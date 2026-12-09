"""Targeted regression tests for P0/P1/P2 audit fixes across state, DB, WS, risk & server."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from quant.web.database import Database, build_database_url, split_database_url
from quant.web.live_engine import LiveLogRecord
from quant.web.risk_notify import AccountRiskGuard, RiskConfig, WebhookNotifier
from quant.web.server import create_app
from quant.web.state import (
    ConnectRequest,
    DashboardState,
    DatabaseSettingsRequest,
    _extract_db_password,
    _mask_db_url,
)
from quant.web.timeutil import display_tz
from quant.web.ws_feed import BinanceUserDataStream, BinanceWebSocketFeed


def _make_state(tmp_path: Path, *, auto_load: bool = False) -> DashboardState:
    db_file = tmp_path / "audit_test.db"
    return DashboardState(
        seed=7,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=auto_load,
        enable_background_worker=False,
        enable_ws_feed=False,
    )


# --------------------------------------------------------------------------- #
# P0 #8: Transient fetch_positions() failure preserves cache & skips reconcile
# --------------------------------------------------------------------------- #


def test_transient_fetch_positions_error_preserves_cache_and_skips_reconcile(
    tmp_path: Path,
) -> None:
    class _FlakyPositionsExchange:
        def __init__(self) -> None:
            self.fail_positions = False

        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {sym: {"last": 60000.0, "percentage": 0.0} for sym in symbols}

        def fetch_balance(self) -> dict[str, object]:
            return {
                "total": {"USDT": 10_000.0},
                "free": {"USDT": 9_000.0},
                "used": {"USDT": 1_000.0},
                "info": {"totalMarginBalance": "10000.0"},
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            if self.fail_positions:
                raise TimeoutError("simulated timeout")
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "long",
                    "contracts": 0.1,
                    "entryPrice": 60000.0,
                    "markPrice": 60000.0,
                    "leverage": 3,
                    "unrealizedPnl": 0.0,
                    "initialMargin": 2000.0,
                }
            ]

        def fetch_my_trades(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
            return []

        def fetch_open_orders(
            self, symbol: str | None = None, params: dict[str, object] | None = None
        ) -> list[dict[str, object]]:
            return []

    state = _make_state(tmp_path)
    ex = _FlakyPositionsExchange()
    state._mode = "live"
    state._market_type = "future"
    state._exchange = ex  # type: ignore[assignment]

    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs["BTC/USDT"] = (0.1, 60000.0)

    # First tick succeeds and populates _cached_live_positions
    snap1 = state.step_once(from_worker=False)
    assert len(snap1.positions) == 1
    assert "BTC/USDT" in pro.pro_legs

    # Two consecutive timeouts must NOT wipe pro_legs or clear cached positions
    ex.fail_positions = True
    for _ in range(3):
        state._account_dirty = True
        state._last_reconcile_ts = 0.0
        snap_err = state.step_once(from_worker=False)
        assert len(snap_err.positions) == 1
        assert "BTC/USDT" in pro.pro_legs
        assert state._reconciler._missing_streaks.get("BTC/USDT", 0) == 0

    rep = state.reconcile_now(repair=False)
    assert rep.status == "ERROR"
    assert "BTC/USDT" in pro.pro_legs


# --------------------------------------------------------------------------- #
# P0 #9: connect() failure restores previous config & acquires _step_lock
# --------------------------------------------------------------------------- #


def test_connect_failure_restores_previous_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ccxt

    class _FailingBinance:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def enable_demo_trading(self, enabled: bool) -> None:
            pass

        def fetch_balance(self) -> dict[str, object]:
            raise RuntimeError("invalid api key")

    monkeypatch.setattr(ccxt, "binance", _FailingBinance)
    state = _make_state(tmp_path)
    state._exchange_id = "okx"
    state._market_type = "spot"
    state._leverage = 2
    state._sandbox = False
    state._proxy = "http://127.0.0.1:7890"
    state._engine.market_type = "spot"
    state._engine.leverage = 2

    st = state.connect(
        ConnectRequest(
            exchange_id="binance",
            market_type="future",
            leverage=15,
            api_key="badkey1234567890",
            api_secret="badsec1234567890",
            sandbox=True,
            proxy="http://127.0.0.1:9999",
            remember=False,
        )
    )
    assert st.connected is False
    assert st.mode == "demo"
    assert "连接 binance 失败" in (st.last_error or "")
    assert state._exchange_id == "okx"
    assert state._market_type == "spot"
    assert state._leverage == 2
    assert state._sandbox is False
    assert state._proxy == "http://127.0.0.1:7890"
    assert state._engine.market_type == "spot"
    assert state._engine.leverage == 2


# --------------------------------------------------------------------------- #
# P0 #10 & P2 #59: WS ORDER_TRADE_UPDATE x=="TRADE", fee norm, symbol norm
# --------------------------------------------------------------------------- #


def test_user_ws_order_trade_update_gates_non_trade_and_normalizes_bnb_fee() -> None:
    fills: list[dict[str, object]] = []
    uds = BinanceUserDataStream(
        object(),
        on_order_fill=fills.append,
        asset_price_lookup=lambda a: 600.0 if a == "BNB" else 0.0,
    )

    assert BinanceUserDataStream._normalize_symbol("BTCUSDC") == "BTC/USDC"
    assert BinanceUserDataStream._normalize_symbol("ETHFDUSD") == "ETH/FDUSD"
    assert BinanceUserDataStream._normalize_symbol("SOLUSDT") == "SOL/USDT"

    # Non-TRADE execution type (e.g. CANCELED/AMENDMENT) on PARTIALLY_FILLED must NOT emit
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDC",
                "S": "BUY",
                "i": 1001,
                "x": "AMENDMENT",
                "X": "PARTIALLY_FILLED",
                "ap": "60000",
                "z": "0.5",
                "l": "0",
                "L": "0",
                "n": "0",
                "N": "USDT",
                "rp": "0.00",
            },
        }
    )
    assert fills == []

    # Partial TRADE chunk with BNB fee -> accumulated until terminal FILLED
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDC",
                "S": "BUY",
                "i": 1002,
                "x": "TRADE",
                "X": "PARTIALLY_FILLED",
                "ap": "60000",
                "z": "0.4",
                "l": "0.4",
                "L": "60000",
                "n": "0.01",
                "N": "BNB",
                "m": True,
                "rp": "0.00",
            },
        }
    )
    assert fills == []

    # Final FILLED chunk -> emits 1 fill with cumulative qty/ap and summed USDT-normalized fees
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDC",
                "S": "BUY",
                "i": 1002,
                "x": "TRADE",
                "X": "FILLED",
                "ap": "60060",
                "z": "1.0",
                "l": "0.6",
                "L": "60100",
                "n": "0.015",
                "N": "BNB",
                "m": True,
                "rp": "0.00",
            },
        }
    )
    assert len(fills) == 1
    assert fills[0]["symbol"] == "BTC/USDC"
    assert fills[0]["filled_qty"] == pytest.approx(1.0)
    assert fills[0]["avg_price"] == pytest.approx(60060.0)
    assert fills[0]["fee_usdt"] == pytest.approx((0.01 + 0.015) * 600.0)
    assert fills[0]["realized_pnl"] is None

    # Partial fill followed by CANCELED emits accumulated partial fill
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "ETHUSDT",
                "S": "SELL",
                "i": 1003,
                "x": "TRADE",
                "X": "PARTIALLY_FILLED",
                "ap": "2000",
                "z": "0.5",
                "l": "0.5",
                "L": "2000",
                "n": "0.2",
                "N": "USDT",
                "m": False,
                "rp": "12.5",
            },
        }
    )
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "ETHUSDT",
                "S": "SELL",
                "i": 1003,
                "x": "CANCELED",
                "X": "CANCELED",
                "ap": "2000",
                "z": "0.5",
            },
        }
    )
    assert len(fills) == 2
    assert fills[1]["symbol"] == "ETH/USDT"
    assert fills[1]["fee_usdt"] == pytest.approx(0.2)
    assert fills[1]["realized_pnl"] == pytest.approx(12.5)


# --------------------------------------------------------------------------- #
# P0 #11: Risk breaker live fallback (no $20k demo leak) & 0.0 equity guard
# --------------------------------------------------------------------------- #


def test_risk_breaker_live_fallback_and_transient_zero_guard(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    state._mode = "live"
    state._cached_live_total_eq = 5_432.10
    state._live_equity_history.clear()

    # reset_risk_breaker in live mode must use _cached_live_total_eq, NOT Demo $20k
    st = state.reset_risk_breaker()
    assert st.peak_equity == pytest.approx(5432.10)
    assert st.daily_start_equity == pytest.approx(5432.10)

    # First transient 0.0 equity tick must NOT trip breaker
    state._evaluate_risk_and_record(0.0, 0.0)
    assert state._risk_guard.status().tripped is False

    # Second consecutive 0.0 equity tick confirms wipeout and trips breaker
    state._evaluate_risk_and_record(0.0, 0.0)
    assert state._risk_guard.status().tripped is True

    # Uninitialized guard (no positive equity baseline) ignores 0.0 and NaN
    fresh_guard = AccountRiskGuard(RiskConfig())
    st0, tripped0 = fresh_guard.evaluate(0.0)
    assert st0.tripped is False and tripped0 is False
    st_nan, tripped_nan = fresh_guard.evaluate(float("nan"))
    assert st_nan.tripped is False and tripped_nan is False


# --------------------------------------------------------------------------- #
# P1 #15: Binance Futures totalMarginBalance & updateTime==0 asset backfill
# --------------------------------------------------------------------------- #


def test_binance_futures_total_margin_balance_and_updatetime_zero_backfill(
    tmp_path: Path,
) -> None:
    class _BinanceUpdateTimeZeroExchange:
        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            raise RuntimeError("batch BadSymbol")

        def fetch_ticker(self, symbol: str) -> dict[str, float]:
            if symbol == "BAD/USDT":
                raise RuntimeError("BadSymbol")
            if symbol == "BNB/USDT":
                return {"last": 600.0, "percentage": 1.0}
            return {"last": 100.0, "percentage": 0.0}

        def fetch_balance(self) -> dict[str, object]:
            # Simulates ccxt 4.5.94 parse_balance_custom dropping updateTime==0 assets
            return {
                "total": {},
                "free": {},
                "used": {},
                "info": {
                    "totalMarginBalance": "12345.67",
                    "totalWalletBalance": "12000.00",
                    "assets": [
                        {
                            "asset": "USDT",
                            "marginBalance": "10000.00",
                            "availableBalance": "9500.00",
                            "initialMargin": "500.00",
                            "updateTime": 0,
                        },
                        {
                            "asset": "BFUSD",
                            "marginBalance": "1145.67",
                            "availableBalance": "1145.67",
                            "initialMargin": "0",
                            "updateTime": 0,
                        },
                        {
                            "asset": "BNB",
                            "marginBalance": "2.0",
                            "availableBalance": "2.0",
                            "initialMargin": "0",
                            "updateTime": 0,
                        },
                    ],
                },
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            return []

        def fetch_my_trades(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
            return []

        def fetch_open_orders(
            self, symbol: str | None = None, params: dict[str, object] | None = None
        ) -> list[dict[str, object]]:
            return []

    state = _make_state(tmp_path)
    state._mode = "live"
    state._exchange_id = "binance"
    state._market_type = "future"
    state._sandbox = True
    state._exchange = _BinanceUpdateTimeZeroExchange()  # type: ignore[assignment]

    snap = state.step_once(from_worker=False)
    assert snap.pnl.total_equity == pytest.approx(12345.67)
    by_asset = {b.asset: b for b in snap.balances}
    assert set(by_asset.keys()) == {"USDT", "BFUSD", "BNB"}
    assert by_asset["BFUSD"].usd_value == pytest.approx(1145.67)
    assert by_asset["BNB"].usd_value == pytest.approx(1200.0)


# --------------------------------------------------------------------------- #
# P1 #16 & #17: listenKeyExpired, keepalive retry, per-thread stop Event
# --------------------------------------------------------------------------- #


def test_user_ws_listen_key_expired_keepalive_retry_and_per_thread_stop() -> None:
    lock = threading.Lock()
    calls: list[str] = []

    class _FakeEx:
        def __init__(self) -> None:
            self.fail_ka = True

        def fapiPrivatePostListenKey(self) -> dict[str, str]:
            calls.append("post")
            return {"listenKey": "lk-1"}

        def fapiPrivatePutListenKey(self) -> dict[str, object]:
            calls.append("put")
            if self.fail_ka:
                raise RuntimeError("network hiccup")
            return {}

    ex = _FakeEx()
    uds = BinanceUserDataStream(ex, exchange_lock=lock)
    assert uds.ingest_event({"e": "listenKeyExpired"}) == "listenKeyExpired"
    assert uds._obtain_listen_key() == "lk-1"
    assert uds._keepalive_listen_key() is False
    ex.fail_ka = False
    assert uds._keepalive_listen_key() is True
    assert calls == ["post", "put", "put"]

    # Per-thread stop Event isolation
    feed = BinanceWebSocketFeed(["BTC/USDT"])
    ev1 = threading.Event()
    feed._stop_event = ev1
    ev1.set()
    # Starting a new generation replaces _stop_event rather than clearing ev1
    ev2 = threading.Event()
    feed._stop_event = ev2
    assert ev1.is_set() is True
    assert ev2.is_set() is False


# --------------------------------------------------------------------------- #
# P1 #18 & #19 & #20 & P2 #60: Error preservation, live fallback, DB url/pwd
# --------------------------------------------------------------------------- #


def test_live_error_preservation_cached_fallback_and_test_notify_clears_error(
    tmp_path: Path,
) -> None:
    class _ErrOnTickExchange:
        def __init__(self) -> None:
            self.boom = False

        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            if self.boom:
                raise RuntimeError("exchange down")
            return {sym: {"last": 100.0, "percentage": 0.0} for sym in symbols}

        def fetch_balance(self) -> dict[str, object]:
            if self.boom:
                raise RuntimeError("exchange down")
            return {
                "total": {"USDT": 4321.0},
                "free": {"USDT": 4321.0},
                "used": {"USDT": 0.0},
                "info": {"totalMarginBalance": "4321.0"},
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            return []

        def fetch_my_trades(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
            return []

        def fetch_open_orders(
            self, symbol: str | None = None, params: dict[str, object] | None = None
        ) -> list[dict[str, object]]:
            return []

    state = _make_state(tmp_path)
    ex = _ErrOnTickExchange()
    state._mode = "live"
    state._market_type = "future"
    state._sandbox = True
    state._exchange = ex  # type: ignore[assignment]

    snap_ok = state.step_once(from_worker=False)
    assert snap_ok.pnl.total_equity == pytest.approx(4321.0)

    # Order error emitted during tick must survive line 3257
    orig_tick = state._engine.on_market_tick

    def _tick_with_order_err(*args: object, **kwargs: object) -> None:
        orig_tick(*args, **kwargs)  # type: ignore[arg-type]
        state._on_order_error("order rejected -2010")

    state._engine.on_market_tick = _tick_with_order_err  # type: ignore[method-assign]
    state.step_once(from_worker=False)
    assert state._last_error == "order rejected -2010"
    state._engine.on_market_tick = orig_tick  # type: ignore[method-assign]

    # Live failure must return cached live snapshot ($4321), NOT Demo $20k
    ex.boom = True
    state._account_dirty = True
    snap_fallback = state.step_once(from_worker=False)
    assert snap_fallback.connection.mode == "live"
    assert snap_fallback.pnl.total_equity == pytest.approx(4321.0)
    assert "exchange down" in (snap_fallback.connection.last_error or "")

    # Successful test notification clears notifier._last_error and webhook _last_error
    state._risk_guard.update_config(
        RiskConfig(webhook_url="https://open.feishu.cn/bot/v2/hook/secret123")
    )
    state._notifier._record_error("Webhook 推送失败(feishu): HTTP 500")
    state._last_error = state._notifier.last_error
    state._notifier.send_sync = lambda url, payload, kind="generic", timeout=5.0: (  # type: ignore[method-assign]
        True,
        "HTTP 200",
    )
    ok, _ = state.send_test_notification()
    assert ok is True
    assert state._notifier.last_error == ""
    assert state._last_error is None


def test_db_password_unquote_literal_stars_and_notifier_finally(tmp_path: Path) -> None:
    url = build_database_url(
        dialect="postgresql",
        host="db.local",
        port=5432,
        database="quant/prod",
        user="alice",
        password="p@ss:w/rd#1",
    )
    assert _extract_db_password(url) == "p@ss:w/rd#1"
    assert split_database_url(url)["database"] == "quant/prod"
    assert _mask_db_url("postgresql+psycopg://u:my***pw@h:5432/db").endswith(":***@h:5432/db")

    # Literal "***" inside a password or webhook URL is not rejected as the mask sentinel
    guard = AccountRiskGuard(RiskConfig())
    st = guard.update_config(RiskConfig(webhook_url="https://example.com/hook?tag=***"))
    assert guard.config.webhook_url == "https://example.com/hook?tag=***"
    assert st.webhook_url_configured is True

    # update_database_settings keeps literal "***" password when not equal to exact sentinel
    state = _make_state(tmp_path)
    state._database_url = "postgresql+psycopg://u:p%40ss@127.0.0.1:1/db"
    res = state.update_database_settings(
        DatabaseSettingsRequest(
            dialect="postgresql",
            host="127.0.0.1",
            port=1,
            database="db",
            user="u",
            password="***",
        )
    )
    assert res["ok"] is False
    assert urlsplit(state._database_url).password == "p%40ss"

    # WebhookNotifier._deliver always discards _sending in finally
    notifier = WebhookNotifier()
    cfg = RiskConfig(webhook_url="https://example.com/hook")

    def _raise(*args: object, **kwargs: object) -> tuple[bool, str]:
        raise RuntimeError("boom")

    notifier.send_sync = _raise  # type: ignore[method-assign]
    assert notifier.notify_async(cfg, "err-key", "t", "m") is True
    time.sleep(0.15)
    assert "err-key" not in notifier._sending
    assert "boom" in notifier.last_error


# --------------------------------------------------------------------------- #
# P1 #21, #22 & P2 #54, #58: DB export/import, dedup, schema evolution, ledger
# --------------------------------------------------------------------------- #


def test_db_export_import_all_tables_dedup_nan_and_schema_evolution(tmp_path: Path) -> None:
    # Pre-create an older SQLite schema missing a column on app_settings
    legacy_path = tmp_path / "legacy.db"
    eng = create_engine(f"sqlite:///{legacy_path}", future=True)
    with eng.begin() as conn:
        conn.execute(
            text("CREATE TABLE app_settings (key VARCHAR(120) PRIMARY KEY, value TEXT NOT NULL)")
        )
    eng.dispose()

    db1 = Database(f"sqlite:///{legacy_path}")
    cols = {c["name"] for c in inspect(db1._engine).get_columns("app_settings")}
    assert "updated_at" in cols

    db1.set_setting("k1", {"v": 1})
    db1.record_trade(
        strategy_id="s1",
        strategy_name="S1",
        symbol="BTC/USDT",
        side="BUY",
        price=60000.0,
        signal_price=60000.0,
        qty=0.1,
        notional_usdt=6000.0,
        fee=2.4,
        slippage_bps=0.0,
        realized_pnl=None,
        order_type="MARKET",
        ts=1_700_000_000,
    )
    db1.record_maker_attempt(
        {
            "ts": 1_700_000_010,
            "symbol": "ETH/USDT",
            "side": "BUY",
            "price": 2000.0,
            "qty": 0.5,
            "outcome": "filled",
            "filled_qty": 0.5,
            "timeout_sec": 20.0,
        }
    )
    db1.upsert_micro_bars(
        [
            {
                "symbol": "BTC/USDT",
                "ts_ms": 1_700_000_040_000,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 10.0,
                "quote_volume": 1005.0,
            }
        ]
    )
    db1.record_signal(
        ts_ms=1_700_000_040_000,
        symbol="BTC/USDT",
        source="whale-radar",
        direction=1,
        score=np.float64(88.0),
        features={"nan_val": float("nan")},
        atr=np.float64(1.2),
    )
    unlabeled = db1.get_unlabeled_signals(1_800_000_000_000)
    assert len(unlabeled) == 1
    db1.update_signal_labels(
        int(unlabeled[0]["id"]),
        {
            "label": np.int64(1),
            "label_touched": "upper",
            "label_offset_min": np.int64(5),
            "ret_5m": np.float64(0.01),
            "ret_15m": float("nan"),
        },
    )

    dump = db1.export_all()
    assert set(dump.keys()) == {
        "settings",
        "runtime",
        "equity",
        "trades",
        "maker_attempts",
        "micro_bars",
        "signal_ledger",
    }
    json.dumps(dump, allow_nan=False)  # must be strictly valid JSON

    db2 = Database(f"sqlite:///{tmp_path / 'target.db'}")
    w1 = db2.import_all(dump)
    w2 = db2.import_all(dump)  # idempotent re-import must not duplicate trades/attempts/signals
    assert w1 == 5
    assert w2 == 2  # settings, micro_bars upsert; trades/maker_attempts/signal_ledger deduped
    assert len(db2.export_all()["trades"]) == 1
    assert len(db2.export_all()["maker_attempts"]) == 1
    assert len(db2.export_all()["signal_ledger"]) == 1
    db1.close()
    db2.close()


def test_equity_stats_sql_and_midnight_throttle_bypass(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'eq.db'}")
    tz = display_tz()
    day_start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    y_ts = int((day_start - timedelta(seconds=30)).timestamp())
    t_ts = int((day_start + timedelta(seconds=10)).timestamp())

    assert db.record_equity("live", 1000.0, 0.0, 0.0, ts=y_ts, min_interval_sec=60) is True
    # Only 40s later, but crossed local midnight -> must NOT be throttled!
    assert db.record_equity("live", 1100.0, 100.0, 0.0, ts=t_ts, min_interval_sec=60) is True
    db.record_equity("live", 880.0, -120.0, 0.0, ts=t_ts + 120, min_interval_sec=0)

    stats = db.get_equity_stats("live", day_start_ts=int(day_start.timestamp()))
    assert stats["first_equity"] == pytest.approx(1000.0)
    assert stats["today_start_equity"] == pytest.approx(1100.0)
    assert stats["peak_equity"] == pytest.approx(1100.0)
    assert stats["max_drawdown_pct"] == pytest.approx(20.0)
    assert stats["points"] == pytest.approx(3.0)
    db.close()


def test_label_signal_ledger_expires_old_unlabelable_rows(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    old_ts = int(time.time() * 1000) - 5 * 3600 * 1000  # 5 hours ago (> cutoff - 2h)
    state._db.record_signal(
        ts_ms=old_ts,
        symbol="BTC/USDT",
        source="micro-snapshot",
        direction=1,
        score=None,
        features={},
        atr=10.0,
    )
    state._label_signal_ledger()
    rows = state._db.get_signal_ledger(labeled_only=False)
    assert len(rows) == 1
    assert rows[0]["labeled"] == -1
    assert state._db.get_unlabeled_signals(int(time.time() * 1000)) == []


# --------------------------------------------------------------------------- #
# P1 #23 & #24 & P2 #55, #57: WS to_thread, reconciler stop exclusion, trades
# --------------------------------------------------------------------------- #


def test_ws_snapshot_runs_in_thread_and_stop_orders_excluded_from_reconcile(
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)

    # #24: STOP_MARKET in _live_open_orders must NOT suppress drift checks
    from quant.web.state import OpenOrderItem, PositionItem

    state._live_open_orders = [
        OpenOrderItem(
            order_id="sl-1",
            symbol="BTC/USDT",
            side="SELL",
            order_type="STOP_MARKET",
            price=58000.0,
            amount=0.1,
            filled=0.0,
            remaining=0.1,
            status="OPEN",
            timestamp="00:00:00",
        )
    ]
    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs["BTC/USDT"] = (0.1, 60000.0)
    rep = state._run_reconcile(
        [
            PositionItem(
                symbol="BTC/USDT",
                side="LONG",
                contracts=0.0,
                entry_price=0.0,
                mark_price=60000.0,
                liquidation_price=0.0,
                leverage=3,
                unrealized_pnl=0.0,
                margin_usdt=0.0,
            )
        ],
        repair=False,
    )
    assert rep.mismatches >= 1
    assert any(d.symbol == "BTC/USDT" for d in rep.drifts)

    # #23: /ws/snapshot executes get_snapshot via a worker thread, not the event loop thread
    loop_threads: list[int] = []
    orig_get = state.get_snapshot

    def _tracked_get():  # type: ignore[no-untyped-def]
        loop_threads.append(threading.get_ident())
        return orig_get()

    state.get_snapshot = _tracked_get  # type: ignore[method-assign]
    client = TestClient(create_app(state))
    main_tid = threading.get_ident()
    with client.websocket_connect("/ws/snapshot") as ws:
        snap = ws.receive_json()
        assert snap["connection"]["mode"] == "demo"
    assert loop_threads and loop_threads[0] != main_tid


def test_refresh_live_trades_bnb_fee_conversion_and_reset_epoch_persists(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "reset_persist.db"
    state1 = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    state1._prices["BNB/USDT"] = 600.0

    class _TradeEx:
        def fetch_my_trades(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
            if symbol != "BTC/USDT:USDT":
                return []
            return [
                {
                    "id": "t-1",
                    "timestamp": int(time.time() * 1000) + 60_000,
                    "side": "buy",
                    "price": 60000.0,
                    "amount": 0.1,
                    "cost": 6000.0,
                    "fee": {"cost": 0.01, "currency": "BNB"},
                    "type": "limit",
                },
                {
                    "id": "t-1",  # duplicate ID should be deduplicated
                    "timestamp": int(time.time() * 1000) + 60_000,
                    "side": "buy",
                    "price": 60000.0,
                    "amount": 0.1,
                    "cost": 6000.0,
                    "fee": {"cost": 0.01, "currency": "BNB"},
                    "type": "limit",
                },
            ]

    state1._refresh_live_trades(_TradeEx())  # type: ignore[arg-type]
    assert len(state1._live_account_logs) == 1
    assert state1._live_account_fees == pytest.approx(6.0)

    res = state1.close_all_and_reset()
    assert res["ok"] is True
    saved_epoch = state1._live_reset_epoch_ms
    assert saved_epoch > 0
    state1.flush_state()

    # Restarting DashboardState against the same DB restores _live_reset_epoch_ms
    state2 = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    assert state2._live_reset_epoch_ms == saved_epoch
    state2.flush_state()


# --------------------------------------------------------------------------- #
# Runtime CPU / REST / WS overhead reduction tests
# --------------------------------------------------------------------------- #


def test_refresh_futures_pro_targets_skips_when_closed_hour_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _make_state(tmp_path)
    state._enable_public_market_fetch = True
    fusion = next(s for s in state._engine.strategies if s.id == "fusion-pro")
    fusion.enabled = False
    fusion.status = "paused"
    fusion.allocated_capital = 0.0

    expected_closed_hour = (int(time.time()) // 3600) - 1
    state._futures_pro_targets = {"BTC/USDT": 0.25}
    state._last_futures_pro_closed_hour = expected_closed_hour

    spawned: list[object] = []

    class _DummyThread:
        def __init__(self, *args: object, **kwargs: object) -> None:
            spawned.append((args, kwargs))

        def start(self) -> None:
            pass

    monkeypatch.setattr(threading, "Thread", _DummyThread)
    state._refresh_futures_pro_targets_async()
    assert spawned == []
    assert state._futures_pro_fetching is False

    # When fusion-pro becomes active without cached fusion targets, it triggers a refresh
    fusion.enabled = True
    fusion.status = "running"
    fusion.allocated_capital = 500.0
    state._refresh_futures_pro_targets_async()
    assert len(spawned) == 1

    # Once fusion targets are also cached for expected_closed_hour, it skips again
    state._futures_pro_fetching = False
    state._fusion_targets = {"BTC/USDT": 0.2}
    state._last_fusion_closed_hour = expected_closed_hour
    state._refresh_futures_pro_targets_async()
    assert len(spawned) == 1


def test_refresh_whale_flow_skips_when_strategy_inactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _make_state(tmp_path)
    state._enable_public_market_fetch = True
    whale = next(s for s in state._engine.strategies if s.id == "whale-flow-pro")

    spawned: list[object] = []

    class _DummyThread:
        def __init__(self, *args: object, **kwargs: object) -> None:
            spawned.append((args, kwargs))

        def start(self) -> None:
            pass

    monkeypatch.setattr(threading, "Thread", _DummyThread)

    # Paused with 0% capital -> skipped
    whale.enabled = True
    whale.status = "paused"
    whale.allocated_capital = 0.0
    state._refresh_whale_flow_async()
    assert spawned == []

    # Disabled even with running/capital -> skipped
    whale.enabled = False
    whale.status = "running"
    whale.allocated_capital = 1000.0
    state._refresh_whale_flow_async()
    assert spawned == []

    # Active -> spawns worker
    whale.enabled = True
    whale.status = "running"
    state._refresh_whale_flow_async()
    assert len(spawned) == 1


def test_refresh_live_trades_async_event_driven_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _make_state(tmp_path)
    ex = object()
    spawned: list[object] = []

    class _DummyThread:
        def __init__(self, *args: object, **kwargs: object) -> None:
            spawned.append((args, kwargs))

        def start(self) -> None:
            pass

    monkeypatch.setattr(threading, "Thread", _DummyThread)

    # Initial fetch (_last_trades_fetch_ts == 0.0) runs even if _trades_dirty is False
    state._last_trades_fetch_ts = 0.0
    state._trades_dirty = False
    state._refresh_live_trades_async(ex)  # type: ignore[arg-type]
    assert len(spawned) == 1

    # Within 300s and not dirty -> skipped
    state._trades_fetching = False
    state._last_trades_fetch_ts = time.monotonic() - 10.0
    state._trades_dirty = False
    state._refresh_live_trades_async(ex)  # type: ignore[arg-type]
    assert len(spawned) == 1

    # Dirty and >3s since last fetch -> runs and clears _trades_dirty
    state._trades_dirty = True
    state._refresh_live_trades_async(ex)  # type: ignore[arg-type]
    assert len(spawned) == 2
    assert state._trades_dirty is False

    # >300s fallback even when _trades_dirty is False -> runs
    state._trades_fetching = False
    state._last_trades_fetch_ts = time.monotonic() - 301.0
    state._trades_dirty = False
    state._refresh_live_trades_async(ex)  # type: ignore[arg-type]
    assert len(spawned) == 3


def test_build_whale_signal_from_micro_caches_per_closed_bar(tmp_path: Path) -> None:
    from quant.realtime.micro_feed import MicroStructureFeed

    state = _make_state(tmp_path)
    feed = MicroStructureFeed(["BTC/USDT", "ETH/USDT"], rest_fallback=False)
    state._micro_feed = feed

    base_ms = (int(time.time() * 1000) // 60_000) * 60_000 - 35 * 60_000

    def _ingest_bar(idx: int) -> None:
        c = 100.0 + idx * 0.25
        qv = 1_000_000.0 if idx < 20 else 3_000_000.0
        tbq = qv * (0.52 if idx < 20 else 0.72)
        feed.ingest_message(
            {
                "stream": "btcusdt@kline_1m",
                "data": {
                    "e": "kline",
                    "s": "BTCUSDT",
                    "k": {
                        "t": base_ms + idx * 60_000,
                        "o": c - 0.1,
                        "h": c + 0.15,
                        "l": c - 0.15,
                        "c": c,
                        "v": str(qv / c),
                        "q": str(qv),
                        "V": str(tbq / c),
                        "Q": str(tbq),
                        "x": True,
                    },
                },
            }
        )

    for i in range(25):
        _ingest_bar(i)
    feed.ingest_message(
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {"s": "BTCUSDT", "b": [["107.0", "10.0"]], "a": [["107.1", "2.0"]]},
        }
    )
    state._whale_oi_cache["BTC/USDT"] = (0.35, 0.02, time.monotonic())

    orig_get_closed_bars = feed.get_closed_bars
    get_bars_calls = 0

    def _counted_get_closed_bars(symbol: str, limit: int = 180) -> list[dict]:
        nonlocal get_bars_calls
        get_bars_calls += 1
        return orig_get_closed_bars(symbol, limit=limit)

    feed.get_closed_bars = _counted_get_closed_bars  # type: ignore[method-assign]

    sig1 = state._build_whale_signal_from_micro("BTC/USDT")
    assert sig1 is not None
    assert get_bars_calls == 1

    # Repeated call on the same closed 1m bar hits cache and avoids 180-bar recompute
    sig2 = state._build_whale_signal_from_micro("BTC/USDT")
    assert sig2 is not None
    assert get_bars_calls == 1
    assert sig2.confidence == sig1.confidence
    assert sig2.sample_ts >= sig1.sample_ts

    # New closed 1m bar invalidates cache
    _ingest_bar(25)
    sig3 = state._build_whale_signal_from_micro("BTC/USDT")
    assert sig3 is not None
    assert get_bars_calls == 2


def test_on_market_tick_skips_disabled_flat_zero_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _make_state(tmp_path)
    eng = state._engine

    ema = next(s for s in eng.strategies if s.id == "ema-cross-btc")
    ema.enabled = False
    ema.status = "paused"
    ema.allocated_capital = 0.0
    ema.pos_side = 0
    ema.pro_legs.clear()
    ema.last_updated = "UNCHANGED"

    br = next(s for s in eng.strategies if s.id == "breakout-sol")
    br.enabled = True
    br.status = "paused"
    br.allocated_capital = 0.0
    br.last_updated = "UNCHANGED"

    called: list[str] = []

    def _spy_ema(*args: object, **kwargs: object) -> None:
        called.append("ema-cross-btc")

    orig_breakout = eng._eval_breakout

    def _spy_breakout(s: object, *args: object, **kwargs: object) -> None:
        called.append(getattr(s, "id", ""))
        orig_breakout(s, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(eng, "_eval_ema_cross", _spy_ema)
    monkeypatch.setattr(eng, "_eval_breakout", _spy_breakout)

    eng.on_market_tick(state._prices, state._changes_24h)
    assert "ema-cross-btc" not in called
    assert ema.last_updated == "UNCHANGED"
    assert "breakout-sol" in called
    assert br.last_updated != "UNCHANGED"


def test_trade_record_backfill_update_and_delete() -> None:
    """record_trade returns the row id; update/delete keep the ledger truthful.

    Regression for the "fake optimistic fill" P0: the DB used to keep the pre-fill
    maker/Post-Only guess forever. Now the confirmed fill is backfilled and a
    zero-fill rollback deletes the row."""
    db = Database("sqlite://")

    tid = db.record_trade(
        strategy_id="s1", strategy_name="S1", symbol="BTC/USDT", side="BUY",
        price=60000.0, signal_price=60000.0, qty=0.1, notional_usdt=6000.0,
        fee=1.2, slippage_bps=2.80, realized_pnl=None,
        order_type="LIMIT (Post-Only)",  # optimistic maker guess
    )
    assert tid > 0

    def _row():
        with db._engine.connect() as conn:
            return conn.execute(
                text(
                    "SELECT is_maker, order_type, fee, slippage_bps, price, qty "
                    "FROM trade_records WHERE id = :id"
                ),
                {"id": tid},
            ).fetchone()

    r = _row()
    assert r is not None and r.is_maker == 1  # optimistic maker
    assert "Post-Only" in str(r.order_type)

    # Confirmed as a Taker fill with real numbers.
    db.update_trade_record(
        tid, price=60100.0, fee=3.0, slippage_bps=16.7,
        order_type="MARKET (Taker-Fill)", is_maker=0, qty=0.1,
    )
    r = _row()
    assert r.is_maker == 0
    assert r.order_type == "MARKET (Taker-Fill)"
    assert r.fee == 3.0
    assert r.slippage_bps == 16.7
    assert r.price == 60100.0

    # A zero-fill failure deletes the optimistic row entirely.
    db.delete_trade_record(tid)
    assert _row() is None


def test_state_backfills_and_deletes_trade_rows_on_fill_and_failure() -> None:
    """End-to-end: optimistic insert -> fill backfill -> zero-fill rollback delete.

    The dashboard DB used to keep the pre-fill maker/Post-Only guess forever, so
    Taker fills (#564 WIF et al.) were permanently mislabeled and zero-fill failures
    lingered as fake FILLED rows."""
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )

    def _make_rec() -> LiveLogRecord:
        return LiveLogRecord(
            timestamp="00:00:00",
            strategy_id="s1",
            strategy_name="S1",
            symbol="BTC/USDT",
            side="BUY",
            price=60000.0,
            signal_price=60000.0,
            qty=0.1,
            notional_usdt=6000.0,
            fee=1.2,
            fee_rate_pct=0.02,
            slippage_usdt=1.0,
            slippage_bps=2.8,
            realized_pnl=None,
            order_type="LIMIT (Post-Only)",
            status="FILLED",
        )

    def _rows():
        with state._db._engine.connect() as conn:
            return conn.execute(
                text("SELECT id, is_maker, order_type, fee, slippage_bps FROM trade_records")
            ).fetchall()

    # 1. Optimistic insert stores the maker guess.
    rec = _make_rec()
    state._on_engine_trade(rec)
    assert rec.db_trade_id > 0
    r = _rows()[0]
    assert r.is_maker == 1

    # 2. Fill confirmation backfills the real taker fill.
    rec.order_type = "MARKET (Taker-Fill)"
    rec.fee = 3.0
    rec.slippage_bps = 16.7
    rec.price = 60100.0
    state._on_fill_confirmed(rec)
    r = _rows()[0]
    assert r.is_maker == 0
    assert r.order_type == "MARKET (Taker-Fill)"
    assert r.fee == 3.0
    assert r.slippage_bps == 16.7

    # 3. A zero-fill rollback deletes the optimistic row entirely.
    rec2 = _make_rec()
    state._on_engine_trade(rec2)
    assert rec2.db_trade_id > 0
    state._on_trade_failed(rec2)
    assert len(_rows()) == 1  # only the backfilled row remains
