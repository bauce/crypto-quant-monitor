"""Tests for the secret-key-authenticated Debug & Post-Mortem API."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quant.web.server import create_app
from quant.web.state import ConnectRequest, DashboardState


def _make_state(db_url: str = "sqlite://") -> DashboardState:
    return DashboardState(
        seed=7,
        enable_public_market_fetch=False,
        database_url=db_url,
        auto_load_saved=False,
        enable_background_worker=False,
    )


def _basic_auth_header(user: str, password: str) -> str:
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


def test_debug_key_lifecycle_persistence_and_rotation(tmp_path: Path) -> None:
    db_file = tmp_path / "debug_life.db"
    db_url = f"sqlite:///{db_file}"

    state1 = _make_state(db_url=db_url)
    client1 = TestClient(create_app(state1))

    # Before any key is created, verify_debug_key returns False and does not create one.
    assert state1.verify_debug_key("qdbg_anything") is False
    assert state1._db.get_setting("debug_api_key") is None

    # GET /api/settings/debug lazily creates and persists a qdbg_* key.
    r1 = client1.get("/api/settings/debug")
    assert r1.status_code == 200
    assert r1.headers.get("cache-control") == "no-store"
    d1 = r1.json()
    key1 = d1["key"]
    assert key1.startswith("qdbg_")
    assert d1["enabled"] is True
    assert d1["header_name"] == "X-Debug-Key"
    assert d1["created_at"] > 0

    # Key persists across a new DashboardState pointing to the same SQLite DB.
    state2 = _make_state(db_url=db_url)
    client2 = TestClient(create_app(state2))
    r2 = client2.get("/api/settings/debug")
    assert r2.status_code == 200
    assert r2.json()["key"] == key1
    assert client2.get("/api/debug", headers={"X-Debug-Key": key1}).status_code == 200

    # Reset generates a new key and immediately invalidates the old key.
    r_reset = client2.post("/api/settings/debug/reset")
    assert r_reset.status_code == 200
    assert r_reset.headers.get("cache-control") == "no-store"
    key2 = r_reset.json()["key"]
    assert key2.startswith("qdbg_")
    assert key2 != key1

    assert client2.get("/api/debug/system", headers={"X-Debug-Key": key1}).status_code == 401
    assert client2.get("/api/debug/system", headers={"X-Debug-Key": key2}).status_code == 200


def test_debug_key_env_seed_and_reset_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_DEBUG_KEY", "qdbg_seeded_from_env_12345")
    state = _make_state()
    client = TestClient(create_app(state))

    # Seeded key works immediately even before visiting /api/settings/debug.
    resp = client.get("/api/debug/system", headers={"X-Debug-Key": "qdbg_seeded_from_env_12345"})
    assert resp.status_code == 200

    # Resetting replaces the env-seeded key in app_settings and rejects the old seed.
    r_reset = client.post("/api/settings/debug/reset")
    assert r_reset.status_code == 200
    new_key = r_reset.json()["key"]
    assert new_key != "qdbg_seeded_from_env_12345"
    assert (
        client.get(
            "/api/debug/system", headers={"X-Debug-Key": "qdbg_seeded_from_env_12345"}
        ).status_code
        == 401
    )
    assert client.get("/api/debug/system", headers={"X-Debug-Key": new_key}).status_code == 200


def test_debug_auth_matrix_and_dashboard_password_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DASHBOARD_USER", "admin")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "pw_super_secret")
    state = _make_state()
    client = TestClient(create_app(state))

    # Settings endpoints require Basic Auth when DASHBOARD_PASSWORD is set.
    assert client.get("/api/settings/debug").status_code == 401
    assert client.post("/api/settings/debug/reset").status_code == 401

    basic_hdr = {"Authorization": _basic_auth_header("admin", "pw_super_secret")}
    settings_resp = client.get("/api/settings/debug", headers=basic_hdr)
    assert settings_resp.status_code == 200
    dbg_key = settings_resp.json()["key"]

    # Basic Auth alone cannot access /api/debug/* endpoints.
    for path in (
        "/api/debug",
        "/api/debug/system",
        "/api/debug/runtime",
        "/api/debug/postmortem",
        "/api/debug/db/overview",
        "/api/debug/db/table/trade_records",
    ):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=basic_hdr).status_code == 401
        assert client.get(path, headers={"X-Debug-Key": "wrong_key"}).status_code == 401

    assert client.post("/api/debug/db/query", json={"sql": "SELECT 1"}).status_code == 401
    assert (
        client.post(
            "/api/debug/db/query", json={"sql": "SELECT 1"}, headers=basic_hdr
        ).status_code
        == 401
    )

    # Debug key alone works for all GET & POST /api/debug/* endpoints without Basic Auth.
    r_hdr = client.get("/api/debug/system", headers={"X-Debug-Key": dbg_key})
    assert r_hdr.status_code == 200
    assert r_hdr.headers.get("cache-control") == "no-store"

    r_bearer = client.get("/api/debug/runtime", headers={"Authorization": f"Bearer {dbg_key}"})
    assert r_bearer.status_code == 200

    r_query_param = client.get(f"/api/debug/db/overview?key={dbg_key}")
    assert r_query_param.status_code == 200

    r_sql = client.post(
        "/api/debug/db/query",
        headers={"X-Debug-Key": dbg_key},
        json={"sql": "SELECT 1 AS ok"},
    )
    assert r_sql.status_code == 200
    assert r_sql.json()["rows"] == [{"ok": 1}]


def test_postmortem_and_loss_breakdown_math() -> None:
    state = _make_state()
    now_ts = int(time.time())

    # Seed equity and a mix of winning/losing trades.
    state._db.record_equity("demo", 10_000.0, 0.0, 0.0)
    state._db.record_trade(
        ts=now_ts - 300,
        strategy_id="futures-pro",
        strategy_name="FuturesPro V5",
        symbol="BTC/USDT",
        side="SELL",
        price=60_000.0,
        signal_price=60_060.0,
        qty=0.1,
        notional_usdt=6_000.0,
        fee=2.4,
        slippage_bps=10.0,
        realized_pnl=-120.0,
        order_type="MARKET_STOP",
    )
    state._db.record_trade(
        ts=now_ts - 200,
        strategy_id="futures-pro",
        strategy_name="FuturesPro V5",
        symbol="ETH/USDT",
        side="BUY",
        price=3_000.0,
        signal_price=3_000.0,
        qty=1.0,
        notional_usdt=3_000.0,
        fee=0.6,
        slippage_bps=2.0,
        realized_pnl=45.0,
        order_type="POST-ONLY",
    )
    state._db.record_trade(
        ts=now_ts - 100,
        strategy_id="cs-neutral",
        strategy_name="CS50 中性",
        symbol="SOL/USDT",
        side="BUY",
        price=150.0,
        signal_price=150.0,
        qty=10.0,
        notional_usdt=1_500.0,
        fee=0.3,
        slippage_bps=0.0,
        realized_pnl=None,  # open entry trade
        order_type="POST-ONLY",
    )

    client = TestClient(create_app(state))
    dbg_key = client.get("/api/settings/debug").json()["key"]
    hdr = {"X-Debug-Key": dbg_key}

    pm_resp = client.get("/api/debug/postmortem?days=7&trade_limit=50&log_limit=20", headers=hdr)
    assert pm_resp.status_code == 200
    pm = pm_resp.json()

    assert pm["window_days"] == 7
    assert pm["mode"] == "demo"
    assert "system" in pm
    assert "runtime" in pm
    assert "strategy_attribution" in pm
    assert "execution_diagnostics" in pm
    assert "drift_monitor" in pm

    lb = pm["loss_breakdown"]
    summary = lb["summary"]
    assert summary["total_trades"] == 3
    assert summary["closed_trades"] == 2
    assert summary["win_trades"] == 1
    assert summary["loss_trades"] == 1
    assert summary["win_rate_pct"] == 50.0
    assert summary["gross_profit_usdt"] == 45.0
    assert summary["gross_loss_usdt"] == -120.0
    assert summary["net_realized_pnl_usdt"] == -75.0
    assert summary["total_fees_usdt"] == pytest.approx(3.3, rel=1e-4)
    assert summary["net_after_fees_usdt"] == pytest.approx(-78.3, rel=1e-4)
    # 6000*10/10000 + 3000*2/10000 = 6.0 + 0.6 = 6.6
    assert summary["est_slippage_cost_usdt"] == pytest.approx(6.6, rel=1e-4)
    assert summary["profit_factor"] == pytest.approx(0.375, rel=1e-3)

    # Worst trades sorted most-negative first
    assert len(lb["worst_trades"]) == 2
    assert lb["worst_trades"][0]["symbol"] == "BTC/USDT"
    assert lb["worst_trades"][0]["realized_pnl"] == -120.0

    # Strategy breakdown sorted worst net_after_fees_usdt first
    assert lb["by_strategy"][0]["strategy_id"] == "futures-pro"
    assert lb["by_symbol"][0]["symbol"] == "BTC/USDT"
    assert lb["by_order_type"][0]["order_type"] == "MARKET_STOP"
    assert len(lb["by_utc_day"]) == 1
    assert len(lb["recent_trades"]) == 3


def test_db_overview_table_filters_and_secret_redaction() -> None:
    state = _make_state()
    state._save_credentials(
        ConnectRequest(
            exchange_id="okx",
            api_key="my_super_live_key_9876",
            api_secret="my_super_secret_abcdef",
            passphrase="my_passphrase_xyz",
            sandbox=True,
            remember=True,
        )
    )
    state._risk_guard._config.webhook_url = "https://open.feishu.cn/open-apis/bot/v2/hook/secret123"
    state._force_save_runtime_state()
    state._db.record_trade(
        ts=int(time.time()),
        strategy_id="macro-trend",
        strategy_name="MacroTrend",
        symbol="ETH/USDT",
        side="BUY",
        price=3200.0,
        signal_price=3200.0,
        qty=0.5,
        notional_usdt=1600.0,
        fee=0.5,
        slippage_bps=1.5,
        realized_pnl=-10.0,
        order_type="POST-ONLY",
    )

    client = TestClient(create_app(state))
    dbg_key = client.get("/api/settings/debug").json()["key"]
    hdr = {"X-Debug-Key": dbg_key}

    ov = client.get("/api/debug/db/overview", headers=hdr).json()
    table_names = {t["name"] for t in ov["tables"]}
    assert {
        "app_settings",
        "runtime_state",
        "equity_points",
        "trade_records",
        "maker_attempts",
        "micro_bars",
        "signal_ledger",
        "intraday_funding_snapshots",
    }.issubset(table_names)

    # Filtering on trade_records works and unknown tables return 404.
    tr_resp = client.get(
        "/api/debug/db/table/trade_records?symbol=ETH/USDT&strategy_id=macro-trend",
        headers=hdr,
    )
    assert tr_resp.status_code == 200
    assert tr_resp.json()["total_count"] == 1
    assert tr_resp.json()["rows"][0]["symbol"] == "ETH/USDT"

    assert client.get("/api/debug/db/table/no_such_table", headers=hdr).status_code == 404

    # app_settings redacts api_secret, passphrase, api_key, and debug_api_key.
    settings_tbl = client.get("/api/debug/db/table/app_settings", headers=hdr).json()
    raw_dump = json.dumps(settings_tbl)
    assert "my_super_secret_abcdef" not in raw_dump
    assert "my_passphrase_xyz" not in raw_dump
    assert "my_super_live_key_9876" not in raw_dump
    assert dbg_key not in raw_dump
    by_key = {r["key"]: json.loads(r["value"]) for r in settings_tbl["rows"]}
    assert by_key["api_credentials"]["api_key"] == "my_s****9876"
    assert by_key["api_credentials"]["api_secret"] == "***REDACTED***"
    assert by_key["api_credentials"]["passphrase"] == "***REDACTED***"
    assert by_key["debug_api_key"]["key"] == "***REDACTED***"

    # runtime_state masks webhook_url.
    rt_tbl = client.get("/api/debug/db/table/runtime_state", headers=hdr).json()
    rt_dump = json.dumps(rt_tbl)
    assert "secret123" not in rt_dump
    rt_payload = json.loads(rt_tbl["rows"][0]["payload"])
    assert "***" in rt_payload["risk_guard"]["config"]["webhook_url"]


def test_readonly_sql_query_guardrails_and_writability_restored() -> None:
    state = _make_state()
    now_ts = int(time.time())
    state._db.record_trade(
        ts=now_ts,
        strategy_id="futures-pro",
        strategy_name="FuturesPro V5",
        symbol="BTC/USDT",
        side="BUY",
        price=60_000.0,
        signal_price=60_000.0,
        qty=0.05,
        notional_usdt=3_000.0,
        fee=1.0,
        slippage_bps=2.0,
        realized_pnl=15.0,
        order_type="POST-ONLY",
    )
    state._db.record_trade(
        ts=now_ts + 1,
        strategy_id="futures-pro",
        strategy_name="FuturesPro V5",
        symbol="SOL/USDT",
        side="SELL",
        price=140.0,
        signal_price=140.0,
        qty=5.0,
        notional_usdt=700.0,
        fee=0.3,
        slippage_bps=3.0,
        realized_pnl=-25.0,
        order_type="MARKET",
    )

    client = TestClient(create_app(state))
    dbg_key = client.get("/api/settings/debug").json()["key"]
    hdr = {"X-Debug-Key": dbg_key}

    # Valid SELECT, WITH, and EXPLAIN QUERY PLAN SELECT queries succeed.
    r1 = client.post(
        "/api/debug/db/query",
        headers=hdr,
        json={
            "sql": "SELECT symbol, realized_pnl FROM trade_records ORDER BY id ASC;",
            "limit": 1,
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["row_count"] == 1
    assert b1["truncated"] is True
    assert b1["rows"][0]["symbol"] == "BTC/USDT"

    r_cte = client.post(
        "/api/debug/db/query",
        headers=hdr,
        json={
            "sql": (
                "WITH agg AS ("
                "SELECT symbol, SUM(realized_pnl) AS pnl FROM trade_records GROUP BY symbol"
                ") SELECT * FROM agg ORDER BY pnl ASC"
            )
        },
    )
    assert r_cte.status_code == 200
    assert r_cte.json()["rows"][0]["symbol"] == "SOL/USDT"

    r_exp = client.post(
        "/api/debug/db/query",
        headers=hdr,
        json={"sql": "EXPLAIN QUERY PLAN SELECT * FROM trade_records"},
    )
    assert r_exp.status_code == 200

    # Blocked mutating / multi-statement / comment queries return 400.
    for bad_sql in (
        "",
        "INSERT INTO trade_records (ts) VALUES (1)",
        "UPDATE trade_records SET fee = 0",
        "DELETE FROM trade_records",
        "DROP TABLE trade_records",
        "ALTER TABLE trade_records ADD COLUMN x INT",
        "PRAGMA table_info(trade_records)",
        "SELECT * FROM trade_records; DROP TABLE trade_records",
        "SELECT * FROM trade_records -- comment",
        "SELECT /* comment */ * FROM trade_records",
    ):
        resp = client.post("/api/debug/db/query", headers=hdr, json={"sql": bad_sql})
        assert resp.status_code == 400, f"Expected 400 for {bad_sql!r}, got {resp.status_code}"

    # Queries referencing app_settings or runtime_state return 403.
    for secret_sql in (
        "SELECT * FROM app_settings",
        "SELECT payload FROM runtime_state",
    ):
        resp = client.post("/api/debug/db/query", headers=hdr, json={"sql": secret_sql})
        assert resp.status_code == 403

    # Verify SQLite PRAGMA query_only was restored so subsequent writes still work.
    state._db.record_equity("demo", 10_123.0, 123.0, 1.3)
    eq_stats = state._db.get_equity_stats("demo")
    assert eq_stats["points"] == 1.0
    assert eq_stats["peak_equity"] == 10_123.0


def test_debug_runtime_and_postmortem_with_cached_snapshot_and_numpy_meta() -> None:
    import numpy as np
    import pandas as pd

    state = _make_state()
    client = TestClient(create_app(state))
    dbg_key = client.get("/api/settings/debug").json()["key"]
    hdr = {"X-Debug-Key": dbg_key}

    # Populate state._latest_snapshot via /api/snapshot (this previously caused AttributeError)
    # and store numpy/Timestamp/set values in meta dicts.
    assert client.get("/api/snapshot").status_code == 200
    state._latest_snapshot = state.get_snapshot()
    state._cs_neutral_meta = {
        "valid_coins": np.int64(50),
        "net_beta": np.float64(0.0123),
        "nan_val": np.float64(float("nan")),
        "last_bar": pd.Timestamp("2026-12-09T03:00:00Z"),
        "tags": {"b", "a"},
    }

    rt_resp = client.get("/api/debug/runtime", headers=hdr)
    assert rt_resp.status_code == 200
    rt_body = rt_resp.json()
    assert rt_body["snapshot_cached"] is True
    assert rt_body["snapshot"]["updated_at"] != ""
    meta = rt_body["model_targets"]["cs_neutral_meta"]
    assert meta["valid_coins"] == 50
    assert meta["nan_val"] is None
    assert meta["last_bar"].startswith("2026-12-09")
    assert meta["tags"] == ["a", "b"]

    pm_resp = client.get("/api/debug/postmortem?days=7", headers=hdr)
    assert pm_resp.status_code == 200
    assert "loss_breakdown" in pm_resp.json()
