"""Unified relational persistence layer (SQLite / PostgreSQL / MySQL).

The monitoring dashboard previously scattered state across three JSON/SQLite
files (``.env.api.json``, ``.env.runtime_state.json`` and ``quant_history.db``).
This module consolidates all of it into a single relational database behind one
SQLAlchemy Core engine, selected by ``DATABASE_URL`` (or ``db_config.json``).

Supported dialects:

* ``sqlite:///path/to.db``  (default local fallback)
* ``postgresql+psycopg://user:pass@host:port/db``
* ``mysql+pymysql://user:pass@host:port/db``
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote_plus

from pydantic import BaseModel
from sqlalchemy import (
    BigInteger,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from quant.web.timeutil import display_tz

HistoryRange = Literal["1h", "24h", "7d", "30d"]

_RANGE_SECONDS: dict[str, int] = {
    "1h": 3600,
    "24h": 86_400,
    "7d": 7 * 86_400,
    "30d": 30 * 86_400,
}

_DB_CONFIG_FILE = "db_config.json"

_EMPTY_MEMORY_URLS = {"sqlite://", "sqlite:///:memory:"}


class HistoryEquityPoint(BaseModel):
    timestamp: str
    equity: float


class StrategyAttribution(BaseModel):
    strategy_id: str
    strategy_name: str
    trades_count: int
    closed_trades: int
    wins: int
    win_rate_pct: float
    profit_factor: float
    total_realized_pnl: float
    total_fees: float
    avg_slippage_bps: float
    maker_ratio_pct: float


def resolve_database_url(state_dir: Path | None = None) -> str:
    """Resolve the active database URL: env -> db_config.json -> sqlite default."""
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url

    base = (state_dir or Path(os.getenv("QUANT_STATE_DIR", "."))).expanduser()
    config_path = base / _DB_CONFIG_FILE
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            saved = (data.get("database_url") or "").strip()
            if saved:
                return saved
        except Exception:  # noqa: BLE001
            pass

    return f"sqlite:///{base / 'quant.db'}"


def build_database_url(
    *,
    dialect: str,
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
) -> str:
    """Build a SQLAlchemy URL from the settings-page connection fields."""
    if dialect == "sqlite":
        return f"sqlite:///{database or 'quant.db'}"
    if dialect == "postgresql":
        driver = "psycopg"
    elif dialect == "mysql":
        driver = "pymysql"
    else:
        raise ValueError(f"Unsupported database dialect: {dialect}")

    # 用户名/密码可能包含 @ : / 等保留字符，必须 URL 编码后再拼接
    cred = f"{quote_plus(user)}:{quote_plus(password)}@" if user else ""
    host_part = host or "127.0.0.1"
    port_part = int(port) if port else (5432 if dialect == "postgresql" else 3306)
    return f"{dialect}+{driver}://{cred}{host_part}:{port_part}/{database or 'quant'}"


def split_database_url(url: str) -> dict[str, Any]:
    """Best-effort parse of a SQLAlchemy URL into settings-page fields."""
    from urllib.parse import unquote, urlsplit

    info: dict[str, Any] = {
        "url": url,
        "dialect": "sqlite",
        "host": "",
        "port": 0,
        "database": "",
        "user": "",
    }
    if url.startswith("sqlite"):
        info["dialect"] = "sqlite"
        info["database"] = url.split(":///", 1)[-1] if ":///" in url else ""
        return info

    try:
        parts = urlsplit(url)
    except ValueError:
        return info

    scheme = parts.scheme.split("+")[0]
    info["dialect"] = scheme
    info["host"] = parts.hostname or ""
    info["port"] = parts.port or (5432 if scheme == "postgresql" else 3306)
    info["database"] = unquote((parts.path or "/").lstrip("/"))
    info["user"] = unquote(parts.username or "")
    return info


def test_database_url(url: str) -> str | None:
    """Probe a database URL with ``SELECT 1``; return an error string, else None."""
    if url in _EMPTY_MEMORY_URLS:
        return None
    if url.startswith("sqlite"):
        probe = create_engine(url, future=True)
    else:
        probe = create_engine(
            url, pool_pre_ping=True, future=True, connect_args={"connect_timeout": 5}
        )
    try:
        with probe.connect() as conn:
            conn.execute(text("SELECT 1"))
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    finally:
        probe.dispose()


def save_database_config(state_dir: Path | None, url: str) -> Path:
    """Persist a new database URL to ``db_config.json`` (takes effect on restart)."""
    base = (state_dir or Path(os.environ.get("QUANT_STATE_DIR", "."))).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    config_path = base / _DB_CONFIG_FILE
    config_path.write_text(json.dumps({"database_url": url}, indent=2), encoding="utf-8")
    return config_path


class Database:
    """Thread-safe relational store for settings, runtime state, equity & trades."""

    def __init__(self, url: str) -> None:
        self.url = url
        if url in _EMPTY_MEMORY_URLS:
            engine_kwargs: dict[str, Any] = {
                "connect_args": {"check_same_thread": False},
                "poolclass": StaticPool,
            }
        else:
            engine_kwargs = {"pool_pre_ping": True}
        self._engine: Engine = create_engine(url, future=True, **engine_kwargs)
        self._lock = threading.Lock()
        self._last_eq_ts: dict[str, int] = {}

        meta = MetaData()
        self._settings = Table(
            "app_settings",
            meta,
            Column("key", String(120), primary_key=True),
            Column("value", Text, nullable=False),
            Column("updated_at", Integer, nullable=False),
        )
        self._runtime = Table(
            "runtime_state",
            meta,
            Column("id", Integer, primary_key=True),
            Column("payload", Text, nullable=False),
            Column("updated_at", Integer, nullable=False),
        )
        self._equity = Table(
            "equity_points",
            meta,
            Column("ts", Integer, primary_key=True),
            Column("mode", String(16), primary_key=True),
            Column("equity", Float, nullable=False),
            Column("strategy_pnl", Float, nullable=False),
            Column("total_fees", Float, nullable=False),
        )
        self._trades = Table(
            "trade_records",
            meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("ts", Integer, nullable=False),
            Column("strategy_id", String(64), nullable=False),
            Column("strategy_name", String(160), nullable=False),
            Column("symbol", String(40), nullable=False),
            Column("side", String(8), nullable=False),
            Column("price", Float, nullable=False),
            Column("signal_price", Float, nullable=False),
            Column("qty", Float, nullable=False),
            Column("notional_usdt", Float, nullable=False),
            Column("fee", Float, nullable=False),
            Column("slippage_bps", Float, nullable=False),
            Column("realized_pnl", Float, nullable=True),
            Column("order_type", String(64), nullable=False),
            Column("is_maker", Integer, nullable=False),
        )
        Index("idx_trades_ts", self._trades.c.ts)
        Index("idx_trades_sid", self._trades.c.strategy_id, self._trades.c.ts)
        # One row per POST-ONLY attempt (including orders that never filled) so the
        # maker queue fill model can be calibrated without survivorship bias.
        self._maker_attempts = Table(
            "maker_attempts",
            meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("ts", Integer, nullable=False),
            Column("symbol", String(40), nullable=False),
            Column("side", String(8), nullable=False),
            Column("limit_price", Float, nullable=False),
            Column("qty", Float, nullable=False),
            Column("best_bid", Float, nullable=True),
            Column("best_ask", Float, nullable=True),
            Column("bid_size", Float, nullable=True),
            Column("ask_size", Float, nullable=True),
            Column("outcome", String(24), nullable=False),
            Column("filled_qty", Float, nullable=False),
            Column("timeout_sec", Float, nullable=False),
        )
        Index("idx_maker_ts", self._maker_attempts.c.ts)
        # Closed 1m bars enriched with order-flow aggregates (MicroStructureFeed).
        self._micro_bars = Table(
            "micro_bars",
            meta,
            Column("symbol", String(40), primary_key=True),
            Column("ts_ms", BigInteger, primary_key=True),
            Column("open", Float, nullable=False),
            Column("high", Float, nullable=False),
            Column("low", Float, nullable=False),
            Column("close", Float, nullable=False),
            Column("volume", Float, nullable=False),
            Column("quote_volume", Float, nullable=False),
            Column("taker_buy_base", Float, nullable=False),
            Column("taker_buy_quote", Float, nullable=False),
            Column("cvd_usd", Float, nullable=False),
            Column("big_buy_usd", Float, nullable=False),
            Column("big_sell_usd", Float, nullable=False),
            Column("ofi", Float, nullable=False),
            Column("liq_buy_usd", Float, nullable=False),
            Column("liq_sell_usd", Float, nullable=False),
        )
        # Signal ledger: every recorded directional hypothesis + features, later
        # labeled with triple-barrier outcomes by a delayed job.
        self._signal_ledger = Table(
            "signal_ledger",
            meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("ts_ms", BigInteger, nullable=False),
            Column("symbol", String(40), nullable=False),
            Column("source", String(40), nullable=False),
            Column("direction", Integer, nullable=False),
            Column("score", Float, nullable=True),
            Column("features", Text, nullable=False),
            Column("atr", Float, nullable=False),
            Column("k_atr", Float, nullable=False),
            Column("horizon_min", Integer, nullable=False),
            Column("labeled", Integer, nullable=False, default=0),
            Column("label", Integer, nullable=True),
            Column("label_touched", String(20), nullable=True),
            Column("label_offset_min", Integer, nullable=True),
            Column("ret_5m", Float, nullable=True),
            Column("ret_15m", Float, nullable=True),
            Column("ret_30m", Float, nullable=True),
            Column("ret_60m", Float, nullable=True),
        )
        Index("idx_ledger_ts", self._signal_ledger.c.ts_ms)
        Index("idx_ledger_unlabeled", self._signal_ledger.c.labeled, self._signal_ledger.c.ts_ms)
        meta.create_all(self._engine)

    # ------------------------------------------------------------------ settings

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            with self._engine.connect() as conn:
                raw = conn.execute(
                    select(self._settings.c.value).where(self._settings.c.key == key)
                ).scalar_one_or_none()
        return json.loads(raw) if raw is not None else default

    def set_setting(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        now = int(time.time())
        with self._lock:
            with self._engine.begin() as conn:
                exists = conn.execute(
                    select(self._settings.c.key).where(self._settings.c.key == key)
                ).scalar_one_or_none()
                if exists is not None:
                    conn.execute(
                        update(self._settings)
                        .where(self._settings.c.key == key)
                        .values(value=payload, updated_at=now)
                    )
                else:
                    conn.execute(
                        insert(self._settings).values(key=key, value=payload, updated_at=now)
                    )

    def delete_setting(self, key: str) -> None:
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(delete(self._settings).where(self._settings.c.key == key))

    # ------------------------------------------------------------- runtime state

    def save_runtime_state(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        now = int(time.time())
        with self._lock:
            with self._engine.begin() as conn:
                exists = conn.execute(
                    select(self._runtime.c.id).where(self._runtime.c.id == 1)
                ).scalar_one_or_none()
                if exists is not None:
                    conn.execute(
                        update(self._runtime)
                        .where(self._runtime.c.id == 1)
                        .values(payload=data, updated_at=now)
                    )
                else:
                    conn.execute(
                        insert(self._runtime).values(id=1, payload=data, updated_at=now)
                    )

    def load_runtime_state(self) -> dict[str, Any] | None:
        with self._lock:
            with self._engine.connect() as conn:
                raw = conn.execute(
                    select(self._runtime.c.payload).where(self._runtime.c.id == 1)
                ).scalar_one_or_none()
        return json.loads(raw) if raw is not None else None

    # ---------------------------------------------------------------- equity/trades

    def record_equity(
        self,
        mode: str,
        equity: float,
        strategy_pnl: float,
        total_fees: float,
        ts: int | None = None,
        min_interval_sec: int = 60,
    ) -> bool:
        now_s = int(ts if ts is not None else time.time())
        with self._lock:
            last = self._last_eq_ts.get(mode, 0)
            if min_interval_sec > 0 and (now_s - last) < min_interval_sec:
                return False
            with self._engine.begin() as conn:
                exists = conn.execute(
                    select(self._equity.c.ts).where(
                        self._equity.c.mode == mode, self._equity.c.ts == now_s
                    )
                ).scalar_one_or_none()
                values = {
                    "equity": float(equity),
                    "strategy_pnl": float(strategy_pnl),
                    "total_fees": float(total_fees),
                }
                if exists is not None:
                    conn.execute(
                        update(self._equity)
                        .where(self._equity.c.mode == mode, self._equity.c.ts == now_s)
                        .values(**values)
                    )
                else:
                    conn.execute(
                        insert(self._equity).values(ts=now_s, mode=mode, **values)
                    )
            self._last_eq_ts[mode] = now_s
        return True

    def record_trade(
        self,
        *,
        strategy_id: str,
        strategy_name: str,
        symbol: str,
        side: str,
        price: float,
        signal_price: float,
        qty: float,
        notional_usdt: float,
        fee: float,
        slippage_bps: float,
        realized_pnl: float | None,
        order_type: str,
        ts: int | None = None,
    ) -> None:
        now_s = int(ts if ts is not None else time.time())
        ot_up = order_type.upper()
        is_maker = 1 if ("MAKER" in ot_up or "POST-ONLY" in ot_up) else 0
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    insert(self._trades).values(
                        ts=now_s,
                        strategy_id=strategy_id,
                        strategy_name=strategy_name,
                        symbol=symbol,
                        side=side,
                        price=float(price),
                        signal_price=float(signal_price),
                        qty=float(qty),
                        notional_usdt=float(notional_usdt),
                        fee=float(fee),
                        slippage_bps=float(slippage_bps),
                        realized_pnl=float(realized_pnl) if realized_pnl is not None else None,
                        order_type=order_type,
                        is_maker=is_maker,
                    )
                )

    def record_maker_attempt(self, ev: dict[str, Any]) -> None:
        now_s = int(ev.get("ts") or time.time())
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    insert(self._maker_attempts).values(
                        ts=now_s,
                        symbol=str(ev.get("symbol", "")),
                        side=str(ev.get("side", "")),
                        limit_price=float(ev.get("price") or 0.0),
                        qty=float(ev.get("qty") or 0.0),
                        best_bid=ev.get("best_bid"),
                        best_ask=ev.get("best_ask"),
                        bid_size=ev.get("bid_size"),
                        ask_size=ev.get("ask_size"),
                        outcome=str(ev.get("outcome", "unknown")),
                        filled_qty=float(ev.get("filled_qty") or 0.0),
                        timeout_sec=float(ev.get("timeout_sec") or 0.0),
                    )
                )

    def get_maker_attempts(self, limit: int = 5000) -> list[dict[str, Any]]:
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    select(self._maker_attempts)
                    .order_by(self._maker_attempts.c.ts.asc())
                    .limit(limit)
                ).fetchall()
        return [dict(r._mapping) for r in rows]

    # ----------------------------------------------------------- microstructure

    def upsert_micro_bars(self, bars: list[dict[str, Any]]) -> int:
        """Idempotent write of closed 1m enriched bars keyed by (symbol, ts_ms)."""
        written = 0
        cols = (
            "open", "high", "low", "close", "volume", "quote_volume",
            "taker_buy_base", "taker_buy_quote", "cvd_usd", "big_buy_usd",
            "big_sell_usd", "ofi", "liq_buy_usd", "liq_sell_usd",
        )
        with self._lock:
            with self._engine.begin() as conn:
                for bar in bars:
                    symbol = str(bar.get("symbol", ""))
                    ts_ms = int(bar.get("ts_ms") or 0)
                    if not symbol or ts_ms <= 0:
                        continue
                    vals = {c: float(bar.get(c) or 0.0) for c in cols}
                    exists = conn.execute(
                        select(self._micro_bars.c.ts_ms).where(
                            self._micro_bars.c.symbol == symbol,
                            self._micro_bars.c.ts_ms == ts_ms,
                        )
                    ).scalar_one_or_none()
                    if exists is not None:
                        conn.execute(
                            update(self._micro_bars)
                            .where(
                                self._micro_bars.c.symbol == symbol,
                                self._micro_bars.c.ts_ms == ts_ms,
                            )
                            .values(**vals)
                        )
                    else:
                        conn.execute(
                            insert(self._micro_bars).values(
                                symbol=symbol, ts_ms=ts_ms, **vals
                            )
                        )
                    written += 1
        return written

    def get_micro_bars(
        self, symbol: str, start_ms: int | None = None, end_ms: int | None = None
    ) -> list[dict[str, Any]]:
        q = select(self._micro_bars).where(self._micro_bars.c.symbol == symbol)
        if start_ms is not None:
            q = q.where(self._micro_bars.c.ts_ms >= int(start_ms))
        if end_ms is not None:
            q = q.where(self._micro_bars.c.ts_ms <= int(end_ms))
        q = q.order_by(self._micro_bars.c.ts_ms.asc())
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(q).fetchall()
        return [dict(r._mapping) for r in rows]

    def record_signal(
        self,
        *,
        ts_ms: int,
        symbol: str,
        source: str,
        direction: int,
        score: float | None,
        features: dict[str, Any],
        atr: float,
        k_atr: float = 1.5,
        horizon_min: int = 15,
    ) -> None:
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    insert(self._signal_ledger).values(
                        ts_ms=int(ts_ms),
                        symbol=str(symbol),
                        source=str(source),
                        direction=int(direction),
                        score=float(score) if score is not None else None,
                        features=json.dumps(features, ensure_ascii=False),
                        atr=float(atr),
                        k_atr=float(k_atr),
                        horizon_min=int(horizon_min),
                        labeled=0,
                    )
                )

    def get_unlabeled_signals(self, cutoff_ts_ms: int, limit: int = 500) -> list[dict[str, Any]]:
        """Unlabeled rows old enough that their full horizon (+60m rets) has passed."""
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    select(self._signal_ledger)
                    .where(
                        self._signal_ledger.c.labeled == 0,
                        self._signal_ledger.c.ts_ms <= int(cutoff_ts_ms),
                    )
                    .order_by(self._signal_ledger.c.ts_ms.asc())
                    .limit(limit)
                ).fetchall()
        return [dict(r._mapping) for r in rows]

    def update_signal_labels(self, row_id: int, labels: dict[str, Any]) -> None:
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    update(self._signal_ledger)
                    .where(self._signal_ledger.c.id == int(row_id))
                    .values(labeled=1, **labels)
                )

    def get_signal_ledger(
        self,
        *,
        symbol: str | None = None,
        source: str | None = None,
        labeled_only: bool = False,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        q = select(self._signal_ledger)
        if symbol:
            q = q.where(self._signal_ledger.c.symbol == symbol)
        if source:
            q = q.where(self._signal_ledger.c.source == source)
        if labeled_only:
            q = q.where(self._signal_ledger.c.labeled == 1)
        q = q.order_by(self._signal_ledger.c.ts_ms.desc()).limit(int(limit))
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(q).fetchall()
        out = []
        for r in rows:
            d = dict(r._mapping)
            try:
                d["features"] = json.loads(d.get("features") or "{}")
            except ValueError:
                d["features"] = {}
            out.append(d)
        return out

    def get_equity_history(
        self, mode: str, range_key: HistoryRange = "24h"
    ) -> list[HistoryEquityPoint]:
        window = _RANGE_SECONDS.get(range_key, 86_400)
        cutoff = int(time.time()) - window
        fmt = "%H:%M" if range_key in ("1h", "24h") else "%m-%d %H:%M"
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    select(self._equity.c.ts, self._equity.c.equity)
                    .where(self._equity.c.mode == mode, self._equity.c.ts >= cutoff)
                    .order_by(self._equity.c.ts.asc())
                ).fetchall()

        if len(rows) > 180:
            step = max(1, len(rows) // 180)
            sampled = rows[::step]
            if sampled[-1] != rows[-1]:
                sampled.append(rows[-1])
            rows = sampled

        tz = display_tz()
        out: list[HistoryEquityPoint] = []
        for ts_val, eq_val in rows:
            ts_str = (
                datetime.fromtimestamp(int(ts_val), tz=UTC).astimezone(tz).strftime(fmt)
            )
            out.append(HistoryEquityPoint(timestamp=ts_str, equity=round(float(eq_val), 2)))
        return out

    def get_equity_stats(
        self, mode: str, day_start_ts: int | None = None
    ) -> dict[str, float]:
        """Compute historical baseline, today's opening equity, peak, and MaxDD."""
        if day_start_ts is None:
            now_local = datetime.now(display_tz())
            day_start_ts = int(
                now_local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            )
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    select(self._equity.c.ts, self._equity.c.equity)
                    .where(self._equity.c.mode == mode, self._equity.c.equity > 0.0)
                    .order_by(self._equity.c.ts.asc())
                ).fetchall()

        first_eq = float(rows[0][1]) if rows else 0.0
        today_start_eq = 0.0
        peak = 0.0
        max_dd = 0.0
        for ts_val, eq_val in rows:
            eq = float(eq_val)
            if today_start_eq <= 0.0 and int(ts_val) >= int(day_start_ts):
                today_start_eq = eq
            if eq > peak:
                peak = eq
            if peak > 0.0:
                dd = (peak - eq) / peak
                if dd > max_dd:
                    max_dd = dd
        return {
            "first_equity": round(first_eq, 2),
            "today_start_equity": round(today_start_eq, 2),
            "peak_equity": round(peak, 2),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "points": float(len(rows)),
        }

    def get_strategy_analytics(self, days: int = 30) -> list[StrategyAttribution]:
        cutoff = int(time.time()) - max(1, days) * 86_400
        with self._lock:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    select(
                        self._trades.c.strategy_id,
                        self._trades.c.strategy_name,
                        self._trades.c.fee,
                        self._trades.c.slippage_bps,
                        self._trades.c.realized_pnl,
                        self._trades.c.is_maker,
                    )
                    .where(self._trades.c.ts >= cutoff)
                    .order_by(self._trades.c.id.asc())
                ).fetchall()

        agg: dict[str, dict[str, object]] = {}
        for sid, sname, fee, slip, rpnl, is_maker in rows:
            entry = agg.setdefault(
                str(sid),
                {
                    "name": str(sname),
                    "trades": 0,
                    "closed": 0,
                    "wins": 0,
                    "gross_win": 0.0,
                    "gross_loss": 0.0,
                    "realized": 0.0,
                    "fees": 0.0,
                    "slip_sum": 0.0,
                    "makers": 0,
                },
            )
            entry["name"] = str(sname)
            entry["trades"] = int(entry["trades"]) + 1
            entry["fees"] = float(entry["fees"]) + float(fee or 0.0)
            entry["slip_sum"] = float(entry["slip_sum"]) + float(slip or 0.0)
            entry["makers"] = int(entry["makers"]) + int(is_maker or 0)
            if rpnl is not None:
                pnl_v = float(rpnl)
                entry["closed"] = int(entry["closed"]) + 1
                entry["realized"] = float(entry["realized"]) + pnl_v
                if pnl_v > 0:
                    entry["wins"] = int(entry["wins"]) + 1
                    entry["gross_win"] = float(entry["gross_win"]) + pnl_v
                elif pnl_v < 0:
                    entry["gross_loss"] = float(entry["gross_loss"]) + abs(pnl_v)

        result: list[StrategyAttribution] = []
        for sid, d in agg.items():
            trades = int(d["trades"])
            closed = int(d["closed"])
            wins = int(d["wins"])
            g_win = float(d["gross_win"])
            g_loss = float(d["gross_loss"])
            win_rate = round((wins / closed) * 100.0, 1) if closed > 0 else 0.0
            if g_loss > 1e-9:
                pf = round(g_win / g_loss, 2)
            elif g_win > 0:
                pf = 99.99
            else:
                pf = 0.0
            result.append(
                StrategyAttribution(
                    strategy_id=sid,
                    strategy_name=str(d["name"]),
                    trades_count=trades,
                    closed_trades=closed,
                    wins=wins,
                    win_rate_pct=win_rate,
                    profit_factor=pf,
                    total_realized_pnl=round(float(d["realized"]), 2),
                    total_fees=round(float(d["fees"]), 4),
                    avg_slippage_bps=round(float(d["slip_sum"]) / trades, 2) if trades > 0 else 0.0,
                    maker_ratio_pct=round((int(d["makers"]) / trades) * 100.0, 1)
                    if trades > 0
                    else 0.0,
                )
            )
        result.sort(key=lambda r: (r.total_realized_pnl, r.trades_count), reverse=True)
        return result

    def export_all(self) -> dict[str, list[dict[str, Any]]]:
        """Dump every persisted row into a JSON-serializable dict (for cross-DB migration)."""
        with self._lock:
            with self._engine.connect() as conn:
                settings = [
                    dict(r._mapping) for r in conn.execute(select(self._settings)).fetchall()
                ]
                runtime = [
                    dict(r._mapping) for r in conn.execute(select(self._runtime)).fetchall()
                ]
                equity = [
                    dict(r._mapping) for r in conn.execute(select(self._equity)).fetchall()
                ]
                trades = [
                    dict(r._mapping) for r in conn.execute(select(self._trades)).fetchall()
                ]
        return {"settings": settings, "runtime": runtime, "equity": equity, "trades": trades}

    def import_all(self, data: dict[str, Any]) -> int:
        """Import rows exported by :meth:`export_all` (merge/overwrite by primary key).

        ``app_settings`` / ``runtime_state`` / ``equity_points`` are upserted by their
        primary keys; ``trade_records`` are appended with a fresh autoincrement id.
        Returns the number of rows written.
        """
        written = 0
        trade_cols = (
            "ts",
            "strategy_id",
            "strategy_name",
            "symbol",
            "side",
            "price",
            "signal_price",
            "qty",
            "notional_usdt",
            "fee",
            "slippage_bps",
            "realized_pnl",
            "order_type",
            "is_maker",
        )
        with self._lock:
            with self._engine.begin() as conn:
                for row in data.get("settings", []):
                    key = row.get("key")
                    if key is None:
                        continue
                    vals = {"value": row.get("value"), "updated_at": row.get("updated_at", 0)}
                    exists = conn.execute(
                        select(self._settings.c.key).where(self._settings.c.key == key)
                    ).scalar_one_or_none()
                    if exists is not None:
                        conn.execute(
                            update(self._settings).where(self._settings.c.key == key).values(**vals)
                        )
                    else:
                        conn.execute(insert(self._settings).values(key=key, **vals))
                    written += 1

                for row in data.get("runtime", []):
                    rid = int(row.get("id", 1))
                    vals = {"payload": row.get("payload"), "updated_at": row.get("updated_at", 0)}
                    exists = conn.execute(
                        select(self._runtime.c.id).where(self._runtime.c.id == rid)
                    ).scalar_one_or_none()
                    if exists is not None:
                        conn.execute(
                            update(self._runtime).where(self._runtime.c.id == rid).values(**vals)
                        )
                    else:
                        conn.execute(insert(self._runtime).values(id=rid, **vals))
                    written += 1

                for row in data.get("equity", []):
                    ts = row.get("ts")
                    mode = row.get("mode")
                    if ts is None or mode is None:
                        continue
                    vals = {
                        "equity": row.get("equity"),
                        "strategy_pnl": row.get("strategy_pnl"),
                        "total_fees": row.get("total_fees"),
                    }
                    exists = conn.execute(
                        select(self._equity.c.ts).where(
                            self._equity.c.mode == mode, self._equity.c.ts == ts
                        )
                    ).scalar_one_or_none()
                    if exists is not None:
                        conn.execute(
                            update(self._equity)
                            .where(self._equity.c.mode == mode, self._equity.c.ts == ts)
                            .values(**vals)
                        )
                    else:
                        conn.execute(insert(self._equity).values(ts=ts, mode=mode, **vals))
                    written += 1

                for row in data.get("trades", []):
                    conn.execute(
                        insert(self._trades).values(
                            **{c: row.get(c) for c in trade_cols if c in row}
                        )
                    )
                    written += 1
        return written

    def clear_all(self) -> None:
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(delete(self._equity))
                conn.execute(delete(self._trades))
                conn.execute(delete(self._maker_attempts))
                conn.execute(delete(self._micro_bars))
                conn.execute(delete(self._signal_ledger))
            self._last_eq_ts.clear()

    def close(self) -> None:
        with self._lock:
            try:
                self._engine.dispose()
            except Exception:  # noqa: BLE001
                pass


class HistoryStore:
    """Backward-compatible wrapper around :class:`Database` for a SQLite file."""

    def __init__(self, db_path: Path) -> None:
        self._db = Database(f"sqlite:///{db_path}")

    def record_equity(self, *args: Any, **kwargs: Any) -> Any:
        return self._db.record_equity(*args, **kwargs)

    def record_trade(self, *args: Any, **kwargs: Any) -> Any:
        return self._db.record_trade(*args, **kwargs)

    def get_equity_history(self, *args: Any, **kwargs: Any) -> Any:
        return self._db.get_equity_history(*args, **kwargs)

    def get_equity_stats(self, *args: Any, **kwargs: Any) -> Any:
        return self._db.get_equity_stats(*args, **kwargs)

    def get_strategy_analytics(self, *args: Any, **kwargs: Any) -> Any:
        return self._db.get_strategy_analytics(*args, **kwargs)

    def clear_all(self) -> None:
        self._db.clear_all()

    def close(self) -> None:
        self._db.close()
