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
import math
import os
import re
import threading
import time
from collections import Counter
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, quote_plus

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
    asc,
    create_engine,
    delete,
    desc,
    func,
    insert,
    inspect,
    select,
    text,
    update,
)
from sqlalchemy.dialects import mysql as mysql_dialect
from sqlalchemy.dialects import postgresql as pg_dialect
from sqlalchemy.dialects import sqlite as sqlite_dialect
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError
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

_FORBIDDEN_SQL_KEYWORDS_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|VACUUM|REINDEX|PRAGMA|GRANT|REVOKE|COPY|LOAD|"
    r"INTO\s+OUTFILE|EXEC|EXECUTE|CALL|SET|COMMIT|ROLLBACK|SAVEPOINT|LOCK)\b",
    re.IGNORECASE,
)
_BLOCKED_SQL_TABLES_RE = re.compile(r"\b(app_settings|runtime_state)\b", re.IGNORECASE)
_SQL_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")


def _mask_secret_key(raw: str) -> str:
    clean = (raw or "").strip()
    if not clean:
        return ""
    if len(clean) > 8:
        return f"{clean[:4]}****{clean[-4:]}"
    return "****"


def _redact_debug_row(table_name: str, row: dict[str, Any]) -> dict[str, Any]:
    """Redact credentials/secrets before exposing app_settings or runtime_state rows."""
    out = dict(row)
    if table_name == "app_settings":
        key = str(out.get("key") or "")
        if key == "api_credentials":
            try:
                parsed = json.loads(str(out.get("value") or "{}"))
            except Exception:  # noqa: BLE001
                parsed = None
            if isinstance(parsed, dict):
                if parsed.get("api_key"):
                    parsed["api_key"] = _mask_secret_key(str(parsed["api_key"]))
                if parsed.get("api_secret"):
                    parsed["api_secret"] = "***REDACTED***"
                if parsed.get("passphrase"):
                    parsed["passphrase"] = "***REDACTED***"
                out["value"] = json.dumps(parsed, ensure_ascii=False)
            else:
                out["value"] = "***REDACTED***"
        elif key == "debug_api_key":
            try:
                parsed = json.loads(str(out.get("value") or "{}"))
            except Exception:  # noqa: BLE001
                parsed = None
            if isinstance(parsed, dict):
                if parsed.get("key"):
                    parsed["key"] = "***REDACTED***"
                out["value"] = json.dumps(parsed, ensure_ascii=False)
            else:
                out["value"] = "***REDACTED***"
    elif table_name == "runtime_state":
        try:
            parsed = json.loads(str(out.get("payload") or "{}"))
        except Exception:  # noqa: BLE001
            parsed = None
        if isinstance(parsed, dict):
            rg = parsed.get("risk_guard")
            if isinstance(rg, dict):
                cfg = rg.get("config")
                if isinstance(cfg, dict) and cfg.get("webhook_url"):
                    from quant.web.risk_notify import mask_webhook_url

                    cfg["webhook_url"] = mask_webhook_url(str(cfg["webhook_url"]))
                    out["payload"] = json.dumps(parsed, ensure_ascii=False)
    return out


def _validate_readonly_sql(sql: str) -> str:
    """Validate that a debug SQL query is a single read-only SELECT/WITH/EXPLAIN statement."""
    cleaned = (sql or "").strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty")
    if len(cleaned) > 8000:
        raise ValueError("SQL query exceeds maximum length of 8000 characters")
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not allowed in debug queries")

    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if not cleaned:
        raise ValueError("SQL query must not be empty")

    stripped = _SQL_STRING_LITERAL_RE.sub("''", cleaned)
    if ";" in stripped:
        raise ValueError("Multiple SQL statements are not allowed")

    if _BLOCKED_SQL_TABLES_RE.search(cleaned) or _BLOCKED_SQL_TABLES_RE.search(stripped):
        raise PermissionError(
            "Direct SQL on app_settings/runtime_state is blocked to protect credentials; "
            "use /api/debug/db/table/{table} or /api/debug/runtime instead."
        )

    m_head = re.match(r"^(SELECT|WITH|EXPLAIN)\b(.*)$", stripped, flags=re.IGNORECASE | re.DOTALL)
    if not m_head:
        raise ValueError("Only SELECT, WITH, or EXPLAIN SELECT/WITH queries are allowed")
    head = m_head.group(1).upper()
    if head == "EXPLAIN":
        rest = m_head.group(2).lstrip()
        if not re.match(r"^(?:QUERY\s+PLAN\s+)?(SELECT|WITH)\b", rest, flags=re.IGNORECASE):
            raise ValueError("EXPLAIN is only allowed for SELECT or WITH statements")

    m_bad = _FORBIDDEN_SQL_KEYWORDS_RE.search(stripped)
    if m_bad:
        kw = m_bad.group(1).upper()
        raise ValueError(f"Forbidden SQL keyword in read-only debug query: {kw}")

    return cleaned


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


def _clean_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (datetime, date)):
        try:
            iso = val.isoformat()
            return None if iso == "NaT" else iso
        except Exception:  # noqa: BLE001
            return None
    if isinstance(val, Decimal):
        f = float(val)
        return f if math.isfinite(f) else None
    if hasattr(val, "item"):
        try:
            val = val.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(val, float) and not math.isfinite(val):
        return None
    if isinstance(val, (str, int, float, bool)):
        return val
    return str(val)


def _clean_float(val: Any, default: float = 0.0) -> float:
    val = _clean_scalar(val)
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _clean_opt_float(val: Any) -> float | None:
    val = _clean_scalar(val)
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any, default: int = 0) -> int:
    val = _clean_scalar(val)
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _clean_opt_int(val: Any) -> int | None:
    val = _clean_scalar(val)
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_json_obj(v) for v in sorted(obj, key=str)]
    return _clean_scalar(obj)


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
    db_part = quote(database or "quant", safe="")
    return f"{dialect}+{driver}://{cred}{host_part}:{port_part}/{db_part}"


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
        # Intraday 50-coin funding / basis / microstructure telemetry snapshots (5m cadence)
        self._intraday_funding = Table(
            "intraday_funding_snapshots",
            meta,
            Column("symbol", String(40), primary_key=True),
            Column("ts_ms", BigInteger, primary_key=True),
            Column("mark_price", Float, nullable=False),
            Column("index_price", Float, nullable=False),
            Column("basis_bps", Float, nullable=False),
            Column("funding_rate_pct", Float, nullable=False),
            Column("mins_to_funding", Float, nullable=False),
            Column("liq_total_usd_300s", Float, nullable=False, default=0.0),
            Column("max_spread_bps", Float, nullable=False, default=0.0),
        )
        Index("idx_intraday_funding_ts", self._intraday_funding.c.ts_ms)
        self._meta = meta
        meta.create_all(self._engine)
        self._evolve_schema()

    def _evolve_schema(self) -> None:
        """Lightweight additive schema evolution for pre-existing tables missing columns."""
        try:
            insp = inspect(self._engine)
            with self._engine.begin() as conn:
                for table in self._meta.sorted_tables:
                    if not insp.has_table(table.name):
                        continue
                    existing = {c["name"] for c in insp.get_columns(table.name)}
                    for col in table.columns:
                        if col.name in existing:
                            continue
                        col_type = col.type.compile(dialect=self._engine.dialect)
                        if col.nullable:
                            null_sql = "NULL"
                        else:
                            default_arg = col.default.arg if col.default is not None else None
                            if default_arg is not None and not callable(default_arg):
                                lit = (
                                    f"'{default_arg}'"
                                    if isinstance(default_arg, str)
                                    else str(default_arg)
                                )
                            elif isinstance(col.type, (Integer, BigInteger, Float)):
                                lit = "0"
                            else:
                                lit = "''"
                            null_sql = f"NOT NULL DEFAULT {lit}"
                        ddl = (
                            f'ALTER TABLE "{table.name}" '
                            f'ADD COLUMN "{col.name}" {col_type} {null_sql}'
                        )
                        conn.execute(text(ddl))
        except Exception:  # noqa: BLE001
            pass

    def _upsert_row(
        self,
        conn: Connection,
        table: Table,
        index_elements: list[str],
        values: dict[str, Any],
        update_cols: list[str],
    ) -> None:
        """Atomic single-statement upsert across SQLite, PostgreSQL, and MySQL."""
        dname = self._engine.dialect.name
        if dname == "sqlite":
            stmt = sqlite_dialect.insert(table).values(**values)
            stmt = stmt.on_conflict_do_update(
                index_elements=index_elements,
                set_={c: getattr(stmt.excluded, c) for c in update_cols},
            )
            conn.execute(stmt)
            return
        if dname == "postgresql":
            stmt_pg = pg_dialect.insert(table).values(**values)
            stmt_pg = stmt_pg.on_conflict_do_update(
                index_elements=index_elements,
                set_={c: getattr(stmt_pg.excluded, c) for c in update_cols},
            )
            conn.execute(stmt_pg)
            return
        if dname == "mysql":
            stmt_my = mysql_dialect.insert(table).values(**values)
            stmt_my = stmt_my.on_duplicate_key_update(
                {c: getattr(stmt_my.inserted, c) for c in update_cols}
            )
            conn.execute(stmt_my)
            return
        try:
            with conn.begin_nested():
                conn.execute(insert(table).values(**values))
        except IntegrityError:
            where_clauses = [getattr(table.c, k) == values[k] for k in index_elements]
            conn.execute(
                update(table)
                .where(*where_clauses)
                .values(**{c: values[c] for c in update_cols})
            )

    # ------------------------------------------------------------------ settings

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            with self._engine.connect() as conn:
                raw = conn.execute(
                    select(self._settings.c.value).where(self._settings.c.key == key)
                ).scalar_one_or_none()
        return json.loads(raw) if raw is not None else default

    def set_setting(self, key: str, value: Any) -> None:
        payload = json.dumps(_sanitize_json_obj(value), ensure_ascii=False, allow_nan=False)
        now = int(time.time())
        with self._lock:
            with self._engine.begin() as conn:
                self._upsert_row(
                    conn,
                    self._settings,
                    ["key"],
                    {"key": key, "value": payload, "updated_at": now},
                    ["value", "updated_at"],
                )

    def delete_setting(self, key: str) -> None:
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(delete(self._settings).where(self._settings.c.key == key))

    # ------------------------------------------------------------- runtime state

    def save_runtime_state(self, payload: dict[str, Any]) -> None:
        data = json.dumps(_sanitize_json_obj(payload), ensure_ascii=False, allow_nan=False)
        now = int(time.time())
        with self._lock:
            with self._engine.begin() as conn:
                self._upsert_row(
                    conn,
                    self._runtime,
                    ["id"],
                    {"id": 1, "payload": data, "updated_at": now},
                    ["payload", "updated_at"],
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
        tz = display_tz()
        with self._lock:
            last = self._last_eq_ts.get(mode, 0)
            same_day = (
                last > 0
                and datetime.fromtimestamp(last, tz=UTC).astimezone(tz).date()
                == datetime.fromtimestamp(now_s, tz=UTC).astimezone(tz).date()
            )
            if min_interval_sec > 0 and same_day and (now_s - last) < min_interval_sec:
                return False
            values = {
                "ts": now_s,
                "mode": mode,
                "equity": _clean_float(equity),
                "strategy_pnl": _clean_float(strategy_pnl),
                "total_fees": _clean_float(total_fees),
            }
            with self._engine.begin() as conn:
                self._upsert_row(
                    conn,
                    self._equity,
                    ["ts", "mode"],
                    values,
                    ["equity", "strategy_pnl", "total_fees"],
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
    ) -> int:
        """Insert a trade row and return its auto-increment id.

        The row is first written with the optimistic pre-fill estimate; callers
        must update it via ``update_trade_record`` once the exchange fill is
        confirmed (real maker/taker, real price/slippage/fee), or delete it via
        ``delete_trade_record`` when the order rolls back with zero fills.
        """
        now_s = int(ts if ts is not None else time.time())
        ot_up = order_type.upper()
        is_maker = 1 if ("MAKER" in ot_up or "POST-ONLY" in ot_up) else 0
        with self._lock:
            with self._engine.begin() as conn:
                result = conn.execute(
                    insert(self._trades).values(
                        ts=now_s,
                        strategy_id=strategy_id,
                        strategy_name=strategy_name,
                        symbol=symbol,
                        side=side,
                        price=_clean_float(price),
                        signal_price=_clean_float(signal_price),
                        qty=_clean_float(qty),
                        notional_usdt=_clean_float(notional_usdt),
                        fee=_clean_float(fee),
                        slippage_bps=_clean_float(slippage_bps),
                        realized_pnl=_clean_opt_float(realized_pnl),
                        order_type=order_type,
                        is_maker=is_maker,
                    )
                )
                pk = result.inserted_primary_key
                return int(pk[0]) if pk else 0

    def update_trade_record(self, trade_id: int, **fields: Any) -> None:
        """Backfill a trade row with the confirmed exchange fill (price, fee, slippage,
        qty, order_type, is_maker). ``trade_id`` is the id returned by ``record_trade``."""
        if trade_id <= 0 or not fields:
            return
        allowed = {
            "price", "signal_price", "qty", "notional_usdt", "fee", "slippage_bps",
            "realized_pnl", "order_type", "is_maker",
        }
        clean: dict[str, Any] = {}
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "order_type":
                clean[k] = str(v)
            elif k == "realized_pnl":
                clean[k] = _clean_opt_float(v)
            elif k == "is_maker":
                clean[k] = 1 if bool(v) else 0
            else:
                clean[k] = _clean_float(v)
        if not clean:
            return
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    update(self._trades)
                    .where(self._trades.c.id == int(trade_id))
                    .values(**clean)
                )

    def delete_trade_record(self, trade_id: int) -> None:
        """Remove a trade row whose order rolled back with zero confirmed fills."""
        if trade_id <= 0:
            return
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(delete(self._trades).where(self._trades.c.id == int(trade_id)))

    def record_maker_attempt(self, ev: dict[str, Any]) -> None:
        now_s = _clean_int(ev.get("ts") or time.time())
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    insert(self._maker_attempts).values(
                        ts=now_s,
                        symbol=str(ev.get("symbol", "")),
                        side=str(ev.get("side", "")),
                        limit_price=_clean_float(ev.get("price")),
                        qty=_clean_float(ev.get("qty")),
                        best_bid=_clean_opt_float(ev.get("best_bid")),
                        best_ask=_clean_opt_float(ev.get("best_ask")),
                        bid_size=_clean_opt_float(ev.get("bid_size")),
                        ask_size=_clean_opt_float(ev.get("ask_size")),
                        outcome=str(ev.get("outcome", "unknown")),
                        filled_qty=_clean_float(ev.get("filled_qty")),
                        timeout_sec=_clean_float(ev.get("timeout_sec")),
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

    # ----------------------------------------------------------- intraday funding telemetry

    def record_intraday_funding_batch(self, rows: list[dict[str, Any]]) -> int:
        """Persist 50-coin intraday funding/basis/liquidity snapshots idempotently."""
        written = 0
        cols = (
            "mark_price",
            "index_price",
            "basis_bps",
            "funding_rate_pct",
            "mins_to_funding",
            "liq_total_usd_300s",
            "max_spread_bps",
        )
        with self._lock:
            with self._engine.begin() as conn:
                for row in rows:
                    symbol = str(row.get("symbol", ""))
                    ts_ms = _clean_int(row.get("ts_ms"))
                    if not symbol or ts_ms <= 0:
                        continue
                    vals = {c: _clean_float(row.get(c)) for c in cols}
                    self._upsert_row(
                        conn,
                        self._intraday_funding,
                        ["symbol", "ts_ms"],
                        {"symbol": symbol, "ts_ms": ts_ms, **vals},
                        list(cols),
                    )
                    written += 1
        return written

    def get_intraday_funding_snapshots(
        self, *, symbol: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self._lock:
            with self._engine.connect() as conn:
                stmt = select(self._intraday_funding).order_by(
                    self._intraday_funding.c.ts_ms.desc()
                )
                if symbol:
                    stmt = stmt.where(self._intraday_funding.c.symbol == str(symbol))
                rows = conn.execute(stmt.limit(limit)).fetchall()
        return [dict(r._mapping) for r in rows]

    def count_intraday_funding_snapshots(self) -> int:
        with self._lock:
            with self._engine.connect() as conn:
                cnt = conn.execute(
                    select(func.count()).select_from(self._intraday_funding)
                ).scalar()
        return int(cnt or 0)

    def prune_intraday_funding_snapshots(self, keep_days: int = 365) -> int:
        if keep_days <= 0:
            return 0
        cutoff_ms = int((time.time() - keep_days * 86_400) * 1000)
        with self._lock:
            with self._engine.begin() as conn:
                res = conn.execute(
                    delete(self._intraday_funding).where(
                        self._intraday_funding.c.ts_ms < cutoff_ms
                    )
                )
        return int(res.rowcount or 0)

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
                    ts_ms = _clean_int(bar.get("ts_ms"))
                    if not symbol or ts_ms <= 0:
                        continue
                    vals = {c: _clean_float(bar.get(c)) for c in cols}
                    self._upsert_row(
                        conn,
                        self._micro_bars,
                        ["symbol", "ts_ms"],
                        {"symbol": symbol, "ts_ms": ts_ms, **vals},
                        list(cols),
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
        clean_feats = json.dumps(_sanitize_json_obj(features), ensure_ascii=False, allow_nan=False)
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    insert(self._signal_ledger).values(
                        ts_ms=_clean_int(ts_ms),
                        symbol=str(symbol),
                        source=str(source),
                        direction=_clean_int(direction),
                        score=_clean_opt_float(score),
                        features=clean_feats,
                        atr=_clean_float(atr),
                        k_atr=_clean_float(k_atr, 1.5),
                        horizon_min=_clean_int(horizon_min, 15),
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
        valid_cols = set(self._signal_ledger.c.keys()) - {"id"}
        int_cols = {"label", "label_offset_min", "labeled", "direction", "horizon_min"}
        str_cols = {"label_touched", "symbol", "source", "features"}
        clean_labels: dict[str, Any] = {}
        for k, v in labels.items():
            if k not in valid_cols:
                continue
            if k in int_cols:
                clean_labels[k] = _clean_opt_int(v)
            elif k in str_cols:
                clean_labels[k] = str(v) if v is not None else None
            else:
                clean_labels[k] = _clean_opt_float(v)
        clean_labels.setdefault("labeled", 1)
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(
                    update(self._signal_ledger)
                    .where(self._signal_ledger.c.id == _clean_int(row_id))
                    .values(**clean_labels)
                )

    def mark_signals_expired(self, row_ids: list[int]) -> int:
        """Mark old unlabelable signal_ledger rows as labeled=-1 to prevent queue starvation."""
        ids = [_clean_int(r) for r in row_ids if r is not None]
        if not ids:
            return 0
        with self._lock:
            with self._engine.begin() as conn:
                res = conn.execute(
                    update(self._signal_ledger)
                    .where(self._signal_ledger.c.id.in_(ids))
                    .values(labeled=-1)
                )
                return int(res.rowcount or 0)

    def get_signal_ledger(
        self,
        *,
        symbol: str | None = None,
        source: str | None = None,
        labeled_only: bool = False,
        since_ts: int | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        q = select(self._signal_ledger)
        if symbol:
            q = q.where(self._signal_ledger.c.symbol == symbol)
        if source:
            q = q.where(self._signal_ledger.c.source == source)
        if labeled_only:
            q = q.where(self._signal_ledger.c.labeled == 1)
        if since_ts is not None:
            q = q.where(self._signal_ledger.c.ts_ms >= int(since_ts))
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
        self,
        mode: str,
        day_start_ts: int | None = None,
        since_ts: int | None = None,
    ) -> dict[str, float]:
        """Compute historical baseline, today's opening equity, peak, and MaxDD via SQL.

        ``since_ts`` bounds the equity epoch: deposits/withdrawals and the
        paper->live switch change the account size without being PnL, so stats
        must not span such a boundary.
        """
        if day_start_ts is None:
            now_local = datetime.now(display_tz())
            day_start_ts = int(
                now_local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            )
        eq_col = self._equity.c.equity
        ts_col = self._equity.c.ts
        base_filter = (self._equity.c.mode == mode) & (eq_col > 0.0)
        if since_ts is not None:
            since_ts = int(since_ts)
            base_filter = base_filter & (ts_col >= since_ts)
            day_start_ts = max(int(day_start_ts), since_ts)
        with self._lock:
            with self._engine.connect() as conn:
                agg_row = conn.execute(
                    select(func.max(eq_col), func.count()).where(base_filter)
                ).fetchone()
                peak = float(agg_row[0] or 0.0) if agg_row else 0.0
                points = int(agg_row[1] or 0) if agg_row else 0
                if points == 0:
                    return {
                        "first_equity": 0.0,
                        "today_start_equity": 0.0,
                        "peak_equity": 0.0,
                        "max_drawdown_pct": 0.0,
                        "points": 0.0,
                        "since_ts": float(since_ts) if since_ts is not None else 0.0,
                    }
                first_eq = float(
                    conn.execute(
                        select(eq_col).where(base_filter).order_by(ts_col.asc()).limit(1)
                    ).scalar_one_or_none()
                    or 0.0
                )
                today_start_eq = float(
                    conn.execute(
                        select(eq_col)
                        .where(base_filter, ts_col >= int(day_start_ts))
                        .order_by(ts_col.asc())
                        .limit(1)
                    ).scalar_one_or_none()
                    or 0.0
                )
                max_dd = 0.0
                try:
                    running_peak = func.max(eq_col).over(
                        order_by=ts_col.asc(),
                        rows=(None, 0),
                    )
                    sub = (
                        select(eq_col.label("eq"), running_peak.label("peak"))
                        .where(base_filter)
                        .subquery()
                    )
                    dd_val = conn.execute(
                        select(func.max((sub.c.peak - sub.c.eq) / sub.c.peak)).where(
                            sub.c.peak > 0.0
                        )
                    ).scalar_one_or_none()
                    max_dd = max(0.0, float(dd_val or 0.0))
                except Exception:  # noqa: BLE001
                    rows = conn.execute(
                        select(eq_col).where(base_filter).order_by(ts_col.asc())
                    ).scalars()
                    run_peak = 0.0
                    for eq_val in rows:
                        eq = float(eq_val)
                        if eq > run_peak:
                            run_peak = eq
                        if run_peak > 0.0:
                            dd = (run_peak - eq) / run_peak
                            if dd > max_dd:
                                max_dd = dd

        return {
            "first_equity": round(first_eq, 2),
            "today_start_equity": round(today_start_eq, 2),
            "peak_equity": round(peak, 2),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "points": float(points),
            "since_ts": float(since_ts) if since_ts is not None else 0.0,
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

    def get_execution_diagnostics(
        self,
        *,
        days: int = 30,
        strategy_id: str | None = None,
        high_friction_slip_bps: float = 8.0,
        low_maker_rate_pct: float = 40.0,
        min_trades: int = 3,
    ) -> dict[str, Any]:
        """Aggregate per-symbol and per-UTC-hour execution friction & Maker telemetry."""
        cutoff_s = int(time.time()) - max(1, days) * 86_400
        with self._lock:
            with self._engine.connect() as conn:
                t_stmt = select(
                    self._trades.c.ts,
                    self._trades.c.strategy_id,
                    self._trades.c.symbol,
                    self._trades.c.side,
                    self._trades.c.price,
                    self._trades.c.signal_price,
                    self._trades.c.notional_usdt,
                    self._trades.c.fee,
                    self._trades.c.slippage_bps,
                    self._trades.c.is_maker,
                ).where(self._trades.c.ts >= cutoff_s)
                if strategy_id:
                    t_stmt = t_stmt.where(self._trades.c.strategy_id == str(strategy_id))
                trade_rows = conn.execute(t_stmt).fetchall()
                maker_rows = conn.execute(
                    select(
                        self._maker_attempts.c.ts,
                        self._maker_attempts.c.symbol,
                        self._maker_attempts.c.best_bid,
                        self._maker_attempts.c.best_ask,
                        self._maker_attempts.c.outcome,
                    ).where(self._maker_attempts.c.ts >= cutoff_s)
                ).fetchall()

        sym_stats: dict[str, dict[str, float]] = {}
        hour_stats: dict[int, dict[str, float]] = {}

        def _empty_sym() -> dict[str, float]:
            return {
                "trades": 0.0,
                "maker_trades": 0.0,
                "notional": 0.0,
                "fees": 0.0,
                "slip_bps_sum": 0.0,
                "maker_attempts": 0.0,
                "maker_filled": 0.0,
                "maker_rejected": 0.0,
                "maker_timeout": 0.0,
                "spread_bps_sum": 0.0,
                "spread_n": 0.0,
            }

        for ts_s, _sid, sym_raw, side, price, sig_p, notional, fee, slip_b, is_m in trade_rows:
            sym = str(sym_raw).replace(":USDT", "")
            px = float(price or 0.0)
            sp = float(sig_p or 0.0)
            if sp > 0.0 and px > 0.0:
                raw_adv = (
                    ((px - sp) / sp) * 10_000.0
                    if str(side).upper() == "BUY"
                    else ((sp - px) / sp) * 10_000.0
                )
                adv_bps = max(-500.0, min(500.0, raw_adv))
            else:
                adv_bps = float(slip_b or 0.0)

            s_acc = sym_stats.setdefault(sym, _empty_sym())
            s_acc["trades"] += 1.0
            s_acc["maker_trades"] += float(int(is_m or 0))
            s_acc["notional"] += float(notional or 0.0)
            s_acc["fees"] += float(fee or 0.0)
            s_acc["slip_bps_sum"] += adv_bps

            hr = int(datetime.fromtimestamp(int(ts_s), tz=UTC).hour)
            h_acc = hour_stats.setdefault(
                hr, {"trades": 0.0, "maker_trades": 0.0, "fees": 0.0, "slip_bps_sum": 0.0}
            )
            h_acc["trades"] += 1.0
            h_acc["maker_trades"] += float(int(is_m or 0))
            h_acc["fees"] += float(fee or 0.0)
            h_acc["slip_bps_sum"] += adv_bps

        for _ts_s, sym_raw, b_bid, b_ask, outcome_raw in maker_rows:
            sym = str(sym_raw).replace(":USDT", "")
            s_acc = sym_stats.setdefault(sym, _empty_sym())
            s_acc["maker_attempts"] += 1.0
            out_s = str(outcome_raw or "").lower()
            if out_s == "filled":
                s_acc["maker_filled"] += 1.0
            elif out_s == "rejected":
                s_acc["maker_rejected"] += 1.0
            elif "timeout" in out_s:
                s_acc["maker_timeout"] += 1.0
            if b_bid is not None and b_ask is not None:
                bid_f, ask_f = float(b_bid), float(b_ask)
                mid = 0.5 * (bid_f + ask_f)
                if mid > 0.0 and ask_f >= bid_f:
                    s_acc["spread_bps_sum"] += ((ask_f - bid_f) / mid) * 10_000.0
                    s_acc["spread_n"] += 1.0

        by_symbol: list[dict[str, Any]] = []
        high_friction_symbols: list[str] = []
        tot_trades = 0
        tot_maker_trades = 0
        tot_notional = 0.0
        tot_fees = 0.0
        tot_slip_sum = 0.0
        tot_attempts = 0
        tot_attempt_filled = 0

        for sym, acc in sym_stats.items():
            tr = int(acc["trades"])
            att = int(acc["maker_attempts"])
            att_f = int(acc["maker_filled"])
            avg_slip = (acc["slip_bps_sum"] / tr) if tr > 0 else 0.0
            maker_tr_pct = (acc["maker_trades"] / tr) * 100.0 if tr > 0 else 0.0
            maker_fill_pct = (att_f / att) * 100.0 if att > 0 else 0.0
            maker_rej_pct = (acc["maker_rejected"] / att) * 100.0 if att > 0 else 0.0
            avg_spr = (
                acc["spread_bps_sum"] / acc["spread_n"] if acc["spread_n"] > 0 else 0.0
            )
            slip_cost_usd = acc["notional"] * max(0.0, avg_slip) / 10_000.0
            est_friction_usd = acc["fees"] + slip_cost_usd
            flagged = (
                tr >= min_trades
                and (avg_slip >= high_friction_slip_bps or maker_tr_pct < low_maker_rate_pct)
            ) or (att >= min_trades and maker_fill_pct < low_maker_rate_pct)
            if flagged:
                high_friction_symbols.append(sym)
            by_symbol.append(
                {
                    "symbol": sym,
                    "trades": tr,
                    "notional_usdt": round(acc["notional"], 2),
                    "total_fee_usdt": round(acc["fees"], 4),
                    "avg_slip_bps": round(avg_slip, 2),
                    "maker_trade_ratio_pct": round(maker_tr_pct, 1),
                    "maker_attempts": att,
                    "maker_fill_rate_pct": round(maker_fill_pct, 1),
                    "maker_reject_rate_pct": round(maker_rej_pct, 1),
                    "avg_spread_bps": round(avg_spr, 2),
                    "est_friction_usd": round(est_friction_usd, 4),
                    "status": "HIGH_FRICTION" if flagged else "OK",
                }
            )
            tot_trades += tr
            tot_maker_trades += int(acc["maker_trades"])
            tot_notional += acc["notional"]
            tot_fees += acc["fees"]
            tot_slip_sum += acc["slip_bps_sum"]
            tot_attempts += att
            tot_attempt_filled += att_f

        by_symbol.sort(key=lambda x: (x["est_friction_usd"], x["trades"]), reverse=True)
        high_friction_symbols.sort()

        by_utc_hour = [
            {
                "utc_hour": hr,
                "trades": int(h["trades"]),
                "avg_slip_bps": round(h["slip_bps_sum"] / h["trades"], 2),
                "maker_trade_ratio_pct": round((h["maker_trades"] / h["trades"]) * 100.0, 1),
                "total_fee_usdt": round(h["fees"], 4),
            }
            for hr, h in sorted(hour_stats.items())
            if h["trades"] > 0
        ]

        return {
            "ok": True,
            "days": int(days),
            "strategy_id": strategy_id,
            "summary": {
                "trades": tot_trades,
                "notional_usdt": round(tot_notional, 2),
                "total_fee_usdt": round(tot_fees, 4),
                "avg_slip_bps": round(tot_slip_sum / tot_trades, 2) if tot_trades > 0 else 0.0,
                "maker_trade_ratio_pct": round((tot_maker_trades / tot_trades) * 100.0, 1)
                if tot_trades > 0
                else 0.0,
                "maker_attempts": tot_attempts,
                "maker_fill_rate_pct": round((tot_attempt_filled / tot_attempts) * 100.0, 1)
                if tot_attempts > 0
                else 0.0,
                "high_friction_count": len(high_friction_symbols),
            },
            "high_friction_symbols": high_friction_symbols,
            "by_symbol": by_symbol,
            "by_utc_hour": by_utc_hour,
        }

    def export_all(self) -> dict[str, list[dict[str, Any]]]:
        """Dump every persisted row into a JSON-serializable dict (for cross-DB migration)."""
        with self._lock:
            with self._engine.connect() as conn:
                def _dump(tbl: Table) -> list[dict[str, Any]]:
                    return [
                        {k: _clean_scalar(v) for k, v in dict(r._mapping).items()}
                        for r in conn.execute(select(tbl)).fetchall()
                    ]

                return {
                    "settings": _dump(self._settings),
                    "runtime": _dump(self._runtime),
                    "equity": _dump(self._equity),
                    "trades": _dump(self._trades),
                    "maker_attempts": _dump(self._maker_attempts),
                    "micro_bars": _dump(self._micro_bars),
                    "signal_ledger": _dump(self._signal_ledger),
                }

    def import_all(self, data: dict[str, Any]) -> int:
        """Import rows exported by :meth:`export_all` (merge/dedup/upsert).

        ``app_settings`` / ``runtime_state`` / ``equity_points`` / ``micro_bars`` are
        upserted by their primary keys; ``trade_records``, ``maker_attempts``, and
        ``signal_ledger`` are deduplicated against existing rows before inserting.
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
        maker_cols = (
            "ts",
            "symbol",
            "side",
            "limit_price",
            "qty",
            "best_bid",
            "best_ask",
            "bid_size",
            "ask_size",
            "outcome",
            "filled_qty",
            "timeout_sec",
        )
        micro_cols = (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "taker_buy_base",
            "taker_buy_quote",
            "cvd_usd",
            "big_buy_usd",
            "big_sell_usd",
            "ofi",
            "liq_buy_usd",
            "liq_sell_usd",
        )

        def _trade_sig(row: dict[str, Any]) -> tuple[Any, ...]:
            return (
                _clean_int(row.get("ts")),
                str(row.get("strategy_id") or ""),
                str(row.get("symbol") or ""),
                str(row.get("side") or ""),
                round(_clean_float(row.get("price")), 8),
                round(_clean_float(row.get("qty")), 8),
                round(_clean_float(row.get("fee")), 8),
                str(row.get("order_type") or ""),
            )

        def _maker_sig(row: dict[str, Any]) -> tuple[Any, ...]:
            return (
                _clean_int(row.get("ts")),
                str(row.get("symbol") or ""),
                str(row.get("side") or ""),
                round(_clean_float(row.get("limit_price")), 8),
                round(_clean_float(row.get("qty")), 8),
                str(row.get("outcome") or ""),
                round(_clean_float(row.get("filled_qty")), 8),
            )

        with self._lock:
            with self._engine.begin() as conn:
                for row in data.get("settings", []):
                    key = row.get("key")
                    if key is None:
                        continue
                    vals = {
                        "key": str(key),
                        "value": str(row.get("value") or "{}"),
                        "updated_at": _clean_int(row.get("updated_at")),
                    }
                    self._upsert_row(conn, self._settings, ["key"], vals, ["value", "updated_at"])
                    written += 1

                for row in data.get("runtime", []):
                    rid = _clean_int(row.get("id"), 1)
                    vals = {
                        "id": rid,
                        "payload": str(row.get("payload") or "{}"),
                        "updated_at": _clean_int(row.get("updated_at")),
                    }
                    self._upsert_row(conn, self._runtime, ["id"], vals, ["payload", "updated_at"])
                    written += 1

                for row in data.get("equity", []):
                    ts = row.get("ts")
                    mode = row.get("mode")
                    if ts is None or mode is None:
                        continue
                    vals = {
                        "ts": _clean_int(ts),
                        "mode": str(mode),
                        "equity": _clean_float(row.get("equity")),
                        "strategy_pnl": _clean_float(row.get("strategy_pnl")),
                        "total_fees": _clean_float(row.get("total_fees")),
                    }
                    self._upsert_row(
                        conn,
                        self._equity,
                        ["ts", "mode"],
                        vals,
                        ["equity", "strategy_pnl", "total_fees"],
                    )
                    written += 1

                existing_trade_counts: Counter[tuple[Any, ...]] = Counter(
                    _trade_sig(dict(r._mapping))
                    for r in conn.execute(
                        select(
                            self._trades.c.ts,
                            self._trades.c.strategy_id,
                            self._trades.c.symbol,
                            self._trades.c.side,
                            self._trades.c.price,
                            self._trades.c.qty,
                            self._trades.c.fee,
                            self._trades.c.order_type,
                        )
                    ).fetchall()
                )
                for row in data.get("trades", []):
                    sig = _trade_sig(row)
                    if existing_trade_counts[sig] > 0:
                        existing_trade_counts[sig] -= 1
                        continue
                    clean_row: dict[str, Any] = {}
                    for c in trade_cols:
                        if c not in row:
                            continue
                        if c in ("ts", "is_maker"):
                            clean_row[c] = _clean_int(row.get(c))
                        elif c in ("strategy_id", "strategy_name", "symbol", "side", "order_type"):
                            clean_row[c] = str(row.get(c) or "")
                        elif c == "realized_pnl":
                            clean_row[c] = _clean_opt_float(row.get(c))
                        else:
                            clean_row[c] = _clean_float(row.get(c))
                    conn.execute(insert(self._trades).values(**clean_row))
                    written += 1

                existing_maker_counts: Counter[tuple[Any, ...]] = Counter(
                    _maker_sig(dict(r._mapping))
                    for r in conn.execute(
                        select(
                            self._maker_attempts.c.ts,
                            self._maker_attempts.c.symbol,
                            self._maker_attempts.c.side,
                            self._maker_attempts.c.limit_price,
                            self._maker_attempts.c.qty,
                            self._maker_attempts.c.outcome,
                            self._maker_attempts.c.filled_qty,
                        )
                    ).fetchall()
                )
                for row in data.get("maker_attempts", []):
                    sig = _maker_sig(row)
                    if existing_maker_counts[sig] > 0:
                        existing_maker_counts[sig] -= 1
                        continue
                    clean_maker: dict[str, Any] = {}
                    for c in maker_cols:
                        if c not in row:
                            continue
                        if c == "ts":
                            clean_maker[c] = _clean_int(row.get(c))
                        elif c in ("symbol", "side", "outcome"):
                            clean_maker[c] = str(row.get(c) or "")
                        elif c in ("best_bid", "best_ask", "bid_size", "ask_size"):
                            clean_maker[c] = _clean_opt_float(row.get(c))
                        else:
                            clean_maker[c] = _clean_float(row.get(c))
                    conn.execute(insert(self._maker_attempts).values(**clean_maker))
                    written += 1

                for row in data.get("micro_bars", []):
                    symbol = str(row.get("symbol") or "")
                    ts_ms = _clean_int(row.get("ts_ms"))
                    if not symbol or ts_ms <= 0:
                        continue
                    vals = {c: _clean_float(row.get(c)) for c in micro_cols}
                    self._upsert_row(
                        conn,
                        self._micro_bars,
                        ["symbol", "ts_ms"],
                        {"symbol": symbol, "ts_ms": ts_ms, **vals},
                        list(micro_cols),
                    )
                    written += 1

                existing_signals: dict[tuple[int, str, str, int], tuple[int, int]] = {}
                for r in conn.execute(
                    select(
                        self._signal_ledger.c.id,
                        self._signal_ledger.c.ts_ms,
                        self._signal_ledger.c.symbol,
                        self._signal_ledger.c.source,
                        self._signal_ledger.c.direction,
                        self._signal_ledger.c.labeled,
                    )
                ).fetchall():
                    key_s = (int(r[1]), str(r[2]), str(r[3]), int(r[4]))
                    existing_signals[key_s] = (int(r[0]), int(r[5]))

                for row in data.get("signal_ledger", []):
                    ts_ms = _clean_int(row.get("ts_ms"))
                    symbol = str(row.get("symbol") or "")
                    source = str(row.get("source") or "")
                    direction = _clean_int(row.get("direction"))
                    if ts_ms <= 0 or not symbol:
                        continue
                    sig_key = (ts_ms, symbol, source, direction)
                    incoming_labeled = _clean_int(row.get("labeled"))
                    existing = existing_signals.get(sig_key)
                    if existing is not None:
                        ex_id, ex_labeled = existing
                        if ex_labeled == 0 and incoming_labeled != 0:
                            conn.execute(
                                update(self._signal_ledger)
                                .where(self._signal_ledger.c.id == ex_id)
                                .values(
                                    labeled=incoming_labeled,
                                    label=_clean_opt_int(row.get("label")),
                                    label_touched=(
                                        str(row["label_touched"])
                                        if row.get("label_touched") is not None
                                        else None
                                    ),
                                    label_offset_min=_clean_opt_int(row.get("label_offset_min")),
                                    ret_5m=_clean_opt_float(row.get("ret_5m")),
                                    ret_15m=_clean_opt_float(row.get("ret_15m")),
                                    ret_30m=_clean_opt_float(row.get("ret_30m")),
                                    ret_60m=_clean_opt_float(row.get("ret_60m")),
                                )
                            )
                            existing_signals[sig_key] = (ex_id, incoming_labeled)
                            written += 1
                        continue

                    feats_raw = row.get("features")
                    if isinstance(feats_raw, dict):
                        feats_str = json.dumps(
                            _sanitize_json_obj(feats_raw), ensure_ascii=False, allow_nan=False
                        )
                    else:
                        feats_str = str(feats_raw or "{}")
                    res = conn.execute(
                        insert(self._signal_ledger).values(
                            ts_ms=ts_ms,
                            symbol=symbol,
                            source=source,
                            direction=direction,
                            score=_clean_opt_float(row.get("score")),
                            features=feats_str,
                            atr=_clean_float(row.get("atr")),
                            k_atr=_clean_float(row.get("k_atr"), 1.5),
                            horizon_min=_clean_int(row.get("horizon_min"), 15),
                            labeled=incoming_labeled,
                            label=_clean_opt_int(row.get("label")),
                            label_touched=(
                                str(row["label_touched"])
                                if row.get("label_touched") is not None
                                else None
                            ),
                            label_offset_min=_clean_opt_int(row.get("label_offset_min")),
                            ret_5m=_clean_opt_float(row.get("ret_5m")),
                            ret_15m=_clean_opt_float(row.get("ret_15m")),
                            ret_30m=_clean_opt_float(row.get("ret_30m")),
                            ret_60m=_clean_opt_float(row.get("ret_60m")),
                        )
                    )
                    new_id = int(res.inserted_primary_key[0]) if res.inserted_primary_key else 0
                    existing_signals[sig_key] = (new_id, incoming_labeled)
                    written += 1
        return written

    def clear_trading_history(self) -> None:
        """Clear equity snapshots and strategy trades while preserving settings & collection."""
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(delete(self._equity))
                conn.execute(delete(self._trades))
            self._last_eq_ts.clear()

    def clear_all(self) -> None:
        with self._lock:
            with self._engine.begin() as conn:
                conn.execute(delete(self._equity))
                conn.execute(delete(self._trades))
                conn.execute(delete(self._maker_attempts))
                conn.execute(delete(self._micro_bars))
                conn.execute(delete(self._signal_ledger))
                conn.execute(delete(self._intraday_funding))
            self._last_eq_ts.clear()

    def get_tables_overview(self) -> list[dict[str, Any]]:
        """Return schema metadata, row counts, and time ranges for every table."""
        with self._lock:
            with self._engine.connect() as conn:
                overview: list[dict[str, Any]] = []
                for name, tbl in self._meta.tables.items():
                    row_count = int(
                        conn.execute(select(func.count()).select_from(tbl)).scalar() or 0
                    )
                    time_col_name: str | None = None
                    for candidate in ("ts", "ts_ms", "updated_at"):
                        if candidate in tbl.c:
                            time_col_name = candidate
                            break
                    min_ts: int | None = None
                    max_ts: int | None = None
                    if time_col_name is not None and row_count > 0:
                        tcol = tbl.c[time_col_name]
                        row = conn.execute(select(func.min(tcol), func.max(tcol))).first()
                        if row is not None:
                            min_ts = _clean_opt_int(row[0])
                            max_ts = _clean_opt_int(row[1])
                    cols = [
                        {
                            "name": col.name,
                            "type": str(col.type),
                            "nullable": bool(col.nullable),
                            "primary_key": bool(col.primary_key),
                        }
                        for col in tbl.columns
                    ]
                    overview.append(
                        {
                            "name": name,
                            "row_count": row_count,
                            "columns": cols,
                            "time_column": time_col_name,
                            "min_ts": min_ts,
                            "max_ts": max_ts,
                        }
                    )
                return overview

    def query_table(
        self,
        table_name: str,
        *,
        limit: int = 100,
        offset: int = 0,
        order: Literal["desc", "asc"] = "desc",
        symbol: str | None = None,
        strategy_id: str | None = None,
        side: str | None = None,
        mode: str | None = None,
        since_ts: int | None = None,
        until_ts: int | None = None,
    ) -> dict[str, Any]:
        """Paginated read-only table inspection with optional filters and secret redaction."""
        tbl = self._meta.tables.get(table_name)
        if tbl is None:
            raise KeyError(table_name)

        lim = max(1, min(int(limit), 1000))
        off = max(0, int(offset))
        ord_dir: Literal["desc", "asc"] = "asc" if str(order).lower() == "asc" else "desc"

        conditions: list[Any] = []
        applied_filters: dict[str, Any] = {}
        if symbol is not None and symbol != "" and "symbol" in tbl.c:
            conditions.append(tbl.c.symbol == symbol)
            applied_filters["symbol"] = symbol
        if strategy_id is not None and strategy_id != "" and "strategy_id" in tbl.c:
            conditions.append(tbl.c.strategy_id == strategy_id)
            applied_filters["strategy_id"] = strategy_id
        if side is not None and side != "" and "side" in tbl.c:
            conditions.append(tbl.c.side == side)
            applied_filters["side"] = side
        if mode is not None and mode != "" and "mode" in tbl.c:
            conditions.append(tbl.c.mode == mode)
            applied_filters["mode"] = mode

        time_col_name: str | None = None
        for candidate in ("ts", "ts_ms", "updated_at"):
            if candidate in tbl.c:
                time_col_name = candidate
                break

        if time_col_name is not None:
            tcol = tbl.c[time_col_name]
            if since_ts is not None:
                val = int(since_ts)
                if time_col_name == "ts_ms" and val < 10**11:
                    val *= 1000
                conditions.append(tcol >= val)
                applied_filters["since_ts"] = val
            if until_ts is not None:
                val = int(until_ts)
                if time_col_name == "ts_ms" and val < 10**11:
                    val *= 1000
                conditions.append(tcol <= val)
                applied_filters["until_ts"] = val

        order_cols: list[Any] = []
        for candidate in ("id", "ts", "ts_ms", "updated_at"):
            if candidate in tbl.c:
                order_cols.append(tbl.c[candidate])
        if not order_cols:
            order_cols = list(tbl.primary_key.columns)
        if not order_cols:
            order_cols = [list(tbl.columns)[0]]

        order_exprs = [
            asc(col) if ord_dir == "asc" else desc(col)
            for col in order_cols
        ]

        with self._lock:
            with self._engine.connect() as conn:
                count_stmt = select(func.count()).select_from(tbl)
                data_stmt = select(tbl)
                if conditions:
                    count_stmt = count_stmt.where(*conditions)
                    data_stmt = data_stmt.where(*conditions)
                total_count = int(conn.execute(count_stmt).scalar() or 0)
                data_stmt = data_stmt.order_by(*order_exprs).limit(lim).offset(off)
                raw_rows = conn.execute(data_stmt).fetchall()

        rows = [
            _redact_debug_row(
                table_name,
                {k: _clean_scalar(v) for k, v in dict(r._mapping).items()},
            )
            for r in raw_rows
        ]
        return {
            "table": table_name,
            "total_count": total_count,
            "limit": lim,
            "offset": off,
            "order": ord_dir,
            "filters": applied_filters,
            "columns": [col.name for col in tbl.columns],
            "rows": rows,
        }

    def execute_readonly_sql(self, sql: str, *, limit: int = 200) -> dict[str, Any]:
        """Execute a validated read-only SQL query and return bounded JSON rows."""
        cleaned_sql = _validate_readonly_sql(sql)
        lim = max(1, min(int(limit), 1000))
        dialect = self._engine.dialect.name.lower()

        with self._lock:
            t0 = time.monotonic()
            with self._engine.connect() as conn:
                if dialect == "sqlite":
                    conn.execute(text("PRAGMA query_only = ON"))
                elif dialect in ("postgresql", "mysql"):
                    try:
                        conn.execute(text("SET TRANSACTION READ ONLY"))
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    res = conn.execute(text(cleaned_sql))
                    columns = list(res.keys())
                    fetched = res.fetchmany(lim + 1)
                    truncated = len(fetched) > lim
                    sliced = fetched[:lim]
                    rows = [
                        {
                            col: _clean_scalar(row[idx])
                            for idx, col in enumerate(columns)
                        }
                        for row in sliced
                    ]
                finally:
                    if dialect == "sqlite":
                        try:
                            conn.execute(text("PRAGMA query_only = OFF"))
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        conn.rollback()
                    except Exception:  # noqa: BLE001
                        pass
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "elapsed_ms": elapsed_ms,
        }

    def get_loss_breakdown(self, days: int = 7, recent_limit: int = 200) -> dict[str, Any]:
        """Detailed post-mortem loss, fee, and slippage breakdown from trade_records."""
        win_days = max(1, min(int(days), 365))
        rec_lim = max(1, min(int(recent_limit), 2000))
        cutoff = int(time.time()) - win_days * 86_400

        with self._lock:
            with self._engine.connect() as conn:
                raw_rows = conn.execute(
                    select(self._trades)
                    .where(self._trades.c.ts >= cutoff)
                    .order_by(desc(self._trades.c.ts), desc(self._trades.c.id))
                ).fetchall()

        trades = [{k: _clean_scalar(v) for k, v in dict(r._mapping).items()} for r in raw_rows]

        total_trades = len(trades)
        closed_trades = 0
        win_trades = 0
        loss_trades = 0
        breakeven_trades = 0
        gross_profit = 0.0
        gross_loss = 0.0
        net_realized = 0.0
        total_fees = 0.0
        est_slip_cost = 0.0
        slip_sum = 0.0
        maker_count = 0

        strat_agg: dict[str, dict[str, Any]] = {}
        sym_agg: dict[str, dict[str, Any]] = {}
        otype_agg: dict[str, dict[str, Any]] = {}
        day_agg: dict[str, dict[str, Any]] = {}
        closed_list: list[dict[str, Any]] = []
        recent_trades: list[dict[str, Any]] = []

        for idx, t in enumerate(trades):
            ts_val = _clean_int(t.get("ts"))
            ts_utc = datetime.fromtimestamp(ts_val, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
            day_str = ts_utc[:10]
            sid = str(t.get("strategy_id") or "")
            sname = str(t.get("strategy_name") or sid)
            sym = str(t.get("symbol") or "")
            otype = str(t.get("order_type") or "")
            notional = abs(_clean_float(t.get("notional_usdt")))
            fee = _clean_float(t.get("fee"))
            slip_bps = _clean_float(t.get("slippage_bps"))
            is_maker = _clean_int(t.get("is_maker"))
            rpnl = _clean_opt_float(t.get("realized_pnl"))

            total_fees += fee
            est_slip_cost += notional * max(0.0, slip_bps) / 10_000.0
            slip_sum += slip_bps
            if is_maker:
                maker_count += 1

            is_closed = rpnl is not None
            is_win = is_closed and rpnl > 0.0
            is_loss = is_closed and rpnl < 0.0
            if is_closed:
                closed_trades += 1
                net_realized += rpnl
                if rpnl > 0.0:
                    win_trades += 1
                    gross_profit += rpnl
                elif rpnl < 0.0:
                    loss_trades += 1
                    gross_loss += rpnl
                else:
                    breakeven_trades += 1

            row_with_ts = {**t, "ts_utc": ts_utc}
            if idx < rec_lim:
                recent_trades.append(row_with_ts)
            if is_closed:
                closed_list.append(row_with_ts)

            s_bucket = strat_agg.setdefault(
                sid,
                {
                    "strategy_id": sid,
                    "strategy_name": sname,
                    "trades": 0,
                    "closed_trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "realized_pnl": 0.0,
                    "fees": 0.0,
                    "slip_sum": 0.0,
                    "maker_trades": 0,
                },
            )
            s_bucket["trades"] += 1
            s_bucket["fees"] += fee
            s_bucket["slip_sum"] += slip_bps
            s_bucket["maker_trades"] += 1 if is_maker else 0
            if is_closed and rpnl is not None:
                s_bucket["closed_trades"] += 1
                s_bucket["realized_pnl"] += rpnl
                if is_win:
                    s_bucket["wins"] += 1
                elif is_loss:
                    s_bucket["losses"] += 1

            sym_bucket = sym_agg.setdefault(
                sym,
                {
                    "symbol": sym,
                    "trades": 0,
                    "closed_trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "realized_pnl": 0.0,
                    "fees": 0.0,
                    "notional": 0.0,
                    "slip_sum": 0.0,
                },
            )
            sym_bucket["trades"] += 1
            sym_bucket["fees"] += fee
            sym_bucket["notional"] += notional
            sym_bucket["slip_sum"] += slip_bps
            if is_closed and rpnl is not None:
                sym_bucket["closed_trades"] += 1
                sym_bucket["realized_pnl"] += rpnl
                if is_win:
                    sym_bucket["wins"] += 1
                elif is_loss:
                    sym_bucket["losses"] += 1

            ot_bucket = otype_agg.setdefault(
                otype,
                {
                    "order_type": otype,
                    "trades": 0,
                    "closed_trades": 0,
                    "realized_pnl": 0.0,
                    "fees": 0.0,
                    "slip_sum": 0.0,
                },
            )
            ot_bucket["trades"] += 1
            ot_bucket["fees"] += fee
            ot_bucket["slip_sum"] += slip_bps
            if is_closed and rpnl is not None:
                ot_bucket["closed_trades"] += 1
                ot_bucket["realized_pnl"] += rpnl

            d_bucket = day_agg.setdefault(
                day_str,
                {
                    "day": day_str,
                    "trades": 0,
                    "closed_trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "realized_pnl": 0.0,
                    "fees": 0.0,
                },
            )
            d_bucket["trades"] += 1
            d_bucket["fees"] += fee
            if is_closed and rpnl is not None:
                d_bucket["closed_trades"] += 1
                d_bucket["realized_pnl"] += rpnl
                if is_win:
                    d_bucket["wins"] += 1
                elif is_loss:
                    d_bucket["losses"] += 1

        by_strategy = []
        for b in strat_agg.values():
            tr = b["trades"]
            cl = b["closed_trades"]
            net_after = b["realized_pnl"] - b["fees"]
            by_strategy.append(
                {
                    "strategy_id": b["strategy_id"],
                    "strategy_name": b["strategy_name"],
                    "trades": tr,
                    "closed_trades": cl,
                    "wins": b["wins"],
                    "losses": b["losses"],
                    "win_rate_pct": round((b["wins"] / cl) * 100.0, 2) if cl > 0 else 0.0,
                    "realized_pnl_usdt": round(b["realized_pnl"], 4),
                    "fees_usdt": round(b["fees"], 4),
                    "net_after_fees_usdt": round(net_after, 4),
                    "avg_slip_bps": round(b["slip_sum"] / tr, 2) if tr > 0 else 0.0,
                    "maker_ratio_pct": round((b["maker_trades"] / tr) * 100.0, 1)
                    if tr > 0
                    else 0.0,
                }
            )
        by_strategy.sort(key=lambda x: (x["net_after_fees_usdt"], x["strategy_id"]))

        by_symbol = []
        for b in sym_agg.values():
            tr = b["trades"]
            net_after = b["realized_pnl"] - b["fees"]
            by_symbol.append(
                {
                    "symbol": b["symbol"],
                    "trades": tr,
                    "closed_trades": b["closed_trades"],
                    "wins": b["wins"],
                    "losses": b["losses"],
                    "realized_pnl_usdt": round(b["realized_pnl"], 4),
                    "fees_usdt": round(b["fees"], 4),
                    "net_after_fees_usdt": round(net_after, 4),
                    "notional_usdt": round(b["notional"], 2),
                    "avg_slip_bps": round(b["slip_sum"] / tr, 2) if tr > 0 else 0.0,
                }
            )
        by_symbol.sort(key=lambda x: (x["net_after_fees_usdt"], x["symbol"]))

        by_order_type = []
        for b in otype_agg.values():
            tr = b["trades"]
            by_order_type.append(
                {
                    "order_type": b["order_type"],
                    "trades": tr,
                    "closed_trades": b["closed_trades"],
                    "realized_pnl_usdt": round(b["realized_pnl"], 4),
                    "fees_usdt": round(b["fees"], 4),
                    "avg_slip_bps": round(b["slip_sum"] / tr, 2) if tr > 0 else 0.0,
                }
            )
        by_order_type.sort(key=lambda x: (x["realized_pnl_usdt"], x["order_type"]))

        by_utc_day = [
            {
                "day": b["day"],
                "trades": b["trades"],
                "closed_trades": b["closed_trades"],
                "wins": b["wins"],
                "losses": b["losses"],
                "realized_pnl_usdt": round(b["realized_pnl"], 4),
                "fees_usdt": round(b["fees"], 4),
                "net_after_fees_usdt": round(b["realized_pnl"] - b["fees"], 4),
            }
            for b in day_agg.values()
        ]
        by_utc_day.sort(key=lambda x: x["day"], reverse=True)

        closed_list.sort(
            key=lambda x: (
                _clean_float(x.get("realized_pnl")),
                -_clean_int(x.get("ts")),
            )
        )
        worst_trades = closed_list[:20]

        profit_factor = (
            round(gross_profit / abs(gross_loss), 3) if gross_loss < 0.0 else None
        )
        summary = {
            "window_days": win_days,
            "total_trades": total_trades,
            "closed_trades": closed_trades,
            "win_trades": win_trades,
            "loss_trades": loss_trades,
            "breakeven_trades": breakeven_trades,
            "win_rate_pct": round((win_trades / closed_trades) * 100.0, 2)
            if closed_trades > 0
            else 0.0,
            "gross_profit_usdt": round(gross_profit, 4),
            "gross_loss_usdt": round(gross_loss, 4),
            "net_realized_pnl_usdt": round(net_realized, 4),
            "total_fees_usdt": round(total_fees, 4),
            "est_slippage_cost_usdt": round(est_slip_cost, 4),
            "net_after_fees_usdt": round(net_realized - total_fees, 4),
            "avg_win_usdt": round(gross_profit / win_trades, 4) if win_trades > 0 else 0.0,
            "avg_loss_usdt": round(gross_loss / loss_trades, 4) if loss_trades > 0 else 0.0,
            "profit_factor": profit_factor,
            "maker_ratio_pct": round((maker_count / total_trades) * 100.0, 1)
            if total_trades > 0
            else 0.0,
            "avg_slip_bps": round(slip_sum / total_trades, 2) if total_trades > 0 else 0.0,
        }
        return {
            "summary": summary,
            "by_strategy": by_strategy,
            "by_symbol": by_symbol,
            "by_order_type": by_order_type,
            "by_utc_day": by_utc_day,
            "worst_trades": worst_trades,
            "recent_trades": recent_trades,
        }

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

    def clear_trading_history(self) -> None:
        self._db.clear_trading_history()

    def clear_all(self) -> None:
        self._db.clear_all()

    def close(self) -> None:
        self._db.close()
