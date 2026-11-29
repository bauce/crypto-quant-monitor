"""Lightweight SQLite persistence for long-horizon equity curves and strategy attribution."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from quant.web.timeutil import display_tz

HistoryRange = Literal["1h", "24h", "7d", "30d"]

_RANGE_SECONDS: dict[str, int] = {
    "1h": 3600,
    "24h": 86_400,
    "7d": 7 * 86_400,
    "30d": 30 * 86_400,
}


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


class HistoryStore:
    """Thread-safe SQLite store for equity history and strategy performance attribution."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._last_eq_ts: dict[str, int] = {}
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS equity_points (
                    ts INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    equity REAL NOT NULL,
                    strategy_pnl REAL NOT NULL,
                    total_fees REAL NOT NULL,
                    PRIMARY KEY (mode, ts)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER NOT NULL,
                    strategy_id TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    price REAL NOT NULL,
                    signal_price REAL NOT NULL,
                    qty REAL NOT NULL,
                    notional_usdt REAL NOT NULL,
                    fee REAL NOT NULL,
                    slippage_bps REAL NOT NULL,
                    realized_pnl REAL,
                    order_type TEXT NOT NULL,
                    is_maker INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_ts ON trade_records (ts);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_sid ON trade_records (strategy_id, ts);"
            )
            self._conn.commit()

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
            self._conn.execute(
                """
                INSERT OR REPLACE INTO equity_points (ts, mode, equity, strategy_pnl, total_fees)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now_s, mode, float(equity), float(strategy_pnl), float(total_fees)),
            )
            self._conn.commit()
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
            self._conn.execute(
                """
                INSERT INTO trade_records (
                    ts, strategy_id, strategy_name, symbol, side, price, signal_price,
                    qty, notional_usdt, fee, slippage_bps, realized_pnl, order_type, is_maker
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_s,
                    strategy_id,
                    strategy_name,
                    symbol,
                    side,
                    float(price),
                    float(signal_price),
                    float(qty),
                    float(notional_usdt),
                    float(fee),
                    float(slippage_bps),
                    float(realized_pnl) if realized_pnl is not None else None,
                    order_type,
                    is_maker,
                ),
            )
            self._conn.commit()

    def get_equity_history(
        self, mode: str, range_key: HistoryRange = "24h"
    ) -> list[HistoryEquityPoint]:
        window = _RANGE_SECONDS.get(range_key, 86_400)
        cutoff = int(time.time()) - window
        fmt = "%H:%M" if range_key in ("1h", "24h") else "%m-%d %H:%M"
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, equity FROM equity_points WHERE mode = ? AND ts >= ? ORDER BY ts ASC",
                (mode, cutoff),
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
                datetime.fromtimestamp(int(ts_val), tz=UTC)
                .astimezone(tz)
                .strftime(fmt)
            )
            out.append(HistoryEquityPoint(timestamp=ts_str, equity=round(float(eq_val), 2)))
        return out

    def get_strategy_analytics(self, days: int = 30) -> list[StrategyAttribution]:
        cutoff = int(time.time()) - max(1, days) * 86_400
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT strategy_id, strategy_name, fee, slippage_bps, realized_pnl, is_maker
                FROM trade_records
                WHERE ts >= ?
                ORDER BY id ASC
                """,
                (cutoff,),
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

    def clear_all(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM equity_points;")
            self._conn.execute("DELETE FROM trade_records;")
            self._conn.commit()
            self._last_eq_ts.clear()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
