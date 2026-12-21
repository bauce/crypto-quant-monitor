"""Real-time tick-by-tick market-tracking & Testnet execution engine for the web dashboard."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Literal

import ccxt
import numpy as np

from quant.strategies.cs_neutral import (
    adapt_weights_for_capital,
    neutralize_weights,
    resolve_cs_min_leg_notional,
)
from quant.web.timeutil import format_hms, format_md_hms, now_epoch_ms

# Trailing-grid risk controls: cap total inventory so a persistent downtrend cannot
# over-commit the pool, and stop the whole grid out on a collapse instead of
# endlessly averaging down and re-anchoring the loss at ever-lower prices.
GRID_MAX_INVENTORY_MULT = 3.0  # max cost basis as a multiple of allocated_capital
GRID_STOP_LOSS_PCT = 0.05  # close the entire grid when price falls this far below anchor

# Residual positions whose notional is below this USD value are treated as dust:
# live bookkeeping drops the leg and the reconciler flags-but-skips them (single
# source of truth shared with quant.web.reconciler).
DUST_NOTIONAL_USD = 10.0

# Prefix for exchange-side hard-stop client order ids so each strategy only
# cancels/replaces its own protective orders (multi-strategy same-symbol safety).
STOP_ORDER_ID_PREFIX = "qfl"

# How often to re-check protective stop orders and re-place any that are missing
# (a -4045 "max stop order" failure leaves a leg unhedged until the next rebalance;
# this periodic pass self-heals it without waiting for a rebalance).
STOP_RECONCILE_INTERVAL_SEC = 180.0

# Software-side hard stop for the multi-leg trend strategies (18% from entry).
# Exchange STOP_MARKET orders hit -4045 algo-order caps in demo trading, so the
# engine closes the leg itself when this level is crossed (reliable fallback).
HARD_STOP_PCT = 0.18

# ema-cross-btc anti-churn gates (bar-mirror on 12mo 1h BTC, live-faithful run:
# stops 410 -> 94, turnover 2981x -> 2312x, total return -99.5% -> -91.2%;
# raw signal edge is ~zero, so every saved round-trip is pure fee bleed avoided).
EMA_CROSS_SEP_ENTRY = 0.0010     # min EMA7/25 separation to confirm a cross
EMA_CROSS_SEP_EXIT = 0.0025      # hysteresis: flipping against a position needs more
EMA_CROSS_CONFIRM_SEC = 90.0     # confirmed state must persist before it is tradeable
EMA_CROSS_COOLDOWN_SEC = 300.0   # min gap between any two fills (tick-streak throttle)
EMA_CROSS_STOP_PCT = 0.012       # hard stop from entry (was 0.6%: pure tick noise)
EMA_CROSS_STOP_COOLDOWN_SEC = 900.0  # after a stop-out: no re-entry for 15 min


def _mono_to_epoch_ms(mono: float) -> int:
    """Convert a time.monotonic() stamp to wall-clock epoch ms for persistence."""
    if mono <= 0.0:
        return 0
    return int(now_epoch_ms() - (time.monotonic() - mono) * 1000.0)


def _epoch_ms_to_mono(ms: object) -> float:
    """Convert persisted epoch ms back onto the current process' monotonic axis."""
    try:
        ms_f = float(ms or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if ms_f <= 0.0:
        return 0.0
    return time.monotonic() - (now_epoch_ms() - ms_f) / 1000.0


def _now_hms() -> str:
    return format_hms()


def _ema_series(values: list[float], span: int) -> list[float]:
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


@dataclass
class TechIndicators:
    ema_fast: float
    ema_slow: float
    macd_hist: float
    rsi: float
    signal_label: str
    signal_tone: Literal["bull", "bear", "neutral"]
    detail: str


@dataclass
class WhaleSignal:
    symbol: str
    obi: float  # Order-book imbalance [-1, 1]
    taker_buy_ratio: float  # Taker buy volume ratio [0, 1]
    whale_net_usd: float  # Net 15m taker CVD flow in USD
    label: str
    tone: Literal["bull", "bear", "neutral"]
    detail: str
    sample_ts: float = 0.0
    latency_ms: float = 0.0
    streak: int = 1
    confidence: int = 0
    oi_chg_pct: float = 0.0
    vol_ratio: float = 1.0
    ret_15m_pct: float = 0.0
    top_ls_delta: float = 0.0
    bar_close_ts: int = 0
    trend_dir: int = 0  # +1 bull, -1 bear, 0 unknown (computed from 5m klines)


def compute_tech_indicators(prices: list[float]) -> TechIndicators:
    """Compute real-time EMA(7/25), MACD(12/26/9), RSI(14), and Golden/Death Cross state."""
    if len(prices) < 6:
        p = prices[-1] if prices else 0.0
        return TechIndicators(
            ema_fast=p,
            ema_slow=p,
            macd_hist=0.0,
            rsi=50.0,
            signal_label="预热中",
            signal_tone="neutral",
            detail="正在采集实时价格序列以计算 EMA/MACD/RSI...",
        )

    ema7 = _ema_series(prices, 7)
    ema25 = _ema_series(prices, 25)
    ema12 = _ema_series(prices, 12)
    ema26 = _ema_series(prices, 26)
    macd_line = [a - b for a, b in zip(ema12, ema26, strict=False)]
    macd_sig = _ema_series(macd_line, 9)
    hist = [m - s for m, s in zip(macd_line, macd_sig, strict=False)]

    # RSI(14)
    win = prices[-15:]
    gains = [max(0.0, win[i] - win[i - 1]) for i in range(1, len(win))]
    losses = [max(0.0, win[i - 1] - win[i]) for i in range(1, len(win))]
    avg_g = sum(gains) / max(1, len(gains))
    avg_l = sum(losses) / max(1, len(losses))
    rsi = 100.0 if avg_l <= 1e-12 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))

    f_now, f_prev = ema7[-1], ema7[-2]
    s_now, s_prev = ema25[-1], ema25[-2]
    h_now, h_prev = hist[-1], hist[-2]

    ema_golden = f_prev <= s_prev and f_now > s_now
    ema_death = f_prev >= s_prev and f_now < s_now
    macd_golden = h_prev <= 0.0 < h_now
    macd_death = h_prev >= 0.0 > h_now

    if ema_golden:
        label, tone = "✨ EMA金叉", "bull"
    elif ema_death:
        label, tone = "💀 EMA死叉", "bear"
    elif macd_golden:
        label, tone = "✨ MACD金叉", "bull"
    elif macd_death:
        label, tone = "💀 MACD死叉", "bear"
    elif f_now > s_now and h_now > 0.0:
        label, tone = "多头金叉态", "bull"
    elif f_now < s_now and h_now < 0.0:
        label, tone = "空头死叉态", "bear"
    elif f_now > s_now:
        label, tone = "均线偏多", "bull"
    elif f_now < s_now:
        label, tone = "均线偏空", "bear"
    else:
        label, tone = "均线粘合", "neutral"

    digits = 4 if f_now < 10 else 2
    detail = (
        f"EMA7={f_now:,.{digits}f} / EMA25={s_now:,.{digits}f} | "
        f"MACD柱={h_now:+.{digits}f} | RSI14={rsi:.1f}"
    )
    return TechIndicators(
        ema_fast=f_now,
        ema_slow=s_now,
        macd_hist=h_now,
        rsi=rsi,
        signal_label=label,
        signal_tone=tone,
        detail=detail,
    )


@dataclass
class LiveLogRecord:
    timestamp: str
    strategy_id: str
    strategy_name: str
    symbol: str
    side: Literal["BUY", "SELL"]
    price: float
    signal_price: float
    qty: float
    notional_usdt: float
    fee: float
    fee_rate_pct: float
    slippage_usdt: float
    slippage_bps: float
    realized_pnl: float | None
    order_type: str
    status: Literal["FILLED", "SIMULATED", "FAILED"]
    timestamp_ms: int = field(default_factory=now_epoch_ms)
    fill_confirmed: bool = False
    order_id: str = ""
    closed_qty: float = 0.0
    trade_action: str = ""
    funding_pnl: float = 0.0
    entry_fee: float = 0.0
    entry_slippage_usdt: float = 0.0
    notified: bool = False
    db_trade_id: int = 0  # trade_records row id, backfilled on fill confirmation


@dataclass(frozen=True)
class ExchangeFill:
    symbol: str
    side: Literal["BUY", "SELL"]
    avg_price: float
    filled_qty: float
    fee_usdt: float
    is_maker: bool
    order_id: str = ""
    realized_pnl: float | None = None
    is_partial: bool = False


@dataclass
class RuntimeStrategy:
    id: str
    name: str
    strategy_type: str
    tier: Literal["aggressive", "neutral"]
    symbol: str
    status: Literal["running", "paused"]
    allocated_capital: float
    allocation_pct: float = 10.0
    pos_symbol: str | None = None
    pos_side: int = 0  # +1 long, -1 short, 0 flat
    pos_qty: float = 0.0
    entry_price: float = 0.0
    peak_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    fees_paid: float = 0.0
    trades_count: int = 0
    signal_summary: str = "等待实时大盘行情初始化..."
    position_summary: str = "空仓待命"
    last_updated: str = field(default_factory=_now_hms)
    last_trade_mono: float = 0.0
    flatten_cooldown_until: float = 0.0
    entry_mono: float = 0.0
    recent_open_monos: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    # Dynamic trailing grid anchor
    grid_anchor: float = 0.0
    grid_last_slot: int = -1
    # Multi-asset portfolio legs for FuturesPro: symbol -> (signed_qty, entry_price)
    pro_legs: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Cooldown after exchange hard-stop/reconcile removal: symbol -> (stopped_dir, expiry_mono)
    pro_stop_cooldowns: dict[str, tuple[int, float]] = field(default_factory=dict)
    # Cross-asset funding carry tracking
    last_funding_bucket: int = 0
    entry_funding_bucket: int = 0
    funding_income_total: float = 0.0
    # True when the delta-neutral spot hedge leg is open (long spot + short perp)
    carry_spot_leg: bool = False
    # Spot legs left behind after a perp-leg reconcile (symbol -> qty to sell)
    pending_spot_closes: dict[str, float] = field(default_factory=dict)
    # Per-strategy trade webhook toggle (grid strategies can be very chatty)
    notify_enabled: bool = True
    # Whether the strategy is shown & active on the main dashboard
    enabled: bool = True
    # Shadow mode: runs live signal & simulated PnL/logs without dispatching any exchange orders
    shadow_only: bool = False
    # ema-cross-btc anti-churn state (semantics in _eval_ema_cross)
    ema_state: int = 0  # current confirmed streak: +1 bull, -1 bear, 0 none
    ema_since_mono: float = 0.0  # when the current streak began
    ema_fired: bool = False  # this streak already produced its one entry/flip
    ema_block_until_mono: float = 0.0  # stop-out re-entry block expiry
    # Open-leg accumulated cost/funding ledger for closed-trade breakdowns (symbol -> USDT)
    leg_funding_pnl: dict[str, float] = field(default_factory=dict)
    leg_entry_fee: dict[str, float] = field(default_factory=dict)
    leg_entry_slip: dict[str, float] = field(default_factory=dict)

    @property
    def total_pnl(self) -> float:
        return round(self.realized_pnl + self.unrealized_pnl - self.fees_paid, 2)

    @property
    def total_pnl_pct(self) -> float:
        if self.allocated_capital <= 0:
            return 0.0
        return round((self.total_pnl / self.allocated_capital) * 100.0, 2)


class LiveStrategyEngine:
    """Evaluates aggressive & neutral strategies every second against live market prices."""

    def __init__(self, symbols: list[str]) -> None:
        self._symbols = list(symbols)
        self._ticks: dict[str, deque[float]] = {s: deque(maxlen=180) for s in symbols}
        self._logs: deque[LiveLogRecord] = deque(maxlen=80)
        # Reentrant: protective-stop reconciliation runs under this lock and its
        # on_error -> _push_notice re-enters self._lock (same thread), which a plain
        # Lock would deadlock on.
        self._lock = threading.RLock()
        self.testnet_order_enabled: bool = True
        self.guard_only_mode: bool = False
        self.use_maker_orders: bool = True
        self.hard_stop_enabled: bool = True
        self.order_qty_scale: float = 1.0
        self.risk_halted: bool = False
        self.maker_fills_count: int = 0
        self.taker_fills_count: int = 0
        self._on_trade_callback: Callable[[LiveLogRecord], None] | None = None
        self._on_fill_confirmed_callback: Callable[[LiveLogRecord], None] | None = None
        self._on_trade_failed_callback: Callable[[LiveLogRecord], None] | None = None
        self._on_order_error_callback: Callable[[str], None] | None = None
        self._on_maker_attempt_callback: Callable[[dict], None] | None = None
        self._exchange_io_lock: threading.Lock | None = None
        self.last_order_error: str | None = None
        self._last_stop_reconcile_ts: float = time.monotonic()
        self.market_type: Literal["spot", "future"] = "future"
        self.leverage: int = 3
        self._fee_rate: float = 0.0005  # 0.05% Binance USDT-M VIP0 taker fee
        self._maker_fee_rate: float = 0.0002  # 0.02% Binance USDT-M VIP0 maker fee
        self._maker_blended_fee_rate: float = 0.000275  # 75% Maker + 25% Taker fallback
        # Retry accounting for queued carry spot closes (symbol -> consecutive fails)
        self._pending_spot_close_fails: dict[str, int] = {}
        self._pending_spot_close_next_mono: dict[str, float] = {}
        self._pending_spot_close_entries: dict[str, float] = {}
        # Strategy lifecycle generation & in-flight guards (prevent pause/flip/carry races)
        self._strategy_generations: dict[str, int] = {}
        self._close_inflight: set[str] = set()
        self._carry_inflight: bool = False
        self._inflight_orders: dict[tuple[str, str], int] = {}
        self._recent_order_done_mono: dict[tuple[str, str], float] = {}
        # Tracks partial/terminal fill history per order_id to prevent double-count
        # while allowing terminal fills to supersede partial chunks.
        self._applied_fill_state: dict[str, dict[str, float | bool]] = {}
        self._order_id_aliases: dict[str, str] = {}
        self._symbol_open_quarantine: dict[str, float] = {}
        self._leverage_synced: set[tuple[int, str, int]] = set()
        # Hard order-exit risk veto gate (non-bypassable account-level guardrails
        # for non-reduce-only opening/adding orders; exits/stops are NEVER vetoed).
        self._veto_max_order_notional_pct: float = max(
            0.05,
            float(os.getenv("QUANT_VETO_MAX_ORDER_NOTIONAL_PCT", "0.60") or 0.60),
        )
        self._veto_max_gross_leverage: float = max(
            0.25,
            float(os.getenv("QUANT_VETO_MAX_GROSS_LEV", "2.5") or 2.5),
        )
        self._veto_max_orders_per_min: int = max(
            5,
            int(os.getenv("QUANT_VETO_MAX_ORDERS_PER_MIN", "30") or 30),
        )
        self._veto_order_stamps: dict[str, deque[float]] = {}
        self._veto_count: int = 0
        self._last_veto_reason: str | None = None
        self._last_veto_at: str | None = None
        self._account_equity_ref: float = 0.0
        self._strategies: list[RuntimeStrategy] = self._build_default_strategies()

    def set_exchange_io_lock(self, lock: threading.Lock | None) -> None:
        self._exchange_io_lock = lock

    def set_order_error_callback(self, cb: Callable[[str], None] | None) -> None:
        self._on_order_error_callback = cb

    def set_maker_attempt_callback(self, cb: Callable[[dict], None] | None) -> None:
        self._on_maker_attempt_callback = cb

    def set_fill_confirmed_callback(
        self, cb: Callable[[LiveLogRecord], None] | None
    ) -> None:
        self._on_fill_confirmed_callback = cb

    def set_trade_failed_callback(
        self, cb: Callable[[LiveLogRecord], None] | None
    ) -> None:
        self._on_trade_failed_callback = cb

    def _emit_trade_failed(self, rec: LiveLogRecord) -> None:
        cb = self._on_trade_failed_callback
        if cb is None:
            return
        try:
            cb(rec)
        except Exception:  # noqa: BLE001
            pass

    def _forward_maker_attempt(self, ev: dict) -> None:
        cb = self._on_maker_attempt_callback
        if cb is None:
            return
        try:
            cb(ev)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _stop_tag_for(strategy_id: str) -> str:
        """Deterministic client-order-id prefix so stop orders are per-strategy."""
        clean = "".join(
            ch if (ch.isalnum() or ch in "-_") else "-" for ch in str(strategy_id)
        )[:24]
        return f"{STOP_ORDER_ID_PREFIX}-{clean}"

    def _has_applied_fill(self, order_ids: list[str]) -> bool:
        """True when a user-data-stream fill was already applied for any of these ids."""
        with self._lock:
            for oid in order_ids:
                if oid in self._applied_fill_state:
                    return True
                alias = self._order_id_aliases.get(oid)
                if alias and alias in self._applied_fill_state:
                    return True
        return False

    def _guarded_fill(
        self,
        rollback: Callable[[], None] | None,
        pending_fills: list[ExchangeFill] | None = None,
        oid_box: list[str] | None = None,
        rec_box: list[LiveLogRecord] | None = None,
    ) -> tuple[Callable[[ExchangeFill], bool], Callable[[], None]]:
        """Pair on_fill with an async-failure rollback: roll back pre-booked state
        only when the exchange order failed with ZERO confirmed fills (ghost fix)."""
        seen = {"filled": False}

        def _on_fill(fill: ExchangeFill) -> bool:
            seen["filled"] = True
            ok = self.apply_exchange_fill(fill)
            if not ok and pending_fills is not None:
                pending_fills.append(fill)
            return ok

        def _on_exec_fail() -> None:
            if seen["filled"] or rollback is None:
                return
            # A REST timeout can race a WS fill that already landed: rolling back then
            # erases a REAL position. The WS fill state is the source of truth.
            if oid_box and self._has_applied_fill(oid_box):
                return
            try:
                rollback()
            except Exception:  # noqa: BLE001
                pass
            # The optimistic trade row was persisted as FILLED; a zero-fill failure
            # must not linger in the ledger as a fake fill. Mark it FAILED so the
            # dashboard/DB drops it via the trade-failed callback.
            if rec_box and rec_box[0].status == "FILLED":
                rec_box[0].status = "FAILED"
                self._emit_trade_failed(rec_box[0])

        return _on_fill, _on_exec_fail

    def _bind_log_order_id_locked(self, rec: LiveLogRecord, oid: str) -> None:
        clean_oid = str(oid or "").strip()
        if not clean_oid:
            return
        prev_oid = str(rec.order_id or "").strip()
        if prev_oid and prev_oid != clean_oid:
            if len(self._order_id_aliases) >= 500 and clean_oid not in self._order_id_aliases:
                self._order_id_aliases.pop(next(iter(self._order_id_aliases)), None)
            self._order_id_aliases[clean_oid] = prev_oid
        rec.order_id = clean_oid

    def _make_oid_tracker(
        self, log_box: list[LiveLogRecord], oid_box: list[str]
    ) -> Callable[[str], None]:
        def _on_oid(oid: str) -> None:
            clean_oid = str(oid or "").strip()
            if not clean_oid:
                return
            if oid_box and oid_box[-1] != clean_oid:
                with self._lock:
                    if (
                        len(self._order_id_aliases) >= 500
                        and clean_oid not in self._order_id_aliases
                    ):
                        self._order_id_aliases.pop(next(iter(self._order_id_aliases)), None)
                    self._order_id_aliases[clean_oid] = oid_box[-1]
            oid_box.append(clean_oid)
            if log_box:
                with self._lock:
                    self._bind_log_order_id_locked(log_box[0], clean_oid)

        return _on_oid

    @staticmethod
    def _snapshot_position(s: RuntimeStrategy) -> dict[str, object]:
        """Capture all position-coupled bookkeeping fields for async-fail rollback."""
        return {
            "pos_symbol": s.pos_symbol,
            "pos_side": s.pos_side,
            "pos_qty": s.pos_qty,
            "entry_price": s.entry_price,
            "peak_price": s.peak_price,
            "unrealized_pnl": s.unrealized_pnl,
            "carry_spot_leg": s.carry_spot_leg,
            "fees_paid": s.fees_paid,
            "trades_count": s.trades_count,
            "last_trade_mono": s.last_trade_mono,
            "entry_mono": s.entry_mono,
            "last_funding_bucket": s.last_funding_bucket,
            "entry_funding_bucket": s.entry_funding_bucket,
            "ema_fired": s.ema_fired,
            "grid_anchor": s.grid_anchor,
            "grid_last_slot": s.grid_last_slot,
            "leg_funding_pnl": dict(s.leg_funding_pnl),
            "leg_entry_fee": dict(s.leg_entry_fee),
            "leg_entry_slip": dict(s.leg_entry_slip),
        }

    @staticmethod
    def _restore_position(s: RuntimeStrategy, snap: dict[str, object]) -> None:
        s.pos_symbol = snap["pos_symbol"]  # type: ignore[assignment]
        s.pos_side = int(snap["pos_side"] or 0)  # type: ignore[arg-type]
        s.pos_qty = float(snap["pos_qty"] or 0.0)  # type: ignore[arg-type]
        s.entry_price = float(snap["entry_price"] or 0.0)  # type: ignore[arg-type]
        s.peak_price = float(snap["peak_price"] or 0.0)  # type: ignore[arg-type]
        s.unrealized_pnl = float(snap["unrealized_pnl"] or 0.0)  # type: ignore[arg-type]
        s.carry_spot_leg = bool(snap["carry_spot_leg"])
        s.fees_paid = float(snap["fees_paid"] or 0.0)  # type: ignore[arg-type]
        s.trades_count = int(snap["trades_count"] or 0)  # type: ignore[arg-type]
        s.last_trade_mono = float(snap["last_trade_mono"] or 0.0)  # type: ignore[arg-type]
        s.entry_mono = float(snap["entry_mono"] or 0.0)  # type: ignore[arg-type]
        s.last_funding_bucket = int(snap["last_funding_bucket"] or 0)  # type: ignore[arg-type]
        s.entry_funding_bucket = int(snap["entry_funding_bucket"] or 0)  # type: ignore[arg-type]
        s.ema_fired = bool(snap["ema_fired"])
        s.grid_anchor = float(snap.get("grid_anchor") or 0.0)  # type: ignore[arg-type]
        s.grid_last_slot = int(snap.get("grid_last_slot", -1))  # type: ignore[arg-type]
        s.leg_funding_pnl = dict(snap.get("leg_funding_pnl") or {})  # type: ignore[arg-type]
        s.leg_entry_fee = dict(snap.get("leg_entry_fee") or {})  # type: ignore[arg-type]
        s.leg_entry_slip = dict(snap.get("leg_entry_slip") or {})  # type: ignore[arg-type]

    def _flag_carry_spot_failed(self, s: RuntimeStrategy, symbol: str) -> None:
        """Carry-open spot leg failed: the hedge does not exist; keep perp-only truth."""
        if s.carry_spot_leg and s.pos_symbol == symbol:
            s.carry_spot_leg = False

    def _handle_order_error(self, symbol: str, side: str, reason: str) -> None:
        msg = f"{side} {symbol} 下单异常: {reason}"
        if self._is_non_retryable_symbol_error(reason):
            self.quarantine_symbol(symbol)
            msg = f"{msg} (已隔离该币种 6h 避免重复报错)"
        with self._lock:
            self.last_order_error = msg
            for rec in self._logs:
                if (
                    rec.symbol == symbol
                    and rec.side == side
                    and rec.status == "FILLED"
                    and not rec.fill_confirmed
                ):
                    rec.status = "FAILED"
                    rec.fill_confirmed = True
                    rec.order_type = f"{rec.order_type} (失败)"
                    break
        cb = self._on_order_error_callback
        if cb is not None:
            try:
                cb(msg)
            except Exception:  # noqa: BLE001
                pass

    def _push_notice(self, msg: str) -> None:
        """Alert-only surface (webhook + panel banner); never touches trade logs."""
        with self._lock:
            self.last_order_error = msg
        cb = self._on_order_error_callback
        if cb is not None:
            try:
                cb(msg)
            except Exception:  # noqa: BLE001
                pass

    def _handle_stop_alert(self, symbol: str, side: str, reason: str) -> None:
        """Protective-stop placement/cancel failure: alert only, never touch trade logs."""
        self._push_notice(f"{side} {symbol} 保护性止损单异常: {reason}")

    def _volatility_slip_mult(self, symbol: str) -> float:
        """Scale slippage dynamically up to 3.0x when short-term range expands."""
        dq = self._ticks.get(symbol)
        if not dq or len(dq) < 5:
            return 1.0
        pts = list(dq)[-30:]
        cur = pts[-1]
        if cur <= 0.0:
            return 1.0
        range_pct = (max(pts) - min(pts)) / cur
        if range_pct <= 0.004:
            return 1.0
        return 1.0 + min(2.0, (range_pct - 0.004) / 0.004)

    def _estimate_slip_bps(self, symbol: str) -> float:
        """Tiered spread + market impact + volatility-scaled REST latency slippage in bps."""
        if symbol in ("BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT"):
            base = 2.5
        elif symbol in ("XRP/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT"):
            base = 3.5
        else:
            base = 5.5
        return round(base * self._volatility_slip_mult(symbol), 2)

    def _estimate_maker_slip_bps(self, symbol: str) -> float:
        """Tiered maker adverse-selection / Post-Only timeout fallback slippage in bps."""
        if symbol in ("BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT"):
            base = 1.2
        elif symbol in ("XRP/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT"):
            base = 1.8
        else:
            base = 2.8
        vol_scale = 1.0 + 0.5 * (self._volatility_slip_mult(symbol) - 1.0)
        return round(base * vol_scale, 2)

    @staticmethod
    def _build_default_strategies() -> list[RuntimeStrategy]:
        return [
            RuntimeStrategy(
                id="futures-pro-v4",
                name="🏆 FuturesPro V5 多周期趋势组合",
                strategy_type="FuturesPro V5",
                tier="aggressive",
                symbol="18大主流永续",
                status="paused",
                allocated_capital=5_000.0,
                allocation_pct=50.0,
                signal_summary=(
                    "V5稳健档(上限1.75x · 18币真实损耗回测 +153.5% / MaxDD 35.4% / Sharpe 1.62) · "
                    "正在同步矩阵..."
                ),
            ),
            RuntimeStrategy(
                id="macro-trend-majors",
                name="🌊 MacroTrend 四大主流非对称趋势",
                strategy_type="MacroTrend Majors",
                tier="aggressive",
                symbol="BTC/ETH/SOL/BNB 慢周期永续",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "14/30/45d慢TSMOM+7/30d EMA(默认暂停·0%资金 · 多1.0x/熊空0.4x · "
                    "3年全正收益) · 待同步4币1h矩阵..."
                ),
            ),
            RuntimeStrategy(
                id="dip-buyer-swing",
                name="🕳️ 牛回头 Swing 深度回调",
                strategy_type="Dip-Buyer Swing",
                tier="neutral",
                symbol="BTC/ETH/SOL/BNB 牛回头",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "200日线上方+回撤10%买入·持48h(默认暂停·0%资金 · "
                    "3年 Sharpe1.12/MaxDD13.7%/换手26) · 等待深度回调..."
                ),
            ),
            RuntimeStrategy(
                id="whale-flow-pro",
                name="🐳 主力资金跟庄策略",
                strategy_type="Smart Money Flow",
                tier="aggressive",
                symbol="18大主流主力监控",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "仅监控信号雷达(默认0%资金 · 待历史OI+CVD回测验证) · "
                    "正在扫描5m闭盘CVD/OI/量能..."
                ),
            ),
            RuntimeStrategy(
                id="fusion-pro",
                name="🧬 Fusion V1 多因子自适应融合",
                strategy_type="Fusion V1",
                tier="aggressive",
                symbol="18大主流永续",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "趋势+均值回归+Kalman预测+主力确认 · 动态调权 · 默认0%资金待回测验证 · "
                    "正在同步权重矩阵..."
                ),
            ),
            RuntimeStrategy(
                id="leader-rotation",
                name="全市场强势龙头轮动",
                strategy_type="Leader Rotation",
                tier="aggressive",
                symbol="ALL-18 主流币",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "⛔ 已停用：真实18币回测验证短周期轮动为负期望(1h -90% / 15m -50%)，"
                    "默认0%资金防误开"
                ),
            ),
            RuntimeStrategy(
                id="ema-cross-btc",
                name="BTC 金叉/死叉趋势追踪",
                strategy_type="EMA/MACD Cross",
                tier="aggressive",
                symbol="BTC/USDT",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "[仅观察·0%资金] BTC 金叉/死叉追踪（未通过扣费实证，默认0%防亏手续费）"
                ),
            ),
            RuntimeStrategy(
                id="breakout-sol",
                name="SOL 秒级动量突破追击",
                strategy_type="Momentum Breakout",
                tier="aggressive",
                symbol="SOL/USDT",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "[仅观察·0%资金] SOL 秒级动量突破（未通过扣费实证，默认0%防亏手续费）"
                ),
            ),
            RuntimeStrategy(
                id="breakout-btc",
                name="BTC 极速通道突破追涨",
                strategy_type="Channel Scalper",
                tier="aggressive",
                symbol="BTC/USDT",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "[仅观察·0%资金] BTC 极速通道突破（未通过扣费实证，默认0%防亏手续费）"
                ),
            ),
            RuntimeStrategy(
                id="grid-eth",
                name="ETH 动态跟随高频网格",
                strategy_type="Trailing Grid",
                tier="aggressive",
                symbol="ETH/USDT",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "[仅观察·0%资金] ETH 动态跟随网格（未通过扣费实证，默认0%防亏手续费）"
                ),
            ),
            RuntimeStrategy(
                id="mr-sol",
                name="SOL 布林带+RSI 极速反转",
                strategy_type="Mean Reversion",
                tier="neutral",
                symbol="SOL/USDT",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "[仅观察·0%资金] SOL 布林+RSI 反转（未通过扣费实证，默认0%防亏手续费）"
                ),
            ),
            RuntimeStrategy(
                id="pairs-eth-btc",
                name="ETH/BTC 实时协整套利",
                strategy_type="Pairs Z-Score",
                tier="neutral",
                symbol="ETH/BTC",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary=(
                    "[仅观察·0%资金] ETH/BTC 协整套利（未通过扣费实证，默认0%防亏手续费）"
                ),
            ),
            RuntimeStrategy(
                id="funding-btc",
                name="💰 跨币高费率资金费套利",
                strategy_type="Cross-Coin Funding Carry",
                tier="neutral",
                symbol="ALL-18 高费率永续",
                status="paused",
                allocated_capital=200.0,
                allocation_pct=2.0,
            ),
            RuntimeStrategy(
                id="cs-neutral-50",
                name="⚖️ CS-Neutral 50币 Beta中性多因子",
                strategy_type="CS-Neutral 50",
                tier="neutral",
                symbol="50币 Beta中性永续",
                status="paused",
                allocated_capital=0.0,
                allocation_pct=0.0,
                signal_summary="Pure4_Core 3槽72h交错(默认暂停·0%资金 · 待同步50币矩阵...)",
            ),
        ]

    def reset(self, clear_ticks: bool = False) -> None:
        with self._lock:
            if clear_ticks:
                for dq in self._ticks.values():
                    dq.clear()
            self._logs.clear()
            self._pending_spot_close_fails.clear()
            self._pending_spot_close_next_mono.clear()
            self._pending_spot_close_entries.clear()
            self._close_inflight.clear()
            self._carry_inflight = False
            self._inflight_orders.clear()
            self._recent_order_done_mono.clear()
            self._applied_fill_state.clear()
            self._order_id_aliases.clear()
            self._symbol_open_quarantine.clear()
            self._leverage_synced.clear()
            self._veto_order_stamps.clear()
            self._veto_count = 0
            self._last_veto_reason = None
            self._last_veto_at = None
            self._last_stop_reconcile_ts = time.monotonic()
            self._strategies = self._build_default_strategies()
            # Generations must only ever increase: an order thread that captured its
            # generation before the reset must see a NEW value, otherwise its Taker
            # fallback still fires and reopens a position that was just flattened.
            for sid in {s.id for s in self._strategies} | set(self._strategy_generations):
                self._bump_generation_locked(sid)

    def seed_history(self, symbol: str, closes: list[float]) -> None:
        """Seed initial 1m closes so indicators are warm immediately on startup."""
        if symbol not in self._ticks or not closes:
            return
        with self._lock:
            dq = self._ticks[symbol]
            if len(dq) < 5:
                dq.clear()
                for c in closes[-120:]:
                    if c > 0:
                        dq.append(float(c))

    def _bump_generation_locked(self, strategy_id: str) -> None:
        self._strategy_generations[strategy_id] = (
            self._strategy_generations.get(strategy_id, 0) + 1
        )

    def _mark_order_inflight_locked(
        self, strategy_id: str, symbol: str
    ) -> Callable[[], None]:
        """Track an async exchange order until completion + post-fill grace window."""
        key = (strategy_id, symbol)
        self._inflight_orders[key] = self._inflight_orders.get(key, 0) + 1
        done_flag = [False]

        def _done() -> None:
            with self._lock:
                if done_flag[0]:
                    return
                done_flag[0] = True
                rem = self._inflight_orders.get(key, 0) - 1
                if rem <= 0:
                    self._inflight_orders.pop(key, None)
                else:
                    self._inflight_orders[key] = rem
                self._recent_order_done_mono[key] = time.monotonic()

        return _done

    def _is_symbol_order_pending_locked(
        self,
        strategy_id: str,
        symbol: str,
        now: float,
        grace_sec: float = 60.0,
    ) -> bool:
        if self._inflight_orders.get((strategy_id, symbol), 0) > 0:
            return True
        if any(sym == symbol and cnt > 0 for (_sid, sym), cnt in self._inflight_orders.items()):
            return True
        done_ts = self._recent_order_done_mono.get((strategy_id, symbol), 0.0)
        return done_ts > 0.0 and (now - done_ts) < grace_sec

    def get_inflight_order_symbols(self, grace_sec: float = 60.0) -> set[str]:
        """Return symbols with active async orders or within post-completion grace."""
        now = time.monotonic()
        prune_before = now - max(grace_sec, 180.0)
        with self._lock:
            syms: set[str] = {
                sym for (_sid, sym), cnt in self._inflight_orders.items() if cnt > 0
            }
            for key, done_ts in list(self._recent_order_done_mono.items()):
                if done_ts <= prune_before:
                    self._recent_order_done_mono.pop(key, None)
                elif done_ts > 0.0 and (now - done_ts) < grace_sec:
                    syms.add(key[1])
            return syms

    def _close_strategy_positions_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        can_send: bool,
        *,
        sync_exec: bool = False,
    ) -> bool:
        """Close all positions for a strategy; returns True if anything was closed."""
        self._bump_generation_locked(s.id)
        eff_send = can_send and not s.shadow_only
        if s.pro_legs:
            self._close_all_pro_legs_locked(
                s, prices, exchange, eff_send, sync_exec=sync_exec
            )
            return True
        if s.id == "funding-btc" and s.pos_side != 0:
            self._close_funding_carry_locked(
                s, prices, exchange, eff_send, sync_exec=sync_exec
            )
            return True
        if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
            self._close_position_locked(
                s, prices[s.pos_symbol], exchange, eff_send, sync_exec=sync_exec
            )
            return True
        return False

    def toggle_strategy(
        self,
        strategy_id: str,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> RuntimeStrategy | None:
        with self._lock:
            can_send = (
                exchange is not None
                and self.testnet_order_enabled
                and not self.guard_only_mode
            )
            for s in self._strategies:
                if s.id == strategy_id:
                    if s.status == "running":
                        # Close open position(s) cleanly at current market price when pausing
                        self._close_strategy_positions_locked(s, prices, exchange, can_send)
                        s.status = "paused"
                    else:
                        s.status = "running"
                        s.flatten_cooldown_until = 0.0
                    s.last_updated = _now_hms()
                    return s
        return None

    def toggle_notify(self, strategy_id: str) -> RuntimeStrategy | None:
        """Toggle per-strategy trade webhook notifications on/off."""
        with self._lock:
            for s in self._strategies:
                if s.id == strategy_id:
                    s.notify_enabled = not s.notify_enabled
                    s.last_updated = _now_hms()
                    return s
        return None

    def toggle_shadow(self, strategy_id: str) -> RuntimeStrategy | None:
        """Toggle per-strategy shadow mode (paper PnL on live prices, zero exchange orders).

        Forbidden while the strategy holds open positions to avoid stranding exchange legs.
        """
        with self._lock:
            for s in self._strategies:
                if s.id == strategy_id:
                    has_open = bool(s.pro_legs) or (s.pos_side != 0 and s.pos_qty > 1e-8)
                    if has_open:
                        raise ValueError("持仓期间禁止切换实盘/影子模式，请先暂停平仓后再切换")
                    s.shadow_only = not s.shadow_only
                    s.last_updated = _now_hms()
                    return s
        return None

    def set_strategy_enabled(
        self,
        strategy_id: str,
        enabled: bool | None,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> RuntimeStrategy | None:
        """Enable/disable a strategy's visibility & execution; closing & pausing when disabled."""
        with self._lock:
            can_send = (
                exchange is not None
                and self.testnet_order_enabled
                and not self.guard_only_mode
            )
            for s in self._strategies:
                if s.id == strategy_id:
                    target_enabled = (not s.enabled) if enabled is None else bool(enabled)
                    s.enabled = target_enabled
                    if not target_enabled:
                        self._close_strategy_positions_locked(s, prices, exchange, can_send)
                        s.status = "paused"
                    s.last_updated = _now_hms()
                    return s
        return None

    def set_all_aggressive(
        self,
        running: bool,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> None:
        with self._lock:
            can_send = (
                exchange is not None
                and self.testnet_order_enabled
                and not self.guard_only_mode
            )
            for s in self._strategies:
                if s.tier != "aggressive":
                    continue
                if not running:
                    self._close_strategy_positions_locked(s, prices, exchange, can_send)
                if running and (not s.enabled or s.allocation_pct <= 0.0):
                    continue
                if running:
                    s.flatten_cooldown_until = 0.0
                s.status = "running" if running else "paused"
                s.last_updated = _now_hms()

    def set_all_strategies(
        self,
        running: bool,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> None:
        with self._lock:
            can_send = (
                exchange is not None
                and self.testnet_order_enabled
                and not self.guard_only_mode
            )
            for s in self._strategies:
                if not running:
                    self._close_strategy_positions_locked(s, prices, exchange, can_send)
                if running and (not s.enabled or s.allocation_pct <= 0.0):
                    continue
                if running:
                    s.flatten_cooldown_until = 0.0
                s.status = "running" if running else "paused"
                s.last_updated = _now_hms()

    def pause_all_without_close(self) -> int:
        """Pause all running strategies WITHOUT closing/flattening exchange positions.

        Used when entering Guard-Only mode so manual positions remain untouched.
        """
        paused = 0
        with self._lock:
            for s in self._strategies:
                if s.status == "running":
                    s.status = "paused"
                    s.last_updated = _now_hms()
                    paused += 1
        return paused

    def flatten_all_positions(
        self,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> int:
        """Market-close every ledger position WITHOUT pausing strategies.

        Used by the leverage-change flow: the reconnect would otherwise reset the
        strategy ledger (leaving exchange positions orphaned), so old positions are
        flattened here while the ledger still knows about them. Returns the number
        of strategies whose positions were closed.
        """
        closed = 0
        with self._lock:
            can_send = (
                exchange is not None
                and self.testnet_order_enabled
                and not self.guard_only_mode
            )
            for s in self._strategies:
                if self._close_strategy_positions_locked(
                    s, prices, exchange, can_send, sync_exec=True
                ):
                    closed += 1
                    if s.status == "running":
                        now_m = time.monotonic()
                        s.last_trade_mono = now_m
                        s.flatten_cooldown_until = now_m + 300.0
                s.last_updated = _now_hms()
        return closed

    def sync_capital_pool(self, available_capital: float) -> None:
        """Sync paused or flat strategies with available funds; keep active positions frozen."""
        base_avail = max(0.0, float(available_capital))
        with self._lock:
            if base_avail > 0.0:
                self._account_equity_ref = base_avail
            for s in self._strategies:
                has_open_pos = s.pos_side != 0 or bool(s.pro_legs)
                if s.status == "paused" or not has_open_pos or s.allocated_capital <= 0:
                    s.allocated_capital = round(base_avail * (s.allocation_pct / 100.0), 2)

    def set_allocation(
        self,
        strategy_id: str,
        available_capital: float,
        allocation_pct: float | None = None,
        allocated_capital: float | None = None,
        *,
        confirm_running: bool = False,
    ) -> RuntimeStrategy | None:
        """Allocate funds for a strategy (running edits require explicit confirmation)."""
        with self._lock:
            target = next((s for s in self._strategies if s.id == strategy_id), None)
            if target is None:
                return None
            if target.status == "running" and not confirm_running:
                raise ValueError(
                    "策略运行中调整资金配比需要二次确认（confirm_running=true），防止误操作"
                )

            prev_cap = float(target.allocated_capital)
            base_avail = max(float(available_capital), 0.0)
            other_running_pct = sum(
                s.allocation_pct
                for s in self._strategies
                if s.id != strategy_id and s.status == "running"
            )
            max_pct = max(0.0, round(100.0 - other_running_pct, 1))
            max_usd = round(base_avail * (max_pct / 100.0), 2)

            if allocation_pct is not None:
                pct = max(0.0, min(max_pct, float(allocation_pct)))
                target.allocation_pct = round(pct, 1)
                target.allocated_capital = round(base_avail * (pct / 100.0), 2)
            elif allocated_capital is not None:
                cap = max(0.0, min(max_usd, float(allocated_capital)))
                target.allocated_capital = round(cap, 2)
                target.allocation_pct = (
                    round(min(max_pct, (cap / base_avail) * 100.0), 1) if base_avail > 0 else 0.0
                )

            now_hms = _now_hms()
            total_pct = round(sum(s.allocation_pct for s in self._strategies), 1)
            if total_pct > 100.0:
                other_paused = [
                    s
                    for s in self._strategies
                    if s.id != strategy_id and s.status == "paused" and s.allocation_pct > 0.0
                ]
                other_paused_pct = sum(s.allocation_pct for s in other_paused)
                budget = max(0.0, round(100.0 - other_running_pct - target.allocation_pct, 1))
                if other_paused_pct > 0.0:
                    ratio = budget / other_paused_pct
                    for s in other_paused:
                        s.allocation_pct = round(s.allocation_pct * ratio, 1)
                    overshoot = round(sum(x.allocation_pct for x in self._strategies) - 100.0, 1)
                    if overshoot > 0.0:
                        largest = max(other_paused, key=lambda x: x.allocation_pct)
                        largest.allocation_pct = max(
                            0.0, round(largest.allocation_pct - overshoot, 1)
                        )
                    for s in other_paused:
                        s.allocated_capital = round(base_avail * (s.allocation_pct / 100.0), 2)
                        s.last_updated = now_hms

            if target.status == "running" and abs(target.allocated_capital - prev_cap) >= 1.0:
                target.last_trade_mono = 0.0
                target.flatten_cooldown_until = 0.0
            target.last_updated = now_hms
            return target

    @property
    def strategies(self) -> list[RuntimeStrategy]:
        return list(self._strategies)

    @property
    def logs(self) -> list[LiveLogRecord]:
        return list(self._logs)

    @property
    def total_strategy_pnl(self) -> float:
        return round(sum(s.total_pnl for s in self._strategies), 2)

    @property
    def active_strategy_pnl(self) -> float:
        return round(
            sum(s.total_pnl for s in self._strategies if s.status == "running"), 2
        )

    @property
    def active_strategy_unrealized_pnl(self) -> float:
        return round(
            sum(s.unrealized_pnl for s in self._strategies if s.status == "running"), 2
        )

    @property
    def active_strategies_count(self) -> int:
        return sum(1 for s in self._strategies if s.status == "running")

    @property
    def total_strategy_fees(self) -> float:
        return round(sum(s.fees_paid for s in self._strategies), 2)

    @property
    def maker_fill_rate_pct(self) -> float:
        total = self.maker_fills_count + self.taker_fills_count
        return round((self.maker_fills_count / total) * 100.0, 1) if total > 0 else 0.0

    @staticmethod
    def _allocate_entry_costs_on_close(
        s: RuntimeStrategy, sym: str, prev_abs_qty: float, closed_abs_qty: float
    ) -> tuple[float, float, float]:
        """Allocate entry fee, entry slippage, and funding proportionally on close/reduce."""
        if prev_abs_qty <= 1e-12 or closed_abs_qty <= 1e-12:
            return 0.0, 0.0, 0.0
        ratio = min(1.0, closed_abs_qty / prev_abs_qty)
        e_fee_tot = float(s.leg_entry_fee.get(sym, 0.0))
        e_slip_tot = float(s.leg_entry_slip.get(sym, 0.0))
        f_tot = float(s.leg_funding_pnl.get(sym, 0.0))
        alloc_fee = e_fee_tot * ratio
        alloc_slip = e_slip_tot * ratio
        alloc_fund = f_tot * ratio
        if ratio >= 0.999999:
            s.leg_entry_fee.pop(sym, None)
            s.leg_entry_slip.pop(sym, None)
            s.leg_funding_pnl.pop(sym, None)
        else:
            s.leg_entry_fee[sym] = max(0.0, e_fee_tot - alloc_fee)
            s.leg_entry_slip[sym] = max(0.0, e_slip_tot - alloc_slip)
            s.leg_funding_pnl[sym] = f_tot - alloc_fund
        return alloc_fee, alloc_slip, alloc_fund

    def _finalize_log_locked(
        self, rec: LiveLogRecord, pending_fills: list[ExchangeFill] | None = None
    ) -> None:
        self._logs.appendleft(rec)
        if pending_fills:
            for pf in pending_fills:
                self.apply_exchange_fill(pf)
        cb = self._on_trade_callback
        if cb is not None:
            try:
                cb(rec)
            except Exception:  # noqa: BLE001
                pass

    def _record_log_locked(self, rec: LiveLogRecord) -> None:
        self._finalize_log_locked(rec)

    def apply_exchange_fill(self, fill: ExchangeFill) -> bool:
        """Backfill real exchange avg fill price, fee, and slippage onto strategy ledger."""
        confirmed_rec: LiveLogRecord | None = None
        with self._lock:
            oid = str(fill.order_id or "").strip()
            target_rec: LiveLogRecord | None = None
            if oid:
                for rec in self._logs:
                    if rec.order_id == oid and rec.status == "FILLED":
                        target_rec = rec
                        break
                if target_rec is None:
                    for rec in self._logs:
                        if (
                            rec.order_id == ""
                            and rec.symbol == fill.symbol
                            and rec.side == fill.side
                            and rec.status == "FILLED"
                            and not rec.fill_confirmed
                        ):
                            target_rec = rec
                            break
            else:
                for rec in self._logs:
                    if (
                        rec.symbol == fill.symbol
                        and rec.side == fill.side
                        and rec.status == "FILLED"
                        and not rec.fill_confirmed
                    ):
                        target_rec = rec
                        break

            if target_rec is None:
                return False

            prev_state = self._applied_fill_state.get(oid) if oid else None
            if prev_state is None and oid:
                alias = self._order_id_aliases.get(oid)
                if alias:
                    prev_state = self._applied_fill_state.get(alias)
            if target_rec.fill_confirmed:
                if (
                    not oid
                    or prev_state is None
                    or float(fill.filled_qty) <= float(prev_state["filled_qty"]) + 1e-8
                ):
                    return False
            elif prev_state is not None and fill.is_partial:
                if float(fill.filled_qty) <= float(prev_state["filled_qty"]) + 1e-8:
                    return False

            if oid and not target_rec.order_id:
                target_rec.order_id = oid

            was_counted = (
                bool(prev_state.get("counted", False)) if prev_state is not None else False
            )
            if not fill.is_partial:
                if was_counted and prev_state is not None:
                    prev_maker = bool(prev_state.get("is_maker", False))
                    if prev_maker != fill.is_maker:
                        if prev_maker:
                            self.maker_fills_count = max(0, self.maker_fills_count - 1)
                            self.taker_fills_count += 1
                        else:
                            self.taker_fills_count = max(0, self.taker_fills_count - 1)
                            self.maker_fills_count += 1
                else:
                    if fill.is_maker:
                        self.maker_fills_count += 1
                    else:
                        self.taker_fills_count += 1

            orig_qty = (
                float(prev_state["orig_qty"])
                if prev_state is not None and "orig_qty" in prev_state
                else float(target_rec.qty)
            )
            orig_notional = (
                float(prev_state["orig_notional"])
                if prev_state is not None and "orig_notional" in prev_state
                else float(target_rec.notional_usdt)
            )
            prev_applied_qty = (
                float(prev_state["applied_leg_qty"])
                if prev_state is not None and "applied_leg_qty" in prev_state
                else orig_qty
            )
            applied_leg_qty = prev_applied_qty

            old_fee = float(prev_state["fee"]) if prev_state is not None else float(target_rec.fee)
            old_price = (
                float(prev_state["avg_price"])
                if prev_state is not None
                else float(target_rec.price)
            )
            fill_notional = max(0.0, float(fill.filled_qty) * float(fill.avg_price))
            if fill.fee_usdt > 0.0 and fill_notional > 0.0 and orig_notional > 0.0:
                # Scale the exchange fee onto the booked notional only when this fill
                # covers the whole order; a partial fill's fee is already exact.
                covers_order = (
                    float(fill.filled_qty)
                    >= orig_qty * max(1e-12, self.order_qty_scale) - 1e-8
                )
                scale = orig_notional / fill_notional if covers_order else 1.0
                new_fee = float(fill.fee_usdt) * scale
            elif fill.fee_usdt > 0.0:
                new_fee = float(fill.fee_usdt)
            else:
                if "Carry-Spot" in target_rec.order_type:
                    rate = 0.0010
                else:
                    rate = self._maker_fee_rate if fill.is_maker else self._fee_rate
                new_fee = orig_notional * rate

            strat = next(
                (st for st in self._strategies if st.id == target_rec.strategy_id), None
            )
            if (
                oid
                and not fill.is_partial
                and fill.filled_qty > 0.0
                and self.order_qty_scale > 0.0
                and orig_qty > 0.0
            ):
                actual_qty = float(fill.filled_qty) / float(self.order_qty_scale)
                if actual_qty <= orig_qty + max(1e-6, orig_qty * 0.02):
                    if abs(actual_qty - prev_applied_qty) > max(1e-6, orig_qty * 1e-4):
                        if (
                            strat is not None
                            and fill.symbol in strat.pro_legs
                            and target_rec.trade_action in ("OPEN", "ADD", "REDUCE")
                        ):
                            sq_prev, cur_avg_prev = strat.pro_legs[fill.symbol]
                            sign = 1.0 if target_rec.side == "BUY" else -1.0
                            new_sq = sq_prev + sign * (actual_qty - prev_applied_qty)
                            if abs(new_sq) <= 1e-8:
                                strat.pro_legs.pop(fill.symbol, None)
                            else:
                                strat.pro_legs[fill.symbol] = (new_sq, cur_avg_prev)
                        target_rec.qty = round(actual_qty, 5)
                        if fill.avg_price > 0.0:
                            target_rec.notional_usdt = round(
                                actual_qty * float(fill.avg_price), 2
                            )
                        applied_leg_qty = actual_qty

            if strat is not None:
                strat.fees_paid = max(0.0, strat.fees_paid - old_fee + new_fee)
                if fill.avg_price > 0.0:
                    adj_qty = (
                        float(target_rec.closed_qty)
                        if target_rec.closed_qty > 0.0
                        else float(target_rec.qty)
                    )
                    if (
                        old_price > 0.0
                        and target_rec.realized_pnl is not None
                        and adj_qty > 0.0
                    ):
                        if target_rec.side == "SELL":
                            pnl_adj = (float(fill.avg_price) - old_price) * adj_qty
                        else:
                            pnl_adj = (old_price - float(fill.avg_price)) * adj_qty
                        strat.realized_pnl += pnl_adj
                        target_rec.realized_pnl = round(
                            float(target_rec.realized_pnl) + pnl_adj + (old_fee - new_fee), 4
                        )
                    if fill.symbol in strat.pro_legs:
                        sq, cur_avg = strat.pro_legs[fill.symbol]
                        if (sq > 0 and fill.side == "BUY") or (sq < 0 and fill.side == "SELL"):
                            if abs(abs(sq) - float(target_rec.qty)) <= max(1e-4, abs(sq) * 0.005):
                                strat.pro_legs[fill.symbol] = (sq, float(fill.avg_price))
                            elif old_price > 0.0 and abs(sq) > 1e-8 and target_rec.qty > 0.0:
                                weight = min(1.0, float(target_rec.qty) / abs(sq))
                                new_avg = cur_avg + (float(fill.avg_price) - old_price) * weight
                                strat.pro_legs[fill.symbol] = (sq, new_avg)
                            else:
                                strat.pro_legs[fill.symbol] = (sq, float(fill.avg_price))
                    elif strat.pos_symbol == fill.symbol and strat.pos_side != 0:
                        if (strat.pos_side > 0 and fill.side == "BUY") or (
                            strat.pos_side < 0 and fill.side == "SELL"
                        ):
                            if (
                                abs(strat.pos_qty - float(target_rec.qty))
                                <= max(1e-4, strat.pos_qty * 0.005)
                            ):
                                strat.entry_price = float(fill.avg_price)
                            elif (
                                old_price > 0.0
                                and strat.pos_qty > 1e-8
                                and target_rec.qty > 0.0
                            ):
                                weight = min(1.0, float(target_rec.qty) / strat.pos_qty)
                                strat.entry_price = (
                                    strat.entry_price + (float(fill.avg_price) - old_price) * weight
                                )
                            else:
                                strat.entry_price = float(fill.avg_price)

            old_slip = float(target_rec.slippage_usdt)
            if fill.avg_price > 0.0:
                target_rec.price = round(float(fill.avg_price), 4)
                if target_rec.signal_price > 0.0:
                    dir_s = 1.0 if target_rec.side == "BUY" else -1.0
                    slip_bps = (
                        dir_s * ((float(fill.avg_price) / target_rec.signal_price) - 1.0) * 10_000.0
                    )
                    target_rec.slippage_bps = round(slip_bps, 2)
                    target_rec.slippage_usdt = round(
                        abs(float(fill.avg_price) - target_rec.signal_price) * target_rec.qty, 4
                    )

            target_rec.fee = round(new_fee, 4)
            if strat is not None and target_rec.trade_action in ("OPEN", "ADD", "FLIP"):
                sym_k = target_rec.symbol
                strat.leg_entry_fee[sym_k] = max(
                    0.0, strat.leg_entry_fee.get(sym_k, 0.0) - old_fee + new_fee
                )
                strat.leg_entry_slip[sym_k] = max(
                    0.0,
                    strat.leg_entry_slip.get(sym_k, 0.0)
                    - old_slip
                    + float(target_rec.slippage_usdt),
                )
            if target_rec.notional_usdt > 0.0:
                target_rec.fee_rate_pct = round(
                    (new_fee / target_rec.notional_usdt) * 100.0, 4
                )
            if fill.is_partial:
                target_rec.order_type = (
                    "LIMIT (Maker-Partial)" if fill.is_maker else "MARKET (Partial)"
                )
            else:
                target_rec.order_type = (
                    "LIMIT (Maker-Fill)" if fill.is_maker else "MARKET (Taker-Fill)"
                )
                target_rec.fill_confirmed = True
                if not target_rec.notified:
                    target_rec.notified = True
                    confirmed_rec = target_rec

            if oid:
                if len(self._applied_fill_state) >= 500 and oid not in self._applied_fill_state:
                    self._applied_fill_state.pop(next(iter(self._applied_fill_state)), None)
                self._applied_fill_state[oid] = {
                    "filled_qty": float(fill.filled_qty),
                    "avg_price": float(fill.avg_price) if fill.avg_price > 0.0 else old_price,
                    "fee": float(new_fee),
                    "counted": bool(was_counted or not fill.is_partial),
                    "is_maker": bool(fill.is_maker),
                    "orig_qty": float(orig_qty),
                    "orig_notional": float(orig_notional),
                    "applied_leg_qty": float(applied_leg_qty),
                }

        if confirmed_rec is not None:
            cb_conf = self._on_fill_confirmed_callback
            if cb_conf is not None:
                try:
                    cb_conf(confirmed_rec)
                except Exception:  # noqa: BLE001
                    pass
        return True

    def get_market_indicators(self, symbol: str) -> TechIndicators:
        with self._lock:
            pts = list(self._ticks.get(symbol, ()))
        return compute_tech_indicators(pts)

    def _has_protective_stop(self, exchange: ccxt.Exchange, symbol: str, tag: str) -> bool:
        """True if the exchange already holds a STOP order tagged for ``tag`` on ``symbol``."""
        try:
            open_orders = self._fetch_open_orders_merged(
                exchange,
                symbol,
                exchange_lock=self._exchange_io_lock,
                include_conditional=True,
            )
        except Exception:  # noqa: BLE001
            return False
        for o, is_cond in open_orders:
            raw_info = o.get("info") if isinstance(o.get("info"), dict) else {}
            o_type = str(o.get("type") or raw_info.get("orderType") or "").upper()
            if not is_cond and "STOP" not in o_type and "TAKE_PROFIT" not in o_type:
                continue
            cid = str(
                o.get("clientOrderId")
                or raw_info.get("clientOrderId")
                or raw_info.get("clientAlgoId")
                or ""
            )
            if cid.startswith(tag):
                return True
        return False

    def _reconcile_stop_orders_locked(
        self,
        exchange: ccxt.Exchange | None,
        can_send: bool,
        prices: dict[str, float],
    ) -> None:
        """Re-place missing protective hard-stops without holding self._lock across REST."""
        self._reconcile_stop_orders_unlocked(exchange, can_send, prices)

    def _other_strategies_signed_qty_locked(self, exclude_strategy_id: str, symbol: str) -> float:
        """Signed qty held on ``symbol`` by all OTHER live strategies (One-Way netting)."""
        total = 0.0
        for other in self._strategies:
            if other.id == exclude_strategy_id or other.shadow_only:
                continue
            if other.pro_legs:
                leg = other.pro_legs.get(symbol)
                if leg is not None and abs(leg[0]) > 1e-8:
                    total += float(leg[0])
            elif other.pos_symbol == symbol and other.pos_side != 0 and other.pos_qty > 1e-8:
                total += float(other.pos_side) * float(other.pos_qty)
        return total

    def _is_account_reduce_only_locked(
        self,
        strategy_id: str,
        symbol: str,
        prev_strat_qty: float,
        new_strat_qty: float,
    ) -> bool:
        """Return True iff changing this strategy's leg strictly shrinks account net exposure.

        In Binance One-Way Mode, passing ``reduceOnly=True`` when another strategy holds an
        opposing leg on the same symbol causes ``-2022 ReduceOnly Order is rejected`` or clips
        the close order, silently desyncing the opposing strategy's position.
        """
        other_qty = self._other_strategies_signed_qty_locked(strategy_id, symbol)
        net_before = float(prev_strat_qty) + other_qty
        net_after = float(new_strat_qty) + other_qty
        if abs(net_before) <= 1e-8:
            return False
        if abs(net_after) >= abs(net_before) - 1e-12:
            return False
        if abs(net_after) > 1e-8 and (net_before * net_after) < 0:
            return False
        return True

    def _reconcile_stop_orders_unlocked(
        self,
        exchange: ccxt.Exchange | None,
        can_send: bool,
        prices: dict[str, float],
    ) -> None:
        """Re-place missing protective hard-stops for the multi-leg trend strategies.

        Snapshots leg state under ``self._lock`` and performs all REST checks and
        placements outside ``self._lock`` so WS fill ingestion and state exports are
        never blocked. When software ``HARD_STOP_PCT`` protection is active, a
        -4045 algo-order cap surfaces an alert without force-closing healthy legs.
        """
        if not can_send or not self.hard_stop_enabled or exchange is None:
            return
        candidates: list[tuple[str, str, float, float, str]] = []
        cancel_opposing: list[tuple[str, str]] = []
        with self._lock:
            for s in self._strategies:
                if s.status != "running" or s.allocated_capital <= 0 or s.shadow_only:
                    continue
                if s.id not in ("futures-pro-v4", "fusion-pro", "macro-trend-majors"):
                    continue
                legs = getattr(s, "pro_legs", None) or {}
                if not legs:
                    continue
                tag = self._stop_tag_for(s.id)
                for sym, (qty, entry_p) in legs.items():
                    if abs(qty) < 1e-8 or entry_p <= 0.0:
                        continue
                    other_qty = self._other_strategies_signed_qty_locked(s.id, sym)
                    if (other_qty * float(qty)) < -1e-12:
                        cancel_opposing.append((sym, tag))
                        continue
                    candidates.append((s.id, sym, float(qty), float(entry_p), tag))

        for sym, tag in cancel_opposing:
            fut_sym = f"{sym}:USDT" if self.market_type == "future" and ":" not in sym else sym
            if self._has_protective_stop(exchange, fut_sym, tag):
                self._cancel_symbol_stop_orders(
                    exchange,
                    fut_sym,
                    exchange_lock=self._exchange_io_lock,
                    client_id_prefix=tag,
                )

        for sid, sym, qty, entry_p, tag in candidates:
            fut_sym = f"{sym}:USDT" if self.market_type == "future" and ":" not in sym else sym
            if self._has_protective_stop(exchange, fut_sym, tag):
                continue

            # Re-verify leg still exists after REST check before placing stop
            with self._lock:
                strat = next((x for x in self._strategies if x.id == sid), None)
                if (
                    strat is None
                    or strat.status != "running"
                    or strat.allocated_capital <= 0
                    or strat.shadow_only
                ):
                    continue
                cur_leg = (getattr(strat, "pro_legs", None) or {}).get(sym)
                if cur_leg is None or abs(cur_leg[0]) < 1e-8 or cur_leg[1] <= 0.0:
                    continue
                qty, entry_p = float(cur_leg[0]), float(cur_leg[1])
                other_qty = self._other_strategies_signed_qty_locked(sid, sym)
                if (other_qty * qty) < -1e-12:
                    continue

            entry_side = "sell" if qty < 0 else "buy"
            close_side = "buy" if qty < 0 else "sell"

            def _on_stop_err(reason: str, _s: str = sym, _c: str = close_side) -> None:
                with self._lock:
                    self.last_order_error = f"{_c.upper()} {_s} 保护性止损单异常: {reason}"

            result = self._place_hard_stop_order(
                exchange,
                fut_sym,
                entry_side,
                abs(qty),
                entry_p,
                HARD_STOP_PCT,
                exchange_lock=self._exchange_io_lock,
                stop_order_tag=tag,
                on_error=_on_stop_err,
            )
            if result == "failed:4045" and HARD_STOP_PCT <= 0.0:
                with self._lock:
                    strat = next((x for x in self._strategies if x.id == sid), None)
                    if strat is not None and sym in strat.pro_legs:
                        self._close_single_pro_leg_locked(
                            strat,
                            sym,
                            prices,
                            exchange,
                            can_send,
                            note=f"止损单超限(-4045)，已市价全平 {sym}",
                        )
                        strat.pro_stop_cooldowns[sym] = (
                            -1 if qty < 0 else 1,
                            time.monotonic() + 900.0,
                        )

    def on_market_tick(
        self,
        prices: dict[str, float],
        changes_24h: dict[str, float],
        funding_rates_pct: dict[str, float] | None = None,
        futures_pro_targets: dict[str, float] | None = None,
        futures_pro_crowding: dict[str, object] | None = None,
        futures_pro_stops: dict[str, dict[str, float]] | None = None,
        fusion_targets: dict[str, float] | None = None,
        macro_trend_targets: dict[str, float] | None = None,
        macro_trend_meta: dict[str, object] | None = None,
        dip_buyer_targets: dict[str, float] | None = None,
        dip_buyer_meta: dict[str, object] | None = None,
        cs_neutral_targets: dict[str, float] | None = None,
        cs_neutral_meta: dict[str, object] | None = None,
        whale_signals: dict[str, WhaleSignal] | None = None,
        micro_closes_1m: dict[str, list[float]] | None = None,
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
        funding_bucket: int | None = None,
        execution_gate: dict[str, object] | None = None,
    ) -> None:
        """Ingest latest 1s market prices, update all live signals, and execute active trades."""
        run_stop_reconcile = False
        can_send_testnet_order = (
            exchange is not None
            and self.testnet_order_enabled
            and not self.guard_only_mode
        )
        with self._lock:
            for sym, p in prices.items():
                if sym in self._ticks and p > 0:
                    self._ticks[sym].append(float(p))

            # 0. Close spot legs orphaned by a reconciled carry perp leg (fix: carry
            #    spot residue after funding-btc perp wipeout).
            if can_send_testnet_order:
                for s in self._strategies:
                    if s.pending_spot_closes and not s.shadow_only:
                        self._flush_pending_spot_closes_locked(
                            s, prices, exchange, can_send_testnet_order
                        )

            # 1. Pre-tick MTM unrealized PnL update
            for s in self._strategies:
                self._sync_position_summary(s, prices)

            # 2. Evaluate each strategy's live market-tracking logic
            for s in self._strategies:
                if (
                    not s.enabled
                    and s.pos_side == 0
                    and not s.pro_legs
                    and s.allocated_capital <= 0
                ):
                    continue
                s.last_updated = _now_hms()
                strat_send = can_send_testnet_order and not s.shadow_only
                if s.id == "futures-pro-v4":
                    self._eval_futures_pro(
                        s,
                        prices,
                        futures_pro_targets or {},
                        exchange,
                        strat_send,
                        label="V5稳健档",
                        crowding_info=futures_pro_crowding,
                        chandelier_stops=futures_pro_stops,
                        execution_gate=execution_gate,
                    )
                elif s.id == "fusion-pro":
                    self._eval_futures_pro(
                        s,
                        prices,
                        fusion_targets or {},
                        exchange,
                        strat_send,
                        label="Fusion V1",
                        execution_gate=execution_gate,
                    )
                elif s.id == "macro-trend-majors":
                    self._eval_macro_trend(
                        s,
                        prices,
                        macro_trend_targets or {},
                        exchange,
                        strat_send,
                        meta_info=macro_trend_meta,
                        execution_gate=execution_gate,
                    )
                elif s.id == "dip-buyer-swing":
                    self._eval_dip_buyer(
                        s,
                        prices,
                        dip_buyer_targets or {},
                        exchange,
                        strat_send,
                        meta_info=dip_buyer_meta,
                        execution_gate=execution_gate,
                    )
                elif s.id == "cs-neutral-50":
                    self._eval_cs_neutral(
                        s,
                        prices,
                        cs_neutral_targets or {},
                        exchange,
                        strat_send,
                        meta_info=cs_neutral_meta,
                        execution_gate=execution_gate,
                    )
                elif s.id == "whale-flow-pro":
                    self._eval_whale_flow(
                        s,
                        prices,
                        whale_signals or {},
                        changes_24h,
                        exchange,
                        strat_send,
                    )
                elif s.id == "leader-rotation":
                    self._eval_leader_rotation(
                        s, prices, changes_24h, exchange, strat_send
                    )
                elif s.id == "ema-cross-btc":
                    self._eval_ema_cross(
                        s,
                        "BTC/USDT",
                        prices,
                        exchange,
                        strat_send,
                        clock_closes=(micro_closes_1m or {}).get("BTC/USDT"),
                    )
                elif s.id == "breakout-sol":
                    self._eval_breakout(
                        s, "SOL/USDT", prices, window=24, roc_min=0.0030, trail_pct=0.0055,
                        exchange=exchange, send_order=strat_send,
                    )
                elif s.id == "breakout-btc":
                    self._eval_breakout(
                        s, "BTC/USDT", prices, window=24, roc_min=0.0025, trail_pct=0.0045,
                        exchange=exchange, send_order=strat_send,
                    )
                elif s.id == "grid-eth":
                    self._eval_trailing_grid(
                        s, "ETH/USDT", prices, exchange, strat_send
                    )
                elif s.id == "mr-sol":
                    self._eval_mean_reversion(
                        s, "SOL/USDT", prices, exchange, strat_send
                    )
                elif s.id == "pairs-eth-btc":
                    self._eval_pairs(s, prices, exchange, strat_send)
                elif s.id == "funding-btc":
                    self._eval_funding_carry(
                        s,
                        prices,
                        funding_rates_pct or {},
                        exchange,
                        strat_send,
                        funding_bucket=funding_bucket,
                    )
                bucket = (
                    funding_bucket if funding_bucket is not None else int(time.time() // 28800)
                )
                self._settle_perp_funding_locked(s, prices, funding_rates_pct or {}, bucket)
                # Refresh summary immediately if this tick opened/closed a trade
                self._sync_position_summary(s, prices)

            # 3. Self-heal protective stops outside self._lock
            if can_send_testnet_order:
                now_mono = time.monotonic()
                if now_mono - self._last_stop_reconcile_ts >= STOP_RECONCILE_INTERVAL_SEC:
                    self._last_stop_reconcile_ts = now_mono
                    run_stop_reconcile = True

        if run_stop_reconcile:
            self._reconcile_stop_orders_unlocked(exchange, can_send_testnet_order, prices)

    def _settle_perp_funding_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        funding_rates_pct: dict[str, float],
        bucket: int,
    ) -> None:
        """Settle 8h perpetual funding on directional positions (multi-leg or single-leg)."""
        if s.id == "funding-btc":
            return
        has_single_perp = (
            s.pos_side != 0
            and s.pos_symbol is not None
            and s.pos_qty > 0
            and self.market_type == "future"
        )
        has_pos = bool(s.pro_legs) or has_single_perp
        if not has_pos:
            s.last_funding_bucket = 0
            return
        if s.last_funding_bucket <= 0:
            s.last_funding_bucket = bucket
            return
        if bucket <= s.last_funding_bucket:
            return
        periods = min(3, bucket - s.last_funding_bucket)
        funding_pnl = 0.0
        if s.pro_legs:
            for sym, (signed_qty, entry_p) in s.pro_legs.items():
                cur_p = prices.get(sym, entry_p)
                if cur_p > 0:
                    rate = float(funding_rates_pct.get(sym, 0.01)) / 100.0
                    leg_f = -(signed_qty * cur_p) * rate * periods
                    funding_pnl += leg_f
                    s.leg_funding_pnl[sym] = s.leg_funding_pnl.get(sym, 0.0) + leg_f
        elif s.pos_symbol and s.pos_qty > 0:
            cur_p = prices.get(s.pos_symbol, s.entry_price)
            if cur_p > 0:
                rate = float(funding_rates_pct.get(s.pos_symbol, 0.01)) / 100.0
                leg_f = -(s.pos_side * s.pos_qty * cur_p) * rate * periods
                funding_pnl += leg_f
                s.leg_funding_pnl[s.pos_symbol] = (
                    s.leg_funding_pnl.get(s.pos_symbol, 0.0) + leg_f
                )
        s.realized_pnl += funding_pnl
        s.funding_income_total += funding_pnl
        s.last_funding_bucket = bucket

    @staticmethod
    def _sync_position_summary(s: RuntimeStrategy, prices: dict[str, float]) -> None:
        if s.pro_legs:
            total_upnl = 0.0
            parts: list[str] = []
            for sym, (signed_qty, entry_p) in s.pro_legs.items():
                cur_p = prices.get(sym, entry_p)
                leg_upnl = signed_qty * (cur_p - entry_p)
                total_upnl += leg_upnl
                coin = sym.split("/")[0]
                dir_lbl = "多" if signed_qty > 0 else "空"
                notional = abs(signed_qty) * cur_p
                parts.append(f"{dir_lbl}{coin}(${notional:,.0f})")
            s.unrealized_pnl = total_upnl
            extra = f" 等{len(parts)}币" if len(parts) > 4 else ""
            s.position_summary = (
                f"{' · '.join(parts[:4])}{extra} (总浮盈 {total_upnl:+.2f} USDT)"
            )
            return

        if s.id == "funding-btc" and s.pos_side != 0 and s.pos_symbol:
            cur_p = prices.get(s.pos_symbol, s.entry_price)
            notional = s.pos_qty * cur_p
            coin = s.pos_symbol.split("/")[0]
            if s.carry_spot_leg:
                s.unrealized_pnl = 0.0
                s.position_summary = (
                    f"Delta中性套利: 多现货/空永续 {coin} (${notional:,.0f}) · "
                    f"累计收息 {s.funding_income_total:+.2f} USDT"
                )
            else:
                s.unrealized_pnl = s.pos_side * s.pos_qty * (cur_p - s.entry_price)
                s.position_summary = (
                    f"⚠️ 永续单腿裸露(现货腿缺失): 空永续 {coin} (${notional:,.0f}) · "
                    f"浮盈 {s.unrealized_pnl:+.2f} USDT"
                )
            return

        if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices and s.pos_qty > 0:
            cur_p = prices[s.pos_symbol]
            s.unrealized_pnl = s.pos_side * s.pos_qty * (cur_p - s.entry_price)
            side_lbl = "持多" if s.pos_side > 0 else "持空"
            coin = s.pos_symbol.split("/")[0]
            s.position_summary = (
                f"{side_lbl} {s.pos_qty:.4f} {coin} @ ${s.entry_price:,.4f} "
                f"(浮盈 {s.unrealized_pnl:+.2f})"
            )
        else:
            s.unrealized_pnl = 0.0
            s.position_summary = "空仓待突破" if s.status == "running" else "已暂停"

    def _eval_cs_neutral(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        targets: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        meta_info: dict[str, object] | None = None,
        execution_gate: dict[str, object] | None = None,
    ) -> None:
        """Execute 50-coin beta-neutral weights with capital-aware leg pruning."""
        leg_hard_stop = max(
            0.04,
            min(0.35, float((meta_info or {}).get("leg_hard_stop_pct") or 0.10)),
        )
        if s.status == "running" and s.allocated_capital <= 0 and s.pro_legs:
            self._eval_futures_pro(
                s,
                prices,
                {k: 0.0 for k in s.pro_legs},
                exchange,
                send_order,
                label="CS50中性",
                entry_weight_thr=0.012,
                exit_weight_thr=0.005,
                rebal_weight_thr=0.025,
                display_weight_thr=0.01,
                hard_stop_pct=leg_hard_stop,
                place_exchange_stop=False,
                maker_timeout_sec=45.0,
                maker_poll_sec=3.0,
            )
            return

        if not targets:
            reason = str((meta_info or {}).get("reason", "pending"))
            valid_c = int((meta_info or {}).get("valid_coins", 0) or 0)
            mode_tag = "PostOnly优先" if self.use_maker_orders else "市价Taker"
            if s.pro_legs:
                s.signal_summary = (
                    f"CS50中性({mode_tag} · 降级持仓中 {len(s.pro_legs)}腿 · "
                    f"矩阵={reason}/{valid_c}币)"
                )
            else:
                s.signal_summary = (
                    f"Pure4_Core 3槽72h交错({mode_tag} · 待同步50币矩阵 {reason}/{valid_c}币)"
                )
            return

        meta_betas: dict[str, float] | None = None
        raw_betas = (meta_info or {}).get("betas")
        if isinstance(raw_betas, dict):
            meta_betas = {}
            for k, v in raw_betas.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    meta_betas[str(k).split("/")[0]] = fv

        now_mono = time.monotonic()
        for cd_sym in list(s.pro_stop_cooldowns.keys()):
            if now_mono >= s.pro_stop_cooldowns[cd_sym][1]:
                s.pro_stop_cooldowns.pop(cd_sym, None)

        base_filtered: dict[str, float] = {}
        for sym, w in targets.items():
            if self.is_symbol_quarantined(sym):
                continue
            if send_order and not self._is_exchange_symbol_tradable(
                exchange, sym, self.market_type
            ):
                continue
            base_filtered[sym] = w
        non_tradable_cnt = len(targets) - len(base_filtered)
        if not base_filtered:
            mode_tag = "PostOnly优先" if self.use_maker_orders else "市价Taker"
            if s.pro_legs:
                s.signal_summary = (
                    f"CS50中性({mode_tag} · 持仓{len(s.pro_legs)}腿 · 无可交易目标)"
                )
            else:
                s.signal_summary = f"Pure4_Core 3槽72h交错({mode_tag} · 目标币种暂不可交易)"
            return

        # Pre-exclude non-held symbols in active same-direction stop/exit cooldown before
        # neutralize_weights and adapt_weights_for_capital when enough breadth remains, so
        # remaining legs stay dollar/beta neutral and do not starve gross exposure.
        cd_candidate = {
            sym: w
            for sym, w in base_filtered.items()
            if not (
                sym in s.pro_stop_cooldowns
                and sym not in s.pro_legs
                and (s.pro_stop_cooldowns[sym][0] * float(w)) > 0.0
            )
        }
        cd_pos = sum(1 for v in cd_candidate.values() if float(v) > 1e-6)
        cd_neg = sum(1 for v in cd_candidate.values() if float(v) < -1e-6)
        if cd_pos >= 2 and cd_neg >= 2:
            filtered_targets = cd_candidate
        else:
            filtered_targets = base_filtered
        skipped_cnt = len(targets) - len(filtered_targets)

        cfg_gross = float((meta_info or {}).get("gross_target") or 1.0)
        cfg_max_single = float((meta_info or {}).get("max_single") or 0.08)
        # The live row is the 3-slot staggered partial book the backtest actually runs
        # (avg gross ~0.82). Re-solving it to cfg gross_target silently levers the book up
        # to 1.0, so every re-neutralization below targets the row's own gross instead.
        row_gross = float(sum(abs(float(v)) for v in targets.values()))
        eff_gross = min(cfg_gross, row_gross) if row_gross > 1e-6 else cfg_gross

        raw_coins = {k.split("/")[0]: float(v) for k, v in filtered_targets.items()}
        if skipped_cnt > 0 and len(raw_coins) >= 2:
            coin_order = sorted(raw_coins.keys())
            raw_arr = np.array([raw_coins[c] for c in coin_order], dtype=float)
            beta_arr = (
                np.array([float(meta_betas.get(c, 1.0)) for c in coin_order], dtype=float)
                if meta_betas
                else None
            )
            w_arr = neutralize_weights(
                raw_arr,
                betas=beta_arr,
                gross_target=eff_gross,
                max_single=cfg_max_single,
            )
            raw_coins = {
                c: float(w)
                for c, w in zip(coin_order, w_arr, strict=True)
                if abs(w) > 1e-6
            }

        min_leg = resolve_cs_min_leg_notional(s.allocated_capital)

        eff_targets = {(c if "/" in c else f"{c}/USDT"): w for c, w in raw_coins.items()}
        if s.allocated_capital > 0:
            min_notional_map: dict[str, float] = {}
            for coin in raw_coins:
                sym_q = coin if "/" in coin else f"{coin}/USDT"
                order_sym = (
                    f"{sym_q}:USDT"
                    if self.market_type == "future" and ":" not in sym_q
                    else sym_q
                )
                min_notional_map[coin] = self._exchange_min_notional(
                    exchange,
                    order_sym,
                    default_min=6.0,
                    price=float(prices.get(sym_q, 0.0) or 0.0),
                )
            cur_signs = {
                sym_l.split("/")[0]: (1 if qty_l > 0.0 else -1)
                for sym_l, (qty_l, _) in s.pro_legs.items()
                if abs(qty_l) > 1e-8
            }
            adapted = adapt_weights_for_capital(
                raw_coins,
                s.allocated_capital,
                betas=meta_betas,
                min_leg_notional=min_leg,
                gross_target=eff_gross,
                max_single=cfg_max_single,
                current_signs=cur_signs,
                sticky_boost=1.35,
                min_notional_by_coin=min_notional_map,
            )
            if adapted:
                eff_targets = {
                    (c if "/" in c else f"{c}/USDT"): w for c, w in adapted.items()
                }

        meta_tag = ""
        if meta_info:
            vc = int(meta_info.get("valid_coins", 0) or 0)
            nb = float(meta_info.get("net_beta", 0.0) or 0.0)
            slots = int(meta_info.get("stagger_slots", 3) or 3)
            reb = int(meta_info.get("rebal_every", 72) or 72)
            fbm = str(meta_info.get("factor_beta_mode") or "").strip()
            fbm_tag = f" 残差β={fbm}" if fbm else ""
            meta_tag = f" · {vc}币 {slots}槽/{reb}h Δβ={nb:+.2f}{fbm_tag}"
        if s.allocated_capital > 0 and min_leg < 25.0:
            meta_tag += f" · 小资金适配(${min_leg:.0f}/腿)"
        if non_tradable_cnt > 0:
            meta_tag += f" · 已过滤{non_tradable_cnt}非交易币"

        self._eval_futures_pro(
            s,
            prices,
            eff_targets,
            exchange,
            send_order,
            label="CS50中性",
            entry_weight_thr=0.012,
            exit_weight_thr=0.005,
            rebal_weight_thr=0.025,
            display_weight_thr=0.01,
            hard_stop_pct=leg_hard_stop,
            place_exchange_stop=False,
            meta_tag=meta_tag,
            maker_timeout_sec=45.0,
            maker_poll_sec=3.0,
            execution_gate=execution_gate,
            stop_cooldown_sec=72.0 * 3600.0,
            hard_stop_cooldown_sec=72.0 * 3600.0,
            exit_cooldown_sec=6.0 * 3600.0,
        )

    def _run_emergency_hard_stops_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        *,
        hard_stop_pct: float = HARD_STOP_PCT,
        stop_cooldown_sec: float = 12.0 * 3600.0,
    ) -> int:
        """Run software hard stops even when target matrix is empty/unavailable."""
        if s.status != "running" or not s.pro_legs or not send_order or hard_stop_pct <= 0.0:
            return 0
        now = time.monotonic()
        closed = 0
        for sym, (qty, entry_p) in list(s.pro_legs.items()):
            if abs(qty) <= 1e-8 or entry_p <= 0.0:
                continue
            cur_p = float(prices.get(sym, 0.0) or 0.0)
            if cur_p <= 0.0:
                continue
            hit = (qty < 0 and cur_p >= entry_p * (1.0 + hard_stop_pct)) or (
                qty > 0 and cur_p <= entry_p * (1.0 - hard_stop_pct)
            )
            if not hit:
                continue
            self._close_single_pro_leg_locked(
                s,
                sym,
                prices,
                exchange,
                send_order,
                note=f"{s.name} 空矩阵应急硬止损平仓 {sym}",
            )
            s.pro_stop_cooldowns[sym] = (-1 if qty < 0 else 1, now + stop_cooldown_sec)
            closed += 1
        if closed > 0:
            s.last_trade_mono = now
        return closed

    def _eval_macro_trend(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        targets: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        meta_info: dict[str, object] | None = None,
        execution_gate: dict[str, object] | None = None,
    ) -> None:
        """Execute 4-major slow asymmetric macro trend weights (BTC/ETH/SOL/BNB)."""
        if s.status == "running" and s.allocated_capital <= 0 and s.pro_legs:
            self._eval_futures_pro(
                s,
                prices,
                {k: 0.0 for k in s.pro_legs},
                exchange,
                send_order,
                label="MacroTrend",
                entry_weight_thr=0.04,
                exit_weight_thr=0.02,
                rebal_weight_thr=0.05,
                display_weight_thr=0.03,
                hard_stop_pct=HARD_STOP_PCT,
                place_exchange_stop=True,
                execution_gate=execution_gate,
            )
            return

        if not targets:
            self._run_emergency_hard_stops_locked(
                s, prices, exchange, send_order, hard_stop_pct=HARD_STOP_PCT
            )
            reason = str((meta_info or {}).get("reason", "pending"))
            bars = int((meta_info or {}).get("bars", 0) or 0)
            req = int((meta_info or {}).get("required_bars", 1081) or 1081)
            mode_tag = "PostOnly优先" if self.use_maker_orders else "市价Taker"
            if s.pro_legs:
                s.signal_summary = (
                    f"MacroTrend({mode_tag} · 降级持仓中 {len(s.pro_legs)}腿 · "
                    f"矩阵={reason} {bars}/{req}h)"
                )
            else:
                s.signal_summary = (
                    f"MacroTrend 4主流非对称({mode_tag} · 待同步1h矩阵 {reason} {bars}/{req}h)"
                )
            return

        meta_tag = ""
        if meta_info:
            vc = int(meta_info.get("valid_coins", 0) or 0)
            reg = str(meta_info.get("btc_regime", "unknown"))
            reg_cn = "多头" if reg == "bull" else "熊市防守" if reg == "bear" else "未知"
            ss = float(meta_info.get("short_scale", 0.4) or 0.4)
            slots = int(meta_info.get("stagger_slots", 2) or 2)
            reb = int(meta_info.get("rebalance_every", 24) or 24)
            meta_tag = f" · {vc}主流 {slots}槽/{reb}h BTC={reg_cn} 空系数={ss:.2f}"

        self._eval_futures_pro(
            s,
            prices,
            targets,
            exchange,
            send_order,
            label="MacroTrend",
            entry_weight_thr=0.04,
            exit_weight_thr=0.02,
            rebal_weight_thr=0.05,
            display_weight_thr=0.03,
            hard_stop_pct=HARD_STOP_PCT,
            place_exchange_stop=True,
            meta_tag=meta_tag,
            maker_timeout_sec=30.0,
            maker_poll_sec=2.0,
            execution_gate=execution_gate,
        )

    def _eval_dip_buyer(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        targets: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        meta_info: dict[str, object] | None = None,
        execution_gate: dict[str, object] | None = None,
    ) -> None:
        """Execute the 4-major dip-buyer swing weights (BTC/ETH/SOL/BNB).

        Long-only: entries fire after a deep drawdown inside the 200d uptrend and
        exits come from the weight matrix itself (48h hold expiry or 200d break),
        so no extra stop layer is needed — matching the validated backtest."""
        if s.status == "running" and s.allocated_capital <= 0 and s.pro_legs:
            self._eval_futures_pro(
                s,
                prices,
                {k: 0.0 for k in s.pro_legs},
                exchange,
                send_order,
                label="DipBuyer",
                entry_weight_thr=0.04,
                exit_weight_thr=0.02,
                rebal_weight_thr=0.05,
                display_weight_thr=0.03,
                hard_stop_pct=HARD_STOP_PCT,
                place_exchange_stop=True,
                execution_gate=execution_gate,
            )
            return

        mode_tag = "PostOnly优先" if self.use_maker_orders else "市价Taker"
        if not targets:
            self._run_emergency_hard_stops_locked(
                s, prices, exchange, send_order, hard_stop_pct=HARD_STOP_PCT
            )
            reason = str((meta_info or {}).get("reason", "pending"))
            bars = int((meta_info or {}).get("bars", 0) or 0)
            req = int((meta_info or {}).get("required_bars", 4801) or 4801)
            if s.pro_legs:
                s.signal_summary = (
                    f"牛回头({mode_tag} · 降级持仓中 {len(s.pro_legs)}腿 · "
                    f"矩阵={reason} {bars}/{req}h)"
                )
            else:
                s.signal_summary = (
                    f"牛回头 Swing({mode_tag} · 待同步1h矩阵 {reason} {bars}/{req}h · "
                    f"等待深度回调)"
                )
            return

        meta_tag = ""
        if meta_info:
            dd_thr = float(meta_info.get("dd_thr", 0.10) or 0.10)
            hb = int(meta_info.get("hold_bars", 48) or 48)
            holding = list(meta_info.get("holding") or [])
            if holding:
                meta_tag = f" · 持仓 {','.join(holding)} 持{hb}h"
            else:
                meta_tag = f" · 等待回撤≥{dd_thr * 100.0:.0f}% 持{hb}h"

        self._eval_futures_pro(
            s,
            prices,
            targets,
            exchange,
            send_order,
            label="DipBuyer",
            entry_weight_thr=0.04,
            exit_weight_thr=0.02,
            rebal_weight_thr=0.05,
            display_weight_thr=0.03,
            hard_stop_pct=HARD_STOP_PCT,
            place_exchange_stop=False,
            meta_tag=meta_tag,
            maker_timeout_sec=30.0,
            maker_poll_sec=2.0,
            execution_gate=execution_gate,
        )

    def _pending_derisk_syms(
        self,
        s: RuntimeStrategy,
        eff_targets: dict[str, float],
        prices: dict[str, float],
        exit_weight_thr: float,
    ) -> set[str]:
        """Held legs whose target shrinks exposure (full exit or trim, never a flip).

        Used to let de-risking bypass the 300s rebalance throttle: a risk cut that waits
        5 minutes is a risk cut that may no longer be wanted.
        """
        out: set[str] = set()
        for sym, (qty, entry_p) in s.pro_legs.items():
            if abs(qty) <= 1e-8:
                continue
            tw = float(eff_targets.get(sym, 0.0))
            if abs(tw) < exit_weight_thr:
                out.add(sym)
                continue
            if tw * qty < 0:
                continue
            cur_p = float(prices.get(sym, 0.0) or entry_p or 0.0)
            if cur_p <= 0:
                continue
            cur_notional = qty * cur_p
            if cur_notional * (s.allocated_capital * tw - cur_notional) < 0:
                out.add(sym)
        return out

    def _eval_futures_pro(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        targets: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        label: str = "V5稳健档",
        crowding_info: dict[str, object] | None = None,
        chandelier_stops: dict[str, dict[str, float]] | None = None,
        *,
        entry_weight_thr: float = 0.05,
        exit_weight_thr: float = 0.03,
        rebal_weight_thr: float = 0.06,
        display_weight_thr: float = 0.05,
        hard_stop_pct: float = HARD_STOP_PCT,
        place_exchange_stop: bool = True,
        meta_tag: str = "",
        maker_timeout_sec: float = 20.0,
        maker_poll_sec: float = 2.0,
        execution_gate: dict[str, object] | None = None,
        stop_cooldown_sec: float = 12.0 * 3600.0,
        hard_stop_cooldown_sec: float | None = None,
        exit_cooldown_sec: float = 0.0,
    ) -> None:
        """Execute multi-coin target weights (FuturesPro V5 / Fusion V1 / CS-Neutral)."""
        if not targets and s.allocated_capital > 0:
            self._run_emergency_hard_stops_locked(
                s,
                prices,
                exchange,
                send_order,
                hard_stop_pct=hard_stop_pct,
                stop_cooldown_sec=(
                    hard_stop_cooldown_sec
                    if hard_stop_cooldown_sec is not None
                    else stop_cooldown_sec
                ),
            )
            s.signal_summary = f"{label}(正在同步 1h/6h/8h 永续矩阵...)"
            return

        long_items = sorted(
            ((k, v) for k, v in targets.items() if v > display_weight_thr),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        short_items = sorted(
            ((k, v) for k, v in targets.items() if v < -display_weight_thr),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        longs = [f"{k.split('/')[0]}({v:+.2f}x)" for k, v in long_items[:5]]
        shorts = [f"{k.split('/')[0]}({v:+.2f}x)" for k, v in short_items[:5]]
        gross = sum(abs(v) for v in targets.values())
        long_str = ", ".join(longs) + (
            f" 等{len(long_items)}币" if len(long_items) > 5 else ""
        )
        short_str = ", ".join(shorts) + (
            f" 等{len(short_items)}币" if len(short_items) > 5 else ""
        )
        if not long_items:
            long_str = "无"
        if not short_items:
            short_str = "无"

        throttled_syms: set[str] = set()
        crowd_tag = ""
        if crowding_info:
            if crowding_info.get("active"):
                raw_throt = crowding_info.get("throttled_coins") or []
                if isinstance(raw_throt, (list, tuple, set)):
                    throttled_syms = {
                        c if "/" in str(c) else f"{c}/USDT" for c in raw_throt
                    }
                scope_lbl = str(crowding_info.get("scope", ""))
                mkt_cs = crowding_info.get("mkt_cs_5m")
                cs_str = f"{float(mkt_cs):+.2f}" if isinstance(mkt_cs, (int, float)) else "--"
                if throttled_syms:
                    crowd_tag = (
                        f" · 🛡️拥挤减半({scope_lbl} cs={cs_str}·{len(throttled_syms)}币)"
                    )
                else:
                    crowd_tag = f" · 拥挤风控({scope_lbl} cs={cs_str})"
            elif crowding_info.get("scope") != "off" and crowding_info.get("reason"):
                crowd_tag = " · 拥挤风控(待同步/降级1.0x)"
            raw_os_blk = crowding_info.get("oversold_short_blocked") or []
            if isinstance(raw_os_blk, (list, tuple, set)) and raw_os_blk:
                crowd_tag += f" · 🧊防地板空({len(raw_os_blk)}币)"

        defer_rebal = bool((execution_gate or {}).get("defer_rebalance"))
        gate_reason = str((execution_gate or {}).get("reason") or "")
        block_new_shorts = bool((execution_gate or {}).get("block_new_shorts")) and s.id in (
            "futures-pro-v4",
            "macro-trend-majors",
        )
        gate_tag = ""
        if defer_rebal:
            gate_tag += f" · ⏸️流动性保护({gate_reason or '剧烈波动'})"
        if block_new_shorts:
            gate_tag += " · 🧊强平后禁追空"

        mode_tag = "PostOnly优先" if self.use_maker_orders else "市价Taker"
        halt_prefix = "[⛔风控熔断停开新仓] " if self.risk_halted else ""
        s.signal_summary = (
            f"{halt_prefix}{label}({mode_tag} · 目标杠杆 {gross:.2f}x"
            f"{crowd_tag}{meta_tag}{gate_tag}) | 多: {long_str} | 空: {short_str}"
        )

        if s.status != "running":
            return

        now = time.monotonic()
        if s.allocated_capital <= 0:
            if not s.pro_legs:
                return
            eff_targets = {held_sym: 0.0 for held_sym in s.pro_legs}
        else:
            eff_targets = dict(targets)
            # Close any existing pro_legs that dropped out of targets (e.g. stale OHLCV)
            for held_sym in s.pro_legs:
                if held_sym not in eff_targets:
                    eff_targets[held_sym] = 0.0

        # Software-side protective stop (runs every tick, before the 300s rebalance
        # throttle): checks both live Chandelier dynamic ATR trailing stops (to match
        # backtest intrabar exits) and the fallback HARD_STOP_PCT cap when live orders
        # are active. Exchange STOP_MARKET orders hit -4045 algo-order caps in demo
        # trading, so this keeps every leg hedged.
        stopped_dirs: dict[str, int] = {}
        stopped_reasons: dict[str, str] = {}
        stale_px_syms: set[str] = set()
        if s.pro_legs:
            for sym, (qty, entry_p) in list(s.pro_legs.items()):
                if abs(qty) <= 1e-8 or entry_p <= 0:
                    continue
                cur_p = float(prices.get(sym, 0.0) or 0.0)
                if cur_p <= 0:
                    # No live ticker: a stale price must never trigger a false stop. The leg
                    # stays closable through the order loop below, which falls back to entry_p.
                    stale_px_syms.add(sym)
                    continue
                chand_lvl = 0.0
                if chandelier_stops and sym in chandelier_stops:
                    st_dict = chandelier_stops[sym]
                    chand_lvl = float(
                        (st_dict.get("long") if qty > 0 else st_dict.get("short")) or 0.0
                    )
                chand_hit = chand_lvl > 0.0 and (
                    (qty > 0 and cur_p <= chand_lvl) or (qty < 0 and cur_p >= chand_lvl)
                )
                hard_hit = send_order and (
                    (qty < 0 and cur_p >= entry_p * (1.0 + hard_stop_pct))
                    or (qty > 0 and cur_p <= entry_p * (1.0 - hard_stop_pct))
                )
                if chand_hit or hard_hit:
                    eff_targets[sym] = 0.0
                    stopped_dirs[sym] = -1 if qty < 0 else 1
                    stopped_reasons[sym] = "chandelier" if chand_hit else "hard_stop"

        if not s.pro_legs and s.flatten_cooldown_until > 0.0:
            if now < s.flatten_cooldown_until:
                return
            s.flatten_cooldown_until = 0.0

        derisk_syms = self._pending_derisk_syms(s, eff_targets, prices, exit_weight_thr)
        if s.pro_legs and (now - s.last_trade_mono) < 300.0:
            if not stopped_dirs and not derisk_syms:
                return
            eval_items = [(sym, 0.0) for sym in stopped_dirs]
            eval_items += [
                (sym, w)
                for sym, w in eff_targets.items()
                if sym in derisk_syms and sym not in stopped_dirs
            ]
        else:
            eval_items = list(eff_targets.items())

        rebalanced = False
        normal_exited_dirs: dict[str, int] = {}
        strat_gen = self._strategy_generations.get(s.id, 0)

        for sym, target_w in eval_items:
            cur_p = float(prices.get(sym, 0.0) or 0.0)
            priced_from_entry = False
            if cur_p <= 0:
                # Without a live ticker only a full flatten may proceed, sized from the held
                # qty with entry_p as the price estimate; never size an entry off a stale price.
                if abs(target_w) >= exit_weight_thr:
                    continue
                held_qty, held_entry = s.pro_legs.get(sym, (0.0, 0.0))
                if abs(held_qty) <= 1e-8 or held_entry <= 0:
                    continue
                cur_p = float(held_entry)
                priced_from_entry = True
                stale_px_syms.add(sym)
            stop_reason = stopped_reasons.get(sym)
            if stop_reason is not None:
                # Protective stops must exit immediately via reduce-only market order.
                fee_rate = self._fee_rate
                slip_bps = self._estimate_slip_bps(sym)
                order_style: Literal["market", "maker_post_only"] = "market"
                order_type_lbl = (
                    "MARKET (吊灯止损)" if stop_reason == "chandelier" else "MARKET (硬止损)"
                )
            else:
                fee_rate = (
                    self._maker_blended_fee_rate if self.use_maker_orders else self._fee_rate
                )
                slip_bps = (
                    self._estimate_maker_slip_bps(sym)
                    if self.use_maker_orders
                    else self._estimate_slip_bps(sym)
                )
                order_style = "maker_post_only" if self.use_maker_orders else "market"
                order_type_lbl = "LIMIT (Post-Only)" if self.use_maker_orders else "MARKET"
            if priced_from_entry:
                # A post-only limit anchored to a stale entry price may never fill.
                fee_rate = self._fee_rate
                slip_bps = self._estimate_slip_bps(sym)
                order_style = "market"
                order_type_lbl = "MARKET (无行情平仓)"
            slip_ratio = slip_bps / 10_000.0
            target_notional = s.allocated_capital * target_w
            cur_qty, cur_entry = s.pro_legs.get(sym, (0.0, 0.0))
            cur_notional = cur_qty * cur_p
            delta_notional = target_notional - cur_notional

            # Allow initial entry >= 5% weight; keep 6% hysteresis on normal rebalances
            # and relax to 3% for reduce-only crowding throttle cuts.
            is_initial_entry = abs(cur_qty) <= 1e-8 and abs(target_w) >= entry_weight_thr
            is_exit = abs(target_w) < exit_weight_thr and abs(cur_qty) > 1e-8
            is_flip = (not is_exit) and (target_w * cur_qty) < 0
            is_partial_reduce = (
                abs(cur_qty) > 1e-8 and (cur_qty * delta_notional) < 0 and not is_flip
            )
            is_crowding_reduce = sym in throttled_syms and is_partial_reduce
            min_rebal_notional = s.allocated_capital * (
                min(0.03, rebal_weight_thr) if is_crowding_reduce else rebal_weight_thr
            )
            if (
                not is_initial_entry
                and not is_exit
                and not is_flip
                and abs(delta_notional) < min_rebal_notional
            ):
                continue
            # A tripped breaker must stop exposure growth, never trap risk: exits and trims
            # still execute, only entries/increases/flips are blocked.
            if self.risk_halted and not (is_exit or is_partial_reduce):
                continue

            # Prevent instant re-entry right after exchange hard-stop / reconcile wipeout
            cd = s.pro_stop_cooldowns.get(sym)
            if cd is not None:
                stopped_dir, expiry_ts = cd
                want_dir = 1 if target_w > 0 else (-1 if target_w < 0 else 0)
                if now >= expiry_ts or (want_dir != 0 and want_dir != stopped_dir):
                    s.pro_stop_cooldowns.pop(sym, None)
                elif is_initial_entry:
                    continue

            if is_exit:
                side_str: Literal["BUY", "SELL"] = "SELL" if cur_qty > 0 else "BUY"
                exec_p = (
                    cur_p * (1.0 + slip_ratio) if side_str == "BUY" else cur_p * (1.0 - slip_ratio)
                )
                trade_qty = abs(cur_qty)
                is_reduce_only = True
            elif is_partial_reduce:
                side_str = "SELL" if cur_qty > 0 else "BUY"
                exec_p = (
                    cur_p * (1.0 + slip_ratio) if side_str == "BUY" else cur_p * (1.0 - slip_ratio)
                )
                trade_qty = min(abs(delta_notional) / exec_p, abs(cur_qty))
                is_reduce_only = True
            else:
                side_str = "BUY" if delta_notional > 0 else "SELL"
                exec_p = (
                    cur_p * (1.0 + slip_ratio) if side_str == "BUY" else cur_p * (1.0 - slip_ratio)
                )
                trade_qty = abs(delta_notional) / exec_p
                is_reduce_only = False

            # Real-time liquidity-vacuum & post-liquidation gates never block stops/exits/cuts.
            can_defer = (
                stop_reason is None
                and not is_exit
                and not is_reduce_only
                and s.allocated_capital > 0
            )
            if can_defer:
                if defer_rebal:
                    continue
                if block_new_shorts and side_str == "SELL" and target_w < 0:
                    continue

            if not is_exit and send_order and exchange is not None and self.order_qty_scale > 0.0:
                order_sym_fmt = (
                    f"{sym}:USDT" if self.market_type == "future" and ":" not in sym else sym
                )
                fmt_scaled = self._format_order_qty(
                    exchange, order_sym_fmt, trade_qty * self.order_qty_scale
                )
                if fmt_scaled <= 1e-8:
                    continue
                trade_qty = fmt_scaled / self.order_qty_scale
                if is_partial_reduce:
                    trade_qty = min(trade_qty, abs(cur_qty))

            if not is_exit and trade_qty * exec_p < 5.0:
                continue
            prelim_signed = trade_qty if side_str == "BUY" else -trade_qty
            prelim_new_qty = 0.0 if is_exit else (cur_qty + prelim_signed)
            if not is_exit and abs(prelim_new_qty) * exec_p < DUST_NOTIONAL_USD:
                if abs(cur_qty) <= 1e-8:
                    continue
                if (cur_qty * prelim_signed) < 0:
                    is_exit = True
                    side_str = "SELL" if cur_qty > 0 else "BUY"
                    exec_p = (
                        cur_p * (1.0 + slip_ratio)
                        if side_str == "BUY"
                        else cur_p * (1.0 - slip_ratio)
                    )
                    trade_qty = abs(cur_qty)
                    is_reduce_only = True
                else:
                    continue
            if (
                stop_reason is None
                and not is_exit
                and self._inflight_orders.get((s.id, sym), 0) > 0
            ):
                continue
            prelim_flat_after = is_exit or abs(prelim_new_qty) * exec_p < DUST_NOTIONAL_USD
            acct_reduce_only = is_reduce_only and self._is_account_reduce_only_locked(
                s.id, sym, cur_qty, 0.0 if prelim_flat_after else prelim_new_qty
            )
            if not acct_reduce_only and not self._passes_live_entry_limits(
                exchange,
                send_order,
                sym,
                trade_qty,
                min(cur_p, exec_p),
                is_risk_reducing=is_exit or is_reduce_only,
            ):
                continue
            if not is_reduce_only and not self._check_hard_order_veto_locked(
                s,
                sym,
                trade_qty,
                exec_p,
                prices,
                is_reduce_only=False,
                gross_delta_usd=max(0.0, abs(prelim_new_qty) - abs(cur_qty)) * exec_p,
            ):
                continue

            fee = (trade_qty * exec_p) * fee_rate
            slip_usd = (trade_qty * exec_p) * slip_ratio
            realized: float | None = None

            # Snapshot open-leg costs before mutation so async rollback restores cleanly
            prev_leg_ef = s.leg_entry_fee.get(sym)
            prev_leg_es = s.leg_entry_slip.get(sym)
            prev_leg_fp = s.leg_funding_pnl.get(sym)

            # Update leg inventory & realized PnL
            signed_delta = trade_qty if side_str == "BUY" else -trade_qty
            new_qty = 0.0 if is_exit else (cur_qty + signed_delta)
            pnl_added = 0.0
            closed_qty_val = 0.0
            alloc_ef = 0.0
            alloc_es = 0.0
            alloc_fp = 0.0
            leg_existed = sym in s.pro_legs
            if abs(cur_qty) > 1e-8 and (cur_qty * signed_delta) < 0:
                closed_qty_val = min(abs(cur_qty), abs(signed_delta))
                pnl_dir = 1.0 if cur_qty > 0 else -1.0
                gross_pnl = pnl_dir * closed_qty_val * (exec_p - cur_entry)
                s.realized_pnl += gross_pnl
                pnl_added = gross_pnl
                realized = round(gross_pnl - fee, 4)
                alloc_ef, alloc_es, alloc_fp = self._allocate_entry_costs_on_close(
                    s, sym, abs(cur_qty), closed_qty_val
                )

            if is_exit or abs(new_qty) * exec_p < DUST_NOTIONAL_USD:
                s.pro_legs.pop(sym, None)
                s.leg_entry_fee.pop(sym, None)
                s.leg_entry_slip.pop(sym, None)
                s.leg_funding_pnl.pop(sym, None)
                action_lbl = "CLOSE" if abs(cur_qty) > 1e-8 else "OPEN"
                if (
                    abs(cur_qty) > 1e-8
                    and stop_reason is None
                    and exit_cooldown_sec > 0.0
                    and s.allocated_capital > 0.0
                ):
                    normal_exited_dirs[sym] = 1 if cur_qty > 0 else -1
            elif abs(cur_qty) <= 1e-8:
                s.pro_legs[sym] = (new_qty, exec_p)
                s.leg_entry_fee[sym] = fee
                s.leg_entry_slip[sym] = slip_usd
                s.leg_funding_pnl[sym] = 0.0
                action_lbl = "OPEN"
            elif (cur_qty * new_qty) < 0:
                s.pro_legs[sym] = (new_qty, exec_p)
                open_ratio = min(1.0, abs(new_qty) / max(1e-12, trade_qty))
                s.leg_entry_fee[sym] = fee * open_ratio
                s.leg_entry_slip[sym] = slip_usd * open_ratio
                s.leg_funding_pnl[sym] = 0.0
                action_lbl = "FLIP"
            elif (cur_qty * signed_delta) > 0:
                avg_p = (abs(cur_qty) * cur_entry + abs(signed_delta) * exec_p) / abs(new_qty)
                s.pro_legs[sym] = (new_qty, avg_p)
                s.leg_entry_fee[sym] = float(s.leg_entry_fee.get(sym, 0.0)) + fee
                s.leg_entry_slip[sym] = float(s.leg_entry_slip.get(sym, 0.0)) + slip_usd
                action_lbl = "ADD"
            else:
                s.pro_legs[sym] = (new_qty, cur_entry)
                action_lbl = "REDUCE"

            s.fees_paid += fee
            s.trades_count += 1
            rebalanced = True

            # Ghost-position guard: the async dispatch optimistically reports FILLED;
            # if the exchange leg later fails with no confirmed fill, undo this booking.
            def _rollback_leg(
                _s: RuntimeStrategy = s,
                _sym: str = sym,
                _existed: bool = leg_existed,
                _qty: float = cur_qty,
                _ep: float = cur_entry,
                _pnl: float = pnl_added,
                _fee: float = fee,
                _ef: float | None = prev_leg_ef,
                _es: float | None = prev_leg_es,
                _fp: float | None = prev_leg_fp,
            ) -> None:
                with self._lock:
                    if _existed:
                        _s.pro_legs[_sym] = (_qty, _ep)
                    else:
                        _s.pro_legs.pop(_sym, None)
                    for _d, _v in (
                        (_s.leg_entry_fee, _ef),
                        (_s.leg_entry_slip, _es),
                        (_s.leg_funding_pnl, _fp),
                    ):
                        if _v is None:
                            _d.pop(_sym, None)
                        else:
                            _d[_sym] = _v
                    _s.realized_pnl -= _pnl
                    _s.fees_paid = max(0.0, _s.fees_paid - _fee)
                    _s.trades_count = max(0, _s.trades_count - 1)

            pending_fills: list[ExchangeFill] = []
            oid_box: list[str] = []
            log_box: list[LiveLogRecord] = []
            rec_box: list[LiveLogRecord] = []
            on_fill_cb, on_fail_cb = self._guarded_fill(
                _rollback_leg, pending_fills, oid_box, rec_box
            )
            _on_oid = self._make_oid_tracker(log_box, oid_box)

            eff_lev = self.leverage if self.market_type == "future" else 1
            is_flat_after = is_exit or abs(new_qty) * exec_p < DUST_NOTIONAL_USD
            other_qty = self._other_strategies_signed_qty_locked(s.id, sym)
            has_opposing_leg = (not is_flat_after) and ((other_qty * new_qty) < -1e-12)
            if has_opposing_leg and not place_exchange_stop:
                # Non-stop strategy (e.g. CS50) opened an opposing leg: wake stop reconciler
                # immediately so any conflicting exchange stop on V5/Fusion is canceled.
                self._last_stop_reconcile_ts = 0.0
            hard_sl = (
                hard_stop_pct
                if (
                    place_exchange_stop
                    and self.hard_stop_enabled
                    and not is_flat_after
                    and not has_opposing_leg
                )
                else 0.0
            )
            post_side: Literal["BUY", "SELL"] = "BUY" if new_qty > 0 else "SELL"
            post_qty = abs(new_qty)
            on_done = (
                self._mark_order_inflight_locked(s.id, sym)
                if (send_order and exchange is not None)
                else None
            )
            status = self._dispatch_testnet_order(
                exchange,
                send_order,
                sym,
                side_str,
                trade_qty,
                self.market_type,
                eff_lev,
                order_style=order_style,
                ref_price=cur_p,
                maker_timeout_sec=maker_timeout_sec,
                maker_poll_sec=maker_poll_sec,
                stop_loss_pct=hard_sl,
                cancel_stop_orders=is_flat_after or (place_exchange_stop and has_opposing_leg),
                order_qty_scale=self.order_qty_scale,
                on_fill=on_fill_cb,
                reduce_only=acct_reduce_only,
                stop_position_side=post_side,
                stop_position_qty=post_qty,
                exchange_lock=self._exchange_io_lock,
                leverage_cache=self._leverage_synced,
                on_order_error=self._handle_order_error,
                on_notice=self._push_notice,
                on_exec_fail=on_fail_cb,
                on_alert=self._handle_stop_alert,
                on_maker_attempt=self._forward_maker_attempt,
                stop_order_tag=self._stop_tag_for(s.id),
                on_order_id=_on_oid,
                on_complete=on_done,
                cancel_resting_before_close=is_exit or (stop_reason is not None),
                maker_gtx_retries=1,
                should_abort_fallback=lambda _sid=s.id, _g=strat_gen: (
                    self._strategy_generations.get(_sid, 0) != _g
                ),
            )
            rec = LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=sym,
                side=side_str,
                price=round(exec_p, 4),
                signal_price=round(cur_p, 4),
                qty=round(trade_qty, 5),
                notional_usdt=round(trade_qty * exec_p, 2),
                fee=round(fee, 4),
                fee_rate_pct=round(fee_rate * 100.0, 3),
                slippage_usdt=round(slip_usd, 4),
                slippage_bps=slip_bps,
                realized_pnl=realized,
                order_type=order_type_lbl,
                status=status,
                order_id=oid_box[-1] if oid_box else "",
                closed_qty=round(closed_qty_val, 5),
                trade_action=action_lbl,
                funding_pnl=round(alloc_fp, 4),
                entry_fee=round(alloc_ef, 4),
                entry_slippage_usdt=round(alloc_es, 4),
            )
            log_box.append(rec)
            rec_box.append(rec)
            self._finalize_log_locked(rec, pending_fills)

        if rebalanced:
            s.last_trade_mono = now

        if stale_px_syms:
            s.signal_summary += f" · ⚠️{len(stale_px_syms)}腿无行情(止损暂停/仅可平仓)"

        # Apply post-exit & software-stop cooldowns AFTER the rebalance.
        for sym, d in normal_exited_dirs.items():
            if sym not in stopped_dirs:
                s.pro_stop_cooldowns[sym] = (d, now + exit_cooldown_sec)
        for sym, d in stopped_dirs.items():
            cd_sec = (
                stop_cooldown_sec
                if stopped_reasons.get(sym) == "chandelier"
                else (
                    hard_stop_cooldown_sec
                    if hard_stop_cooldown_sec is not None
                    else stop_cooldown_sec
                )
            )
            s.pro_stop_cooldowns[sym] = (d, now + cd_sec)
        if stopped_dirs:
            s.last_trade_mono = now

    def _close_single_pro_leg_locked(
        self,
        s: RuntimeStrategy,
        sym: str,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        note: str = "",
        sync_exec: bool = False,
    ) -> None:
        """Close one pro-leg with a reduce-only market order and sync the ledger."""
        signed_qty, entry_p = s.pro_legs.get(sym, (0.0, 0.0))
        cur_p = prices.get(sym, entry_p)
        if cur_p <= 0 or abs(signed_qty) <= 1e-8:
            return
        slip_bps = self._estimate_slip_bps(sym)
        slip_ratio = slip_bps / 10_000.0
        side_str: Literal["BUY", "SELL"] = "SELL" if signed_qty > 0 else "BUY"
        exec_p = (
            cur_p * (1.0 - slip_ratio) if signed_qty > 0 else cur_p * (1.0 + slip_ratio)
        )
        gross_pnl = signed_qty * (exec_p - entry_p)
        notional = abs(signed_qty) * exec_p
        fee = notional * self._fee_rate
        prev_leg_ef = s.leg_entry_fee.get(sym)
        prev_leg_es = s.leg_entry_slip.get(sym)
        prev_leg_fp = s.leg_funding_pnl.get(sym)
        alloc_ef, alloc_es, alloc_fp = self._allocate_entry_costs_on_close(
            s, sym, abs(signed_qty), abs(signed_qty)
        )
        s.realized_pnl += gross_pnl
        s.fees_paid += fee
        s.trades_count += 1
        s.pro_legs.pop(sym, None)

        def _rollback_close(
            _s: RuntimeStrategy = s,
            _sym: str = sym,
            _qty: float = signed_qty,
            _ep: float = entry_p,
            _pnl: float = gross_pnl,
            _fee: float = fee,
            _ef: float | None = prev_leg_ef,
            _es: float | None = prev_leg_es,
            _fp: float | None = prev_leg_fp,
        ) -> None:
            with self._lock:
                _s.pro_legs[_sym] = (_qty, _ep)
                for _d, _v in (
                    (_s.leg_entry_fee, _ef),
                    (_s.leg_entry_slip, _es),
                    (_s.leg_funding_pnl, _fp),
                ):
                    if _v is None:
                        _d.pop(_sym, None)
                    else:
                        _d[_sym] = _v
                _s.realized_pnl -= _pnl
                _s.fees_paid = max(0.0, _s.fees_paid - _fee)
                _s.trades_count = max(0, _s.trades_count - 1)

        pending_fills: list[ExchangeFill] = []
        oid_box: list[str] = []
        log_box: list[LiveLogRecord] = []
        rec_box: list[LiveLogRecord] = []
        on_fill_cb, on_fail_cb = self._guarded_fill(
            _rollback_close, pending_fills, oid_box, rec_box
        )
        _on_oid = self._make_oid_tracker(log_box, oid_box)

        eff_lev = self.leverage if self.market_type == "future" else 1
        acct_reduce_only = self._is_account_reduce_only_locked(s.id, sym, signed_qty, 0.0)
        on_done = (
            self._mark_order_inflight_locked(s.id, sym)
            if (send_order and exchange is not None)
            else None
        )
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            sym,
            side_str,
            abs(signed_qty),
            self.market_type,
            eff_lev,
            sync_exec=sync_exec,
            cancel_stop_orders=True,
            cancel_resting_before_close=True,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_cb,
            reduce_only=acct_reduce_only,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_exec_fail=on_fail_cb,
            stop_order_tag=self._stop_tag_for(s.id),
            on_order_id=_on_oid,
            on_complete=on_done,
        )
        rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=sym,
            side=side_str,
            price=round(exec_p, 4),
            signal_price=round(cur_p, 4),
            qty=round(abs(signed_qty), 5),
            notional_usdt=round(notional, 2),
            fee=round(fee, 4),
            fee_rate_pct=round(self._fee_rate * 100.0, 3),
            slippage_usdt=round(notional * slip_ratio, 4),
            slippage_bps=slip_bps,
            realized_pnl=round(gross_pnl - fee, 4),
            order_type="MARKET",
            status=status,
            order_id=oid_box[-1] if oid_box else "",
            closed_qty=round(abs(signed_qty), 5),
            trade_action="CLOSE",
            funding_pnl=round(alloc_fp, 4),
            entry_fee=round(alloc_ef, 4),
            entry_slippage_usdt=round(alloc_es, 4),
        )
        log_box.append(rec)
        rec_box.append(rec)
        self._finalize_log_locked(rec, pending_fills)
        s.last_trade_mono = time.monotonic()
        if note:
            self._push_notice(note)

    def _close_all_pro_legs_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        sync_exec: bool = False,
    ) -> None:
        for sym in list(s.pro_legs.keys()):
            self._close_single_pro_leg_locked(
                s, sym, prices, exchange, send_order, sync_exec=sync_exec
            )
        if not s.pro_legs:
            s.unrealized_pnl = 0.0
        s.last_trade_mono = time.monotonic()

    def _flush_pending_spot_closes_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        """Sell spot legs queued after a carry perp-leg reconcile.

        Runs the dispatch synchronously so the FILLED status is trustworthy."""
        fail_counts = self._pending_spot_close_fails
        now_m = time.monotonic()
        for sym, qty in list(s.pending_spot_closes.items()):
            if qty <= 0.0:
                s.pending_spot_closes.pop(sym, None)
                fail_counts.pop(sym, None)
                self._pending_spot_close_next_mono.pop(sym, None)
                self._pending_spot_close_entries.pop(sym, None)
                continue
            next_try = self._pending_spot_close_next_mono.get(sym, 0.0)
            if now_m < next_try:
                continue
            cur_p = prices.get(sym, 0.0)
            if cur_p <= 0.0:
                continue
            exec_p = cur_p * (1.0 - 1.5 / 10_000.0)
            notional = qty * exec_p
            status = self._dispatch_testnet_order(
                exchange,
                send_order,
                sym,
                "SELL",
                qty,
                market_type="spot",
                leverage=1,
                order_style="market",
                ref_price=cur_p,
                order_qty_scale=self.order_qty_scale,
                exchange_lock=self._exchange_io_lock,
                sync_exec=True,
            )
            if status == "FILLED":
                s.pending_spot_closes.pop(sym, None)
                fail_counts.pop(sym, None)
                self._pending_spot_close_next_mono.pop(sym, None)
                spot_entry = self._pending_spot_close_entries.pop(sym, 0.0)
                spot_fee = notional * 0.001
                spot_pnl: float | None = None
                if spot_entry > 0.0:
                    gross_spot_pnl = qty * (exec_p - spot_entry)
                    s.realized_pnl += gross_spot_pnl
                    spot_pnl = round(gross_spot_pnl - spot_fee, 2)
                s.fees_paid += spot_fee
                self._logs.appendleft(
                    LiveLogRecord(
                        timestamp=format_md_hms(),
                        strategy_id=s.id,
                        strategy_name=s.name,
                        symbol=sym,
                        side="SELL",
                        price=round(exec_p, 4),
                        signal_price=round(cur_p, 4),
                        qty=round(qty, 6),
                        notional_usdt=round(notional, 2),
                        fee=round(spot_fee, 4),
                        fee_rate_pct=0.1,
                        slippage_usdt=0.0,
                        slippage_bps=1.5,
                        realized_pnl=spot_pnl,
                        order_type="MARKET (Carry-Spot-Close)",
                        status="FILLED",
                        fill_confirmed=True,
                    )
                )
            else:
                tries = fail_counts.get(sym, 0) + 1
                fail_counts[sym] = tries
                backoff = min(300.0, float(2 ** min(tries, 8)))
                self._pending_spot_close_next_mono[sym] = now_m + backoff
                reason = f"平仓失败(第{tries}次)，{int(backoff)}s 后继续重试"
                if tries in (3, 10) or tries % 20 == 0:
                    self._push_notice(
                        f"⚠️ {s.id} 现货对冲腿 {sym} x{qty:.6f} 卖出失败(第{tries}次)，"
                        f"保留队列 {int(backoff)}s 后自动重试"
                    )
                self._logs.appendleft(
                    LiveLogRecord(
                        timestamp=format_md_hms(),
                        strategy_id=s.id,
                        strategy_name=s.name,
                        symbol=sym,
                        side="SELL",
                        price=round(exec_p, 4),
                        signal_price=round(cur_p, 4),
                        qty=round(qty, 6),
                        notional_usdt=round(notional, 2),
                        fee=0.0,
                        fee_rate_pct=0.0,
                        slippage_usdt=0.0,
                        slippage_bps=1.5,
                        realized_pnl=None,
                        order_type=f"MARKET (Carry-Spot-Close 失败: {reason})",
                        status="FAILED",
                        fill_confirmed=True,
                    )
                )

    def export_state(self) -> dict[str, object]:
        """Serialize active strategies, allocations, open positions, and logs to JSON-safe dict."""
        with self._lock:
            strategies_data = []
            for s in self._strategies:
                strategies_data.append(
                    {
                        "id": s.id,
                        "status": s.status,
                        "allocation_pct": s.allocation_pct,
                        "allocated_capital": s.allocated_capital,
                        "pos_symbol": s.pos_symbol,
                        "pos_side": s.pos_side,
                        "pos_qty": s.pos_qty,
                        "entry_price": s.entry_price,
                        "peak_price": s.peak_price,
                        "realized_pnl": s.realized_pnl,
                        "fees_paid": s.fees_paid,
                        "trades_count": s.trades_count,
                        "last_funding_bucket": s.last_funding_bucket,
                        "entry_funding_bucket": s.entry_funding_bucket,
                        "funding_income_total": s.funding_income_total,
                        "carry_spot_leg": s.carry_spot_leg,
                        "pending_spot_closes": dict(s.pending_spot_closes),
                        "notify_enabled": s.notify_enabled,
                        "enabled": s.enabled,
                        "shadow_only": s.shadow_only,
                        # Cooldown / anchor state (monotonic stamps persisted as
                        # wall-clock epoch ms so restarts cannot bypass them)
                        "last_trade_ms": _mono_to_epoch_ms(s.last_trade_mono),
                        "entry_ms": _mono_to_epoch_ms(s.entry_mono),
                        "recent_open_ms": [
                            _mono_to_epoch_ms(m) for m in s.recent_open_monos
                        ],
                        "grid_anchor": s.grid_anchor,
                        "grid_last_slot": s.grid_last_slot,
                        "ema_state": s.ema_state,
                        "ema_fired": s.ema_fired,
                        "ema_since_ms": _mono_to_epoch_ms(s.ema_since_mono),
                        "ema_block_ms": _mono_to_epoch_ms(s.ema_block_until_mono),
                        "pro_stop_cooldowns": {
                            sym: [int(d), _mono_to_epoch_ms(exp)]
                            for sym, (d, exp) in s.pro_stop_cooldowns.items()
                        },
                        "pro_legs": {
                            sym: [float(qty), float(ep)]
                            for sym, (qty, ep) in s.pro_legs.items()
                        },
                        "leg_funding_pnl": dict(s.leg_funding_pnl),
                        "leg_entry_fee": dict(s.leg_entry_fee),
                        "leg_entry_slip": dict(s.leg_entry_slip),
                    }
                )
            logs_data = [
                {
                    "timestamp": r.timestamp,
                    "timestamp_ms": r.timestamp_ms,
                    "strategy_id": r.strategy_id,
                    "strategy_name": r.strategy_name,
                    "symbol": r.symbol,
                    "side": r.side,
                    "price": r.price,
                    "signal_price": r.signal_price,
                    "qty": r.qty,
                    "notional_usdt": r.notional_usdt,
                    "fee": r.fee,
                    "fee_rate_pct": r.fee_rate_pct,
                    "slippage_usdt": r.slippage_usdt,
                    "slippage_bps": r.slippage_bps,
                    "realized_pnl": r.realized_pnl,
                    "order_type": r.order_type,
                    "status": r.status,
                    "fill_confirmed": r.fill_confirmed,
                    "order_id": r.order_id,
                    "closed_qty": r.closed_qty,
                    "trade_action": r.trade_action,
                    "funding_pnl": r.funding_pnl,
                    "entry_fee": r.entry_fee,
                    "entry_slippage_usdt": r.entry_slippage_usdt,
                    "notified": r.notified,
                }
                for r in list(self._logs)[:50]
            ]
            return {
                "testnet_order_enabled": self.testnet_order_enabled,
                "guard_only_mode": self.guard_only_mode,
                "use_maker_orders": self.use_maker_orders,
                "hard_stop_enabled": self.hard_stop_enabled,
                "maker_fills_count": self.maker_fills_count,
                "taker_fills_count": self.taker_fills_count,
                "strategies": strategies_data,
                "logs": logs_data,
            }

    def import_state(self, payload: dict[str, object]) -> None:
        """Restore persisted strategies, allocations, open positions, and execution logs."""
        with self._lock:
            if "testnet_order_enabled" in payload:
                self.testnet_order_enabled = bool(payload["testnet_order_enabled"])
            if "guard_only_mode" in payload:
                self.guard_only_mode = bool(payload["guard_only_mode"])
            if "use_maker_orders" in payload:
                self.use_maker_orders = bool(payload["use_maker_orders"])
            if "hard_stop_enabled" in payload:
                self.hard_stop_enabled = bool(payload["hard_stop_enabled"])
            if "maker_fills_count" in payload:
                self.maker_fills_count = int(payload["maker_fills_count"] or 0)
            if "taker_fills_count" in payload:
                self.taker_fills_count = int(payload["taker_fills_count"] or 0)

            by_id = {s.id: s for s in self._strategies}
            saved_strats = payload.get("strategies")
            if isinstance(saved_strats, list):
                for item in saved_strats:
                    if not isinstance(item, dict):
                        continue
                    sid = str(item.get("id") or "")
                    s = by_id.get(sid)
                    if s is None:
                        continue
                    st = str(item.get("status") or s.status)
                    s.status = "running" if st == "running" else "paused"
                    # Preserve explicit 0 / 0%: `or` would silently restore the default.
                    _alloc_pct = item.get("allocation_pct")
                    s.allocation_pct = (
                        float(_alloc_pct) if _alloc_pct is not None else s.allocation_pct
                    )
                    _alloc_cap = item.get("allocated_capital")
                    s.allocated_capital = (
                        float(_alloc_cap) if _alloc_cap is not None else s.allocated_capital
                    )
                    pos_sym = item.get("pos_symbol")
                    s.pos_symbol = str(pos_sym) if pos_sym else None
                    s.pos_side = int(item.get("pos_side") or 0)
                    s.pos_qty = float(item.get("pos_qty") or 0.0)
                    s.entry_price = float(item.get("entry_price") or 0.0)
                    s.peak_price = float(item.get("peak_price") or 0.0)
                    s.realized_pnl = float(item.get("realized_pnl") or 0.0)
                    s.fees_paid = float(item.get("fees_paid") or 0.0)
                    s.trades_count = int(item.get("trades_count") or 0)
                    s.last_funding_bucket = int(item.get("last_funding_bucket") or 0)
                    s.entry_funding_bucket = int(item.get("entry_funding_bucket") or 0)
                    s.funding_income_total = float(item.get("funding_income_total") or 0.0)
                    s.carry_spot_leg = bool(item.get("carry_spot_leg") or False)
                    raw_pending = item.get("pending_spot_closes")
                    s.pending_spot_closes = {}
                    if isinstance(raw_pending, dict):
                        for sym_q, qty_v in raw_pending.items():
                            try:
                                s.pending_spot_closes[str(sym_q)] = float(qty_v)
                            except (TypeError, ValueError):
                                pass
                    s.notify_enabled = bool(item.get("notify_enabled", True))
                    s.enabled = bool(item.get("enabled", True))
                    s.shadow_only = bool(item.get("shadow_only", False))
                    # Restart-safe cooldowns: persisted epoch ms -> fresh monotonic axis
                    s.last_trade_mono = _epoch_ms_to_mono(item.get("last_trade_ms"))
                    s.entry_mono = _epoch_ms_to_mono(item.get("entry_ms"))
                    s.grid_anchor = float(item.get("grid_anchor") or 0.0)
                    s.grid_last_slot = int(item.get("grid_last_slot") or -1)
                    s.ema_state = int(item.get("ema_state") or 0)
                    s.ema_fired = bool(item.get("ema_fired") or False)
                    s.ema_since_mono = _epoch_ms_to_mono(item.get("ema_since_ms"))
                    s.ema_block_until_mono = _epoch_ms_to_mono(item.get("ema_block_ms"))
                    raw_opens = item.get("recent_open_ms")
                    s.recent_open_monos.clear()
                    if isinstance(raw_opens, list):
                        for ms_v in raw_opens:
                            mono_v = _epoch_ms_to_mono(ms_v)
                            if mono_v > 0.0:
                                s.recent_open_monos.append(mono_v)
                    raw_cd = item.get("pro_stop_cooldowns")
                    s.pro_stop_cooldowns = {}
                    if isinstance(raw_cd, dict):
                        for sym_c, pair_c in raw_cd.items():
                            if isinstance(pair_c, list) and len(pair_c) == 2:
                                try:
                                    s.pro_stop_cooldowns[str(sym_c)] = (
                                        int(pair_c[0]),
                                        _epoch_ms_to_mono(pair_c[1]),
                                    )
                                except (TypeError, ValueError):
                                    pass
                    raw_legs = item.get("pro_legs")
                    s.pro_legs = {}
                    if isinstance(raw_legs, dict):
                        for sym, pair in raw_legs.items():
                            if isinstance(pair, list) and len(pair) == 2:
                                s.pro_legs[str(sym)] = (float(pair[0]), float(pair[1]))
                    if s.pro_legs:
                        self._last_stop_reconcile_ts = 0.0
                    for _attr in ("leg_funding_pnl", "leg_entry_fee", "leg_entry_slip"):
                        raw_m = item.get(_attr)
                        tgt_m: dict[str, float] = {}
                        if isinstance(raw_m, dict):
                            for k_m, v_m in raw_m.items():
                                try:
                                    tgt_m[str(k_m)] = float(v_m)
                                except (TypeError, ValueError):
                                    pass
                        setattr(s, _attr, tgt_m)

            saved_logs = payload.get("logs")
            if isinstance(saved_logs, list):
                restored_logs: list[LiveLogRecord] = []
                for r in saved_logs[:50]:
                    if not isinstance(r, dict):
                        continue
                    side_raw = str(r.get("side") or "BUY").upper()
                    side: Literal["BUY", "SELL"] = "SELL" if side_raw == "SELL" else "BUY"
                    status_raw = str(r.get("status") or "SIMULATED").upper()
                    status: Literal["FILLED", "SIMULATED", "FAILED"] = (
                        "FILLED"
                        if status_raw == "FILLED"
                        else ("FAILED" if status_raw == "FAILED" else "SIMULATED")
                    )
                    rpnl = r.get("realized_pnl")
                    restored_logs.append(
                        LiveLogRecord(
                            timestamp=str(r.get("timestamp") or format_md_hms()),
                            timestamp_ms=int(r.get("timestamp_ms") or 0),
                            strategy_id=str(r.get("strategy_id") or ""),
                            strategy_name=str(r.get("strategy_name") or ""),
                            symbol=str(r.get("symbol") or ""),
                            side=side,
                            price=float(r.get("price") or 0.0),
                            signal_price=float(r.get("signal_price") or 0.0),
                            qty=float(r.get("qty") or 0.0),
                            notional_usdt=float(r.get("notional_usdt") or 0.0),
                            fee=float(r.get("fee") or 0.0),
                            fee_rate_pct=float(r.get("fee_rate_pct") or 0.04),
                            slippage_usdt=float(r.get("slippage_usdt") or 0.0),
                            slippage_bps=float(r.get("slippage_bps") or 0.0),
                            realized_pnl=float(rpnl) if rpnl is not None else None,
                            order_type=str(r.get("order_type") or "MARKET"),
                            status=status,
                            # Persisted logs are historical: mark confirmed so a NEW
                            # process' late/duplicate fill events can never backfill
                            # (pollute) old FILLED rows.
                            fill_confirmed=True,
                            order_id=str(r.get("order_id") or ""),
                            closed_qty=float(r.get("closed_qty") or 0.0),
                            trade_action=str(r.get("trade_action") or ""),
                            funding_pnl=float(r.get("funding_pnl") or 0.0),
                            entry_fee=float(r.get("entry_fee") or 0.0),
                            entry_slippage_usdt=float(r.get("entry_slippage_usdt") or 0.0),
                            notified=bool(r.get("notified", True)),
                        )
                    )
                self._logs = deque(restored_logs, maxlen=80)

    def _trend_aligned(self, symbol: str, side_int: int) -> bool:
        """Check EMA7/EMA25 trend alignment when enough live ticks are collected."""
        dq = self._ticks.get(symbol)
        if not dq or len(dq) < 12:
            return True
        ind = compute_tech_indicators(list(dq))
        return ind.ema_fast >= ind.ema_slow if side_int > 0 else ind.ema_fast <= ind.ema_slow

    def _eval_whale_flow(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        whale_signals: dict[str, WhaleSignal],
        changes_24h: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        """Follow high-confidence 5-pillar institutional flow; never force trades."""
        if not whale_signals:
            s.signal_summary = (
                "正在扫描 5m CVD + 持仓量(OI) + 大户多空 + 放量共振 (置信度<85分不动)..."
            )
            return

        now = time.monotonic()
        fresh_signals = [
            w
            for w in whale_signals.values()
            if w.sample_ts <= 0.0 or (now - w.sample_ts) <= 100.0
        ]
        acc_candidates = [
            w
            for w in fresh_signals
            if (
                w.tone == "bull"
                and w.confidence >= 85
                and w.streak >= 2
                and w.oi_chg_pct >= 0.10
                and w.vol_ratio >= 1.5
                and w.ret_15m_pct >= 0.20
                and (w.trend_dir > 0 if w.trend_dir != 0 else self._trend_aligned(w.symbol, +1))
            )
        ]
        dist_candidates = [
            w
            for w in fresh_signals
            if (
                w.tone == "bear"
                and w.confidence >= 85
                and w.streak >= 2
                and w.oi_chg_pct >= 0.10
                and w.vol_ratio >= 1.5
                and w.ret_15m_pct <= -0.20
                and (w.trend_dir < 0 if w.trend_dir != 0 else self._trend_aligned(w.symbol, -1))
            )
        ]
        acc_candidates.sort(key=lambda w: (w.confidence, abs(w.whale_net_usd)), reverse=True)
        dist_candidates.sort(key=lambda w: (w.confidence, abs(w.whale_net_usd)), reverse=True)

        btc_chg = changes_24h.get("BTC/USDT", 0.0)
        max_lat = max((w.latency_ms for w in fresh_signals), default=0.0)
        radar_prefix = "[仅监控雷达·0%资金] " if s.allocated_capital <= 0 else ""

        if acc_candidates:
            top = acc_candidates[0]
            coin = top.symbol.split("/")[0]
            s.signal_summary = (
                f"{radar_prefix}确认主力吸筹 {coin} "
                f"[{top.confidence}/100分 · 连续{top.streak}根5m]: "
                f"15m CVD +${top.whale_net_usd / 1000:.0f}K | 量能 {top.vol_ratio:.1f}x | "
                f"OI {top.oi_chg_pct:+.2f}%"
            )
        elif dist_candidates:
            bot = dist_candidates[0]
            coin = bot.symbol.split("/")[0]
            s.signal_summary = (
                f"{radar_prefix}确认主力派发 {coin} "
                f"[{bot.confidence}/100分 · 连续{bot.streak}根5m]: "
                f"15m CVD -${abs(bot.whale_net_usd) / 1000:.0f}K | 量能 {bot.vol_ratio:.1f}x | "
                f"OI {bot.oi_chg_pct:+.2f}%"
            )
        else:
            best_watch = max(fresh_signals, key=lambda w: w.confidence, default=None)
            best_coin = best_watch.symbol.split("/")[0] if best_watch else "--"
            best_conf = best_watch.confidence if best_watch else 0
            s.signal_summary = (
                f"{radar_prefix}观望中(不准不动) · 最高置信度 {best_coin} {best_conf}/100分 "
                f"(需≥85分+连续2根5m+OI增仓+放量 · 延时 {max_lat:.0f}ms)"
            )

        if s.status != "running" or s.allocated_capital <= 0:
            return

        cooldown_ok = s.last_trade_mono <= 0.0 or (now - s.last_trade_mono) >= 900.0
        recent_opens = sum(1 for ts in s.recent_open_monos if (now - ts) < 3600.0)
        rate_ok = recent_opens < 2

        if s.pos_side == 0 and cooldown_ok and rate_ok:
            if acc_candidates and btc_chg > -3.5:
                best = acc_candidates[0]
                p = prices.get(best.symbol, 0.0)
                if p > 0:
                    self._open_position_locked(s, best.symbol, +1, p, exchange, send_order)
            elif dist_candidates and btc_chg < 3.5:
                worst = dist_candidates[0]
                p = prices.get(worst.symbol, 0.0)
                if p > 0:
                    self._open_position_locked(s, worst.symbol, -1, p, exchange, send_order)
        elif s.pos_side > 0 and s.pos_symbol:
            cur_p = prices.get(s.pos_symbol, 0.0)
            if cur_p > 0:
                s.peak_price = max(s.peak_price, cur_p)
                hold_sec = (now - s.entry_mono) if s.entry_mono > 0 else 9999.0
                w = whale_signals.get(s.pos_symbol)
                hard_stop = s.entry_price > 0 and cur_p <= s.entry_price * 0.988
                trail_armed = s.entry_price > 0 and s.peak_price >= s.entry_price * 1.018
                hit_trail = trail_armed and cur_p <= s.peak_price * 0.994
                sig_or_oi_exit = hold_sec >= 900.0 and w is not None and (
                    (w.tone == "bear" and w.confidence >= 75)
                    or (w.oi_chg_pct <= -0.25 and w.ret_15m_pct <= -0.20)
                )
                if hard_stop or hit_trail or sig_or_oi_exit:
                    self._close_position_locked(s, cur_p, exchange, send_order)
        elif s.pos_side < 0 and s.pos_symbol:
            cur_p = prices.get(s.pos_symbol, 0.0)
            if cur_p > 0:
                s.peak_price = min(s.peak_price, cur_p) if s.peak_price > 0 else cur_p
                hold_sec = (now - s.entry_mono) if s.entry_mono > 0 else 9999.0
                w = whale_signals.get(s.pos_symbol)
                hard_stop = s.entry_price > 0 and cur_p >= s.entry_price * 1.012
                trail_armed = (
                    s.entry_price > 0
                    and s.peak_price > 0
                    and s.peak_price <= s.entry_price * 0.982
                )
                hit_trail = trail_armed and cur_p >= s.peak_price * 1.006
                sig_or_oi_exit = hold_sec >= 900.0 and w is not None and (
                    (w.tone == "bull" and w.confidence >= 75)
                    or (w.oi_chg_pct <= -0.25 and w.ret_15m_pct >= 0.20)
                )
                if hard_stop or hit_trail or sig_or_oi_exit:
                    self._close_position_locked(s, cur_p, exchange, send_order)

    def _eval_ema_cross(
        self,
        s: RuntimeStrategy,
        symbol: str,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        clock_closes: list[float] | None = None,
    ) -> None:
        use_1m_clock = clock_closes is not None and len(clock_closes) >= 26
        pts = list(clock_closes) if use_1m_clock else list(self._ticks.get(symbol) or ())
        ind = compute_tech_indicators(pts)
        mon_prefix = "[仅观察·0%资金] " if s.allocated_capital <= 0 else ""
        clk_prefix = "[1m时钟轴] " if use_1m_clock else ""
        s.signal_summary = f"{mon_prefix}{clk_prefix}[{ind.signal_label}] {ind.detail}"

        if s.allocated_capital <= 0:
            if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                self._close_position_locked(s, prices[s.pos_symbol], exchange, send_order)
            return

        if s.status != "running" or len(pts) < 12:
            return

        cur = pts[-1]
        now = time.monotonic()
        sep_pct = abs(ind.ema_fast - ind.ema_slow) / cur if cur > 0 else 0.0
        bull = (
            ind.ema_fast > ind.ema_slow
            and ind.macd_hist > 0.0
            and sep_pct >= EMA_CROSS_SEP_ENTRY
        )
        bear = (
            ind.ema_fast < ind.ema_slow
            and ind.macd_hist < 0.0
            and sep_pct >= EMA_CROSS_SEP_ENTRY
        )
        raw = 1 if bull else -1 if bear else 0
        if raw != s.ema_state:
            s.ema_state = raw
            s.ema_since_mono = now
            s.ema_fired = False
        # One position per confirmed cross event: the streak only becomes
        # tradeable once it has held for EMA_CROSS_CONFIRM_SEC and has not
        # already fired (kills the stop-out -> instant state re-entry loop).
        event = (
            s.ema_state != 0
            and not s.ema_fired
            and (now - s.ema_since_mono) >= EMA_CROSS_CONFIRM_SEC
        )
        cooldown_ok = (now - s.last_trade_mono) >= EMA_CROSS_COOLDOWN_SEC
        block_ok = now >= s.ema_block_until_mono
        # Hysteresis: flipping against an open position needs wider separation
        # than opening flat, so boundary flicker cannot ping-pong the book.
        flip_side = -s.pos_side if sep_pct >= EMA_CROSS_SEP_EXIT else 0
        confirmed_flip = flip_side != 0 and flip_side == s.ema_state

        if s.id in self._close_inflight:
            return

        if s.pos_side == 0:
            if event and block_ok and cooldown_ok:
                self._open_position_locked(
                    s, symbol, s.ema_state, cur, exchange, send_order
                )
                s.ema_fired = True
        else:
            stop_hit = (
                (s.pos_side > 0 and cur <= s.entry_price * (1.0 - EMA_CROSS_STOP_PCT))
                or (s.pos_side < 0 and cur >= s.entry_price * (1.0 + EMA_CROSS_STOP_PCT))
            )
            if confirmed_flip:
                self._close_position_locked(s, cur, exchange, send_order)
                # In live/sandbox mode, wait for the async close to settle before
                # opening the opposite side on the next tick so close & open never race.
                if (not send_order or exchange is None) and event and cooldown_ok and block_ok:
                    self._open_position_locked(
                        s, symbol, flip_side, cur, exchange, send_order
                    )
                    s.ema_fired = True
            elif stop_hit:
                self._close_position_locked(s, cur, exchange, send_order)
                s.ema_block_until_mono = now + EMA_CROSS_STOP_COOLDOWN_SEC

        churn_note = ""
        if s.pos_side == 0 and now < s.ema_block_until_mono:
            churn_note = f" | 🧊 止损冷却 {int(s.ema_block_until_mono - now)}s"
        elif s.pos_side == 0 and s.ema_state != 0 and s.ema_fired:
            churn_note = " | 本轮交叉已交易，等待新交叉"
        s.signal_summary = s.signal_summary + churn_note

    def _eval_leader_rotation(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        changes_24h: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        """Deprecated negative-expectancy short-horizon rotation: monitor-only, never opens."""
        scores: list[tuple[str, float]] = []
        for sym in self._symbols:
            dq = self._ticks[sym]
            if len(dq) < 8:
                continue
            cur = dq[-1]
            prev_short = dq[-min(len(dq), 12)]
            prev_med = dq[-min(len(dq), 35)]
            short_bps = ((cur / prev_short) - 1.0) * 10_000.0
            med_bps = ((cur / prev_med) - 1.0) * 10_000.0
            scores.append((sym, 0.65 * short_bps + 0.35 * med_bps))

        if scores:
            scores.sort(key=lambda x: x[1], reverse=True)
            top_sym, top_score = scores[0]
            bot_sym, bot_score = scores[-1]
            s.signal_summary = (
                f"⛔ 已停用(短周期负期望 · 1h回测-90%) | "
                f"实时最强 {top_sym.split('/')[0]} ({top_score:+.1f}bp) / "
                f"最弱 {bot_sym.split('/')[0]} ({bot_score:+.1f}bp)"
            )
        else:
            s.signal_summary = (
                "⛔ 已停用：真实18币回测验证短周期轮动为负期望(1h -90% / 15m -50%)，已禁止开仓"
            )

        # Cleanly close any legacy open leg if still held; never open new positions
        if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
            self._close_position_locked(s, prices[s.pos_symbol], exchange, send_order)

    def _eval_breakout(
        self,
        s: RuntimeStrategy,
        symbol: str,
        prices: dict[str, float],
        window: int,
        roc_min: float,
        trail_pct: float,
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        dq = self._ticks.get(symbol)
        if not dq or len(dq) < 5:
            p = prices.get(symbol, 0.0)
            s.signal_summary = f"{symbol} 实时 ${p:,.4f} · 正在构建秒级突破通道 ({len(dq or [])}/5)"
            return

        pts = list(dq)
        cur = pts[-1]
        prior = pts[-min(len(pts) - 1, window) - 1 : -1]
        hi = max(prior)
        lo = min(prior)
        chan_width_pct = (hi - lo) / cur if cur > 0 else 0.0
        ref = pts[-min(len(pts), 10)]
        roc = (cur / ref) - 1.0

        if s.pos_side > 0:
            s.peak_price = max(s.peak_price, cur)
            stop_p = s.peak_price * (1.0 - trail_pct)
            s.signal_summary = (
                f"持多中 | 现价 ${cur:,.4f} | 峰值 ${s.peak_price:,.4f} | 止盈止损 ${stop_p:,.4f}"
            )
        elif s.pos_side < 0:
            s.peak_price = min(s.peak_price, cur) if s.peak_price > 0 else cur
            stop_p = s.peak_price * (1.0 + trail_pct)
            s.signal_summary = (
                f"持空中 | 现价 ${cur:,.4f} | 低点 ${s.peak_price:,.4f} | 止盈止损 ${stop_p:,.4f}"
            )
        else:
            s.signal_summary = (
                f"现价 ${cur:,.4f} | 通道 [${lo:,.4f}, ${hi:,.4f}] "
                f"(宽 {chan_width_pct * 100:.2f}%) | 动量 {roc * 100:+.2f}%"
            )

        if s.allocated_capital <= 0:
            s.signal_summary = f"[仅观察·0%资金] {s.signal_summary}"
            if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                self._close_position_locked(s, prices[s.pos_symbol], exchange, send_order)
            return

        if s.status != "running":
            return

        now = time.monotonic()
        cooldown_ok = (now - s.last_trade_mono) >= 60.0
        # Require minimum volatility expansion (>= 0.20%) + momentum >= roc_min so edge > 4x fees
        vol_ready = chan_width_pct >= 0.0020 or abs(roc) >= roc_min * 1.2

        if s.pos_side == 0 and cooldown_ok and vol_ready:
            if cur > hi and roc >= roc_min:
                self._open_position_locked(s, symbol, +1, cur, exchange, send_order)
            elif cur < lo and roc <= -roc_min:
                # Breakdown short in falling market!
                self._open_position_locked(s, symbol, -1, cur, exchange, send_order)
        elif s.pos_side > 0:
            stop_p = s.peak_price * (1.0 - trail_pct)
            if cur <= stop_p:
                self._close_position_locked(s, cur, exchange, send_order)
        elif s.pos_side < 0:
            stop_p = s.peak_price * (1.0 + trail_pct)
            if cur >= stop_p:
                self._close_position_locked(s, cur, exchange, send_order)

    def _eval_trailing_grid(
        self,
        s: RuntimeStrategy,
        symbol: str,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        cur = prices.get(symbol, 0.0)
        if cur <= 0:
            return

        if s.id in self._close_inflight:
            return

        # Grid stop-loss: liquidate the whole grid on a collapse before the trailing
        # re-anchor moves the band down (which would otherwise lock in the loss at a
        # lower anchor and start averaging into a falling knife).
        if (
            s.status == "running"
            and s.pos_qty > 0
            and s.pos_side > 0
            and s.grid_anchor > 0
            and cur <= s.grid_anchor * (1.0 - GRID_STOP_LOSS_PCT)
        ):
            def _reset_grid_anchor(_s: RuntimeStrategy = s) -> None:
                with self._lock:
                    if _s.pos_qty <= 1e-8 and _s.pos_side == 0:
                        _s.grid_anchor = 0.0
                        _s.grid_last_slot = -1

            self._close_position_locked(
                s,
                cur,
                exchange,
                send_order,
                on_confirmed=_reset_grid_anchor if (send_order and exchange is not None) else None,
            )
            if not send_order or exchange is None:
                s.grid_anchor = 0.0  # re-anchor fresh on the next tick
                s.grid_last_slot = -1
            return

        # Auto-anchor grid around live market price (±2.0% band, 16 slots -> 0.25% step >> fee)
        half_band = 0.020
        n_slots = 16
        if s.grid_anchor <= 0:
            s.grid_anchor = cur
            low_b = s.grid_anchor * (1.0 - half_band)
            step = (s.grid_anchor * 2.0 * half_band) / n_slots
            s.grid_last_slot = int((cur - low_b) / step)

        # Trailing shift if market breaks outside ±2.0% band
        low_b = s.grid_anchor * (1.0 - half_band)
        high_b = s.grid_anchor * (1.0 + half_band)
        shifted = False
        if cur < low_b or cur > high_b:
            s.grid_anchor = cur
            low_b = s.grid_anchor * (1.0 - half_band)
            high_b = s.grid_anchor * (1.0 + half_band)
            shifted = True

        step = (high_b - low_b) / n_slots
        slot = max(0, min(n_slots - 1, int((cur - low_b) / step)))
        if shifted:
            s.grid_last_slot = slot
        shift_tag = " · ⚡区间自动移网!" if shifted else ""
        s.signal_summary = (
            f"区间 [${low_b:,.2f}, ${high_b:,.2f}] · 第 {slot + 1}/{n_slots} 格 "
            f"(单格利润 0.25% > 6×手续费){shift_tag}"
        )

        if s.allocated_capital <= 0:
            s.signal_summary = f"[仅观察·0%资金] {s.signal_summary}"
            if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                self._close_position_locked(s, prices[s.pos_symbol], exchange, send_order)
            return

        if s.status != "running":
            return

        now = time.monotonic()
        slot_center = low_b + (s.grid_last_slot + 0.5) * step
        moved_enough = abs(cur - slot_center) >= step * 0.90
        if (
            not shifted
            and slot != s.grid_last_slot
            and moved_enough
            and (now - s.last_trade_mono) >= 30.0
        ):
            traded = True
            if slot < s.grid_last_slot:
                traded = self._grid_step_trade_locked(s, symbol, "BUY", cur, exchange, send_order)
            elif slot > s.grid_last_slot and s.pos_qty > 0:
                traded = self._grid_step_trade_locked(s, symbol, "SELL", cur, exchange, send_order)
            if traded:
                s.grid_last_slot = slot

    def _eval_mean_reversion(
        self,
        s: RuntimeStrategy,
        symbol: str,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        dq = self._ticks.get(symbol)
        if not dq or len(dq) < 10:
            p = prices.get(symbol, 0.0)
            s.signal_summary = (
                f"{symbol} 实时 ${p:,.4f} · 正在预热布林带与 RSI ({len(dq or [])}/10)"
            )
            return

        pts = list(dq)[-30:]
        cur = pts[-1]
        mean = sum(pts) / len(pts)
        var = sum((x - mean) ** 2 for x in pts) / max(1, len(pts) - 1)
        # Require minimum band half-width >= 0.25% so reversion to mean beats round-trip fees
        std = max(math.sqrt(var), cur * 0.0014)
        upper = mean + 2.0 * std
        lower = mean - 2.0 * std

        gains = [max(0.0, pts[i] - pts[i - 1]) for i in range(1, len(pts))]
        losses = [max(0.0, pts[i - 1] - pts[i]) for i in range(1, len(pts))]
        avg_g = sum(gains) / len(gains)
        avg_l = sum(losses) / len(losses)
        rsi = 100.0 if avg_l <= 1e-12 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))

        s.signal_summary = (
            f"现价 ${cur:,.4f} | 布林 [${lower:,.3f}, ${upper:,.3f}] | 实时 RSI={rsi:.1f}"
        )

        if s.allocated_capital <= 0:
            s.signal_summary = f"[仅观察·0%资金] {s.signal_summary}"
            if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                self._close_position_locked(s, prices[s.pos_symbol], exchange, send_order)
            return

        if s.status != "running":
            return

        now = time.monotonic()
        cooldown_ok = (now - s.last_trade_mono) >= 45.0
        if s.pos_side == 0 and cooldown_ok:
            if cur <= lower and rsi <= 30.0:
                self._open_position_locked(s, symbol, +1, cur, exchange, send_order)
            elif cur >= upper and rsi >= 70.0:
                self._open_position_locked(s, symbol, -1, cur, exchange, send_order)
        elif s.pos_side > 0:
            stop_hit = cur <= s.entry_price * 0.992
            if cur >= mean or stop_hit:
                self._close_position_locked(s, cur, exchange, send_order)
        elif s.pos_side < 0:
            stop_hit = cur >= s.entry_price * 1.008
            if cur <= mean or stop_hit:
                self._close_position_locked(s, cur, exchange, send_order)

    def _eval_pairs(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        eth_dq = self._ticks.get("ETH/USDT")
        btc_dq = self._ticks.get("BTC/USDT")
        if not eth_dq or not btc_dq or min(len(eth_dq), len(btc_dq)) < 15:
            s.signal_summary = "正在采集 ETH/BTC 实时价差序列..."
            return

        k = min(len(eth_dq), len(btc_dq), 45)
        ratios = [list(eth_dq)[-k + i] / list(btc_dq)[-k + i] for i in range(k)]
        cur_r = ratios[-1]
        mean_r = sum(ratios) / len(ratios)
        raw_std = math.sqrt(sum((r - mean_r) ** 2 for r in ratios) / max(1, len(ratios) - 1))
        # Floor spread std at 0.15% of ratio so tiny 1bp tick noise never triggers Z-score trades
        eff_std = max(raw_std, mean_r * 0.0015)
        z = (cur_r - mean_r) / eff_std
        s.signal_summary = (
            f"ETH/BTC 汇率 {cur_r:.5f} | 防噪 Z-Score: {z:+.2f} (开仓阈值 ±2.0)"
        )

        if s.allocated_capital <= 0:
            s.signal_summary = f"[仅观察·0%资金] {s.signal_summary}"
            if s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                self._close_position_locked(s, prices[s.pos_symbol], exchange, send_order)
            return

        if s.status != "running":
            return

        eth_p = float(prices.get("ETH/USDT", 0.0))
        if eth_p <= 0.0:
            return

        now = time.monotonic()
        if s.pos_side == 0 and (now - s.last_trade_mono) >= 60.0:
            if z <= -2.0:
                self._open_position_locked(s, "ETH/USDT", +1, eth_p, exchange, send_order)
            elif z >= 2.0:
                self._open_position_locked(s, "ETH/USDT", -1, eth_p, exchange, send_order)
        elif s.pos_side > 0 and (z >= -0.2 or z <= -3.8):
            self._close_position_locked(s, eth_p, exchange, send_order)
        elif s.pos_side < 0 and (z <= 0.2 or z >= 3.8):
            self._close_position_locked(s, eth_p, exchange, send_order)

    def _eval_funding_carry(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        funding_rates_pct: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        funding_bucket: int | None = None,
    ) -> None:
        """Scan all universe coins for highest positive 8h funding rate carry."""
        ranked = sorted(
            ((sym, float(funding_rates_pct.get(sym, 0.0))) for sym in self._symbols),
            key=lambda item: item[1],
            reverse=True,
        )
        if not ranked:
            s.signal_summary = "正在扫描 18 币永续 8h 资金费率矩阵..."
            return

        top3 = [
            f"{sym.split('/')[0]}({r:+.3f}%·年化{r * 1095:.0f}%)" for sym, r in ranked[:3]
        ]
        s.signal_summary = f"Top3: {' | '.join(top3)} (入场门槛 ≥+0.020%/8h)"

        if s.status != "running" or s.allocated_capital <= 0:
            return

        bucket = funding_bucket if funding_bucket is not None else int(time.time() // 28800)
        best_sym, best_rate = ranked[0]

        if s.pos_side != 0 and s.pos_symbol:
            cur_sym = s.pos_symbol
            cur_p = prices.get(cur_sym, s.entry_price)
            cur_rate = float(funding_rates_pct.get(cur_sym, 0.0))

            if s.last_funding_bucket > 0 and bucket > s.last_funding_bucket and cur_p > 0:
                periods = min(3, bucket - s.last_funding_bucket)
                carry_usd = (s.pos_qty * cur_p) * (cur_rate / 100.0) * periods
                s.realized_pnl += carry_usd
                s.funding_income_total += carry_usd
                s.leg_funding_pnl[cur_sym] = s.leg_funding_pnl.get(cur_sym, 0.0) + carry_usd
                s.last_funding_bucket = bucket

            if self._carry_inflight:
                return

            low_rate = cur_rate < 0.005
            can_rotate = (
                best_sym != cur_sym
                and (best_rate - cur_rate) >= 0.015
                and bucket > s.entry_funding_bucket
            )
            if low_rate or can_rotate:
                self._close_funding_carry_locked(s, prices, exchange, send_order)
                # In live/sandbox mode, wait for the async close worker to finish
                # before opening the rotated symbol on the next tick.
                if (
                    can_rotate
                    and (not send_order or exchange is None)
                    and best_rate >= 0.020
                    and prices.get(best_sym, 0.0) > 0
                ):
                    self._open_funding_carry_locked(
                        s, best_sym, prices[best_sym], bucket, exchange, send_order
                    )
        else:
            if self._carry_inflight:
                return
            if best_rate >= 0.020 and prices.get(best_sym, 0.0) > 0:
                self._open_funding_carry_locked(
                    s, best_sym, prices[best_sym], bucket, exchange, send_order
                )

    def _open_funding_carry_locked(
        self,
        s: RuntimeStrategy,
        symbol: str,
        price: float,
        bucket: int,
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        if price <= 0 or self.risk_halted:
            return
        notional = s.allocated_capital * 0.90
        slip_bps = 1.5
        slip_ratio = slip_bps / 10_000.0
        exec_p = price * (1.0 - slip_ratio)
        qty = notional / exec_p
        if not self._passes_live_entry_limits(exchange, send_order, symbol, qty, exec_p):
            return
        if not self._check_hard_order_veto_locked(
            s, symbol, qty, exec_p, {symbol: price}, is_reduce_only=False
        ):
            return
        spot_fee_rate = 0.0010  # VIP0 spot maker/taker 0.10%
        perp_fee_rate = self._maker_fee_rate  # VIP0 perp maker 0.02%
        spot_fee = notional * spot_fee_rate
        perp_fee = notional * perp_fee_rate
        now = time.monotonic()
        snap = self._snapshot_position(s)
        strat_gen = self._strategy_generations.get(s.id, 0)

        s.pos_symbol = symbol
        s.pos_side = -1
        s.pos_qty = qty
        s.entry_price = exec_p
        s.peak_price = exec_p
        s.unrealized_pnl = 0.0
        s.carry_spot_leg = True
        s.fees_paid += spot_fee + perp_fee
        s.trades_count += 1
        s.last_trade_mono = now
        s.entry_mono = now
        s.last_funding_bucket = bucket
        s.entry_funding_bucket = bucket
        s.leg_entry_fee[symbol] = spot_fee + perp_fee
        s.leg_entry_slip[symbol] = (notional * slip_ratio) * 2.0
        s.leg_funding_pnl[symbol] = 0.0

        if not send_order or exchange is None:
            spot_rec = LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="BUY",
                price=round(exec_p, 4),
                signal_price=round(price, 4),
                qty=round(qty, 5),
                notional_usdt=round(notional, 2),
                fee=round(spot_fee, 4),
                fee_rate_pct=round(spot_fee_rate * 100.0, 3),
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=None,
                order_type="LIMIT (Maker-Carry-Spot)",
                status="SIMULATED",
                trade_action="OPEN",
            )
            perp_rec = LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="SELL",
                price=round(exec_p, 4),
                signal_price=round(price, 4),
                qty=round(qty, 5),
                notional_usdt=round(notional, 2),
                fee=round(perp_fee, 4),
                fee_rate_pct=round(perp_fee_rate * 100.0, 3),
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=None,
                order_type="LIMIT (Maker-Carry)",
                status="SIMULATED",
                trade_action="OPEN",
            )
            self._record_log_locked(spot_rec)
            self._record_log_locked(perp_rec)
            return

        spot_rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side="BUY",
            price=round(exec_p, 4),
            signal_price=round(price, 4),
            qty=round(qty, 5),
            notional_usdt=round(notional, 2),
            fee=round(spot_fee, 4),
            fee_rate_pct=round(spot_fee_rate * 100.0, 3),
            slippage_usdt=round(notional * slip_ratio, 4),
            slippage_bps=slip_bps,
            realized_pnl=None,
            order_type="LIMIT (Maker-Carry-Spot)",
            status="FILLED",
            trade_action="OPEN",
        )
        perp_rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side="SELL",
            price=round(exec_p, 4),
            signal_price=round(price, 4),
            qty=round(qty, 5),
            notional_usdt=round(notional, 2),
            fee=round(perp_fee, 4),
            fee_rate_pct=round(perp_fee_rate * 100.0, 3),
            slippage_usdt=round(notional * slip_ratio, 4),
            slippage_bps=slip_bps,
            realized_pnl=None,
            order_type="LIMIT (Maker-Carry)",
            status="FILLED",
            trade_action="OPEN",
        )
        self._record_log_locked(spot_rec)
        self._record_log_locked(perp_rec)
        self._carry_inflight = True

        def _run_open() -> None:
            spot_filled_qty = 0.0
            perp_filled = False

            def _on_spot_fill(fill: ExchangeFill) -> None:
                nonlocal spot_filled_qty
                spot_filled_qty = max(spot_filled_qty, float(fill.filled_qty or 0.0))
                self.apply_exchange_fill(fill)

            def _on_perp_fill(fill: ExchangeFill) -> None:
                nonlocal perp_filled
                perp_filled = True
                self.apply_exchange_fill(fill)

            def _on_spot_oid(oid: str) -> None:
                with self._lock:
                    self._bind_log_order_id_locked(spot_rec, oid)

            def _on_perp_oid(oid: str) -> None:
                with self._lock:
                    self._bind_log_order_id_locked(perp_rec, oid)

            def _aborted() -> bool:
                return self._strategy_generations.get(s.id, 0) != strat_gen

            try:
                spot_status = self._dispatch_testnet_order(
                    exchange,
                    send_order,
                    symbol,
                    "BUY",
                    qty,
                    market_type="spot",
                    leverage=1,
                    order_style="maker_post_only",
                    ref_price=price,
                    sync_exec=True,
                    order_qty_scale=self.order_qty_scale,
                    on_fill=_on_spot_fill,
                    exchange_lock=self._exchange_io_lock,
                    on_order_error=self._handle_order_error,
                    on_notice=self._push_notice,
                    on_maker_attempt=self._forward_maker_attempt,
                    on_order_id=_on_spot_oid,
                    should_abort_fallback=_aborted,
                )
                if spot_status == "FAILED" and spot_filled_qty <= 1e-8:
                    with self._lock:
                        self._restore_position(s, snap)
                        spot_rec.status = "FAILED"
                        spot_rec.fill_confirmed = True
                        perp_rec.status = "FAILED"
                        perp_rec.order_type = "LIMIT (Maker-Carry 现货腿未成跳过)"
                        perp_rec.fill_confirmed = True
                    return

                if _aborted():
                    if spot_filled_qty > 1e-8:
                        with self._lock:
                            s.pending_spot_closes[symbol] = (
                                s.pending_spot_closes.get(symbol, 0.0) + spot_filled_qty
                            )
                            self._pending_spot_close_entries[symbol] = price
                    return

                perp_status = self._dispatch_testnet_order(
                    exchange,
                    send_order,
                    symbol,
                    "SELL",
                    qty,
                    self.market_type,
                    1,
                    order_style="maker_post_only",
                    ref_price=price,
                    sync_exec=True,
                    order_qty_scale=self.order_qty_scale,
                    on_fill=_on_perp_fill,
                    exchange_lock=self._exchange_io_lock,
                    on_order_error=self._handle_order_error,
                    on_notice=self._push_notice,
                    on_maker_attempt=self._forward_maker_attempt,
                    stop_order_tag=self._stop_tag_for(s.id),
                    on_order_id=_on_perp_oid,
                    should_abort_fallback=_aborted,
                )
                if perp_status == "FAILED" and not perp_filled:
                    sell_spot_q = spot_filled_qty if spot_filled_qty > 1e-8 else qty
                    with self._lock:
                        self._restore_position(s, snap)
                        perp_rec.status = "FAILED"
                        perp_rec.fill_confirmed = True
                        s.pending_spot_closes[symbol] = (
                            s.pending_spot_closes.get(symbol, 0.0) + sell_spot_q
                        )
                        self._pending_spot_close_entries[symbol] = price
                    self._push_notice(
                        f"⚠️ {s.id} 永续腿 {symbol} 开仓失败，现货腿 x{sell_spot_q:.6f} 已入待平队列"
                    )
            finally:
                with self._lock:
                    self._carry_inflight = False

        threading.Thread(target=_run_open, daemon=True).start()

    def _close_funding_carry_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        sync_exec: bool = False,
    ) -> None:
        if s.pos_side == 0 or not s.pos_symbol or s.pos_qty <= 0:
            return
        symbol = s.pos_symbol
        cur_p = prices.get(symbol, s.entry_price)
        if cur_p <= 0:
            return
        notional = s.pos_qty * cur_p
        slip_bps = 1.5
        slip_ratio = slip_bps / 10_000.0
        exec_p = cur_p * (1.0 + slip_ratio)
        spot_fee_rate = 0.0010
        perp_fee_rate = self._maker_fee_rate
        spot_fee = notional * spot_fee_rate
        perp_fee = notional * perp_fee_rate
        qty_closed = s.pos_qty
        snap = self._snapshot_position(s)
        has_spot_leg = bool(snap["carry_spot_leg"])
        alloc_ef, alloc_es, alloc_fp = self._allocate_entry_costs_on_close(
            s, symbol, qty_closed, qty_closed
        )

        s.unrealized_pnl = 0.0
        s.fees_paid += spot_fee + perp_fee
        s.trades_count += 1
        s.pos_side = 0
        s.pos_qty = 0.0
        s.pos_symbol = None
        s.entry_price = 0.0
        s.peak_price = 0.0
        s.carry_spot_leg = False
        s.entry_mono = 0.0
        s.last_funding_bucket = 0
        s.entry_funding_bucket = 0
        s.last_trade_mono = time.monotonic()

        if not send_order or exchange is None:
            spot_rec = LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="SELL",
                price=round(exec_p, 4),
                signal_price=round(cur_p, 4),
                qty=round(qty_closed, 5),
                notional_usdt=round(notional, 2),
                fee=round(spot_fee, 4),
                fee_rate_pct=round(spot_fee_rate * 100.0, 3),
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=round(-spot_fee, 2),
                order_type="LIMIT (Maker-Carry-Spot)",
                status="SIMULATED",
                closed_qty=round(qty_closed, 5),
                trade_action="CLOSE",
            )
            perp_rec = LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="BUY",
                price=round(exec_p, 4),
                signal_price=round(cur_p, 4),
                qty=round(qty_closed, 5),
                notional_usdt=round(notional, 2),
                fee=round(perp_fee, 4),
                fee_rate_pct=round(perp_fee_rate * 100.0, 3),
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=round(-perp_fee, 2),
                order_type="LIMIT (Maker-Carry)",
                status="SIMULATED",
                closed_qty=round(qty_closed, 5),
                trade_action="CLOSE",
                funding_pnl=round(alloc_fp, 4),
                entry_fee=round(alloc_ef, 4),
                entry_slippage_usdt=round(alloc_es, 4),
            )
            self._record_log_locked(spot_rec)
            self._record_log_locked(perp_rec)
            return

        spot_rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side="SELL",
            price=round(exec_p, 4),
            signal_price=round(cur_p, 4),
            qty=round(qty_closed, 5),
            notional_usdt=round(notional, 2),
            fee=round(spot_fee, 4),
            fee_rate_pct=round(spot_fee_rate * 100.0, 3),
            slippage_usdt=round(notional * slip_ratio, 4),
            slippage_bps=slip_bps,
            realized_pnl=round(-spot_fee, 2),
            order_type="LIMIT (Maker-Carry-Spot)",
            status="FILLED",
            closed_qty=round(qty_closed, 5),
            trade_action="CLOSE",
        )
        perp_rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side="BUY",
            price=round(exec_p, 4),
            signal_price=round(cur_p, 4),
            qty=round(qty_closed, 5),
            notional_usdt=round(notional, 2),
            fee=round(perp_fee, 4),
            fee_rate_pct=round(perp_fee_rate * 100.0, 3),
            slippage_usdt=round(notional * slip_ratio, 4),
            slippage_bps=slip_bps,
            realized_pnl=round(-perp_fee, 2),
            order_type="LIMIT (Maker-Carry)",
            status="FILLED",
            closed_qty=round(qty_closed, 5),
            trade_action="CLOSE",
            funding_pnl=round(alloc_fp, 4),
            entry_fee=round(alloc_ef, 4),
            entry_slippage_usdt=round(alloc_es, 4),
        )
        if has_spot_leg:
            self._record_log_locked(spot_rec)
        self._record_log_locked(perp_rec)
        self._carry_inflight = True

        def _run_close() -> None:
            spot_sold = not has_spot_leg
            perp_bought = False

            def _on_spot_fill(fill: ExchangeFill) -> None:
                nonlocal spot_sold
                spot_sold = True
                self.apply_exchange_fill(fill)

            def _on_perp_fill(fill: ExchangeFill) -> None:
                nonlocal perp_bought
                perp_bought = True
                self.apply_exchange_fill(fill)

            def _on_spot_oid(oid: str) -> None:
                with self._lock:
                    self._bind_log_order_id_locked(spot_rec, oid)

            def _on_perp_oid(oid: str) -> None:
                with self._lock:
                    self._bind_log_order_id_locked(perp_rec, oid)

            try:
                if has_spot_leg:
                    spot_status = self._dispatch_testnet_order(
                        exchange,
                        send_order,
                        symbol,
                        "SELL",
                        qty_closed,
                        market_type="spot",
                        leverage=1,
                        order_style="maker_post_only",
                        ref_price=cur_p,
                        sync_exec=True,
                        cancel_resting_before_close=True,
                        order_qty_scale=self.order_qty_scale,
                        on_fill=_on_spot_fill,
                        exchange_lock=self._exchange_io_lock,
                        on_order_error=self._handle_order_error,
                        on_notice=self._push_notice,
                        on_maker_attempt=self._forward_maker_attempt,
                        on_order_id=_on_spot_oid,
                    )
                    if spot_status == "FAILED" and not spot_sold:
                        with self._lock:
                            s.pending_spot_closes[symbol] = qty_closed
                            self._pending_spot_close_entries[symbol] = float(
                                snap["entry_price"] or cur_p
                            )
                            spot_rec.status = "FAILED"
                            spot_rec.fill_confirmed = True

                perp_status = self._dispatch_testnet_order(
                    exchange,
                    send_order,
                    symbol,
                    "BUY",
                    qty_closed,
                    self.market_type,
                    1,
                    order_style="maker_post_only",
                    ref_price=cur_p,
                    sync_exec=True,
                    cancel_resting_before_close=True,
                    order_qty_scale=self.order_qty_scale,
                    on_fill=_on_perp_fill,
                    reduce_only=True,
                    exchange_lock=self._exchange_io_lock,
                    on_order_error=self._handle_order_error,
                    on_notice=self._push_notice,
                    on_maker_attempt=self._forward_maker_attempt,
                    stop_order_tag=self._stop_tag_for(s.id),
                    on_order_id=_on_perp_oid,
                )
                if perp_status == "FAILED" and not perp_bought:
                    with self._lock:
                        self._restore_position(s, snap)
                        perp_rec.status = "FAILED"
                        perp_rec.fill_confirmed = True
                        if spot_sold:
                            s.carry_spot_leg = False
                        else:
                            s.pending_spot_closes.pop(symbol, None)
                            self._pending_spot_close_entries.pop(symbol, None)
            finally:
                with self._lock:
                    self._carry_inflight = False

        if sync_exec:
            _run_close()
        else:
            threading.Thread(target=_run_close, daemon=True).start()

    def sync_missing_exchange_positions(
        self, missing_symbols: list[str], prices: dict[str, float]
    ) -> list[str]:
        """Auto-clear ghost internal legs confirmed missing on exchange (e.g. hard-stop hit)."""
        if not missing_symbols:
            return []
        missing_set = set(missing_symbols)
        actions: list[str] = []
        now = time.monotonic()
        with self._lock:
            for s in self._strategies:
                if s.last_trade_mono > 0 and (now - s.last_trade_mono) < 120.0:
                    continue
                for sym in list(s.pro_legs.keys()):
                    if sym not in missing_set:
                        continue
                    if self._is_symbol_order_pending_locked(s.id, sym, now, grace_sec=60.0):
                        continue
                    signed_qty, entry_p = s.pro_legs.pop(sym)
                    s.pro_stop_cooldowns[sym] = (
                        1 if signed_qty > 0 else -1,
                        now + 12.0 * 3600.0,
                    )
                    cur_p = prices.get(sym, entry_p)
                    stop_slip_bps = round(max(8.0, 2.0 * self._estimate_slip_bps(sym)), 2)
                    slip_ratio = stop_slip_bps / 10_000.0
                    exec_p = (
                        cur_p * (1.0 - slip_ratio)
                        if signed_qty > 0
                        else cur_p * (1.0 + slip_ratio)
                    )
                    notional = abs(signed_qty) * exec_p
                    fee = notional * self._fee_rate
                    slip_usd = notional * slip_ratio
                    pnl = signed_qty * (exec_p - entry_p)
                    s.realized_pnl += pnl
                    s.fees_paid += fee
                    side_lbl: Literal["BUY", "SELL"] = "SELL" if signed_qty > 0 else "BUY"
                    self._logs.appendleft(
                        LiveLogRecord(
                            timestamp=format_md_hms(),
                            strategy_id=s.id,
                            strategy_name=s.name,
                            symbol=sym,
                            side=side_lbl,
                            price=round(exec_p, 4),
                            signal_price=round(cur_p, 4),
                            qty=round(abs(signed_qty), 5),
                            notional_usdt=round(notional, 2),
                            fee=round(fee, 4),
                            fee_rate_pct=round(self._fee_rate * 100.0, 3),
                            slippage_usdt=round(slip_usd, 4),
                            slippage_bps=stop_slip_bps,
                            realized_pnl=round(pnl - fee, 2),
                            order_type="RECONCILE",
                            status="FILLED",
                        )
                    )
                    actions.append(
                        f"同步核销 {s.id} 缺失仓位 {sym} (结算 {pnl - fee:+.2f} USDT)"
                    )
                if s.pos_side != 0 and s.pos_symbol in missing_set:
                    if s.id == "funding-btc" and s.pos_side > 0:
                        continue
                    sym = s.pos_symbol
                    if self._is_symbol_order_pending_locked(s.id, sym, now, grace_sec=60.0):
                        continue
                    cur_p = prices.get(sym, s.entry_price)
                    stop_slip_bps = round(max(8.0, 2.0 * self._estimate_slip_bps(sym)), 2)
                    slip_ratio = stop_slip_bps / 10_000.0
                    exec_p = (
                        cur_p * (1.0 - slip_ratio)
                        if s.pos_side > 0
                        else cur_p * (1.0 + slip_ratio)
                    )
                    qty_closed = s.pos_qty
                    notional = qty_closed * exec_p
                    fee = notional * self._fee_rate
                    slip_usd = notional * slip_ratio
                    pnl = s.pos_side * qty_closed * (exec_p - s.entry_price)
                    side_lbl = "SELL" if s.pos_side > 0 else "BUY"
                    # The perp leg died on-exchange; the delta-neutral SPOT leg is still
                    # real. Queue it for closing through the dedicated flush channel,
                    # otherwise the carry strategy silently turns directional long.
                    if s.carry_spot_leg and qty_closed > 0:
                        s.pending_spot_closes[sym] = qty_closed
                        self._pending_spot_close_entries[sym] = s.entry_price
                        actions.append(
                            f"{s.id} 核销永续腿，现货对冲腿 {sym} x{qty_closed:.6f} 已入待平队列"
                        )
                    s.realized_pnl += pnl
                    s.fees_paid += fee
                    s.unrealized_pnl = 0.0
                    s.pos_side = 0
                    s.pos_qty = 0.0
                    s.pos_symbol = None
                    s.entry_price = 0.0
                    s.peak_price = 0.0
                    s.carry_spot_leg = False
                    s.last_funding_bucket = 0
                    s.entry_funding_bucket = 0
                    self._logs.appendleft(
                        LiveLogRecord(
                            timestamp=format_md_hms(),
                            strategy_id=s.id,
                            strategy_name=s.name,
                            symbol=sym,
                            side=side_lbl,
                            price=round(exec_p, 4),
                            signal_price=round(cur_p, 4),
                            qty=round(qty_closed, 5),
                            notional_usdt=round(notional, 2),
                            fee=round(fee, 4),
                            fee_rate_pct=round(self._fee_rate * 100.0, 3),
                            slippage_usdt=round(slip_usd, 4),
                            slippage_bps=stop_slip_bps,
                            realized_pnl=round(pnl - fee, 2),
                            order_type="RECONCILE",
                            status="FILLED",
                            closed_qty=round(qty_closed, 5),
                        )
                    )
                    actions.append(f"同步核销 {s.id} 缺失仓位 {sym}")
        return actions

    def _open_position_locked(
        self,
        s: RuntimeStrategy,
        symbol: str,
        side_int: int,
        price: float,
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        if price <= 0 or self.risk_halted:
            return
        if s.id == "whale-flow-pro":
            eff_lev = 1
        else:
            eff_lev = self.leverage if self.market_type == "future" else 1
        notional = s.allocated_capital * 0.95 * eff_lev
        slip_bps = self._estimate_slip_bps(symbol)
        slip_ratio = slip_bps / 10_000.0
        exec_price = price * (1.0 + slip_ratio) if side_int > 0 else price * (1.0 - slip_ratio)
        qty = notional / exec_price
        if not self._passes_live_entry_limits(exchange, send_order, symbol, qty, exec_price):
            return
        if not self._check_hard_order_veto_locked(
            s, symbol, qty, exec_price, {symbol: price}, is_reduce_only=False
        ):
            return
        fee = notional * self._fee_rate
        slippage_usdt = notional * slip_ratio
        now = time.monotonic()
        snap = self._snapshot_position(s)

        def _rb(_s: RuntimeStrategy = s, _snap: dict = snap) -> None:
            with self._lock:
                self._restore_position(_s, _snap)

        pending_fills: list[ExchangeFill] = []
        oid_box: list[str] = []
        log_box: list[LiveLogRecord] = []
        on_fill_cb, on_fail_cb = self._guarded_fill(_rb, pending_fills, oid_box)
        _on_oid = self._make_oid_tracker(log_box, oid_box)

        s.pos_symbol = symbol
        s.pos_side = side_int
        s.pos_qty = qty
        s.entry_price = exec_price
        s.peak_price = exec_price
        s.unrealized_pnl = 0.0
        s.fees_paid += fee
        s.trades_count += 1
        s.last_trade_mono = now
        s.entry_mono = now
        s.recent_open_monos.append(now)
        s.leg_entry_fee[symbol] = fee
        s.leg_entry_slip[symbol] = slippage_usdt
        s.leg_funding_pnl[symbol] = 0.0

        side_str: Literal["BUY", "SELL"] = "BUY" if side_int > 0 else "SELL"
        hard_sl = 0.0
        if self.hard_stop_enabled:
            hard_sl = 0.015 if s.id == "whale-flow-pro" else 0.02
        on_done = (
            self._mark_order_inflight_locked(s.id, symbol)
            if (send_order and exchange is not None)
            else None
        )
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            symbol,
            side_str,
            qty,
            self.market_type,
            eff_lev,
            ref_price=price,
            stop_loss_pct=hard_sl,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_cb,
            stop_position_side=side_str,
            stop_position_qty=qty,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_exec_fail=on_fail_cb,
            on_alert=self._handle_stop_alert,
            stop_order_tag=self._stop_tag_for(s.id),
            on_order_id=_on_oid,
            on_complete=on_done,
        )
        rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side=side_str,
            price=round(exec_price, 4),
            signal_price=round(price, 4),
            qty=round(qty, 5),
            notional_usdt=round(notional, 2),
            fee=round(fee, 4),
            fee_rate_pct=round(self._fee_rate * 100.0, 3),
            slippage_usdt=round(slippage_usdt, 4),
            slippage_bps=slip_bps,
            realized_pnl=None,
            order_type="MARKET",
            status=status,
            order_id=oid_box[-1] if oid_box else "",
            trade_action="OPEN",
        )
        log_box.append(rec)
        self._finalize_log_locked(rec, pending_fills)

    def _close_position_locked(
        self,
        s: RuntimeStrategy,
        price: float,
        exchange: ccxt.Exchange | None,
        send_order: bool,
        sync_exec: bool = False,
        on_confirmed: Callable[[], None] | None = None,
    ) -> None:
        if s.pos_side == 0 or s.pos_qty <= 0 or price <= 0:
            return
        symbol = s.pos_symbol or s.symbol
        slip_bps = self._estimate_slip_bps(symbol)
        slip_ratio = slip_bps / 10_000.0
        exec_price = price * (1.0 - slip_ratio) if s.pos_side > 0 else price * (1.0 + slip_ratio)
        pnl = s.pos_side * s.pos_qty * (exec_price - s.entry_price)
        notional = s.pos_qty * exec_price
        fee = notional * self._fee_rate
        slippage_usdt = notional * slip_ratio
        side_str: Literal["BUY", "SELL"] = "SELL" if s.pos_side > 0 else "BUY"
        qty_closed = s.pos_qty
        snap = self._snapshot_position(s)

        def _rb(_s: RuntimeStrategy = s, _snap: dict = snap) -> None:
            with self._lock:
                self._restore_position(_s, _snap)

        pending_fills: list[ExchangeFill] = []
        oid_box: list[str] = []
        log_box: list[LiveLogRecord] = []
        on_fill_cb, on_fail_cb = self._guarded_fill(_rb, pending_fills, oid_box)
        confirmed_called = False

        def _on_fill_wrap(fill: ExchangeFill) -> None:
            nonlocal confirmed_called
            on_fill_cb(fill)
            if on_confirmed is not None and not confirmed_called:
                confirmed_called = True
                on_confirmed()

        is_async = bool(send_order and exchange is not None and not sync_exec)
        if is_async:
            self._close_inflight.add(s.id)
        on_done = (
            self._mark_order_inflight_locked(s.id, symbol)
            if (send_order and exchange is not None)
            else None
        )

        def _on_complete() -> None:
            if is_async:
                with self._lock:
                    self._close_inflight.discard(s.id)
            if on_done is not None:
                on_done()

        _on_oid = self._make_oid_tracker(log_box, oid_box)

        alloc_ef, alloc_es, alloc_fp = self._allocate_entry_costs_on_close(
            s, symbol, qty_closed, qty_closed
        )
        s.realized_pnl += pnl
        s.unrealized_pnl = 0.0
        s.fees_paid += fee
        s.trades_count += 1
        prev_signed = float(s.pos_side) * float(qty_closed)
        acct_reduce_only = self._is_account_reduce_only_locked(s.id, symbol, prev_signed, 0.0)
        s.pos_side = 0
        s.pos_qty = 0.0
        s.pos_symbol = None
        s.entry_price = 0.0
        s.peak_price = 0.0
        s.entry_mono = 0.0
        s.last_trade_mono = time.monotonic()

        eff_lev = self.leverage if self.market_type == "future" else 1
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            symbol,
            side_str,
            qty_closed,
            self.market_type,
            eff_lev,
            ref_price=price,
            sync_exec=sync_exec,
            cancel_stop_orders=True,
            cancel_resting_before_close=True,
            order_qty_scale=self.order_qty_scale,
            on_fill=_on_fill_wrap,
            reduce_only=acct_reduce_only,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_exec_fail=on_fail_cb,
            stop_order_tag=self._stop_tag_for(s.id),
            on_order_id=_on_oid,
            on_complete=_on_complete,
        )
        if status == "SIMULATED" and on_confirmed is not None and not confirmed_called:
            confirmed_called = True
            on_confirmed()
        rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side=side_str,
            price=round(exec_price, 4),
            signal_price=round(price, 4),
            qty=round(qty_closed, 5),
            notional_usdt=round(notional, 2),
            fee=round(fee, 4),
            fee_rate_pct=round(self._fee_rate * 100.0, 3),
            slippage_usdt=round(slippage_usdt, 4),
            slippage_bps=slip_bps,
            realized_pnl=round(pnl - fee, 4),
            order_type="MARKET",
            status=status,
            order_id=oid_box[-1] if oid_box else "",
            closed_qty=round(qty_closed, 5),
            trade_action="CLOSE",
            funding_pnl=round(alloc_fp, 4),
            entry_fee=round(alloc_ef, 4),
            entry_slippage_usdt=round(alloc_es, 4),
        )
        log_box.append(rec)
        self._finalize_log_locked(rec, pending_fills)

    def _grid_step_trade_locked(
        self,
        s: RuntimeStrategy,
        symbol: str,
        side_str: Literal["BUY", "SELL"],
        price: float,
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> bool:
        if self.risk_halted and side_str == "BUY":
            return False
        slice_usd = s.allocated_capital / 10.0
        slip_bps = 0.5
        slip_ratio = slip_bps / 10_000.0
        exec_p = price * (1.0 + slip_ratio) if side_str == "BUY" else price * (1.0 - slip_ratio)
        qty = slice_usd / exec_p
        fee_rate = 0.0002  # Maker limit grid order
        fee = (qty * exec_p) * fee_rate
        realized: float | None = None
        closed_qty_val = 0.0

        if side_str == "BUY":
            if not self._passes_live_entry_limits(exchange, send_order, symbol, qty, exec_p):
                return False
            if not self._check_hard_order_veto_locked(
                s, symbol, qty, exec_p, {symbol: price}, is_reduce_only=False
            ):
                return False
            # Inventory cap: never commit more than a fixed multiple of allocated
            # capital so a persistent downtrend cannot over-leverage the pool.
            current_cost = s.entry_price * s.pos_qty
            max_cost = s.allocated_capital * GRID_MAX_INVENTORY_MULT
            if current_cost + exec_p * qty > max_cost:
                return False
            prev_leg_ef = s.leg_entry_fee.get(symbol)
            prev_leg_es = s.leg_entry_slip.get(symbol)
            prev_leg_fp = s.leg_funding_pnl.get(symbol)
            alloc_ef = alloc_es = alloc_fp = 0.0
            total_cost = current_cost + exec_p * qty
            prev_qty = s.pos_qty
            prev_entry = s.entry_price
            prev_side = s.pos_side
            prev_symbol = s.pos_symbol
            action_lbl = "OPEN" if prev_qty <= 1e-8 else "ADD"
            s.pos_qty += qty
            s.entry_price = total_cost / s.pos_qty
            s.pos_side = 1
            s.pos_symbol = symbol
            slip_grid_usd = qty * exec_p * slip_ratio
            s.leg_entry_fee[symbol] = float(s.leg_entry_fee.get(symbol, 0.0)) + fee
            s.leg_entry_slip[symbol] = float(s.leg_entry_slip.get(symbol, 0.0)) + slip_grid_usd
        else:
            sell_qty = s.pos_qty if (s.pos_qty - qty) * exec_p < 5.0 else min(qty, s.pos_qty)
            if sell_qty <= 1e-8:
                return False
            qty = sell_qty
            closed_qty_val = sell_qty
            fee = (qty * exec_p) * fee_rate
            gross_pnl = qty * (exec_p - s.entry_price)
            s.realized_pnl += gross_pnl
            realized = round(gross_pnl - fee, 2)
            prev_qty = s.pos_qty
            prev_entry = s.entry_price
            prev_side = s.pos_side
            prev_symbol = s.pos_symbol
            prev_leg_ef = s.leg_entry_fee.get(symbol)
            prev_leg_es = s.leg_entry_slip.get(symbol)
            prev_leg_fp = s.leg_funding_pnl.get(symbol)
            alloc_ef, alloc_es, alloc_fp = self._allocate_entry_costs_on_close(
                s, symbol, prev_qty, sell_qty
            )
            s.pos_qty -= qty
            if s.pos_qty * exec_p < 1.0:
                s.pos_qty = 0.0
                s.pos_side = 0
                s.pos_symbol = None
                s.entry_price = 0.0
                action_lbl = "CLOSE"
            else:
                action_lbl = "REDUCE"

        def _rb_grid(
            _s: RuntimeStrategy = s,
            _q: float = prev_qty,
            _ep: float = prev_entry,
            _sd: int = prev_side,
            _sy: str | None = prev_symbol,
            _pnl: float = gross_pnl if realized is not None else 0.0,
            _fee: float = fee,
            _sym_k: str = symbol,
            _ef: float | None = prev_leg_ef,
            _es: float | None = prev_leg_es,
            _fp: float | None = prev_leg_fp,
        ) -> None:
            with self._lock:
                _s.pos_qty = _q
                _s.entry_price = _ep
                _s.pos_side = _sd
                _s.pos_symbol = _sy
                for _d, _v in (
                    (_s.leg_entry_fee, _ef),
                    (_s.leg_entry_slip, _es),
                    (_s.leg_funding_pnl, _fp),
                ):
                    if _v is None:
                        _d.pop(_sym_k, None)
                    else:
                        _d[_sym_k] = _v
                _s.realized_pnl -= _pnl
                _s.fees_paid = max(0.0, _s.fees_paid - _fee)
                _s.trades_count = max(0, _s.trades_count - 1)

        pending_fills: list[ExchangeFill] = []
        oid_box: list[str] = []
        log_box: list[LiveLogRecord] = []
        on_fill_cb, on_fail_cb = self._guarded_fill(_rb_grid, pending_fills, oid_box)
        _on_oid = self._make_oid_tracker(log_box, oid_box)

        notional = qty * exec_p
        s.fees_paid += fee
        s.trades_count += 1
        s.last_trade_mono = time.monotonic()
        eff_lev = self.leverage if self.market_type == "future" else 1
        on_done = (
            self._mark_order_inflight_locked(s.id, symbol)
            if (send_order and exchange is not None)
            else None
        )
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            symbol,
            side_str,
            qty,
            self.market_type,
            eff_lev,
            ref_price=price,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_cb,
            reduce_only=(side_str == "SELL"),
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_exec_fail=on_fail_cb,
            stop_order_tag=self._stop_tag_for(s.id),
            on_order_id=_on_oid,
            on_complete=on_done,
        )
        rec = LiveLogRecord(
            timestamp=format_md_hms(),
            strategy_id=s.id,
            strategy_name=s.name,
            symbol=symbol,
            side=side_str,
            price=round(exec_p, 4),
            signal_price=round(price, 4),
            qty=round(qty, 5),
            notional_usdt=round(notional, 2),
            fee=round(fee, 4),
            fee_rate_pct=round(fee_rate * 100.0, 3),
            slippage_usdt=round(notional * slip_ratio, 4),
            slippage_bps=slip_bps,
            realized_pnl=realized,
            order_type="LIMIT (Maker)",
            status=status,
            order_id=oid_box[-1] if oid_box else "",
            closed_qty=round(closed_qty_val, 5),
            trade_action=action_lbl,
            funding_pnl=round(alloc_fp, 4),
            entry_fee=round(alloc_ef, 4),
            entry_slippage_usdt=round(alloc_es, 4),
        )
        log_box.append(rec)
        self._finalize_log_locked(rec, pending_fills)
        return status != "FAILED"

    @staticmethod
    def _format_order_qty(exchange: object, order_symbol: str, raw_qty: float) -> float:
        val = max(0.0, float(raw_qty))
        if val <= 1e-8:
            return 0.0
        fmt_val: float | None = None
        if exchange is not None and hasattr(exchange, "amount_to_precision"):
            try:
                fmt_val = float(exchange.amount_to_precision(order_symbol, val))
            except Exception:  # noqa: BLE001
                return 0.0
        if fmt_val is None:
            fmt_val = round(val, 4)

        markets = getattr(exchange, "markets", None) if exchange is not None else None
        if isinstance(markets, dict) and order_symbol in markets:
            mkt = markets.get(order_symbol) or {}
            limits = mkt.get("limits") if isinstance(mkt, dict) else None
            amt_limits = limits.get("amount") if isinstance(limits, dict) else None
            min_amt = amt_limits.get("min") if isinstance(amt_limits, dict) else None
            if min_amt is not None:
                try:
                    min_f = float(min_amt)
                    if min_f > 0.0 and fmt_val < min_f - 1e-12:
                        return 0.0
                except (TypeError, ValueError):
                    pass
        return fmt_val

    @staticmethod
    def _exchange_min_notional(
        exchange: object,
        order_symbol: str,
        default_min: float = 6.0,
        price: float = 0.0,
        *,
        include_min_amount_buffer: bool = True,
    ) -> float:
        base_coin = order_symbol.split("/")[0].upper()
        if base_coin == "BTC":
            base_floor = max(default_min, 105.0)
        elif base_coin == "ETH":
            base_floor = max(default_min, 21.0)
        else:
            base_floor = default_min

        markets = getattr(exchange, "markets", None) if exchange is not None else None
        if isinstance(markets, dict) and order_symbol in markets:
            mkt = markets.get(order_symbol) or {}
            limits = mkt.get("limits") if isinstance(mkt, dict) else None
            cost_limits = limits.get("cost") if isinstance(limits, dict) else None
            min_cost = cost_limits.get("min") if isinstance(cost_limits, dict) else None
            if min_cost is not None:
                try:
                    min_c = float(min_cost)
                    if min_c > 0.0:
                        mult = 1.12 if min_c <= 10.0 else 1.05
                        base_floor = max(base_floor, min_c * mult)
                except (TypeError, ValueError):
                    pass
            amt_limits = limits.get("amount") if isinstance(limits, dict) else None
            min_amt = amt_limits.get("min") if isinstance(amt_limits, dict) else None
            if min_amt is not None and price > 0.0:
                try:
                    min_a = float(min_amt)
                    if min_a > 0.0:
                        amt_mult = 1.05 if include_min_amount_buffer else 1.0
                        base_floor = max(base_floor, min_a * float(price) * amt_mult)
                except (TypeError, ValueError):
                    pass
        return base_floor

    @staticmethod
    def _is_non_retryable_symbol_error(exc_or_msg: object) -> bool:
        msg = str(exc_or_msg).lower()
        return any(
            tok in msg
            for tok in (
                "-4140",
                "-1121",
                "-4131",
                "invalid symbol status",
                "invalid symbol",
                "market is closed",
                "not trading",
                "symbol is closed",
                "delist",
            )
        )

    @staticmethod
    def _is_exchange_symbol_tradable(
        exchange: ccxt.Exchange | None,
        symbol: str,
        market_type: Literal["spot", "future"] = "future",
    ) -> bool:
        if exchange is None:
            return True
        markets = getattr(exchange, "markets", None)
        if not isinstance(markets, dict) or not markets:
            return True
        order_sym = f"{symbol}:USDT" if market_type == "future" and ":" not in symbol else symbol
        m = markets.get(order_sym) or markets.get(symbol)
        if m is None:
            return len(markets) < 10
        if isinstance(m, dict):
            if m.get("active") is False:
                return False
            info = m.get("info")
            if isinstance(info, dict):
                st = str(info.get("status") or "").strip().upper()
                if st and st != "TRADING":
                    return False
        return True

    def quarantine_symbol(self, symbol: str, ttl_sec: float = 21600.0) -> None:
        exp = time.monotonic() + max(60.0, float(ttl_sec))
        with self._lock:
            self._symbol_open_quarantine[symbol] = exp

    def is_symbol_quarantined(self, symbol: str, now: float | None = None) -> bool:
        t_now = time.monotonic() if now is None else now
        with self._lock:
            exp = self._symbol_open_quarantine.get(symbol)
            if exp is None:
                return False
            if t_now >= exp:
                self._symbol_open_quarantine.pop(symbol, None)
                return False
            return True

    def quarantined_symbols(self) -> set[str]:
        t_now = time.monotonic()
        with self._lock:
            expired = [k for k, exp in self._symbol_open_quarantine.items() if t_now >= exp]
            for k in expired:
                self._symbol_open_quarantine.pop(k, None)
            return set(self._symbol_open_quarantine.keys())

    def clear_symbol_quarantine(self) -> None:
        with self._lock:
            self._symbol_open_quarantine.clear()

    def clear_leverage_cache(self) -> None:
        with self._lock:
            self._leverage_synced.clear()

    def _passes_live_entry_limits(
        self,
        exchange: ccxt.Exchange | None,
        send_order: bool,
        symbol: str,
        qty: float,
        price: float,
        *,
        is_risk_reducing: bool = False,
    ) -> bool:
        """Check quarantine, exchange tradability, precision, and min notional before opening.

        Risk-reducing orders (protective stops, exits, trims) skip the quarantine and
        tradability gates: a symbol that failed to open must still be closable. Precision and
        min-notional checks still apply so we never submit dust the exchange rejects.
        """
        if not is_risk_reducing and self.is_symbol_quarantined(symbol):
            return False
        if not send_order or exchange is None or self.order_qty_scale <= 0.0:
            return True
        if not is_risk_reducing and not self._is_exchange_symbol_tradable(
            exchange, symbol, self.market_type
        ):
            return False
        order_sym = (
            f"{symbol}:USDT" if self.market_type == "future" and ":" not in symbol else symbol
        )
        fmt_scaled = self._format_order_qty(exchange, order_sym, qty * self.order_qty_scale)
        min_notional = self._exchange_min_notional(
            exchange,
            order_sym,
            default_min=6.0,
            price=price,
            include_min_amount_buffer=False,
        )
        return fmt_scaled > 1e-8 and (fmt_scaled * price) >= min_notional

    def _record_veto_locked(self, strategy_id: str, reason: str) -> None:
        self._veto_count += 1
        self._last_veto_reason = f"[{strategy_id}] {reason}"
        self._last_veto_at = _now_hms()
        self.last_order_error = f"风控闸门拦截 [{strategy_id}]: {reason}"

    def _compute_live_gross_usd_locked(self, prices: dict[str, float] | None = None) -> float:
        px_map = prices or {}
        gross = 0.0
        for st in self._strategies:
            if st.shadow_only:
                continue
            if st.pro_legs:
                for leg_sym, (signed_qty, entry_p) in st.pro_legs.items():
                    if abs(signed_qty) <= 1e-8:
                        continue
                    px = float(px_map.get(leg_sym) or entry_p or 0.0)
                    gross += abs(float(signed_qty)) * px
            elif st.pos_side != 0 and st.pos_symbol and st.pos_qty > 1e-8:
                if st.id == "funding-btc" and st.pos_side > 0:
                    continue
                px = float(px_map.get(st.pos_symbol) or st.entry_price or 0.0)
                gross += abs(float(st.pos_qty)) * px
        return gross

    def _check_hard_order_veto_locked(
        self,
        s: RuntimeStrategy,
        symbol: str,
        qty: float,
        price: float,
        prices: dict[str, float] | None = None,
        *,
        is_reduce_only: bool = False,
        gross_delta_usd: float | None = None,
    ) -> bool:
        """Non-bypassable order-exit hard risk veto gate for entries/adds.

        Exits, protective stops, and strictly account-reducing orders are NEVER vetoed.
        """
        if is_reduce_only:
            return True
        if not (math.isfinite(qty) and math.isfinite(price) and qty > 0.0 and price > 0.0):
            self._record_veto_locked(s.id, f"{symbol} 非法下单参数 qty={qty} price={price}")
            return False

        order_notional = float(qty) * float(price)
        if not s.shadow_only:
            alloc_sum = sum(
                float(st.allocated_capital)
                for st in self._strategies
                if not st.shadow_only and st.allocated_capital > 0.0
            )
            eff_equity = max(float(self._account_equity_ref), alloc_sum, 1000.0)

            max_single = max(500.0, eff_equity * self._veto_max_order_notional_pct)
            if order_notional > max_single + 1e-6:
                self._record_veto_locked(
                    s.id,
                    f"{symbol} 单笔名义 ${order_notional:,.0f} 超硬上限 ${max_single:,.0f}",
                )
                return False

            cur_gross = self._compute_live_gross_usd_locked(prices)
            add_gross = (
                order_notional
                if gross_delta_usd is None
                else max(0.0, float(gross_delta_usd))
            )
            max_gross = eff_equity * self._veto_max_gross_leverage
            if (cur_gross + add_gross) > max_gross + 1e-6:
                self._record_veto_locked(
                    s.id,
                    (
                        f"{symbol} 下单后账户总毛敞口 ${cur_gross + add_gross:,.0f} "
                        f"超 {self._veto_max_gross_leverage:.2f}x 上限 (${max_gross:,.0f})"
                    ),
                )
                return False

        now_mono = time.monotonic()
        dq = self._veto_order_stamps.setdefault(s.id, deque())
        while dq and (now_mono - dq[0]) > 60.0:
            dq.popleft()
        max_per_min = (
            max(65, self._veto_max_orders_per_min * 2)
            if s.id == "cs-neutral-50"
            else self._veto_max_orders_per_min
        )
        if len(dq) >= max_per_min:
            self._record_veto_locked(
                s.id,
                f"{symbol} 60秒下单频率触及熔断上限 ({len(dq)}/{max_per_min}笔)",
            )
            return False
        dq.append(now_mono)
        return True

    def compute_portfolio_exposure(
        self,
        prices: dict[str, float],
        *,
        symbol_betas: dict[str, float] | None = None,
        account_equity: float | None = None,
    ) -> dict[str, object]:
        """Compute account-wide live (non-shadow) gross/net dollar & net beta exposure."""
        betas = symbol_betas or {}
        with self._lock:
            long_usd = 0.0
            short_usd = 0.0
            shadow_gross_usd = 0.0
            shadow_strategies: list[str] = []
            net_by_sym: dict[str, float] = {}
            sym_sides: dict[str, set[int]] = {}
            alloc_sum = 0.0

            for st in self._strategies:
                if st.shadow_only:
                    shadow_strategies.append(st.id)
                    if st.pro_legs:
                        for sym, (sq, ep) in st.pro_legs.items():
                            if abs(sq) > 1e-8:
                                px = float(prices.get(sym) or ep or 0.0)
                                shadow_gross_usd += abs(float(sq)) * px
                    elif st.pos_side != 0 and st.pos_symbol and st.pos_qty > 1e-8:
                        px = float(prices.get(st.pos_symbol) or st.entry_price or 0.0)
                        shadow_gross_usd += abs(float(st.pos_qty)) * px
                    continue

                if st.allocated_capital > 0.0:
                    alloc_sum += float(st.allocated_capital)

                legs_iter: list[tuple[str, float, float]] = []
                if st.pro_legs:
                    for sym, (sq, ep) in st.pro_legs.items():
                        if abs(sq) > 1e-8:
                            legs_iter.append((sym, float(sq), float(ep)))
                elif st.pos_side != 0 and st.pos_symbol and st.pos_qty > 1e-8:
                    if not (st.id == "funding-btc" and st.pos_side > 0):
                        legs_iter.append(
                            (
                                st.pos_symbol,
                                float(st.pos_side) * float(st.pos_qty),
                                float(st.entry_price),
                            )
                        )

                for sym, sq, ep in legs_iter:
                    px = float(prices.get(sym) or ep or 0.0)
                    notional = sq * px
                    if notional > 0.0:
                        long_usd += notional
                        sym_sides.setdefault(sym, set()).add(1)
                    elif notional < 0.0:
                        short_usd += abs(notional)
                        sym_sides.setdefault(sym, set()).add(-1)
                    net_by_sym[sym] = net_by_sym.get(sym, 0.0) + notional

            gross_usd = long_usd + short_usd
            net_exchange_gross_usd = sum(abs(v) for v in net_by_sym.values())
            net_dollar_usd = long_usd - short_usd

            if account_equity is not None and float(account_equity) > 0.0:
                eq = float(account_equity)
            else:
                eq = max(float(self._account_equity_ref), alloc_sum)

            net_beta_usd = 0.0
            for sym, signed_val in net_by_sym.items():
                base = sym.split("/")[0]
                raw_b = betas.get(sym, betas.get(base, 1.0))
                try:
                    b_val = float(raw_b)
                    if not math.isfinite(b_val):
                        b_val = 1.0
                except (TypeError, ValueError):
                    b_val = 1.0
                net_beta_usd += signed_val * b_val

            netted_symbols = sorted(
                sym for sym, sides in sym_sides.items() if 1 in sides and -1 in sides
            )
            active_symbols_count = sum(
                1 for v in net_by_sym.values() if abs(v) > DUST_NOTIONAL_USD
            )

            return {
                "equity_ref_usd": round(eq, 2),
                "gross_notional_usd": round(gross_usd, 2),
                "net_exchange_gross_usd": round(net_exchange_gross_usd, 2),
                "gross_leverage": round(gross_usd / eq, 3) if eq > 0.0 else 0.0,
                "net_exchange_leverage": round(net_exchange_gross_usd / eq, 3) if eq > 0.0 else 0.0,
                "long_notional_usd": round(long_usd, 2),
                "short_notional_usd": round(short_usd, 2),
                "net_dollar_usd": round(net_dollar_usd, 2),
                "net_dollar_pct": round((net_dollar_usd / eq) * 100.0, 2) if eq > 0.0 else 0.0,
                "net_beta_usd": round(net_beta_usd, 2),
                "net_beta": round(net_beta_usd / eq, 3) if eq > 0.0 else 0.0,
                "active_symbols_count": active_symbols_count,
                "netted_symbols": netted_symbols,
                "shadow_strategies": shadow_strategies,
                "shadow_gross_usd": round(shadow_gross_usd, 2),
                "veto_count": self._veto_count,
                "last_veto_reason": self._last_veto_reason,
                "last_veto_at": self._last_veto_at,
                "veto_limits": {
                    "max_order_notional_pct": self._veto_max_order_notional_pct,
                    "max_gross_leverage": self._veto_max_gross_leverage,
                    "max_orders_per_min": self._veto_max_orders_per_min,
                },
            }

    @staticmethod
    def _is_reduce_only_rejected(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "-2022" in msg or "reduceonly" in msg or "reduce only" in msg

    @staticmethod
    def _fetch_symbol_net_position(
        exchange: ccxt.Exchange,
        order_symbol: str,
        exchange_lock: threading.Lock | None = None,
    ) -> float | None:
        """Query signed contracts for a symbol (None if exchange lacks fetch_positions)."""
        if not hasattr(exchange, "fetch_positions"):
            return None
        ctx = exchange_lock if exchange_lock is not None else nullcontext()
        raw_positions: list[dict[str, object]] = []
        try:
            with ctx:
                raw_positions = exchange.fetch_positions([order_symbol]) or []
        except Exception:  # noqa: BLE001
            try:
                with ctx:
                    raw_positions = exchange.fetch_positions() or []
            except Exception:  # noqa: BLE001
                return None

        base_sym = order_symbol.replace(":USDT", "")
        net = 0.0
        for p in raw_positions:
            p_sym = str(p.get("symbol") or "")
            if p_sym not in (order_symbol, base_sym) and p_sym.replace(":USDT", "") != base_sym:
                continue
            contracts = float(p.get("contracts") or 0.0)
            if abs(contracts) <= 1e-8:
                continue
            side_raw = str(p.get("side") or "").upper()
            net += -abs(contracts) if side_raw == "SHORT" else abs(contracts)
        return net

    @staticmethod
    def _fetch_open_orders_merged(
        exchange: ccxt.Exchange,
        order_symbol: str | None = None,
        exchange_lock: threading.Lock | None = None,
        include_conditional: bool = True,
    ) -> list[tuple[dict[str, object], bool]]:
        """Fetch both regular and Binance Algo/conditional open orders, deduped by id."""
        if not hasattr(exchange, "fetch_open_orders"):
            return []
        ctx = exchange_lock if exchange_lock is not None else nullcontext()
        merged: list[tuple[dict[str, object], bool]] = []
        seen_ids: set[str] = set()
        non_type_errors: list[Exception] = []
        cond_ok = False
        reg_ok = False

        if include_conditional:
            try:
                with ctx:
                    cond_orders = (
                        exchange.fetch_open_orders(order_symbol, None, None, {"stop": True}) or []
                    )
                cond_ok = True
                for o in cond_orders:
                    oid = str(o.get("id") or "")
                    if oid:
                        if oid in seen_ids:
                            continue
                        seen_ids.add(oid)
                    merged.append((o, True))
            except TypeError:
                pass
            except Exception as exc:  # noqa: BLE001
                non_type_errors.append(exc)

        try:
            with ctx:
                reg_orders = (
                    (
                        exchange.fetch_open_orders(order_symbol)
                        if order_symbol is not None
                        else exchange.fetch_open_orders()
                    )
                    or []
                )
            reg_ok = True
            for o in reg_orders:
                oid = str(o.get("id") or "")
                if oid:
                    if oid in seen_ids:
                        continue
                    seen_ids.add(oid)
                raw_info = o.get("info")
                is_algo = isinstance(raw_info, dict) and bool(
                    raw_info.get("algoId") or raw_info.get("algoType")
                )
                merged.append((o, is_algo))
        except Exception as exc:  # noqa: BLE001
            non_type_errors.append(exc)

        if not cond_ok and not reg_ok and non_type_errors:
            raise non_type_errors[-1]
        return merged

    @staticmethod
    def _cancel_order_compat(
        exchange: ccxt.Exchange,
        order_id: str,
        order_symbol: str,
        is_conditional: bool = False,
        exchange_lock: threading.Lock | None = None,
    ) -> None:
        """Cancel regular or Binance Algo conditional order with signature/endpoint fallback."""
        ctx = exchange_lock if exchange_lock is not None else nullcontext()
        if is_conditional:
            try:
                with ctx:
                    exchange.cancel_order(order_id, order_symbol, {"stop": True})
                return
            except TypeError:
                pass
            except Exception:  # noqa: BLE001
                try:
                    with ctx:
                        exchange.cancel_order(order_id, order_symbol)
                    return
                except Exception:  # noqa: BLE001
                    raise
            with ctx:
                exchange.cancel_order(order_id, order_symbol)
            return

        try:
            with ctx:
                exchange.cancel_order(order_id, order_symbol)
            return
        except Exception:  # noqa: BLE001
            try:
                with ctx:
                    exchange.cancel_order(order_id, order_symbol, {"stop": True})
                return
            except TypeError:
                pass
            raise

    @staticmethod
    def _cancel_open_non_stop_orders(
        exchange: ccxt.Exchange,
        order_symbol: str,
        exchange_lock: threading.Lock | None = None,
    ) -> None:
        """Cancel resting non-stop open orders (e.g. pending Maker limit entries) before closing."""
        if not hasattr(exchange, "fetch_open_orders") or not hasattr(exchange, "cancel_order"):
            return
        try:
            open_orders = LiveStrategyEngine._fetch_open_orders_merged(
                exchange, order_symbol, exchange_lock=exchange_lock, include_conditional=False
            )
        except Exception:  # noqa: BLE001
            return
        for o, is_cond in open_orders:
            raw_info = o.get("info") if isinstance(o.get("info"), dict) else {}
            o_type = str(o.get("type") or raw_info.get("orderType") or "").upper()
            if is_cond or "STOP" in o_type or "TAKE_PROFIT" in o_type:
                continue
            oid = o.get("id")
            if not oid:
                continue
            try:
                LiveStrategyEngine._cancel_order_compat(
                    exchange,
                    str(oid),
                    order_symbol,
                    is_conditional=False,
                    exchange_lock=exchange_lock,
                )
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _cancel_symbol_stop_orders(
        exchange: ccxt.Exchange,
        order_symbol: str,
        exchange_lock: threading.Lock | None = None,
        client_id_prefix: str = "",
        on_error: Callable[[str], None] | None = None,
        sweep_legacy: bool = False,
    ) -> None:
        """Cancel this strategy's STOP/STOP_MARKET orders on a futures symbol.

        When client_id_prefix is set, only orders whose clientOrderId carries the
        prefix are cancelled; untagged orders (manual/legacy) are still cancelled
        for compatibility, but orders tagged to ANOTHER strategy are left alone.
        When ``sweep_legacy`` is True (on -4045 recovery), legacy ``qfl-legacy-*``
        tags are also swept while active sibling strategy tags remain protected.
        Cancel failures retry once and then surface an alert instead of failing
        silently.
        """
        if not hasattr(exchange, "fetch_open_orders") or not hasattr(exchange, "cancel_order"):
            return
        try:
            open_orders = LiveStrategyEngine._fetch_open_orders_merged(
                exchange, order_symbol, exchange_lock=exchange_lock, include_conditional=True
            )
        except Exception as exc:  # noqa: BLE001
            if on_error is not None:
                on_error(f"止损单枚举失败: {exc}")
            return
        for o, is_cond in open_orders:
            raw_info = o.get("info") if isinstance(o.get("info"), dict) else {}
            o_type = str(o.get("type") or raw_info.get("orderType") or "").upper()
            if not o.get("id") or ("STOP" not in o_type and not is_cond):
                continue
            cid = str(
                o.get("clientOrderId")
                or raw_info.get("clientOrderId")
                or raw_info.get("clientAlgoId")
                or ""
            )
            if (
                client_id_prefix
                and cid.startswith(f"{STOP_ORDER_ID_PREFIX}-")
                and not cid.startswith(client_id_prefix)
                and not (sweep_legacy and cid.startswith(f"{STOP_ORDER_ID_PREFIX}-legacy"))
            ):
                continue  # belongs to another strategy -> never touch
            for _attempt in range(2):
                try:
                    LiveStrategyEngine._cancel_order_compat(
                        exchange,
                        str(o["id"]),
                        order_symbol,
                        is_conditional=is_cond,
                        exchange_lock=exchange_lock,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    if _attempt == 1 and on_error is not None:
                        on_error(f"止损单 {o['id']} 撤销失败(已重试): {exc}")

    @staticmethod
    def _place_hard_stop_order(
        exchange: ccxt.Exchange,
        order_symbol: str,
        entry_side_lower: str,
        qty: float,
        ref_price: float,
        stop_loss_pct: float,
        exchange_lock: threading.Lock | None = None,
        stop_order_tag: str = "",
        on_error: Callable[[str], None] | None = None,
    ) -> str:
        """Place exchange-side STOP_MARKET reduceOnly protective order.

        Returns ``"placed"`` on success, ``"skipped"`` when there is nothing to
        do, or ``"failed:4045"`` / ``"failed:other"`` when both attempts failed.
        """
        fmt_qty = LiveStrategyEngine._format_order_qty(exchange, order_symbol, qty)
        if fmt_qty <= 1e-6 or ref_price <= 0.0 or stop_loss_pct <= 0.0:
            return "skipped"
        # Only replace OUR previous protective stop for this symbol (multi-strategy
        # same-symbol safety); failures are alerted, never silent.
        LiveStrategyEngine._cancel_symbol_stop_orders(
            exchange,
            order_symbol,
            exchange_lock=exchange_lock,
            client_id_prefix=stop_order_tag,
            on_error=on_error,
        )
        close_side = "sell" if entry_side_lower == "buy" else "buy"
        raw_stop = (
            ref_price * (1.0 - stop_loss_pct)
            if entry_side_lower == "buy"
            else ref_price * (1.0 + stop_loss_pct)
        )
        stop_price = raw_stop
        if hasattr(exchange, "price_to_precision"):
            try:
                stop_price = float(exchange.price_to_precision(order_symbol, raw_stop))
            except Exception as exc:  # noqa: BLE001
                if on_error is not None:
                    on_error(f"止损价精度转换失败: {exc}")
                return "failed:other"
        if stop_price <= 0.0:
            return "skipped"

        params_full: dict[str, object] = {
            "stopPrice": stop_price,
            "reduceOnly": True,
            "workingType": "MARK_PRICE",
        }
        params_basic: dict[str, object] = {"stopPrice": stop_price, "reduceOnly": True}
        if stop_order_tag:
            base_cid = f"{stop_order_tag}-{int(time.time() * 1000) % 10**10}"
            params_full["newClientOrderId"] = base_cid[:36]
            params_basic["newClientOrderId"] = f"{base_cid}R"[:36]
        ctx = exchange_lock if exchange_lock is not None else nullcontext()
        try:
            with ctx:
                exchange.create_order(
                    order_symbol, "STOP_MARKET", close_side, fmt_qty, None, params_full
                )
            return "placed"
        except Exception as exc:  # noqa: BLE001
            if "-4045" in str(exc):
                LiveStrategyEngine._cancel_symbol_stop_orders(
                    exchange,
                    order_symbol,
                    exchange_lock=exchange_lock,
                    client_id_prefix=stop_order_tag,
                    on_error=None,
                    sweep_legacy=True,
                )
            try:
                with ctx:
                    exchange.create_order(
                        order_symbol,
                        "STOP_MARKET",
                        close_side,
                        fmt_qty,
                        None,
                        params_basic,
                    )
                return "placed"
            except Exception as exc2:  # noqa: BLE001
                if on_error is not None:
                    on_error(f"硬止损挂单两次失败: {exc2} (首次: {exc})")
                return (
                    "failed:4045"
                    if ("-4045" in str(exc2) or "-4045" in str(exc))
                    else "failed:other"
                )

    @staticmethod
    def _dispatch_testnet_order(
        exchange: ccxt.Exchange | None,
        send_order: bool,
        symbol: str,
        side: Literal["BUY", "SELL"],
        qty: float,
        market_type: Literal["spot", "future"] = "future",
        leverage: int = 1,
        order_style: Literal["market", "maker_post_only"] = "market",
        ref_price: float = 0.0,
        maker_timeout_sec: float = 20.0,
        maker_poll_sec: float = 2.0,
        sync_exec: bool = False,
        stop_loss_pct: float = 0.0,
        cancel_stop_orders: bool = False,
        order_qty_scale: float = 1.0,
        on_fill: Callable[[ExchangeFill], None] | None = None,
        reduce_only: bool = False,
        stop_position_side: Literal["BUY", "SELL"] | None = None,
        stop_position_qty: float | None = None,
        exchange_lock: threading.Lock | None = None,
        on_order_error: Callable[[str, str, str], None] | None = None,
        on_exec_fail: Callable[[], None] | None = None,
        on_alert: Callable[[str, str, str], None] | None = None,
        on_notice: Callable[[str], None] | None = None,
        on_maker_attempt: Callable[[dict], None] | None = None,
        stop_order_tag: str = "",
        on_order_id: Callable[[str], None] | None = None,
        on_complete: Callable[[], None] | None = None,
        should_abort_fallback: Callable[[], bool] | None = None,
        cancel_resting_before_close: bool = False,
        leverage_cache: set[tuple[int, str, int]] | None = None,
        maker_gtx_retries: int = 0,
    ) -> Literal["FILLED", "SIMULATED", "FAILED"]:
        """Execute Sandbox/Testnet order with Maker Post-Only, hard stop & fill backfill."""
        if not send_order or exchange is None:
            if on_complete is not None:
                try:
                    on_complete()
                except Exception:  # noqa: BLE001
                    pass
            return "SIMULATED"

        order_symbol = f"{symbol}:USDT" if market_type == "future" and ":" not in symbol else symbol
        side_lower = side.lower()
        scale = max(0.0, float(order_qty_scale))
        capped_qty = LiveStrategyEngine._format_order_qty(exchange, order_symbol, qty * scale)
        if capped_qty <= 1e-8:
            if reduce_only:
                if cancel_stop_orders and market_type == "future":
                    if sync_exec:
                        LiveStrategyEngine._cancel_symbol_stop_orders(
                            exchange,
                            order_symbol,
                            exchange_lock=exchange_lock,
                            client_id_prefix=stop_order_tag,
                        )
                    else:
                        threading.Thread(
                            target=LiveStrategyEngine._cancel_symbol_stop_orders,
                            args=(exchange, order_symbol),
                            kwargs={
                                "exchange_lock": exchange_lock,
                                "client_id_prefix": stop_order_tag,
                            },
                            daemon=True,
                        ).start()
                if on_complete is not None:
                    try:
                        on_complete()
                    except Exception:  # noqa: BLE001
                        pass
                return "SIMULATED"
            if on_order_error is not None:
                on_order_error(symbol, side, "下单数量过小或低于交易所精度要求")
            if on_exec_fail is not None:
                try:
                    on_exec_fail()
                except Exception:  # noqa: BLE001
                    pass
            if on_complete is not None:
                try:
                    on_complete()
                except Exception:  # noqa: BLE001
                    pass
            return "FAILED"

        stop_side_lower = (stop_position_side or side).lower()
        raw_stop_qty = stop_position_qty if stop_position_qty is not None else qty
        stop_qty = LiveStrategyEngine._format_order_qty(
            exchange, order_symbol, raw_stop_qty * scale
        )

        def _ex_lock():
            return exchange_lock if exchange_lock is not None else nullcontext()

        def _notify_oid(resp: object) -> None:
            if on_order_id is not None and isinstance(resp, dict) and resp.get("id"):
                try:
                    on_order_id(str(resp["id"]))
                except Exception:  # noqa: BLE001
                    pass

        fail_handled = {"done": False}

        def _report_err(reason: str) -> None:
            if on_order_error is not None:
                on_order_error(symbol, side, reason)
            if on_exec_fail is not None and not fail_handled["done"]:
                fail_handled["done"] = True
                try:
                    on_exec_fail()
                except Exception:  # noqa: BLE001
                    pass

        def _notify_alert(reason: str) -> None:
            # Alert-only channel: the primary order already filled, so this must
            # NOT flip the trade log or trigger the ghost-position rollback.
            if on_alert is not None:
                try:
                    on_alert(symbol, side, reason)
                except Exception:  # noqa: BLE001
                    pass

        stops_canceled = False

        def _is_reconciled_flat(resp: object) -> bool:
            return isinstance(resp, dict) and resp.get("status") == "reconciled_flat"

        def _is_aborted(resp: object) -> bool:
            return isinstance(resp, dict) and resp.get("status") == "aborted"

        def _place_market(amt: float) -> object:
            nonlocal stops_canceled
            fmt_amt = LiveStrategyEngine._format_order_qty(exchange, order_symbol, amt)
            if fmt_amt <= 1e-6:
                return None
            if not (reduce_only and market_type == "future"):
                with _ex_lock():
                    if should_abort_fallback is not None and should_abort_fallback():
                        return {"id": "", "status": "aborted", "filled": 0.0}
                    resp = exchange.create_order(order_symbol, "market", side_lower, fmt_amt)
                _notify_oid(resp)
                return resp
            try:
                with _ex_lock():
                    if should_abort_fallback is not None and should_abort_fallback():
                        return {"id": "", "status": "aborted", "filled": 0.0}
                    resp = exchange.create_order(
                        order_symbol, "market", side_lower, fmt_amt, None, {"reduceOnly": True}
                    )
                _notify_oid(resp)
                return resp
            except Exception as exc:
                if not LiveStrategyEngine._is_reduce_only_rejected(exc):
                    raise
                actual_signed = LiveStrategyEngine._fetch_symbol_net_position(
                    exchange, order_symbol, exchange_lock=exchange_lock
                )
                if actual_signed is None:
                    raise
                no_opposite = (
                    abs(actual_signed) <= 1e-8
                    or (side_lower == "buy" and actual_signed > 0)
                    or (side_lower == "sell" and actual_signed < 0)
                )
                if no_opposite:
                    if not stops_canceled:
                        LiveStrategyEngine._cancel_symbol_stop_orders(
                            exchange,
                            order_symbol,
                            exchange_lock=exchange_lock,
                            client_id_prefix=stop_order_tag,
                        )
                        stops_canceled = True
                    return {"id": "", "status": "reconciled_flat", "filled": 0.0}

                if not stops_canceled:
                    LiveStrategyEngine._cancel_symbol_stop_orders(
                        exchange,
                        order_symbol,
                        exchange_lock=exchange_lock,
                        client_id_prefix=stop_order_tag,
                    )
                    stops_canceled = True
                retry_qty = LiveStrategyEngine._format_order_qty(
                    exchange, order_symbol, min(fmt_amt, abs(actual_signed))
                )
                if retry_qty <= 1e-8:
                    return {"id": "", "status": "reconciled_flat", "filled": 0.0}
                try:
                    with _ex_lock():
                        if should_abort_fallback is not None and should_abort_fallback():
                            return {"id": "", "status": "aborted", "filled": 0.0}
                        resp = exchange.create_order(
                            order_symbol,
                            "market",
                            side_lower,
                            retry_qty,
                            None,
                            {"reduceOnly": True},
                        )
                    _notify_oid(resp)
                    return resp
                except Exception as exc2:
                    if LiveStrategyEngine._is_reduce_only_rejected(exc2):
                        recheck = LiveStrategyEngine._fetch_symbol_net_position(
                            exchange, order_symbol, exchange_lock=exchange_lock
                        )
                        if recheck is not None and abs(recheck) <= 1e-8:
                            return {"id": "", "status": "reconciled_flat", "filled": 0.0}
                    raise

        def _extract_fill_fields(
            resp: object, fb_price: float, fb_qty: float
        ) -> tuple[float, float, float, str]:
            info = resp if isinstance(resp, dict) else {}
            try:
                avg_p = float(info.get("average") or info.get("price") or fb_price or 0.0)
                f_qty = float(info.get("filled") or fb_qty or 0.0)
                fee_obj = info.get("fee")
                fee_cost = (
                    float(fee_obj.get("cost") or 0.0) if isinstance(fee_obj, dict) else 0.0
                )
            except (TypeError, ValueError):
                avg_p, f_qty, fee_cost = fb_price, fb_qty, 0.0
            return avg_p, f_qty, fee_cost, str(info.get("id") or "")

        def _emit_fill(
            resp: object, fallback_price: float, fallback_qty: float, is_maker: bool
        ) -> float:
            avg_p, f_qty, fee_cost, oid = _extract_fill_fields(resp, fallback_price, fallback_qty)
            if on_fill is not None:
                try:
                    on_fill(
                        ExchangeFill(
                            symbol=symbol,
                            side=side,
                            avg_price=avg_p,
                            filled_qty=f_qty,
                            fee_usdt=fee_cost,
                            is_maker=is_maker,
                            order_id=oid,
                        )
                    )
                except Exception:  # noqa: BLE001
                    pass
            return avg_p

        def _post_execution(stop_ref_price: float) -> None:
            if market_type != "future":
                return
            if cancel_stop_orders:
                if not stops_canceled:
                    LiveStrategyEngine._cancel_symbol_stop_orders(
                        exchange,
                        order_symbol,
                        exchange_lock=exchange_lock,
                        client_id_prefix=stop_order_tag,
                    )
            elif stop_loss_pct > 0.0 and stop_ref_price > 0.0 and stop_qty > 1e-6:
                LiveStrategyEngine._place_hard_stop_order(
                    exchange,
                    order_symbol,
                    stop_side_lower,
                    stop_qty,
                    stop_ref_price,
                    stop_loss_pct,
                    exchange_lock=exchange_lock,
                    stop_order_tag=stop_order_tag,
                    on_error=_notify_alert,
                )

        sync_failed = False

        def _execute() -> None:
            nonlocal sync_failed, stops_canceled
            maker_filled = 0.0
            maker_avg = 0.0
            maker_fee = 0.0
            limit_p = 0.0
            order_id = ""
            maker_emitted = False

            def _emit_maker_partial() -> float:
                nonlocal maker_emitted
                maker_emitted = True
                maker_resp = {
                    "id": order_id,
                    "average": maker_avg if maker_avg > 0.0 else limit_p,
                    "filled": maker_filled,
                    "fee": {"cost": maker_fee},
                }
                return _emit_fill(maker_resp, limit_p, maker_filled, is_maker=True)

            try:
                if cancel_resting_before_close:
                    LiveStrategyEngine._cancel_open_non_stop_orders(
                        exchange, order_symbol, exchange_lock=exchange_lock
                    )
                lev_key = (id(exchange), order_symbol, int(leverage))
                need_set_lev = leverage_cache is None or lev_key not in leverage_cache
                if market_type == "future" and hasattr(exchange, "set_leverage") and need_set_lev:
                    try:
                        with _ex_lock():
                            exchange.set_leverage(leverage, order_symbol)
                        if leverage_cache is not None:
                            leverage_cache.add(lev_key)
                    except Exception as exc:  # noqa: BLE001
                        # Position may already be open at another leverage: the fill
                        # still executes, but the panel must show why sizing differs.
                        if on_notice is not None:
                            try:
                                on_notice(
                                    f"{order_symbol} 交易所杠杆设为 {leverage}x 失败"
                                    f"（持仓实际杠杆可能不一致，可先平仓后重试）: {exc}"
                                )
                            except Exception:  # noqa: BLE001
                                pass

                if order_style != "maker_post_only":
                    # FIX(裸仓): do NOT cancel the protective STOP before the close
                    # order goes out. _post_execution cancels it only after the
                    # market close succeeded; on failure the stop stays live.
                    mkt_resp = _place_market(capped_qty)
                    if _is_aborted(mkt_resp):
                        return
                    if _is_reconciled_flat(mkt_resp):
                        _post_execution(0.0)
                        return
                    fill_p = _emit_fill(mkt_resp, ref_price, capped_qty, is_maker=False)
                    _post_execution(fill_p if fill_p > 0.0 else ref_price)
                    return

                def _record_attempt(outcome: str, filled: float) -> None:
                    # Persist EVERY post-only attempt (unfilled included): the queue
                    # model needs the denominator, not just the fills.
                    if on_maker_attempt is None:
                        return
                    try:
                        on_maker_attempt(
                            {
                                "ts": time.time(),
                                "symbol": order_symbol,
                                "side": side_lower,
                                "price": limit_p,
                                "qty": capped_qty,
                                "best_bid": quote_obs.get("best_bid"),
                                "bid_size": quote_obs.get("bid_size"),
                                "best_ask": quote_obs.get("best_ask"),
                                "ask_size": quote_obs.get("ask_size"),
                                "outcome": outcome,
                                "filled_qty": float(filled),
                                "timeout_sec": float(maker_timeout_sec),
                            }
                        )
                    except Exception:  # noqa: BLE001
                        pass

                maker_params: dict[str, object] = (
                    {"timeInForce": "GTX"} if market_type == "future" else {"postOnly": True}
                )
                if reduce_only and market_type == "future":
                    maker_params["reduceOnly"] = True

                if should_abort_fallback is not None and should_abort_fallback():
                    return

                limit_p = 0.0
                quote_obs: dict[str, float] = {}
                order: object = None
                max_gtx_retries = max(0, int(maker_gtx_retries))
                prev_limit_p = 0.0
                for attempt_idx in range(1 + max_gtx_retries):
                    limit_p = 0.0
                    quote_obs = {}
                    order = None
                    maker_exc: Exception | None = None
                    live_below_min_notional = False
                    maker_aborted = False
                    with _ex_lock():
                        if hasattr(exchange, "fetch_order_book"):
                            try:
                                ob = exchange.fetch_order_book(order_symbol, limit=5)
                                bids = ob.get("bids") or []
                                asks = ob.get("asks") or []
                                book_side = bids if side_lower == "buy" else asks
                                if book_side:
                                    limit_p = float(book_side[0][0])
                                if bids:
                                    quote_obs["best_bid"] = float(bids[0][0])
                                    quote_obs["bid_size"] = float(bids[0][1])
                                if asks:
                                    quote_obs["best_ask"] = float(asks[0][0])
                                    quote_obs["ask_size"] = float(asks[0][1])
                            except Exception:  # noqa: BLE001
                                limit_p = 0.0

                        if limit_p <= 0.0 and ref_price > 0.0:
                            limit_p = ref_price * (0.9999 if side_lower == "buy" else 1.0001)

                        if attempt_idx > 0 and prev_limit_p > 0.0 and limit_p > 0.0:
                            book_unchanged_or_crossed = (
                                side_lower == "buy" and limit_p >= prev_limit_p
                            ) or (side_lower == "sell" and limit_p <= prev_limit_p)
                            if book_unchanged_or_crossed:
                                step_tick = 0.0
                                markets_map = getattr(exchange, "markets", None)
                                if isinstance(markets_map, dict) and order_symbol in markets_map:
                                    mkt_info = markets_map.get(order_symbol) or {}
                                    prec_info = (
                                        mkt_info.get("precision")
                                        if isinstance(mkt_info, dict)
                                        else None
                                    )
                                    price_prec = (
                                        prec_info.get("price")
                                        if isinstance(prec_info, dict)
                                        else None
                                    )
                                    if (
                                        isinstance(price_prec, (int, float))
                                        and 0.0 < float(price_prec) < limit_p
                                    ):
                                        step_tick = float(price_prec)
                                if step_tick <= 0.0:
                                    step_tick = max(1e-8, limit_p * 1e-4)
                                limit_p = (
                                    max(1e-8, prev_limit_p - step_tick)
                                    if side_lower == "buy"
                                    else (prev_limit_p + step_tick)
                                )

                        if limit_p > 0.0:
                            if hasattr(exchange, "price_to_precision"):
                                try:
                                    limit_p = float(
                                        exchange.price_to_precision(order_symbol, limit_p)
                                    )
                                except Exception:  # noqa: BLE001
                                    pass
                            live_min_notional = LiveStrategyEngine._exchange_min_notional(
                                exchange,
                                order_symbol,
                                default_min=5.25,
                                price=limit_p,
                                include_min_amount_buffer=False,
                            )
                            if not reduce_only and (capped_qty * limit_p) < live_min_notional:
                                live_below_min_notional = True
                            elif should_abort_fallback is not None and should_abort_fallback():
                                maker_aborted = True
                            else:
                                try:
                                    order = exchange.create_order(
                                        order_symbol,
                                        "limit",
                                        side_lower,
                                        capped_qty,
                                        limit_p,
                                        maker_params,
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    maker_exc = exc

                    if maker_aborted:
                        return

                    if live_below_min_notional:
                        _record_attempt("rejected", 0.0)
                        sync_failed = True
                        if on_exec_fail is not None and not fail_handled["done"]:
                            fail_handled["done"] = True
                            try:
                                on_exec_fail()
                            except Exception:  # noqa: BLE001
                                pass
                        return

                    if limit_p <= 0.0:
                        if should_abort_fallback is not None and should_abort_fallback():
                            return
                        mkt_resp = _place_market(capped_qty)
                        if _is_aborted(mkt_resp):
                            return
                        if _is_reconciled_flat(mkt_resp):
                            _post_execution(0.0)
                            return
                        fill_p = _emit_fill(mkt_resp, ref_price, capped_qty, is_maker=False)
                        _post_execution(fill_p if fill_p > 0.0 else ref_price)
                        return

                    if maker_exc is not None:
                        maker_err_l = str(maker_exc).lower()
                        if (
                            LiveStrategyEngine._is_non_retryable_symbol_error(maker_exc)
                            or "-4164" in maker_err_l
                            or "notional must be no smaller" in maker_err_l
                        ):
                            raise maker_exc
                        _record_attempt("rejected", 0.0)
                        is_gtx_rej = (
                            "-5022" in maker_err_l
                            or "post only" in maker_err_l
                            or "post-only" in maker_err_l
                            or "would immediately match" in maker_err_l
                        )
                        if attempt_idx < max_gtx_retries and is_gtx_rej:
                            if should_abort_fallback is not None and should_abort_fallback():
                                return
                            prev_limit_p = limit_p
                            continue
                        if should_abort_fallback is not None and should_abort_fallback():
                            return
                        mkt_resp = _place_market(capped_qty)
                        if _is_aborted(mkt_resp):
                            return
                        if _is_reconciled_flat(mkt_resp):
                            _post_execution(0.0)
                            return
                        fb_p = ref_price if ref_price > 0 else limit_p
                        fill_p = _emit_fill(mkt_resp, fb_p, capped_qty, is_maker=False)
                        _post_execution(fill_p if fill_p > 0.0 else fb_p)
                        return
                    break

                _notify_oid(order)

                order_id = str((order or {}).get("id") or "")
                init_status = str((order or {}).get("status") or "").lower()
                if init_status in ("closed", "filled") or not order_id:
                    _record_attempt("filled", capped_qty)
                    fill_p = _emit_fill(order, limit_p, capped_qty, is_maker=True)
                    _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    return

                deadline = time.monotonic() + max(0.0, maker_timeout_sec)
                remaining = capped_qty
                maker_avg = limit_p
                last_st = init_status
                while True:
                    if should_abort_fallback is not None and should_abort_fallback():
                        break
                    if hasattr(exchange, "fetch_order"):
                        try:
                            with _ex_lock():
                                info = exchange.fetch_order(order_id, order_symbol) or {}
                            last_st = str(info.get("status") or "").lower()
                            if info.get("remaining") is not None:
                                remaining = float(info["remaining"])
                            if info.get("filled") is not None:
                                maker_filled = float(info["filled"])
                            if info.get("average") or info.get("price"):
                                maker_avg = float(info.get("average") or info.get("price"))
                            fee_obj = info.get("fee")
                            if isinstance(fee_obj, dict) and fee_obj.get("cost") is not None:
                                maker_fee = float(fee_obj.get("cost") or 0.0)
                            if last_st in ("closed", "filled") or remaining <= 1e-6:
                                _record_attempt("filled", maker_filled)
                                fill_p = _emit_fill(info, limit_p, capped_qty, is_maker=True)
                                _post_execution(fill_p if fill_p > 0.0 else limit_p)
                                return
                            if last_st in ("canceled", "cancelled", "expired", "rejected"):
                                break
                        except Exception:  # noqa: BLE001
                            pass
                    now_m = time.monotonic()
                    if now_m >= deadline:
                        break
                    time.sleep(min(maker_poll_sec, deadline - now_m))

                # Unfilled after timeout -> cancel Maker limit order safely before market fallback
                already_terminal = last_st in ("canceled", "cancelled", "expired", "rejected")
                cancel_ok = already_terminal or not hasattr(exchange, "cancel_order")
                ambiguous_cancel = False
                if not already_terminal and hasattr(exchange, "cancel_order"):
                    try:
                        with _ex_lock():
                            exchange.cancel_order(order_id, order_symbol)
                        cancel_ok = True
                    except Exception as exc:  # noqa: BLE001
                        err_lower = str(exc).lower()
                        if any(
                            tok in err_lower
                            for tok in ("unknown order", "not found", "already closed", "canceled")
                        ):
                            # Cancel response ambiguous -> must verify real filled/remaining
                            cancel_ok = True
                            ambiguous_cancel = True

                post_fill_confirmed = False
                if hasattr(exchange, "fetch_order"):
                    try:
                        with _ex_lock():
                            info = exchange.fetch_order(order_id, order_symbol) or {}
                        last_st = str(info.get("status") or "").lower()
                        if info.get("remaining") is not None:
                            remaining = float(info["remaining"])
                        if info.get("filled") is not None:
                            maker_filled = float(info["filled"])
                        if info.get("average") or info.get("price"):
                            maker_avg = float(info.get("average") or info["price"])
                        fee_obj = info.get("fee")
                        if isinstance(fee_obj, dict) and fee_obj.get("cost") is not None:
                            maker_fee = float(fee_obj.get("cost") or 0.0)
                        post_fill_confirmed = True
                        if last_st in ("closed", "filled") or remaining <= 1e-6:
                            _record_attempt("filled", maker_filled)
                            fill_p = _emit_fill(info, limit_p, capped_qty, is_maker=True)
                            _post_execution(fill_p if fill_p > 0.0 else limit_p)
                            return
                    except Exception:  # noqa: BLE001
                        post_fill_confirmed = False

                if should_abort_fallback is not None and should_abort_fallback():
                    _record_attempt(
                        "partial_timeout" if maker_filled > 1e-8 else "unfilled_timeout",
                        maker_filled,
                    )
                    if maker_filled > 1e-8 and not maker_emitted:
                        _emit_maker_partial()
                    return

                terminal_closed = last_st in ("canceled", "cancelled", "expired", "rejected")
                if not post_fill_confirmed:
                    # Never market-fallback from stale (pre-cancel) fill data;
                    # preserve any already-confirmed partial maker fill before alerting.
                    if maker_filled > 1e-8 and not maker_emitted:
                        fill_p = _emit_maker_partial()
                        _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    sync_failed = True
                    _record_attempt("unconfirmed", maker_filled)
                    _report_err(
                        "限价单超时撤单后无法确认订单终态(UNCONFIRMED)，"
                        "已放弃市价补单，留待对账"
                    )
                    return
                if not cancel_ok and not terminal_closed:
                    if maker_filled > 1e-8 and not maker_emitted:
                        fill_p = _emit_maker_partial()
                        _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    sync_failed = True
                    _record_attempt("unconfirmed", maker_filled)
                    _report_err("限价单超时撤单失败，已跳过市价兜底防双倍开仓")
                    return
                if ambiguous_cancel and not terminal_closed:
                    if maker_filled > 1e-8 and not maker_emitted:
                        fill_p = _emit_maker_partial()
                        _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    sync_failed = True
                    _record_attempt("unconfirmed", maker_filled)
                    _report_err(
                        "撤单响应不明确且订单未确认终态(UNCONFIRMED)，"
                        "已放弃市价补单，留待对账"
                    )
                    return

                _record_attempt(
                    "partial_timeout" if maker_filled > 1e-8 else "unfilled_timeout",
                    maker_filled,
                )
                fb_qty = LiveStrategyEngine._format_order_qty(exchange, order_symbol, remaining)
                if fb_qty <= 1e-8:
                    if maker_filled > 1e-8:
                        fill_p = _emit_maker_partial()
                        _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    elif reduce_only:
                        _post_execution(0.0)
                    else:
                        sync_failed = True
                        _report_err("限价单超时且剩余可补数量低于交易所精度要求")
                    return

                fb_p = limit_p if limit_p > 0 else ref_price
                fb_min_notional = LiveStrategyEngine._exchange_min_notional(
                    exchange,
                    order_symbol,
                    default_min=5.25,
                    price=fb_p,
                    include_min_amount_buffer=False,
                )
                if not reduce_only and fb_p > 0.0 and (fb_qty * fb_p) < fb_min_notional:
                    if maker_filled > 1e-8:
                        fill_p = _emit_maker_partial()
                        _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    else:
                        sync_failed = True
                        if on_exec_fail is not None and not fail_handled["done"]:
                            fail_handled["done"] = True
                            try:
                                on_exec_fail()
                            except Exception:  # noqa: BLE001
                                pass
                    return

                mkt_resp = _place_market(fb_qty)
                if _is_aborted(mkt_resp):
                    if maker_filled > 1e-8 and not maker_emitted:
                        _emit_maker_partial()
                    return
                if _is_reconciled_flat(mkt_resp):
                    if maker_filled > 1e-8 and not maker_emitted:
                        fill_p = _emit_maker_partial()
                        _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    else:
                        _post_execution(0.0)
                    return
                fb_p = limit_p if limit_p > 0 else ref_price
                mkt_avg, mkt_filled, mkt_fee, mkt_id = _extract_fill_fields(mkt_resp, fb_p, fb_qty)
                tot_filled = maker_filled + mkt_filled
                if maker_filled > 1e-8 and mkt_filled > 1e-8 and tot_filled > 0.0:
                    blend_avg = (maker_filled * maker_avg + mkt_filled * mkt_avg) / tot_filled
                    combined_resp = {
                        "id": mkt_id or order_id,
                        "average": blend_avg,
                        "filled": tot_filled,
                        "fee": {"cost": maker_fee + mkt_fee},
                    }
                    fill_p = _emit_fill(combined_resp, fb_p, capped_qty, is_maker=False)
                elif maker_filled > 1e-8:
                    fill_p = _emit_maker_partial()
                else:
                    fill_p = _emit_fill(mkt_resp, fb_p, capped_qty, is_maker=False)
                _post_execution(fill_p if fill_p > 0.0 else fb_p)
            except Exception as exc:  # noqa: BLE001
                if maker_filled > 1e-8 and not maker_emitted:
                    fill_p = _emit_maker_partial()
                    _post_execution(fill_p if fill_p > 0.0 else limit_p)
                sync_failed = True
                _report_err(str(exc))
            finally:
                if on_complete is not None:
                    try:
                        on_complete()
                    except Exception:  # noqa: BLE001
                        pass

        if sync_exec:
            _execute()
            return "FAILED" if sync_failed else "FILLED"
        threading.Thread(target=_execute, daemon=True).start()
        return "FILLED"
