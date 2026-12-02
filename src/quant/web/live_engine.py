"""Real-time tick-by-tick market-tracking & Testnet execution engine for the web dashboard."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Literal

import ccxt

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
    # ema-cross-btc anti-churn state (semantics in _eval_ema_cross)
    ema_state: int = 0  # current confirmed streak: +1 bull, -1 bear, 0 none
    ema_since_mono: float = 0.0  # when the current streak began
    ema_fired: bool = False  # this streak already produced its one entry/flip
    ema_block_until_mono: float = 0.0  # stop-out re-entry block expiry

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
        self.use_maker_orders: bool = True
        self.hard_stop_enabled: bool = True
        self.order_qty_scale: float = 1.0
        self.risk_halted: bool = False
        self.maker_fills_count: int = 0
        self.taker_fills_count: int = 0
        self._on_trade_callback: Callable[[LiveLogRecord], None] | None = None
        self._on_order_error_callback: Callable[[str], None] | None = None
        self._on_maker_attempt_callback: Callable[[dict], None] | None = None
        self._exchange_io_lock: threading.Lock | None = None
        self.last_order_error: str | None = None
        self._last_stop_reconcile_ts: float = 0.0
        self.market_type: Literal["spot", "future"] = "future"
        self.leverage: int = 3
        self._fee_rate: float = 0.0005  # 0.05% Binance USDT-M VIP0 taker fee
        self._maker_fee_rate: float = 0.0002  # 0.02% Binance USDT-M VIP0 maker fee
        self._maker_blended_fee_rate: float = 0.000275  # 75% Maker + 25% Taker fallback
        # Retry accounting for queued carry spot closes (symbol -> consecutive fails)
        self._pending_spot_close_fails: dict[str, int] = {}
        self._strategies: list[RuntimeStrategy] = self._build_default_strategies()

    def set_exchange_io_lock(self, lock: threading.Lock | None) -> None:
        self._exchange_io_lock = lock

    def set_order_error_callback(self, cb: Callable[[str], None] | None) -> None:
        self._on_order_error_callback = cb

    def set_maker_attempt_callback(self, cb: Callable[[dict], None] | None) -> None:
        self._on_maker_attempt_callback = cb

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

    def _guarded_fill(
        self, rollback: Callable[[], None] | None
    ) -> tuple[Callable[[ExchangeFill], bool], Callable[[], None]]:
        """Pair on_fill with an async-failure rollback: roll back pre-booked state
        only when the exchange order failed with ZERO confirmed fills (ghost fix)."""
        seen = {"filled": False}

        def _on_fill(fill: ExchangeFill) -> bool:
            seen["filled"] = True
            return self.apply_exchange_fill(fill)

        def _on_exec_fail() -> None:
            if seen["filled"] or rollback is None:
                return
            try:
                rollback()
            except Exception:  # noqa: BLE001
                pass

        return _on_fill, _on_exec_fail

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

    def _flag_carry_spot_failed(self, s: RuntimeStrategy, symbol: str) -> None:
        """Carry-open spot leg failed: the hedge does not exist; keep perp-only truth."""
        if s.carry_spot_leg and s.pos_symbol == symbol:
            s.carry_spot_leg = False

    def _handle_order_error(self, symbol: str, side: str, reason: str) -> None:
        msg = f"{side} {symbol} 下单异常: {reason}"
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
                allocated_capital=200.0,
                allocation_pct=2.0,
            ),
            RuntimeStrategy(
                id="mr-sol",
                name="SOL 布林带+RSI 极速反转",
                strategy_type="Mean Reversion",
                tier="neutral",
                symbol="SOL/USDT",
                status="paused",
                allocated_capital=200.0,
                allocation_pct=2.0,
            ),
            RuntimeStrategy(
                id="pairs-eth-btc",
                name="ETH/BTC 实时协整套利",
                strategy_type="Pairs Z-Score",
                tier="neutral",
                symbol="ETH/BTC",
                status="paused",
                allocated_capital=200.0,
                allocation_pct=2.0,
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
        ]

    def reset(self, clear_ticks: bool = False) -> None:
        with self._lock:
            if clear_ticks:
                for dq in self._ticks.values():
                    dq.clear()
            self._logs.clear()
            self._pending_spot_close_fails.clear()
            self._strategies = self._build_default_strategies()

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

    def toggle_strategy(
        self,
        strategy_id: str,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> RuntimeStrategy | None:
        with self._lock:
            can_send = exchange is not None and is_sandbox and self.testnet_order_enabled
            for s in self._strategies:
                if s.id == strategy_id:
                    if s.status == "running":
                        # Close open position(s) cleanly at current market price when pausing
                        if s.pro_legs:
                            self._close_all_pro_legs_locked(s, prices, exchange, can_send)
                        elif s.id == "funding-btc" and s.pos_side != 0:
                            self._close_funding_carry_locked(s, prices, exchange, can_send)
                        elif s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                            self._close_position_locked(s, prices[s.pos_symbol], exchange, can_send)
                        s.status = "paused"
                    else:
                        s.status = "running"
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

    def set_all_aggressive(
        self,
        running: bool,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
    ) -> None:
        with self._lock:
            can_send = exchange is not None and is_sandbox and self.testnet_order_enabled
            for s in self._strategies:
                if s.tier != "aggressive":
                    continue
                if not running:
                    if s.pro_legs:
                        self._close_all_pro_legs_locked(s, prices, exchange, can_send)
                    elif s.id == "funding-btc" and s.pos_side != 0:
                        self._close_funding_carry_locked(s, prices, exchange, can_send)
                    elif s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                        self._close_position_locked(s, prices[s.pos_symbol], exchange, can_send)
                if running and s.allocation_pct <= 0.0:
                    continue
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
            can_send = exchange is not None and is_sandbox and self.testnet_order_enabled
            for s in self._strategies:
                if not running:
                    if s.pro_legs:
                        self._close_all_pro_legs_locked(s, prices, exchange, can_send)
                    elif s.id == "funding-btc" and s.pos_side != 0:
                        self._close_funding_carry_locked(s, prices, exchange, can_send)
                    elif s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                        self._close_position_locked(s, prices[s.pos_symbol], exchange, can_send)
                if running and s.allocation_pct <= 0.0:
                    continue
                s.status = "running" if running else "paused"
                s.last_updated = _now_hms()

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
            can_send = exchange is not None and is_sandbox and self.testnet_order_enabled
            for s in self._strategies:
                if s.pro_legs:
                    self._close_all_pro_legs_locked(s, prices, exchange, can_send)
                    closed += 1
                elif s.id == "funding-btc" and s.pos_side != 0:
                    self._close_funding_carry_locked(s, prices, exchange, can_send)
                    closed += 1
                elif s.pos_side != 0 and s.pos_symbol and s.pos_symbol in prices:
                    self._close_position_locked(s, prices[s.pos_symbol], exchange, can_send)
                    closed += 1
                s.last_updated = _now_hms()
        return closed

    def sync_capital_pool(self, available_capital: float) -> None:
        """Sync paused or flat strategies with available funds; keep active positions frozen."""
        base_avail = max(0.0, float(available_capital))
        with self._lock:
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
    ) -> RuntimeStrategy | None:
        """Allocate funds for a paused strategy, auto-reclaiming from other paused strategies."""
        with self._lock:
            target = next((s for s in self._strategies if s.id == strategy_id), None)
            if target is None:
                return None
            if target.status == "running":
                raise ValueError("策略运行中，分配资金已冻结，请先暂停平仓后再调整")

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

    def _record_log_locked(self, rec: LiveLogRecord) -> None:
        self._logs.appendleft(rec)
        cb = self._on_trade_callback
        if cb is not None:
            try:
                cb(rec)
            except Exception:  # noqa: BLE001
                pass

    def apply_exchange_fill(self, fill: ExchangeFill) -> bool:
        """Backfill real exchange avg fill price, fee, and slippage onto strategy ledger."""
        with self._lock:
            target_rec: LiveLogRecord | None = None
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

            if fill.is_maker:
                self.maker_fills_count += 1
            else:
                self.taker_fills_count += 1

            old_fee = float(target_rec.fee)
            old_price = float(target_rec.price)
            fill_notional = max(0.0, float(fill.filled_qty) * float(fill.avg_price))
            if fill.fee_usdt > 0.0 and fill_notional > 0.0 and target_rec.notional_usdt > 0.0:
                scale = target_rec.notional_usdt / fill_notional
                new_fee = float(fill.fee_usdt) * scale
            elif fill.fee_usdt > 0.0:
                new_fee = float(fill.fee_usdt)
            else:
                rate = self._maker_fee_rate if fill.is_maker else self._fee_rate
                new_fee = target_rec.notional_usdt * rate

            strat = next(
                (st for st in self._strategies if st.id == target_rec.strategy_id), None
            )
            if strat is not None:
                strat.fees_paid = max(0.0, strat.fees_paid - old_fee + new_fee)
                if fill.avg_price > 0.0:
                    if (
                        old_price > 0.0
                        and target_rec.realized_pnl is not None
                        and target_rec.qty > 0.0
                    ):
                        if target_rec.side == "SELL":
                            pnl_adj = (float(fill.avg_price) - old_price) * float(target_rec.qty)
                        else:
                            pnl_adj = (old_price - float(fill.avg_price)) * float(target_rec.qty)
                        strat.realized_pnl += pnl_adj
                        target_rec.realized_pnl = round(
                            float(target_rec.realized_pnl) + pnl_adj + (old_fee - new_fee), 2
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
                            strat.entry_price = float(fill.avg_price)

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
            if target_rec.notional_usdt > 0.0:
                target_rec.fee_rate_pct = round(
                    (new_fee / target_rec.notional_usdt) * 100.0, 4
                )
            target_rec.order_type = "LIMIT (Maker-Fill)" if fill.is_maker else "MARKET (Taker-Fill)"
            target_rec.fill_confirmed = True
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
        """Re-place missing protective hard-stops for the multi-leg trend strategies.

        A hard-stop placement that failed earlier (e.g. -4045 max-stop-order limit)
        would otherwise leave a leg unhedged until the next rebalance. This periodic
        pass re-checks each leg's symbol for a matching tagged stop and re-places it.
        On -4045 (per-symbol algo-order cap) it force-closes the leg instead, since
        it cannot be hedged.
        """
        if not can_send or not self.hard_stop_enabled or exchange is None:
            return
        now = time.monotonic()
        for s in self._strategies:
            if s.status != "running" or s.allocated_capital <= 0:
                continue
            if s.id not in ("futures-pro-v4", "fusion-pro"):
                continue
            legs = getattr(s, "pro_legs", None) or {}
            if not legs:
                continue
            tag = self._stop_tag_for(s.id)
            for sym, (qty, entry_p) in list(legs.items()):
                if abs(qty) < 1e-8 or entry_p <= 0.0:
                    continue
                # pro_legs keys are base symbols ("ETH/USDT"); the exchange order
                # needs the futures market id ("ETH/USDT:USDT").
                fut_sym = f"{sym}:USDT" if self.market_type == "future" and ":" not in sym else sym
                if self._has_protective_stop(exchange, fut_sym, tag):
                    continue
                entry_side = "sell" if qty < 0 else "buy"
                close_side = "buy" if qty < 0 else "sell"

                def _on_stop_err(reason: str, _s: str = sym, _c: str = close_side) -> None:
                    # The software-side hard stop (HARD_STOP_PCT) is now the primary
                    # protection; the exchange stop is best-effort, so its -4045
                    # failures must not spam the notification bot every 3 minutes.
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
                if result == "failed:4045":
                    # Cannot hedge this leg (per-symbol stop-order cap reached):
                    # close it immediately with a reduce-only market order and block
                    # instant re-entry for 15 min.
                    self._close_single_pro_leg_locked(
                        s,
                        sym,
                        prices,
                        exchange,
                        can_send,
                        note=f"止损单超限(-4045)，已市价全平 {sym}",
                    )
                    s.pro_stop_cooldowns[sym] = (-1 if qty < 0 else 1, now + 900.0)

    def on_market_tick(
        self,
        prices: dict[str, float],
        changes_24h: dict[str, float],
        funding_rates_pct: dict[str, float] | None = None,
        futures_pro_targets: dict[str, float] | None = None,
        fusion_targets: dict[str, float] | None = None,
        whale_signals: dict[str, WhaleSignal] | None = None,
        micro_closes_1m: dict[str, list[float]] | None = None,
        exchange: ccxt.Exchange | None = None,
        is_sandbox: bool = False,
        funding_bucket: int | None = None,
    ) -> None:
        """Ingest latest 1s market prices, update all live signals, and execute active trades."""
        with self._lock:
            for sym, p in prices.items():
                if sym in self._ticks and p > 0:
                    self._ticks[sym].append(float(p))

            can_send_testnet_order = (
                exchange is not None and is_sandbox and self.testnet_order_enabled
            )

            # 0. Close spot legs orphaned by a reconciled carry perp leg (fix: carry
            #    spot residue after funding-btc perp wipeout).
            if can_send_testnet_order:
                for s in self._strategies:
                    if s.pending_spot_closes:
                        self._flush_pending_spot_closes_locked(
                            s, prices, exchange, can_send_testnet_order
                        )

            # 1. Pre-tick MTM unrealized PnL update
            for s in self._strategies:
                self._sync_position_summary(s, prices)

            # 2. Evaluate each strategy's live market-tracking logic
            for s in self._strategies:
                s.last_updated = _now_hms()
                if s.id == "futures-pro-v4":
                    self._eval_futures_pro(
                        s, prices, futures_pro_targets or {}, exchange, can_send_testnet_order,
                        label="V5稳健档",
                    )
                elif s.id == "fusion-pro":
                    self._eval_futures_pro(
                        s, prices, fusion_targets or {}, exchange, can_send_testnet_order,
                        label="Fusion V1",
                    )
                elif s.id == "whale-flow-pro":
                    self._eval_whale_flow(
                        s,
                        prices,
                        whale_signals or {},
                        changes_24h,
                        exchange,
                        can_send_testnet_order,
                    )
                elif s.id == "leader-rotation":
                    self._eval_leader_rotation(
                        s, prices, changes_24h, exchange, can_send_testnet_order
                    )
                elif s.id == "ema-cross-btc":
                    self._eval_ema_cross(
                        s,
                        "BTC/USDT",
                        prices,
                        exchange,
                        can_send_testnet_order,
                        clock_closes=(micro_closes_1m or {}).get("BTC/USDT"),
                    )
                elif s.id == "breakout-sol":
                    self._eval_breakout(
                        s, "SOL/USDT", prices, window=24, roc_min=0.0030, trail_pct=0.0055,
                        exchange=exchange, send_order=can_send_testnet_order,
                    )
                elif s.id == "breakout-btc":
                    self._eval_breakout(
                        s, "BTC/USDT", prices, window=24, roc_min=0.0025, trail_pct=0.0045,
                        exchange=exchange, send_order=can_send_testnet_order,
                    )
                elif s.id == "grid-eth":
                    self._eval_trailing_grid(
                        s, "ETH/USDT", prices, exchange, can_send_testnet_order
                    )
                elif s.id == "mr-sol":
                    self._eval_mean_reversion(
                        s, "SOL/USDT", prices, exchange, can_send_testnet_order
                    )
                elif s.id == "pairs-eth-btc":
                    self._eval_pairs(s, prices, exchange, can_send_testnet_order)
                elif s.id == "funding-btc":
                    self._eval_funding_carry(
                        s,
                        prices,
                        funding_rates_pct or {},
                        exchange,
                        can_send_testnet_order,
                        funding_bucket=funding_bucket,
                    )
                bucket = (
                    funding_bucket if funding_bucket is not None else int(time.time() // 28800)
                )
                self._settle_perp_funding_locked(s, prices, funding_rates_pct or {}, bucket)
                # Refresh summary immediately if this tick opened/closed a trade
                self._sync_position_summary(s, prices)

            # 3. Self-heal protective stops: re-place any missing hard-stop orders
            #    (e.g. after a -4045 max-stop-order failure) on a slow cadence so a
            #    leg never runs unhedged until the next rebalance.
            if can_send_testnet_order:
                now_mono = time.monotonic()
                if now_mono - self._last_stop_reconcile_ts >= STOP_RECONCILE_INTERVAL_SEC:
                    self._last_stop_reconcile_ts = now_mono
                    self._reconcile_stop_orders_locked(exchange, can_send_testnet_order, prices)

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
                    funding_pnl += -(signed_qty * cur_p) * rate * periods
        elif s.pos_symbol and s.pos_qty > 0:
            cur_p = prices.get(s.pos_symbol, s.entry_price)
            if cur_p > 0:
                rate = float(funding_rates_pct.get(s.pos_symbol, 0.01)) / 100.0
                funding_pnl += -(s.pos_side * s.pos_qty * cur_p) * rate * periods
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
            s.unrealized_pnl = 0.0
            s.position_summary = (
                f"Delta中性套利: 多现货/空永续 {coin} (${notional:,.0f}) · "
                f"累计收息 {s.funding_income_total:+.2f} USDT"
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

    def _eval_futures_pro(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        targets: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
        label: str = "V5稳健档",
    ) -> None:
        """Execute multi-coin target weights (FuturesPro V5 / Fusion V1) with Maker Post-Only."""
        if not targets:
            s.signal_summary = f"{label}(正在同步 1h/6h/8h 永续矩阵...)"
            return

        long_items = sorted(
            ((k, v) for k, v in targets.items() if v > 0.05),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        short_items = sorted(
            ((k, v) for k, v in targets.items() if v < -0.05),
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
        mode_tag = "PostOnly优先" if self.use_maker_orders else "市价Taker"
        halt_prefix = "[⛔风控熔断停开新仓] " if self.risk_halted else ""
        s.signal_summary = (
            f"{halt_prefix}{label}({mode_tag} · 目标杠杆 {gross:.2f}x) | "
            f"多: {long_str} | 空: {short_str}"
        )

        if s.status != "running" or s.allocated_capital <= 0:
            return

        now = time.monotonic()

        # Software-side protective stop (runs every tick, before the 300s rebalance
        # throttle): force-close a leg whose price has crossed the 18% hard-stop
        # level. Exchange STOP_MARKET orders hit -4045 algo-order caps in demo
        # trading, so this is the reliable fallback that keeps every leg hedged.
        stopped_dirs: dict[str, int] = {}
        if send_order and s.pro_legs:
            for sym, (qty, entry_p) in list(s.pro_legs.items()):
                if abs(qty) <= 1e-8 or entry_p <= 0:
                    continue
                cur_p = prices.get(sym, 0.0)
                if cur_p <= 0:
                    continue
                hit = (qty < 0 and cur_p >= entry_p * (1.0 + HARD_STOP_PCT)) or (
                    qty > 0 and cur_p <= entry_p * (1.0 - HARD_STOP_PCT)
                )
                if hit:
                    targets[sym] = 0.0
                    stopped_dirs[sym] = -1 if qty < 0 else 1

        if s.pro_legs and (now - s.last_trade_mono) < 300.0 and not stopped_dirs:
            return

        rebalanced = False
        fee_rate = self._maker_blended_fee_rate if self.use_maker_orders else self._fee_rate
        order_style: Literal["market", "maker_post_only"] = (
            "maker_post_only" if self.use_maker_orders else "market"
        )
        order_type_lbl = "LIMIT (Post-Only)" if self.use_maker_orders else "MARKET"

        for sym, target_w in targets.items():
            cur_p = prices.get(sym, 0.0)
            if cur_p <= 0:
                continue
            slip_bps = (
                self._estimate_maker_slip_bps(sym)
                if self.use_maker_orders
                else self._estimate_slip_bps(sym)
            )
            slip_ratio = slip_bps / 10_000.0
            target_notional = s.allocated_capital * target_w
            cur_qty, cur_entry = s.pro_legs.get(sym, (0.0, 0.0))
            cur_notional = cur_qty * cur_p
            delta_notional = target_notional - cur_notional

            # Allow initial entry >= 5% weight; keep 6% hysteresis on existing rebalances
            is_initial_entry = abs(cur_qty) <= 1e-8 and abs(target_w) >= 0.05
            is_exit = abs(target_w) < 0.03 and abs(cur_qty) > 1e-8
            is_flip = (target_w * cur_qty) < 0
            if (
                not is_initial_entry
                and not is_exit
                and not is_flip
                and abs(delta_notional) < s.allocated_capital * 0.06
            ):
                continue
            if self.risk_halted and not is_exit:
                continue

            # Prevent instant re-entry right after exchange hard-stop / reconcile wipeout
            cd = s.pro_stop_cooldowns.get(sym)
            if cd is not None:
                stopped_dir, expiry_ts = cd
                want_dir = 1 if target_w > 0 else (-1 if target_w < 0 else 0)
                if (
                    now >= expiry_ts
                    or want_dir == 0
                    or want_dir != stopped_dir
                    or abs(target_w) < 0.03
                ):
                    s.pro_stop_cooldowns.pop(sym, None)
                elif is_initial_entry:
                    continue

            side_str: Literal["BUY", "SELL"] = "BUY" if delta_notional > 0 else "SELL"
            exec_p = (
                cur_p * (1.0 + slip_ratio) if side_str == "BUY" else cur_p * (1.0 - slip_ratio)
            )
            trade_qty = abs(delta_notional) / exec_p
            if trade_qty * exec_p < 5.0:
                continue
            if not is_exit and not self._passes_live_entry_limits(
                exchange, send_order, sym, trade_qty, exec_p
            ):
                continue

            fee = (trade_qty * exec_p) * fee_rate
            slip_usd = (trade_qty * exec_p) * slip_ratio
            realized: float | None = None

            # Update leg inventory & realized PnL
            signed_delta = trade_qty if side_str == "BUY" else -trade_qty
            is_reduce_only = (
                abs(cur_qty) > 1e-8
                and (cur_qty * signed_delta) < 0
                and abs(signed_delta) <= abs(cur_qty) + 1e-8
            )
            new_qty = cur_qty + signed_delta
            pnl_added = 0.0
            leg_existed = sym in s.pro_legs
            if abs(cur_qty) > 1e-8 and (cur_qty * signed_delta) < 0:
                closed_qty = min(abs(cur_qty), abs(signed_delta))
                pnl_dir = 1.0 if cur_qty > 0 else -1.0
                gross_pnl = pnl_dir * closed_qty * (exec_p - cur_entry)
                s.realized_pnl += gross_pnl
                pnl_added = gross_pnl
                realized = round(gross_pnl - fee, 2)

            if abs(new_qty) * exec_p < DUST_NOTIONAL_USD:
                s.pro_legs.pop(sym, None)
            elif abs(cur_qty) <= 1e-8 or (cur_qty * new_qty) < 0:
                s.pro_legs[sym] = (new_qty, exec_p)
            elif (cur_qty * signed_delta) > 0:
                avg_p = (abs(cur_qty) * cur_entry + abs(signed_delta) * exec_p) / abs(new_qty)
                s.pro_legs[sym] = (new_qty, avg_p)
            else:
                s.pro_legs[sym] = (new_qty, cur_entry)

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
            ) -> None:
                with self._lock:
                    if _existed:
                        _s.pro_legs[_sym] = (_qty, _ep)
                    else:
                        _s.pro_legs.pop(_sym, None)
                    _s.realized_pnl -= _pnl
                    _s.fees_paid = max(0.0, _s.fees_paid - _fee)
                    _s.trades_count = max(0, _s.trades_count - 1)

            on_fill_cb, on_fail_cb = self._guarded_fill(_rollback_leg)

            eff_lev = self.leverage if self.market_type == "future" else 1
            is_flat_after = abs(new_qty) * exec_p < DUST_NOTIONAL_USD
            hard_sl = HARD_STOP_PCT if (self.hard_stop_enabled and not is_flat_after) else 0.0
            post_side: Literal["BUY", "SELL"] = "BUY" if new_qty > 0 else "SELL"
            post_qty = abs(new_qty)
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
                stop_loss_pct=hard_sl,
                cancel_stop_orders=is_flat_after,
                order_qty_scale=self.order_qty_scale,
                on_fill=on_fill_cb,
                reduce_only=is_reduce_only,
                stop_position_side=post_side,
                stop_position_qty=post_qty,
                exchange_lock=self._exchange_io_lock,
                on_order_error=self._handle_order_error,
                on_notice=self._push_notice,
                on_exec_fail=on_fail_cb,
                on_alert=self._handle_stop_alert,
                on_maker_attempt=self._forward_maker_attempt,
                stop_order_tag=self._stop_tag_for(s.id),
            )
            self._record_log_locked(
                LiveLogRecord(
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
                )
            )

        if rebalanced:
            s.last_trade_mono = now

        # Apply the software-stop cooldown AFTER the rebalance (the cooldown check
        # clears when the target is zero, so setting it before would be a no-op).
        for sym, d in stopped_dirs.items():
            s.pro_stop_cooldowns[sym] = (d, now + 900.0)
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
        ) -> None:
            with self._lock:
                _s.pro_legs[_sym] = (_qty, _ep)
                _s.realized_pnl -= _pnl
                _s.fees_paid = max(0.0, _s.fees_paid - _fee)
                _s.trades_count = max(0, _s.trades_count - 1)

        on_fill_cb, on_fail_cb = self._guarded_fill(_rollback_close)
        eff_lev = self.leverage if self.market_type == "future" else 1
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            sym,
            side_str,
            abs(signed_qty),
            self.market_type,
            eff_lev,
            cancel_stop_orders=True,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_cb,
            reduce_only=True,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_exec_fail=on_fail_cb,
            stop_order_tag=self._stop_tag_for(s.id),
        )
        self._record_log_locked(
            LiveLogRecord(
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
                realized_pnl=round(gross_pnl - fee, 2),
                order_type="MARKET",
                status=status,
            )
        )
        s.last_trade_mono = time.monotonic()
        if note:
            self._push_notice(note)

    def _close_all_pro_legs_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        for sym in list(s.pro_legs.keys()):
            self._close_single_pro_leg_locked(s, sym, prices, exchange, send_order)
        s.pro_legs.clear()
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

        Runs the dispatch synchronously so the FILLED status is trustworthy.
        NOTE: must avoid any engine method that re-acquires self._lock (called
        while the caller holds it, and the lock is not reentrant)."""
        fail_counts = self._pending_spot_close_fails
        for sym, qty in list(s.pending_spot_closes.items()):
            cur_p = prices.get(sym, 0.0)
            if cur_p <= 0.0 or qty <= 0.0:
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
                        fee=round(notional * 0.001, 4),
                        fee_rate_pct=0.1,
                        slippage_usdt=0.0,
                        slippage_bps=1.5,
                        realized_pnl=None,
                        order_type="MARKET (Carry-Spot-Close)",
                        status="FILLED",
                        fill_confirmed=True,
                    )
                )
            else:
                tries = fail_counts.get(sym, 0) + 1
                fail_counts[sym] = tries
                if tries >= 3:
                    s.pending_spot_closes.pop(sym, None)
                    fail_counts.pop(sym, None)
                    reason = "已放弃(3次失败)，转人工/对账处理"
                else:
                    reason = f"平仓失败(第{tries}次)，保留待下一tick重试"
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
                }
                for r in list(self._logs)[:50]
            ]
            return {
                "testnet_order_enabled": self.testnet_order_enabled,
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
                    s.allocation_pct = float(item.get("allocation_pct") or s.allocation_pct)
                    s.allocated_capital = float(
                        item.get("allocated_capital") or s.allocated_capital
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
                if event and cooldown_ok and block_ok:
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
            self._close_position_locked(s, cur, exchange, send_order)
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
            if slot < s.grid_last_slot:
                self._grid_step_trade_locked(s, symbol, "BUY", cur, exchange, send_order)
            elif slot > s.grid_last_slot and s.pos_qty > 0:
                self._grid_step_trade_locked(s, symbol, "SELL", cur, exchange, send_order)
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

        if s.status != "running":
            return

        now = time.monotonic()
        if s.pos_side == 0 and (now - s.last_trade_mono) >= 60.0:
            eth_p = prices["ETH/USDT"]
            if z <= -2.0:
                self._open_position_locked(s, "ETH/USDT", +1, eth_p, exchange, send_order)
            elif z >= 2.0:
                self._open_position_locked(s, "ETH/USDT", -1, eth_p, exchange, send_order)
        elif s.pos_side > 0 and (z >= -0.2 or z <= -3.8):
            self._close_position_locked(s, prices["ETH/USDT"], exchange, send_order)
        elif s.pos_side < 0 and (z <= 0.2 or z >= 3.8):
            self._close_position_locked(s, prices["ETH/USDT"], exchange, send_order)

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
                s.last_funding_bucket = bucket

            low_rate = cur_rate < 0.005
            can_rotate = (
                best_sym != cur_sym
                and (best_rate - cur_rate) >= 0.015
                and bucket > s.entry_funding_bucket
            )
            if low_rate or can_rotate:
                self._close_funding_carry_locked(s, prices, exchange, send_order)
                if can_rotate and best_rate >= 0.020 and prices.get(best_sym, 0.0) > 0:
                    self._open_funding_carry_locked(
                        s, best_sym, prices[best_sym], bucket, exchange, send_order
                    )
        else:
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
        fee_rate = 0.0012  # 2-leg Maker entry (VIP0 spot 0.10% + perp 0.02%)
        fee = notional * fee_rate
        now = time.monotonic()
        snap = self._snapshot_position(s)

        def _rb(_s: RuntimeStrategy = s, _snap: dict = snap) -> None:
            with self._lock:
                self._restore_position(_s, _snap)

        def _rb_spot_flag(_s: RuntimeStrategy = s, _sym: str = symbol) -> None:
            with self._lock:
                self._flag_carry_spot_failed(_s, _sym)

        on_fill_spot, on_fail_spot = self._guarded_fill(_rb_spot_flag)
        on_fill_perp, on_fail_perp = self._guarded_fill(_rb)

        s.pos_symbol = symbol
        s.pos_side = -1
        s.pos_qty = qty
        s.entry_price = exec_p
        s.peak_price = exec_p
        s.unrealized_pnl = 0.0
        s.carry_spot_leg = True
        s.fees_paid += fee
        s.trades_count += 1
        s.last_trade_mono = now
        s.entry_mono = now
        s.last_funding_bucket = bucket
        s.entry_funding_bucket = bucket

        # Delta-neutral cash-and-carry: open BOTH legs at matched notional so price
        # moves cancel out and only the 8h funding accrues. The spot leg requires a
        # spot-capable exchange client (e.g. Binance routing to the spot market).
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
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_spot,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_maker_attempt=self._forward_maker_attempt,
            on_exec_fail=on_fail_spot,
        )
        self._record_log_locked(
            LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="BUY",
                price=round(exec_p, 4),
                signal_price=round(price, 4),
                qty=round(qty, 5),
                notional_usdt=round(notional, 2),
                fee=0.0,
                fee_rate_pct=0.0,
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=None,
                order_type="LIMIT (Maker-Carry-Spot)",
                status=spot_status,
            )
        )
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            symbol,
            "SELL",
            qty,
            self.market_type,
            1,
            order_style="maker_post_only",
            ref_price=price,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_perp,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_maker_attempt=self._forward_maker_attempt,
            on_exec_fail=on_fail_perp,
            stop_order_tag=self._stop_tag_for(s.id),
        )
        self._record_log_locked(
            LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="SELL",
                price=round(exec_p, 4),
                signal_price=round(price, 4),
                qty=round(qty, 5),
                notional_usdt=round(notional, 2),
                fee=round(fee, 4),
                fee_rate_pct=round(fee_rate * 100.0, 3),
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=None,
                order_type="LIMIT (Maker-Carry)",
                status=status,
            )
        )

    def _close_funding_carry_locked(
        self,
        s: RuntimeStrategy,
        prices: dict[str, float],
        exchange: ccxt.Exchange | None,
        send_order: bool,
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
        fee_rate = 0.0012  # 2-leg Maker exit (VIP0 spot 0.10% + perp 0.02%)
        fee = notional * fee_rate
        qty_closed = s.pos_qty
        snap = self._snapshot_position(s)

        def _rb_perp(_s: RuntimeStrategy = s, _snap: dict = snap) -> None:
            with self._lock:
                self._restore_position(_s, _snap)

        def _rb_spot(_s: RuntimeStrategy = s, _sym: str = symbol, _q: float = qty_closed) -> None:
            with self._lock:
                _s.pending_spot_closes[_sym] = _q

        on_fill_spot, on_fail_spot = self._guarded_fill(_rb_spot)
        on_fill_perp, on_fail_perp = self._guarded_fill(_rb_perp)

        s.unrealized_pnl = 0.0
        s.fees_paid += fee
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

        # Close BOTH legs: sell the spot hedge and buy back the short perp.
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
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_spot,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_maker_attempt=self._forward_maker_attempt,
            on_exec_fail=on_fail_spot,
        )
        self._record_log_locked(
            LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="SELL",
                price=round(exec_p, 4),
                signal_price=round(cur_p, 4),
                qty=round(qty_closed, 5),
                notional_usdt=round(notional, 2),
                fee=0.0,
                fee_rate_pct=0.0,
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=None,
                order_type="LIMIT (Maker-Carry-Spot)",
                status=spot_status,
            )
        )
        status = self._dispatch_testnet_order(
            exchange,
            send_order,
            symbol,
            "BUY",
            qty_closed,
            self.market_type,
            1,
            order_style="maker_post_only",
            ref_price=cur_p,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_perp,
            reduce_only=True,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_maker_attempt=self._forward_maker_attempt,
            on_exec_fail=on_fail_perp,
            stop_order_tag=self._stop_tag_for(s.id),
        )
        self._record_log_locked(
            LiveLogRecord(
                timestamp=format_md_hms(),
                strategy_id=s.id,
                strategy_name=s.name,
                symbol=symbol,
                side="BUY",
                price=round(exec_p, 4),
                signal_price=round(cur_p, 4),
                qty=round(qty_closed, 5),
                notional_usdt=round(notional, 2),
                fee=round(fee, 4),
                fee_rate_pct=round(fee_rate * 100.0, 3),
                slippage_usdt=round(notional * slip_ratio, 4),
                slippage_bps=slip_bps,
                realized_pnl=round(-fee, 2),
                order_type="LIMIT (Maker-Carry)",
                status=status,
            )
        )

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
                if s.last_trade_mono > 0 and (now - s.last_trade_mono) < 45.0:
                    continue
                for sym in list(s.pro_legs.keys()):
                    if sym not in missing_set:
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
                    sym = s.pos_symbol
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
                    pnl = (
                        0.0
                        if s.id == "funding-btc"
                        else s.pos_side * qty_closed * (exec_p - s.entry_price)
                    )
                    side_lbl = "SELL" if s.pos_side > 0 else "BUY"
                    # The perp leg died on-exchange; the delta-neutral SPOT leg is still
                    # real. Queue it for closing through the dedicated flush channel,
                    # otherwise the carry strategy silently turns directional long.
                    if s.carry_spot_leg and qty_closed > 0:
                        s.pending_spot_closes[sym] = qty_closed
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
        fee = notional * self._fee_rate
        slippage_usdt = notional * slip_ratio
        now = time.monotonic()
        snap = self._snapshot_position(s)

        def _rb(_s: RuntimeStrategy = s, _snap: dict = snap) -> None:
            with self._lock:
                self._restore_position(_s, _snap)

        on_fill_cb, on_fail_cb = self._guarded_fill(_rb)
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

        side_str: Literal["BUY", "SELL"] = "BUY" if side_int > 0 else "SELL"
        hard_sl = 0.0
        if self.hard_stop_enabled:
            hard_sl = 0.015 if s.id == "whale-flow-pro" else 0.02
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
        )
        self._record_log_locked(
            LiveLogRecord(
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
            )
        )

    def _close_position_locked(
        self,
        s: RuntimeStrategy,
        price: float,
        exchange: ccxt.Exchange | None,
        send_order: bool,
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

        on_fill_cb, on_fail_cb = self._guarded_fill(_rb)
        s.realized_pnl += pnl
        s.unrealized_pnl = 0.0
        s.fees_paid += fee
        s.trades_count += 1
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
            cancel_stop_orders=True,
            order_qty_scale=self.order_qty_scale,
            on_fill=on_fill_cb,
            reduce_only=True,
            exchange_lock=self._exchange_io_lock,
            on_order_error=self._handle_order_error,
            on_notice=self._push_notice,
            on_exec_fail=on_fail_cb,
            stop_order_tag=self._stop_tag_for(s.id),
        )
        self._record_log_locked(
            LiveLogRecord(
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
                realized_pnl=round(pnl - fee, 2),
                order_type="MARKET",
                status=status,
            )
        )

    def _grid_step_trade_locked(
        self,
        s: RuntimeStrategy,
        symbol: str,
        side_str: Literal["BUY", "SELL"],
        price: float,
        exchange: ccxt.Exchange | None,
        send_order: bool,
    ) -> None:
        if self.risk_halted and side_str == "BUY":
            return
        slice_usd = s.allocated_capital / 10.0
        slip_bps = 0.5
        slip_ratio = slip_bps / 10_000.0
        exec_p = price * (1.0 + slip_ratio) if side_str == "BUY" else price * (1.0 - slip_ratio)
        qty = slice_usd / exec_p
        fee_rate = 0.0002  # Maker limit grid order
        fee = (qty * exec_p) * fee_rate
        realized: float | None = None

        if side_str == "BUY":
            if not self._passes_live_entry_limits(exchange, send_order, symbol, qty, exec_p):
                return
            # Inventory cap: never commit more than a fixed multiple of allocated
            # capital so a persistent downtrend cannot over-leverage the pool.
            current_cost = s.entry_price * s.pos_qty
            max_cost = s.allocated_capital * GRID_MAX_INVENTORY_MULT
            if current_cost + exec_p * qty > max_cost:
                return
            total_cost = current_cost + exec_p * qty
            prev_qty = s.pos_qty
            prev_entry = s.entry_price
            prev_side = s.pos_side
            prev_symbol = s.pos_symbol
            s.pos_qty += qty
            s.entry_price = total_cost / s.pos_qty
            s.pos_side = 1
            s.pos_symbol = symbol
        else:
            sell_qty = s.pos_qty if (s.pos_qty - qty) * exec_p < 5.0 else min(qty, s.pos_qty)
            if sell_qty <= 1e-8:
                return
            qty = sell_qty
            fee = (qty * exec_p) * fee_rate
            gross_pnl = qty * (exec_p - s.entry_price)
            s.realized_pnl += gross_pnl
            realized = round(gross_pnl - fee, 2)
            prev_qty = s.pos_qty
            prev_entry = s.entry_price
            prev_side = s.pos_side
            prev_symbol = s.pos_symbol
            s.pos_qty -= qty
            if s.pos_qty * exec_p < 1.0:
                s.pos_qty = 0.0
                s.pos_side = 0
                s.pos_symbol = None
                s.entry_price = 0.0

        def _rb_grid(
            _s: RuntimeStrategy = s,
            _q: float = prev_qty,
            _ep: float = prev_entry,
            _sd: int = prev_side,
            _sy: str | None = prev_symbol,
            _pnl: float = gross_pnl if realized is not None else 0.0,
            _fee: float = fee,
        ) -> None:
            with self._lock:
                _s.pos_qty = _q
                _s.entry_price = _ep
                _s.pos_side = _sd
                _s.pos_symbol = _sy
                _s.realized_pnl -= _pnl
                _s.fees_paid = max(0.0, _s.fees_paid - _fee)
                _s.trades_count = max(0, _s.trades_count - 1)

        on_fill_cb, on_fail_cb = self._guarded_fill(_rb_grid)
        notional = qty * exec_p
        s.fees_paid += fee
        s.trades_count += 1
        s.last_trade_mono = time.monotonic()
        eff_lev = self.leverage if self.market_type == "future" else 1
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
        )
        self._record_log_locked(
            LiveLogRecord(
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
            )
        )

    @staticmethod
    def _format_order_qty(exchange: object, order_symbol: str, raw_qty: float) -> float:
        val = max(0.0, float(raw_qty))
        if val <= 1e-8:
            return 0.0
        fmt_val: float | None = None
        if exchange is not None and hasattr(exchange, "amount_to_precision"):
            try:
                fmt_val = float(exchange.amount_to_precision(order_symbol, val))
            except Exception as exc:  # noqa: BLE001
                err = str(exc).lower()
                if any(
                    tok in err
                    for tok in (
                        "minimum",
                        "greater than",
                        "precision",
                        "below",
                        "too small",
                        "must be",
                    )
                ):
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
        exchange: object, order_symbol: str, default_min: float = 5.5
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
                    return max(base_floor, float(min_cost) * 1.05)
                except (TypeError, ValueError):
                    pass
        return base_floor

    def _passes_live_entry_limits(
        self,
        exchange: ccxt.Exchange | None,
        send_order: bool,
        symbol: str,
        qty: float,
        price: float,
    ) -> bool:
        """Check scaled precision and per-symbol min notional before opening on exchange."""
        if not send_order or exchange is None or self.order_qty_scale <= 0.0:
            return True
        order_sym = (
            f"{symbol}:USDT" if self.market_type == "future" and ":" not in symbol else symbol
        )
        fmt_scaled = self._format_order_qty(exchange, order_sym, qty * self.order_qty_scale)
        min_notional = self._exchange_min_notional(exchange, order_sym, default_min=5.5)
        return fmt_scaled > 1e-8 and (fmt_scaled * price) >= min_notional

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
    def _cancel_symbol_stop_orders(
        exchange: ccxt.Exchange,
        order_symbol: str,
        exchange_lock: threading.Lock | None = None,
        client_id_prefix: str = "",
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Cancel this strategy's STOP/STOP_MARKET orders on a futures symbol.

        When client_id_prefix is set, only orders whose clientOrderId carries the
        prefix are cancelled; untagged orders (manual/legacy) are still cancelled
        for compatibility, but orders tagged to ANOTHER strategy are left alone.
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
            except Exception:  # noqa: BLE001
                stop_price = round(raw_stop, 4)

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
                    client_id_prefix="",
                    on_error=None,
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
    ) -> Literal["FILLED", "SIMULATED", "FAILED"]:
        """Execute Sandbox/Testnet order with Maker Post-Only, hard stop & fill backfill."""
        if not send_order or exchange is None:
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
                return "SIMULATED"
            if on_order_error is not None:
                on_order_error(symbol, side, "下单数量过小或低于交易所精度要求")
            return "FAILED"

        stop_side_lower = (stop_position_side or side).lower()
        raw_stop_qty = stop_position_qty if stop_position_qty is not None else qty
        stop_qty = LiveStrategyEngine._format_order_qty(
            exchange, order_symbol, raw_stop_qty * scale
        )

        def _ex_lock():
            return exchange_lock if exchange_lock is not None else nullcontext()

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

        def _place_market(amt: float) -> object:
            nonlocal stops_canceled
            fmt_amt = LiveStrategyEngine._format_order_qty(exchange, order_symbol, amt)
            if fmt_amt <= 1e-6:
                return None
            if not (reduce_only and market_type == "future"):
                with _ex_lock():
                    return exchange.create_order(order_symbol, "market", side_lower, fmt_amt)
            try:
                with _ex_lock():
                    return exchange.create_order(
                        order_symbol, "market", side_lower, fmt_amt, None, {"reduceOnly": True}
                    )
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
                        return exchange.create_order(
                            order_symbol,
                            "market",
                            side_lower,
                            retry_qty,
                            None,
                            {"reduceOnly": True},
                        )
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
            try:
                if market_type == "future" and hasattr(exchange, "set_leverage"):
                    try:
                        with _ex_lock():
                            exchange.set_leverage(leverage, order_symbol)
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
                    if _is_reconciled_flat(mkt_resp):
                        _post_execution(0.0)
                        return
                    fill_p = _emit_fill(mkt_resp, ref_price, capped_qty, is_maker=False)
                    _post_execution(fill_p if fill_p > 0.0 else ref_price)
                    return

                limit_p = 0.0
                quote_obs: dict[str, float] = {}
                if hasattr(exchange, "fetch_order_book"):
                    try:
                        with _ex_lock():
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

                if limit_p <= 0.0 and ref_price > 0.0:
                    limit_p = ref_price * (0.9999 if side_lower == "buy" else 1.0001)

                if limit_p <= 0.0:
                    mkt_resp = _place_market(capped_qty)
                    if _is_reconciled_flat(mkt_resp):
                        _post_execution(0.0)
                        return
                    fill_p = _emit_fill(mkt_resp, ref_price, capped_qty, is_maker=False)
                    _post_execution(fill_p if fill_p > 0.0 else ref_price)
                    return

                if hasattr(exchange, "price_to_precision"):
                    try:
                        limit_p = float(exchange.price_to_precision(order_symbol, limit_p))
                    except Exception:  # noqa: BLE001
                        pass

                maker_params: dict[str, object] = (
                    {"timeInForce": "GTX"} if market_type == "future" else {"postOnly": True}
                )
                if reduce_only and market_type == "future":
                    maker_params["reduceOnly"] = True

                try:
                    with _ex_lock():
                        order = exchange.create_order(
                            order_symbol, "limit", side_lower, capped_qty, limit_p, maker_params
                        )
                except Exception:  # noqa: BLE001
                    _record_attempt("rejected", 0.0)
                    mkt_resp = _place_market(capped_qty)
                    if _is_reconciled_flat(mkt_resp):
                        _post_execution(0.0)
                        return
                    fb_p = ref_price if ref_price > 0 else limit_p
                    fill_p = _emit_fill(mkt_resp, fb_p, capped_qty, is_maker=False)
                    _post_execution(fill_p if fill_p > 0.0 else fb_p)
                    return

                order_id = str((order or {}).get("id") or "")
                init_status = str((order or {}).get("status") or "").lower()
                if init_status in ("closed", "filled") or not order_id:
                    _record_attempt("filled", capped_qty)
                    fill_p = _emit_fill(order, limit_p, capped_qty, is_maker=True)
                    _post_execution(fill_p if fill_p > 0.0 else limit_p)
                    return

                deadline = time.monotonic() + max(0.0, maker_timeout_sec)
                remaining = capped_qty
                maker_filled = 0.0
                maker_avg = limit_p
                maker_fee = 0.0
                last_st = init_status
                while True:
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
                        except Exception:  # noqa: BLE001
                            pass
                    now_m = time.monotonic()
                    if now_m >= deadline:
                        break
                    time.sleep(min(maker_poll_sec, deadline - now_m))

                # Unfilled after timeout -> cancel Maker limit order safely before market fallback
                cancel_ok = not hasattr(exchange, "cancel_order")
                ambiguous_cancel = False
                if hasattr(exchange, "cancel_order"):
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

                terminal_closed = last_st in ("canceled", "cancelled", "expired", "rejected")
                if not post_fill_confirmed:
                    # Never market-fallback from stale (pre-cancel) fill data.
                    sync_failed = True
                    _record_attempt("unconfirmed", maker_filled)
                    _report_err(
                        "限价单超时撤单后无法确认订单终态(UNCONFIRMED)，"
                        "已放弃市价补单，留待对账"
                    )
                    return
                if not cancel_ok and not terminal_closed:
                    sync_failed = True
                    _record_attempt("unconfirmed", maker_filled)
                    _report_err("限价单超时撤单失败，已跳过市价兜底防双倍开仓")
                    return
                if ambiguous_cancel and not terminal_closed:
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
                mkt_resp = _place_market(fb_qty)
                if _is_reconciled_flat(mkt_resp):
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
                else:
                    fill_p = _emit_fill(mkt_resp, fb_p, capped_qty, is_maker=False)
                _post_execution(fill_p if fill_p > 0.0 else fb_p)
            except Exception as exc:  # noqa: BLE001
                sync_failed = True
                _report_err(str(exc))

        if sync_exec:
            _execute()
            return "FAILED" if sync_failed else "FILLED"
        threading.Thread(target=_execute, daemon=True).start()
        return "FILLED"
