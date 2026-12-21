"""Market Anomaly Radar & Manual Position Bodyguard (Guard-Only Mode).

Modules:
1. Guard-Only Mode (`guard_only_mode`): global lock disabling strategy auto-orders
   and strategy reconcile repair so manual Binance positions are never overwritten.
2. Market Radar (`radar_*`): monitors 5m/15m price spikes, liquidation cascades,
   CVD / big-order flow surges, extreme funding near settlement, and custom price
   alerts with configurable per-symbol cooldowns.
3. Manual Position Bodyguard (`bodyguard_*`, configurable setting): tracks every
   live exchange position's entry price, unrealized PnL, and peak PnL. Defaults to
   alert-only (`bodyguard_auto_close=False`). When opted in (`bodyguard_auto_close=True`
   globally or per symbol), requests strictly `reduceOnly=True` market closes.
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from quant.web.timeutil import format_hms, now_epoch_ms

DEFAULT_WATCH_SYMBOLS: list[str] = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
]


def normalize_symbol(raw: str) -> str:
    """Normalize symbol strings like 'btc', 'BTCUSDT', 'btc/usdt:USDT' -> 'BTC/USDT'."""
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    if ":" in s:
        s = s.split(":", 1)[0]
    if "/" not in s:
        if s.endswith("USDT") and len(s) > 4:
            s = f"{s[:-4]}/USDT"
        else:
            s = f"{s}/USDT"
    return s


def _bar_val(bar: Any, key: str, default: float = 0.0) -> float:
    if isinstance(bar, dict):
        raw = bar.get(key, default)
    else:
        raw = getattr(bar, key, default)
    try:
        val = float(raw)
        return val if val == val else default  # noqa: PLR0124
    except (TypeError, ValueError):
        return default


def _pos_val(pos: Any, key: str, default: Any = None) -> Any:
    if isinstance(pos, dict):
        return pos.get(key, default)
    return getattr(pos, key, default)


class PriceAlertRule(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    symbol: str
    direction: Literal["above", "below"]
    target_price: float = Field(..., gt=0.0)
    note: str = Field(default="", max_length=120)
    one_shot: bool = True
    enabled: bool = True
    triggered_at: str = ""

    @field_validator("symbol", mode="before")
    @classmethod
    def _norm_sym(cls, v: object) -> str:
        norm = normalize_symbol(str(v or ""))
        if not norm or norm == "/USDT":
            raise ValueError("Invalid alert symbol")
        return norm


class PositionRuleOverride(BaseModel):
    hard_stop_loss_usd: float | None = Field(default=None, ge=0.0, le=100_000.0)
    hard_stop_loss_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    take_profit_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    trailing_activate_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    trailing_callback_pct: float | None = Field(default=None, ge=0.05, le=25.0)
    auto_close: bool | None = None


class RadarGuardConfig(BaseModel):
    # Module 1: global guard-only mode (default False for full backward compatibility)
    guard_only_mode: bool = False

    # Module 2: market anomaly radar
    radar_enabled: bool = True
    watch_symbols: list[str] = Field(default_factory=lambda: list(DEFAULT_WATCH_SYMBOLS))
    cooldown_sec: int = Field(default=900, ge=30, le=86_400)
    enable_spike_alert: bool = True
    spike_5m_pct: float = Field(default=1.5, ge=0.2, le=30.0)
    spike_15m_pct: float = Field(default=2.5, ge=0.3, le=50.0)
    enable_liq_alert: bool = True
    liq_5m_usd: float = Field(default=500_000.0, ge=10_000.0, le=500_000_000.0)
    enable_cvd_alert: bool = True
    cvd_big_flow_usd: float = Field(default=300_000.0, ge=10_000.0, le=500_000_000.0)
    enable_funding_alert: bool = True
    funding_abs_pct: float = Field(default=0.03, ge=0.005, le=1.0)
    funding_mins_window: float = Field(default=60.0, ge=5.0, le=480.0)
    price_alerts: list[PriceAlertRule] = Field(default_factory=list)

    # Module 3 (setting): manual position bodyguard (default alert-only)
    bodyguard_enabled: bool = True
    bodyguard_auto_close: bool = False
    hard_stop_loss_usd: float = Field(default=12.0, ge=0.0, le=100_000.0)
    hard_stop_loss_pct: float = Field(default=1.5, ge=0.0, le=50.0)
    take_profit_pct: float = Field(default=2.5, ge=0.0, le=100.0)
    trailing_activate_pct: float = Field(default=1.2, ge=0.0, le=50.0)
    trailing_callback_pct: float = Field(default=0.4, ge=0.05, le=25.0)
    daily_loss_limit_usd: float = Field(default=30.0, ge=0.0, le=100_000.0)
    position_overrides: dict[str, PositionRuleOverride] = Field(default_factory=dict)

    @field_validator("watch_symbols", mode="before")
    @classmethod
    def _norm_watch(cls, v: object) -> list[str]:
        if isinstance(v, str):
            raw_list = [p.strip() for p in v.replace("，", ",").split(",") if p.strip()]
        elif isinstance(v, (list, tuple, set)):
            raw_list = [str(p).strip() for p in v if str(p).strip()]
        else:
            return list(DEFAULT_WATCH_SYMBOLS)
        out: list[str] = []
        seen: set[str] = set()
        for item in raw_list:
            sym = normalize_symbol(item)
            if sym and sym != "/USDT" and sym not in seen:
                seen.add(sym)
                out.append(sym)
            if len(out) >= 20:
                break
        return out or list(DEFAULT_WATCH_SYMBOLS)

    @field_validator("position_overrides", mode="before")
    @classmethod
    def _norm_overrides(cls, v: object) -> dict[str, object]:
        if not isinstance(v, dict):
            return {}
        out: dict[str, object] = {}
        for k, val in v.items():
            sym = normalize_symbol(str(k))
            if sym and sym != "/USDT":
                out[sym] = val
        return out


class RadarEvent(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    ts_ms: int = Field(default_factory=now_epoch_ms)
    time: str = Field(default_factory=format_hms)
    symbol: str = ""
    category: str
    severity: Literal["info", "warn", "alert"] = "info"
    title: str
    detail: str
    notified: bool = False


class GuardedPositionStatus(BaseModel):
    symbol: str
    side: Literal["LONG", "SHORT"]
    contracts: float
    leverage: int = 1
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    pnl_pct: float
    peak_pnl_pct: float
    peak_unrealized_pnl: float
    trailing_armed: bool = False
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    trailing_stop_price: float | None = None
    dist_to_stop_pct: float | None = None
    dist_to_tp_pct: float | None = None
    auto_close_effective: bool = False
    status: str = "monitoring"
    last_trigger_reason: str = ""
    opened_at: str = ""
    override: PositionRuleOverride | None = None


@dataclass
class _TrackedPos:
    side: Literal["LONG", "SHORT"]
    entry_price: float
    peak_pnl_pct: float
    peak_unrealized_pnl: float
    opened_at: str
    last_trigger_reason: str = ""
    last_close_attempt_mono: float = -1e9


class RadarGuardEngine:
    """Thread-safe evaluator for market anomaly alerts and manual position bodyguard."""

    def __init__(self, config: RadarGuardConfig | None = None) -> None:
        self._lock = threading.RLock()
        self._config: RadarGuardConfig = config or RadarGuardConfig()
        self._events: deque[RadarEvent] = deque(maxlen=120)
        self._cooldowns: dict[str, float] = {}
        self._price_history: dict[str, deque[tuple[float, float]]] = {}
        self._tracked_positions: dict[str, _TrackedPos] = {}
        self._last_guarded: list[GuardedPositionStatus] = []
        self._daily_loss_alert_day: str = ""

    def get_config(self) -> RadarGuardConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def update_config(self, cfg: RadarGuardConfig | dict[str, object]) -> RadarGuardConfig:
        validated = (
            cfg.model_copy(deep=True)
            if isinstance(cfg, RadarGuardConfig)
            else RadarGuardConfig.model_validate(cfg)
        )
        with self._lock:
            self._config = validated
            return self._config.model_copy(deep=True)

    def add_price_alert(self, rule: PriceAlertRule) -> list[PriceAlertRule]:
        with self._lock:
            alerts = [a for a in self._config.price_alerts if a.id != rule.id]
            alerts.append(rule)
            self._config.price_alerts = alerts
            return [a.model_copy(deep=True) for a in self._config.price_alerts]

    def delete_price_alert(self, rule_id: str) -> bool:
        with self._lock:
            before = len(self._config.price_alerts)
            self._config.price_alerts = [
                a for a in self._config.price_alerts if a.id != rule_id
            ]
            self._cooldowns.pop(f"price_alert:{rule_id}", None)
            return len(self._config.price_alerts) < before

    def set_position_override(
        self, symbol: str, override: PositionRuleOverride | None
    ) -> dict[str, PositionRuleOverride]:
        sym = normalize_symbol(symbol)
        with self._lock:
            overrides = dict(self._config.position_overrides)
            if override is None or (
                override.hard_stop_loss_usd is None
                and override.hard_stop_loss_pct is None
                and override.take_profit_pct is None
                and override.trailing_activate_pct is None
                and override.trailing_callback_pct is None
                and override.auto_close is None
            ):
                overrides.pop(sym, None)
            else:
                overrides[sym] = override.model_copy(deep=True)
            self._config.position_overrides = overrides
            return {k: v.model_copy(deep=True) for k, v in overrides.items()}

    def clear_events(self) -> None:
        with self._lock:
            self._events.clear()

    def record_external_event(
        self,
        *,
        symbol: str,
        category: str,
        severity: Literal["info", "warn", "alert"],
        title: str,
        detail: str,
        notified: bool = False,
    ) -> RadarEvent:
        ev = RadarEvent(
            symbol=normalize_symbol(symbol) if symbol else "",
            category=category,
            severity=severity,
            title=title,
            detail=detail,
            notified=notified,
        )
        with self._lock:
            self._events.appendleft(ev)
        return ev

    def _cooldown_ready(self, key: str, now_mono: float, cooldown_sec: float) -> bool:
        last = self._cooldowns.get(key)
        if last is not None and (now_mono - last) < cooldown_sec:
            return False
        self._cooldowns[key] = now_mono
        return True

    def _append_event(self, ev: RadarEvent) -> RadarEvent:
        self._events.appendleft(ev)
        return ev

    def _record_price_locked(self, now_mono: float, prices: dict[str, float]) -> None:
        cutoff = now_mono - 1200.0
        for raw_sym, raw_px in prices.items():
            try:
                px = float(raw_px)
            except (TypeError, ValueError):
                continue
            if px <= 0.0:
                continue
            sym = normalize_symbol(raw_sym)
            hist = self._price_history.get(sym)
            if hist is None:
                hist = deque(maxlen=600)
                self._price_history[sym] = hist
            hist.append((now_mono, px))
            while hist and hist[0][0] < cutoff:
                hist.popleft()

    def _fallback_ret_locked(
        self, sym: str, now_mono: float, target_sec: float, min_span_sec: float
    ) -> float | None:
        hist = self._price_history.get(sym)
        if not hist or len(hist) < 2:
            return None
        latest_t, latest_px = hist[-1]
        if latest_px <= 0.0:
            return None
        cutoff = now_mono - target_sec
        base_t, base_px = hist[0]
        for t, px in hist:
            if t >= cutoff:
                base_t, base_px = t, px
                break
        if (latest_t - base_t) < min_span_sec or base_px <= 0.0:
            return None
        return ((latest_px / base_px) - 1.0) * 100.0

    def evaluate_radar(
        self,
        now_mono: float,
        prices: dict[str, float],
        funding_rates_pct: dict[str, float] | None = None,
        micro_bars_by_sym: dict[str, list[Any]] | None = None,
        mins_to_funding: float | None = None,
    ) -> tuple[list[RadarEvent], bool]:
        """Evaluate anomaly radar + custom price alerts.

        Returns `(emitted_events, config_changed)`. `config_changed` is True when
        a one-shot price alert fired and disabled itself (caller should persist config).
        """
        funding_map = {
            normalize_symbol(k): float(v)
            for k, v in (funding_rates_pct or {}).items()
            if v is not None
        }
        bars_map = {
            normalize_symbol(k): list(v)
            for k, v in (micro_bars_by_sym or {}).items()
            if v
        }
        norm_prices = {normalize_symbol(k): float(v) for k, v in prices.items() if v and v > 0}
        emitted: list[RadarEvent] = []
        config_changed = False

        with self._lock:
            self._record_price_locked(now_mono, norm_prices)
            cfg = self._config
            cd = float(cfg.cooldown_sec)

            if cfg.radar_enabled:
                for sym in cfg.watch_symbols:
                    px = norm_prices.get(sym, 0.0)
                    bars = bars_map.get(sym, [])

                    # 1. 5m / 15m price spike
                    if cfg.enable_spike_alert:
                        ret_5m: float | None = None
                        ret_15m: float | None = None
                        if len(bars) >= 6:
                            c0 = _bar_val(bars[-6], "close")
                            c1 = _bar_val(bars[-1], "close")
                            if c0 > 0 and c1 > 0:
                                ret_5m = ((c1 / c0) - 1.0) * 100.0
                        if ret_5m is None:
                            ret_5m = self._fallback_ret_locked(sym, now_mono, 300.0, 60.0)

                        if len(bars) >= 16:
                            c0 = _bar_val(bars[-16], "close")
                            c1 = _bar_val(bars[-1], "close")
                            if c0 > 0 and c1 > 0:
                                ret_15m = ((c1 / c0) - 1.0) * 100.0
                        if ret_15m is None:
                            ret_15m = self._fallback_ret_locked(sym, now_mono, 900.0, 300.0)

                        hit_5m = ret_5m is not None and abs(ret_5m) >= cfg.spike_5m_pct
                        hit_15m = ret_15m is not None and abs(ret_15m) >= cfg.spike_15m_pct
                        if (hit_5m or hit_15m) and self._cooldown_ready(
                            f"spike:{sym}", now_mono, cd
                        ):
                            parts: list[str] = []
                            main_ret = ret_5m if hit_5m and ret_5m is not None else (ret_15m or 0.0)
                            if ret_5m is not None:
                                parts.append(f"5m {ret_5m:+.2f}%")
                            if ret_15m is not None:
                                parts.append(f"15m {ret_15m:+.2f}%")
                            dir_txt = "急拉" if main_ret > 0 else "急跌"
                            px_txt = f"现价 {px:,.4f}" if px < 10 else f"现价 {px:,.2f}"
                            emitted.append(
                                self._append_event(
                                    RadarEvent(
                                        symbol=sym,
                                        category="spike",
                                        severity="alert"
                                        if abs(main_ret) >= cfg.spike_15m_pct
                                        else "warn",
                                        title=f"⚡ {sym} {dir_txt}异动 ({main_ret:+.2f}%)",
                                        detail=f"{' · '.join(parts)} · {px_txt}",
                                    )
                                )
                            )

                    # 2. 5m liquidation burst
                    if cfg.enable_liq_alert and bars:
                        tail = bars[-5:]
                        liq_buy = sum(_bar_val(b, "liq_buy_usd") for b in tail)
                        liq_sell = sum(_bar_val(b, "liq_sell_usd") for b in tail)
                        liq_total = liq_buy + liq_sell
                        if liq_total >= cfg.liq_5m_usd and self._cooldown_ready(
                            f"liq:{sym}", now_mono, cd
                        ):
                            # Force SELL = longs liquidated; force BUY = shorts liquidated
                            dom = "多头连环爆仓" if liq_sell >= liq_buy else "空头连环爆仓"
                            emitted.append(
                                self._append_event(
                                    RadarEvent(
                                        symbol=sym,
                                        category="liq",
                                        severity="alert",
                                        title=f"💥 {sym} {dom} (${liq_total / 1000:.0f}k/5m)",
                                        detail=(
                                            f"强平卖单(爆多) ${liq_sell / 1000:.0f}k · "
                                            f"强平买单(爆空) ${liq_buy / 1000:.0f}k"
                                        ),
                                    )
                                )
                            )

                    # 3. 5m CVD / big-order flow surge
                    if cfg.enable_cvd_alert and bars:
                        tail = bars[-5:]
                        big_buy = sum(_bar_val(b, "big_buy_usd") for b in tail)
                        big_sell = sum(_bar_val(b, "big_sell_usd") for b in tail)
                        net_big = big_buy - big_sell
                        cvd_5m = sum(_bar_val(b, "cvd_usd") for b in tail)
                        if (
                            abs(net_big) >= cfg.cvd_big_flow_usd
                            or abs(cvd_5m) >= cfg.cvd_big_flow_usd
                        ) and self._cooldown_ready(f"cvd:{sym}", now_mono, cd):
                            metric_val = (
                                net_big if abs(net_big) >= cfg.cvd_big_flow_usd else cvd_5m
                            )
                            flow_dir = "大单净买入" if metric_val > 0 else "大单净卖出"
                            metric_k = abs(metric_val) / 1000.0
                            emitted.append(
                                self._append_event(
                                    RadarEvent(
                                        symbol=sym,
                                        category="cvd",
                                        severity="warn",
                                        title=f"🐳 {sym} {flow_dir} (${metric_k:.0f}k/5m)",
                                        detail=(
                                            f"大单买 ${big_buy / 1000:.0f}k / "
                                            f"卖 ${big_sell / 1000:.0f}k · "
                                            f"5m CVD ${cvd_5m / 1000:+.0f}k"
                                        ),
                                    )
                                )
                            )

                    # 4. Extreme funding rate near settlement (or >=2x threshold anytime)
                    if cfg.enable_funding_alert and sym in funding_map:
                        fr = funding_map[sym]
                        near_settle = (
                            mins_to_funding is None
                            or mins_to_funding <= cfg.funding_mins_window
                            or abs(fr) >= 2.0 * cfg.funding_abs_pct
                        )
                        if (
                            abs(fr) >= cfg.funding_abs_pct
                            and near_settle
                            and self._cooldown_ready(f"funding:{sym}", now_mono, max(cd, 1800.0))
                        ):
                            side_hint = "多头拥挤(费率高)" if fr > 0 else "空头拥挤(负费率)"
                            mins_txt = (
                                f"距结算约 {mins_to_funding:.0f}m"
                                if mins_to_funding is not None
                                else "实时监控"
                            )
                            emitted.append(
                                self._append_event(
                                    RadarEvent(
                                        symbol=sym,
                                        category="funding",
                                        severity="warn",
                                        title=f"💸 {sym} 极端资金费率 {fr:+.4f}%",
                                        detail=f"{side_hint} · {mins_txt}",
                                    )
                                )
                            )

            # 5. Custom price alerts (evaluated even if general radar is paused)
            for rule in cfg.price_alerts:
                if not rule.enabled:
                    continue
                px = norm_prices.get(rule.symbol, 0.0)
                if px <= 0.0:
                    continue
                hit = (
                    (rule.direction == "above" and px >= rule.target_price)
                    or (rule.direction == "below" and px <= rule.target_price)
                )
                if not hit:
                    continue
                if not rule.one_shot and not self._cooldown_ready(
                    f"price_alert:{rule.id}", now_mono, cd
                ):
                    continue
                dir_txt = "涨破" if rule.direction == "above" else "跌破"
                note_txt = f" · {rule.note}" if rule.note else ""
                px_txt = f"{px:,.4f}" if px < 10 else f"{px:,.2f}"
                tgt_px = rule.target_price
                tgt_txt = f"{tgt_px:,.4f}" if tgt_px < 10 else f"{tgt_px:,.2f}"
                emitted.append(
                    self._append_event(
                        RadarEvent(
                            symbol=rule.symbol,
                            category="price_alert",
                            severity="alert",
                            title=f"🔔 {rule.symbol} {dir_txt}目标价 {tgt_txt}",
                            detail=f"当前价 {px_txt}{note_txt}",
                        )
                    )
                )
                if rule.one_shot:
                    rule.enabled = False
                    rule.triggered_at = format_hms()
                    config_changed = True

        return emitted, config_changed

    def evaluate_positions(
        self,
        now_mono: float,
        positions: list[Any],
        daily_pnl_usd: float = 0.0,
        today_ymd: str = "",
    ) -> tuple[list[GuardedPositionStatus], list[RadarEvent], list[dict[str, object]]]:
        """Evaluate live exchange positions against bodyguard rules.

        Returns `(guarded_statuses, emitted_events, close_requests)`.
        `close_requests` is strictly non-empty ONLY when `bodyguard_enabled=True`
        AND the position's effective `auto_close` setting is `True`.
        """
        emitted: list[RadarEvent] = []
        close_requests: list[dict[str, object]] = []
        statuses: list[GuardedPositionStatus] = []

        with self._lock:
            cfg = self._config
            active_syms: set[str] = set()

            for pos in positions:
                raw_sym = str(_pos_val(pos, "symbol", "") or "")
                sym = normalize_symbol(raw_sym)
                if not sym or sym == "/USDT":
                    continue
                contracts = float(_pos_val(pos, "contracts", 0.0) or 0.0)
                entry_price = float(_pos_val(pos, "entry_price", 0.0) or 0.0)
                mark_price = float(_pos_val(pos, "mark_price", 0.0) or 0.0)
                upnl = float(_pos_val(pos, "unrealized_pnl", 0.0) or 0.0)
                leverage = int(_pos_val(pos, "leverage", 1) or 1)
                side_raw = str(_pos_val(pos, "side", "") or "").upper()
                if abs(contracts) <= 1e-8 or entry_price <= 0.0 or mark_price <= 0.0:
                    continue
                side: Literal["LONG", "SHORT"] = (
                    "SHORT" if (side_raw == "SHORT" or contracts < 0) else "LONG"
                )
                abs_qty = abs(contracts)
                active_syms.add(sym)

                sign = 1.0 if side == "LONG" else -1.0
                pnl_pct = ((mark_price - entry_price) / entry_price) * 100.0 * sign

                tracked = self._tracked_positions.get(sym)
                if tracked is None or tracked.side != side:
                    tracked = _TrackedPos(
                        side=side,
                        entry_price=entry_price,
                        peak_pnl_pct=max(0.0, pnl_pct),
                        peak_unrealized_pnl=max(0.0, upnl),
                        opened_at=format_hms(),
                    )
                    self._tracked_positions[sym] = tracked
                    if cfg.bodyguard_enabled:
                        ov_init = cfg.position_overrides.get(sym)
                        init_auto = (
                            ov_init.auto_close
                            if ov_init is not None and ov_init.auto_close is not None
                            else cfg.bodyguard_auto_close
                        )
                        side_txt = "多" if side == "LONG" else "空"
                        mode_txt = "自动平仓" if init_auto else "仅提醒"
                        emitted.append(
                            self._append_event(
                                RadarEvent(
                                    symbol=sym,
                                    category="bodyguard_takeover",
                                    severity="info",
                                    title=f"🛡️ 保镖接管 {sym} {side_txt}仓",
                                    detail=(
                                        f"数量 {abs_qty:g} · 入场 {entry_price:g} · "
                                        f"模式 {mode_txt}"
                                    ),
                                )
                            )
                        )
                else:
                    tracked.entry_price = entry_price
                    if pnl_pct > tracked.peak_pnl_pct:
                        tracked.peak_pnl_pct = pnl_pct
                    if upnl > tracked.peak_unrealized_pnl:
                        tracked.peak_unrealized_pnl = upnl

                ov = cfg.position_overrides.get(sym)
                sl_usd = (
                    ov.hard_stop_loss_usd
                    if ov is not None and ov.hard_stop_loss_usd is not None
                    else cfg.hard_stop_loss_usd
                )
                sl_pct = (
                    ov.hard_stop_loss_pct
                    if ov is not None and ov.hard_stop_loss_pct is not None
                    else cfg.hard_stop_loss_pct
                )
                tp_pct = (
                    ov.take_profit_pct
                    if ov is not None and ov.take_profit_pct is not None
                    else cfg.take_profit_pct
                )
                tr_act = (
                    ov.trailing_activate_pct
                    if ov is not None and ov.trailing_activate_pct is not None
                    else cfg.trailing_activate_pct
                )
                tr_cb = (
                    ov.trailing_callback_pct
                    if ov is not None and ov.trailing_callback_pct is not None
                    else cfg.trailing_callback_pct
                )
                auto_close_eff = (
                    ov.auto_close
                    if ov is not None and ov.auto_close is not None
                    else cfg.bodyguard_auto_close
                )

                trailing_armed = tr_act > 0.0 and tracked.peak_pnl_pct >= tr_act
                sl_price = (
                    round(entry_price * (1.0 - sign * sl_pct / 100.0), 6)
                    if sl_pct > 0.0
                    else None
                )
                tp_price = (
                    round(entry_price * (1.0 + sign * tp_pct / 100.0), 6)
                    if tp_pct > 0.0
                    else None
                )
                trailing_stop_price = (
                    round(
                        entry_price
                        * (1.0 + sign * (tracked.peak_pnl_pct - tr_cb) / 100.0),
                        6,
                    )
                    if trailing_armed
                    else None
                )

                # Distance from mark_price to active stop line (positive = still safe)
                stop_candidates: list[float] = []
                if sl_price is not None and sl_price > 0.0:
                    stop_candidates.append(((mark_price - sl_price) / mark_price) * 100.0 * sign)
                if trailing_stop_price is not None and trailing_stop_price > 0.0:
                    stop_candidates.append(
                        ((mark_price - trailing_stop_price) / mark_price) * 100.0 * sign
                    )
                dist_to_stop_pct = round(min(stop_candidates), 2) if stop_candidates else None
                dist_to_tp_pct = (
                    round(((tp_price - mark_price) / mark_price) * 100.0 * sign, 2)
                    if tp_price is not None and tp_price > 0.0
                    else None
                )

                trigger_type = ""
                trigger_reason = ""
                if cfg.bodyguard_enabled:
                    if sl_usd > 0.0 and upnl <= -sl_usd:
                        trigger_type = "hard_sl_usd"
                        trigger_reason = f"触发金额硬止损 ({upnl:+.2f} ≤ -{sl_usd:.2f} USDT)"
                    elif sl_pct > 0.0 and pnl_pct <= -sl_pct:
                        trigger_type = "hard_sl_pct"
                        trigger_reason = f"触发幅度硬止损 ({pnl_pct:+.2f}% ≤ -{sl_pct:.2f}%)"
                    elif tp_pct > 0.0 and pnl_pct >= tp_pct:
                        trigger_type = "take_profit"
                        trigger_reason = f"触发固定止盈 ({pnl_pct:+.2f}% ≥ +{tp_pct:.2f}%)"
                    elif trailing_armed and (tracked.peak_pnl_pct - pnl_pct) >= tr_cb:
                        trigger_type = "trailing_tp"
                        trigger_reason = (
                            f"触发移动止盈 (峰值 {tracked.peak_pnl_pct:+.2f}% "
                            f"→ 当前 {pnl_pct:+.2f}%，回撤 {tracked.peak_pnl_pct - pnl_pct:.2f}%)"
                        )

                status_str = "monitoring" if cfg.bodyguard_enabled else "paused"
                if trigger_type:
                    tracked.last_trigger_reason = trigger_reason
                    if auto_close_eff:
                        status_str = "auto_closing"
                        if (now_mono - tracked.last_close_attempt_mono) >= 30.0:
                            tracked.last_close_attempt_mono = now_mono
                            close_requests.append(
                                {
                                    "symbol": sym,
                                    "side": side,
                                    "contracts": abs_qty,
                                    "reason": trigger_reason,
                                }
                            )
                            emitted.append(
                                self._append_event(
                                    RadarEvent(
                                        symbol=sym,
                                        category="bodyguard_close",
                                        severity="alert",
                                        title=f"🛑 保镖自动平仓 {sym} ({trigger_type})",
                                        detail=f"{trigger_reason} · 仅 reduceOnly 市价平仓",
                                    )
                                )
                            )
                    else:
                        status_str = "alert_triggered"
                        if self._cooldown_ready(f"bg_alert:{sym}:{trigger_type}", now_mono, 60.0):
                            emitted.append(
                                self._append_event(
                                    RadarEvent(
                                        symbol=sym,
                                        category="bodyguard_alert",
                                        severity="warn",
                                        title=f"⚠️ {sym} 持仓触线提醒（未开自动平仓）",
                                        detail=f"{trigger_reason} · 请及时手动处理或开启自动平仓",
                                    )
                                )
                            )
                elif trailing_armed:
                    status_str = "trailing_armed"

                statuses.append(
                    GuardedPositionStatus(
                        symbol=sym,
                        side=side,
                        contracts=round(abs_qty, 8),
                        leverage=leverage,
                        entry_price=entry_price,
                        mark_price=mark_price,
                        unrealized_pnl=round(upnl, 2),
                        pnl_pct=round(pnl_pct, 2),
                        peak_pnl_pct=round(tracked.peak_pnl_pct, 2),
                        peak_unrealized_pnl=round(tracked.peak_unrealized_pnl, 2),
                        trailing_armed=trailing_armed,
                        stop_loss_price=sl_price,
                        take_profit_price=tp_price,
                        trailing_stop_price=trailing_stop_price,
                        dist_to_stop_pct=dist_to_stop_pct,
                        dist_to_tp_pct=dist_to_tp_pct,
                        auto_close_effective=auto_close_eff,
                        status=status_str,
                        last_trigger_reason=tracked.last_trigger_reason,
                        opened_at=tracked.opened_at,
                        override=ov.model_copy(deep=True) if ov is not None else None,
                    )
                )

            # Remove closed positions
            for stale_sym in list(self._tracked_positions.keys()):
                if stale_sym not in active_syms:
                    self._tracked_positions.pop(stale_sym, None)

            # Daily loss limit alert (once per day)
            if (
                cfg.bodyguard_enabled
                and cfg.daily_loss_limit_usd > 0.0
                and daily_pnl_usd <= -cfg.daily_loss_limit_usd
                and today_ymd
                and self._daily_loss_alert_day != today_ymd
            ):
                self._daily_loss_alert_day = today_ymd
                emitted.append(
                    self._append_event(
                        RadarEvent(
                            symbol="",
                            category="daily_loss",
                            severity="alert",
                            title=f"🚨 单日亏损红线提醒 ({daily_pnl_usd:+.2f} USDT)",
                            detail=(
                                f"当日净值变动已达红线 -{cfg.daily_loss_limit_usd:.2f} USDT，"
                                "建议立即停手复盘，避免情绪化扛单或报复性开仓。"
                            ),
                        )
                    )
                )

            self._last_guarded = statuses
            return statuses, emitted, close_requests

    def snapshot_dict(self, webhook_configured: bool = False) -> dict[str, object]:
        with self._lock:
            return {
                "config": self._config.model_dump(),
                "guarded_positions": [p.model_dump() for p in self._last_guarded],
                "events": [e.model_dump() for e in list(self._events)[:50]],
                "webhook_configured": bool(webhook_configured),
            }
