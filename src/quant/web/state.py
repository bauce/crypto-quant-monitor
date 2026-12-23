"""In-memory dashboard state manager with real-time market tracking & Testnet execution."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import random
import re
import secrets
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit, urlunsplit

import ccxt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.realtime.labeling import atr_1m, label_triple_barrier
from quant.realtime.micro_feed import MicroStructureFeed
from quant.realtime.whale_scoring import SCORE_BAND_ORDER, score_band, score_whale_signal
from quant.strategies.cs_neutral import (
    CS_NEUTRAL_50_COINS,
    CSNeutralConfig,
    compute_live_cs_neutral_targets,
)
from quant.strategies.dip_buyer import (
    DIP_BUYER_MAJORS,
    DipBuyerConfig,
    compute_live_dip_buyer_targets,
)
from quant.strategies.fusion import FusionConfig, generate_fusion_weights
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _inactive_crowding_summary,
    compute_crowding_scores,
    compute_live_chandelier_stops,
    generate_futures_pro_weights,
)
from quant.strategies.macro_trend import (
    MACRO_TREND_MAJORS,
    MacroTrendConfig,
    compute_live_macro_trend_targets,
)
from quant.web.database import (
    Database,
    HistoryRange,
    StrategyAttribution,
    build_database_url,
    resolve_database_url,
    save_database_config,
    split_database_url,
    test_database_url,
)
from quant.web.live_engine import (
    STOP_ORDER_ID_PREFIX,
    ExchangeFill,
    LiveLogRecord,
    LiveStrategyEngine,
    RuntimeStrategy,
    WhaleSignal,
    _ema_series,
)
from quant.web.radar_guard import (
    PositionRuleOverride,
    PriceAlertRule,
    RadarEvent,
    RadarGuardConfig,
    RadarGuardEngine,
    normalize_symbol,
)
from quant.web.reconciler import PositionReconciler, ReconcileReport
from quant.web.risk_notify import AccountRiskGuard, RiskConfig, RiskStatus, WebhookNotifier
from quant.web.timeutil import display_tz, format_hms, format_md_hms, now_epoch_ms, today_ymd
from quant.web.ws_feed import BinanceUserDataStream, BinanceWebSocketFeed

logger = logging.getLogger("quant.web")

_SECRET_MASK = "***"


def _mask_db_url(url: str) -> str:
    """Mask the password segment of a database URL for API responses."""
    clean = (url or "").strip()
    if not clean:
        return clean
    try:
        parts = urlsplit(clean)
    except ValueError:
        return clean
    if not parts.password or parts.password == _SECRET_MASK:
        return clean
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username or ''}:{_SECRET_MASK}@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _extract_db_password(url: str) -> str:
    try:
        return unquote(urlsplit(url).password or "")
    except ValueError:
        return ""


def compute_whale_streak(
    prev: WhaleSignal | None,
    tone: str,
    confidence: int,
    bar_close_ts: int,
) -> int:
    """Count consecutive *new closed 5m bars* confirming the same high-confidence whale signal."""
    if confidence < 85 or tone not in ("bull", "bear"):
        return 0
    if prev is not None and prev.tone == tone:
        if bar_close_ts > 0 and prev.bar_close_ts == bar_close_ts:
            return max(1, prev.streak)
        return prev.streak + 1
    return 1


DEFAULT_SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "DOGE/USDT",
    "XRP/USDT",
    "AVAX/USDT",
    "ARB/USDT",
    "LINK/USDT",
    "SUI/USDT",
    "AAVE/USDT",
    "NEAR/USDT",
    "UNI/USDT",
    "LTC/USDT",
    "ADA/USDT",
    "APT/USDT",
    "OP/USDT",
    "DOT/USDT",
]

DEFAULT_MICRO_SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
]


def _parse_micro_symbols() -> list[str]:
    """Parse `QUANT_MICRO_SYMBOLS` comma-separated list, defaulting to 5 majors."""
    raw = os.getenv("QUANT_MICRO_SYMBOLS", "").strip()
    if not raw:
        return list(DEFAULT_MICRO_SYMBOLS)
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        sym = part.strip().upper()
        if not sym:
            continue
        if "/" not in sym and sym.endswith("USDT") and len(sym) > 4:
            sym = f"{sym[:-4]}/USDT"
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out or list(DEFAULT_MICRO_SYMBOLS)


_VALID_CROWDING_SCOPES = {"mkt_all_5m", "hybrid_mkt", "5m_only", "off"}


def _build_futures_pro_cfg_from_env() -> FuturesProConfig:
    """Build FuturesProConfig with optional crowding throttle overrides from environment."""
    raw_scope = os.getenv("QUANT_CROWDING_SCOPE", "mkt_all_5m").strip() or "mkt_all_5m"
    if raw_scope not in _VALID_CROWDING_SCOPES:
        logger.warning(
            "Unknown QUANT_CROWDING_SCOPE=%r; falling back to 'mkt_all_5m'", raw_scope
        )
        scope = "mkt_all_5m"
    else:
        scope = raw_scope

    kwargs: dict[str, object] = {"crowding_scope": scope}
    env_specs: tuple[tuple[str, str, type[float] | type[int]], ...] = (
        ("QUANT_CROWDING_ENTER_THR", "crowding_enter_thr", float),
        ("QUANT_CROWDING_EXIT_THR", "crowding_exit_thr", float),
        ("QUANT_CROWDING_CUT_MULT", "crowding_cut_mult", float),
        ("QUANT_CROWDING_MAX_HOLD", "crowding_max_hold", int),
    )
    for env_key, field_name, caster in env_specs:
        raw_val = os.getenv(env_key, "").strip()
        if not raw_val:
            continue
        try:
            kwargs[field_name] = caster(raw_val)
        except ValueError:
            logger.warning("Ignoring invalid %s=%r", env_key, raw_val)

    raw_rsi_thr = os.getenv("QUANT_OVERSOLD_SHORT_RSI_THR", "").strip()
    if raw_rsi_thr:
        if raw_rsi_thr.lower() in {"off", "false", "no", "none"}:
            kwargs["oversold_short_rsi_thr"] = 0.0
        else:
            try:
                kwargs["oversold_short_rsi_thr"] = float(raw_rsi_thr)
            except ValueError:
                logger.warning("Ignoring invalid QUANT_OVERSOLD_SHORT_RSI_THR=%r", raw_rsi_thr)

    try:
        return FuturesProConfig(**kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Invalid FuturesProConfig env overrides (%s); using defaults", exc)
        return FuturesProConfig(crowding_scope=scope)  # type: ignore[arg-type]


def _build_cs_neutral_cfg_from_env() -> CSNeutralConfig:
    """Build CSNeutralConfig with optional environment overrides."""
    kwargs: dict[str, object] = {}
    specs: tuple[tuple[str, str, type[int] | type[float]], ...] = (
        ("QUANT_CS_REBAL_EVERY", "rebal_every", int),
        ("QUANT_CS_STAGGER_SLOTS", "stagger_slots", int),
        ("QUANT_CS_GROSS_TARGET", "gross_target", float),
        ("QUANT_CS_MAX_SINGLE", "max_single", float),
        ("QUANT_CS_KF_BETA_Q", "kf_beta_q", float),
        ("QUANT_CS_KF_HUBER_K", "kf_beta_huber_k", float),
        ("QUANT_CS_KF_SHRINK", "kf_beta_shrink", float),
    )
    for env_key, field_name, caster in specs:
        raw_val = os.getenv(env_key, "").strip()
        if not raw_val:
            continue
        try:
            kwargs[field_name] = caster(raw_val)
        except ValueError:
            logger.warning("Ignoring invalid %s=%r", env_key, raw_val)
    raw_fbm = os.getenv("QUANT_CS_FACTOR_BETA_MODE", "").strip().lower()
    if raw_fbm in {"kalman", "ols"}:
        kwargs["factor_beta_mode"] = raw_fbm
    elif raw_fbm:
        logger.warning("Ignoring invalid QUANT_CS_FACTOR_BETA_MODE=%r", raw_fbm)
    raw_renorm = os.getenv("QUANT_CS_RENORM_STAGGER", "").strip().lower()
    if raw_renorm in {"1", "true", "yes", "on"}:
        kwargs["renormalize_stagger"] = True
    try:
        return CSNeutralConfig(**kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Invalid CSNeutralConfig env overrides (%s); using defaults", exc)
        return CSNeutralConfig()


def _build_macro_trend_cfg_from_env() -> MacroTrendConfig:
    """Build MacroTrendConfig with optional environment overrides."""
    kwargs: dict[str, object] = {}
    specs: tuple[tuple[str, str, type[int] | type[float]], ...] = (
        ("QUANT_MACRO_SHORT_SCALE", "short_scale", float),
        ("QUANT_MACRO_TARGET_VOL", "target_daily_vol", float),
        ("QUANT_MACRO_MAX_GROSS", "max_gross_leverage", float),
        ("QUANT_MACRO_REBAL_EVERY", "rebalance_every", int),
        ("QUANT_MACRO_STAGGER_SLOTS", "stagger_slots", int),
    )
    for env_key, field_name, caster in specs:
        raw_val = os.getenv(env_key, "").strip()
        if not raw_val:
            continue
        try:
            kwargs[field_name] = caster(raw_val)
        except ValueError:
            logger.warning("Ignoring invalid %s=%r", env_key, raw_val)
    try:
        return MacroTrendConfig(**kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Invalid MacroTrendConfig env overrides (%s); using defaults", exc)
        return MacroTrendConfig()

_BASE_PRICES: dict[str, float] = {
    "BTC/USDT": 60000.0,
    "ETH/USDT": 1700.0,
    "SOL/USDT": 75.0,
    "BNB/USDT": 550.0,
    "DOGE/USDT": 0.15,
    "XRP/USDT": 1.40,
    "AVAX/USDT": 18.0,
    "ARB/USDT": 0.12,
    "LINK/USDT": 14.0,
    "SUI/USDT": 2.20,
    "AAVE/USDT": 180.0,
    "NEAR/USDT": 3.50,
    "UNI/USDT": 7.50,
    "LTC/USDT": 85.0,
    "ADA/USDT": 0.65,
    "APT/USDT": 6.00,
    "OP/USDT": 1.10,
    "DOT/USDT": 4.80,
}


class ConnectRequest(BaseModel):
    exchange_id: Literal["binance", "okx", "bybit"] = "binance"
    market_type: Literal["spot", "future"] = Field(
        default="future", description="USDT-M perpetual futures (default) or spot"
    )
    leverage: int = Field(default=3, ge=1, le=20, description="Futures leverage (1x-20x)")
    api_key: str = Field(default="", description="Exchange API key")
    api_secret: str = Field(default="", description="Exchange API secret")
    passphrase: str = Field(default="", description="Optional passphrase (required by OKX)")
    proxy: str | None = Field(default=None, description="Optional HTTP/HTTPS proxy URL")
    sandbox: bool = Field(default=True, description="Use exchange testnet/demo environment")
    remember: bool = Field(default=True, description="Persist credentials locally with 0600 perms")
    flatten_on_leverage_change: bool = Field(
        default=False,
        description="User-confirmed: market-close all strategy/leftover positions "
        "before the reconnect wipes the strategy ledger (sandbox futures only)",
    )


class ConnectionStatus(BaseModel):
    mode: Literal["demo", "live"] = "demo"
    exchange_id: str = "binance"
    market_type: Literal["spot", "future"] = "future"
    leverage: int = 3
    sandbox: bool = True
    connected: bool = False
    saved_locally: bool = False
    runtime_restored: bool = False
    testnet_auto_order: bool = True
    guard_only_mode: bool = False
    collection_only: bool = False
    masked_api_key: str = ""
    proxy: str | None = None
    market_source: str = "离线模拟数据"
    last_error: str | None = None
    updated_at: str
    updated_at_ms: int = 0
    worker_running: bool = False
    worker_ticks: int = 0
    worker_last_tick_at: str = ""
    ws_connected: bool = False
    reconcile_status: str = "IDLE"
    reconcile_mismatches: int = 0
    reconcile_detail: str = ""
    reconcile_last_at: str = ""
    user_ws_connected: bool = False
    risk_tripped: bool = False
    risk_reason: str = ""
    maker_fill_rate_pct: float = 0.0
    notice: str = Field(default="", description="One-shot info banner from the last connect()")


class DatabaseSettingsRequest(BaseModel):
    dialect: Literal["sqlite", "postgresql", "mysql"] = "sqlite"
    host: str = ""
    port: int = 0
    database: str = ""
    user: str = ""
    password: str = ""
    migrate: bool = False


class DatabaseSettings(BaseModel):
    url: str  # password always masked (never return plaintext credentials)
    dialect: str
    host: str
    port: int
    database: str
    user: str
    from_env: bool
    password_configured: bool = False


class PnLSummary(BaseModel):
    total_equity: float
    available_capital: float = 0.0
    allocated_capital_total: float = 0.0
    remaining_capital: float = 0.0
    daily_pnl: float
    daily_pnl_pct: float
    total_return_pct: float
    strategy_pnl: float = 0.0
    strategy_pnl_all: float = 0.0
    strategy_unrealized_pnl: float = 0.0
    active_strategies_count: int = 0
    positions_unrealized_pnl: float = 0.0
    market_leader: str = "--"
    max_drawdown_pct: float
    sharpe_ratio: float
    total_fees: float


class EquityPoint(BaseModel):
    timestamp: str
    equity: float


class BalanceItem(BaseModel):
    asset: str
    free: float
    used: float
    strategy_pos: float = 0.0
    total: float
    usd_value: float
    unrealized_pnl: float = 0.0


class MarketTicker(BaseModel):
    symbol: str
    price: float
    change_24h_pct: float
    high_24h: float
    low_24h: float
    quote_volume_24h: float
    funding_rate_pct: float
    tech_signal: str = "预热中"
    tech_tone: Literal["bull", "bear", "neutral"] = "neutral"
    tech_detail: str = ""
    whale_signal: str = "分析中"
    whale_tone: Literal["bull", "bear", "neutral"] = "neutral"
    whale_detail: str = ""
    sparkline: list[float]


class StrategyItem(BaseModel):
    id: str
    name: str
    strategy_type: str
    tier: Literal["aggressive", "neutral"] = "aggressive"
    symbol: str
    status: Literal["running", "paused"]
    allocated_capital: float
    allocation_pct: float = 10.0
    pnl: float
    pnl_pct: float
    trades_count: int
    position_summary: str = "空仓待命"
    signal_summary: str
    last_updated: str
    notify_enabled: bool = True
    enabled: bool = True
    shadow_only: bool = False


class StrategyEnabledRequest(BaseModel):
    enabled: bool | None = None


class StrategyParamsUpdateRequest(BaseModel):
    params: dict[str, object]


_STRATEGY_PARAM_SCHEMAS: tuple[dict[str, object], ...] = (
    {
        "id": "cs-neutral-50",
        "title": "CS50 截面多因子中性",
        "description": (
            "Pure4_Core 50币贝塔中性策略。默认启用解耦 Huber-Kalman 残差动量去贝塔"
            "（组合对冲恒定 OLS 168h）；修改后将在下次小时信号刷新生效。"
        ),
        "fields": [
            {
                "key": "factor_beta_mode",
                "label": "残差动量去贝塔模式 (F1_ResidMom)",
                "hint": "推荐 kalman（36m Sharpe +0.12 且零额外换手）；组合对冲始终使用 OLS 168h",
                "kind": "enum",
                "options": [
                    {"value": "kalman", "label": "Kalman 动态 β（推荐）"},
                    {"value": "ols", "label": "OLS 168h 滚动 β"},
                ],
            },
            {
                "key": "gross_target",
                "label": "目标双边毛敞口倍数",
                "hint": "范围 0.20 ~ 2.00（默认 1.00 = 多0.5x + 空0.5x）",
                "kind": "float",
                "min": 0.2,
                "max": 2.0,
                "step": 0.1,
            },
            {
                "key": "max_single",
                "label": "单币权重上限",
                "hint": "范围 0.02 ~ 0.20（默认 0.08 = 单币最高 8%）",
                "kind": "float",
                "min": 0.02,
                "max": 0.20,
                "step": 0.01,
            },
            {
                "key": "rebal_every",
                "label": "再平衡周期 (小时)",
                "hint": "范围 24 ~ 168（默认 72h）",
                "kind": "int",
                "min": 24,
                "max": 168,
                "step": 24,
            },
            {
                "key": "stagger_slots",
                "label": "交错再平衡槽位数",
                "hint": "范围 1 ~ 6（默认 3 槽平滑 UTC 时钟偏移）",
                "kind": "int",
                "min": 1,
                "max": 6,
                "step": 1,
            },
            {
                "key": "kf_beta_q",
                "label": "Kalman 过程噪声 Q",
                "hint": "范围 0.0001 ~ 0.01（默认 0.0005）",
                "kind": "float",
                "min": 0.0001,
                "max": 0.01,
                "step": 0.0001,
            },
            {
                "key": "kf_beta_huber_k",
                "label": "Huber 抗插针阈值 k",
                "hint": "范围 1.0 ~ 10.0（默认 3.0，越小越抑制单根插针）",
                "kind": "float",
                "min": 1.0,
                "max": 10.0,
                "step": 0.5,
            },
            {
                "key": "leg_hard_stop_pct",
                "label": "单币硬止损阈值",
                "hint": "范围 0.04 ~ 0.35（默认 0.10 = 单腿浮亏达 10% 强制平仓并冷静 72h）",
                "kind": "float",
                "min": 0.04,
                "max": 0.35,
                "step": 0.01,
            },
        ],
    },
    {
        "id": "macro-trend-majors",
        "title": "MacroTrend 四大主流非对称趋势",
        "description": (
            "BTC/ETH/SOL/BNB 慢周期趋势（14/30/45d TSMOM + 7/30d EMA），"
            "多头满仓、熊市仅在 BTC 同步转弱时轻仓做空。"
        ),
        "fields": [
            {
                "key": "short_scale",
                "label": "熊市防守空头系数",
                "hint": "范围 0.00 ~ 1.00（默认 0.40；设为 0 则熊市纯空仓）",
                "kind": "float",
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
            },
            {
                "key": "target_daily_vol",
                "label": "目标日波动率",
                "hint": "范围 0.010 ~ 0.080（默认 0.025 = 2.5%/日）",
                "kind": "float",
                "min": 0.01,
                "max": 0.08,
                "step": 0.005,
            },
            {
                "key": "max_gross_leverage",
                "label": "总毛杠杆上限",
                "hint": "范围 0.30 ~ 2.50（默认 1.25x）",
                "kind": "float",
                "min": 0.3,
                "max": 2.5,
                "step": 0.05,
            },
            {
                "key": "rebalance_every",
                "label": "UTC 再平衡周期 (小时)",
                "hint": "范围 6 ~ 72（默认 24h）",
                "kind": "int",
                "min": 6,
                "max": 72,
                "step": 6,
            },
            {
                "key": "stagger_slots",
                "label": "交错再平衡槽位数",
                "hint": "范围 1 ~ 4（默认 2 槽 = UTC 00/12 点半仓交错，平滑日线时点波动）",
                "kind": "int",
                "min": 1,
                "max": 4,
                "step": 1,
            },
            {
                "key": "turnover_buffer",
                "label": "换手滞回缓冲带",
                "hint": "范围 0.00 ~ 0.20（默认 0.05，过滤微小调仓摩擦）",
                "kind": "float",
                "min": 0.0,
                "max": 0.20,
                "step": 0.01,
            },
        ],
    },
    {
        "id": "futures-pro-v4",
        "title": "FuturesPro V5 多周期趋势组合",
        "description": (
            "18大主流永续 TSMOM + Chandelier + 6h/8h Supertrend 组合。"
            "调整杠杆与缓冲带会直接影响实盘回撤与换手率。"
        ),
        "fields": [
            {
                "key": "crowding_scope",
                "label": "拥挤度限速风控范围",
                "hint": "默认 mkt_all_5m（全市场 5m 拥挤度触发降杠杆保护）",
                "kind": "enum",
                "options": [
                    {"value": "mkt_all_5m", "label": "全市场 5m (mkt_all_5m)"},
                    {"value": "hybrid_mkt", "label": "混合市场 (hybrid_mkt)"},
                    {"value": "5m_only", "label": "仅 5m (5m_only)"},
                    {"value": "off", "label": "关闭 (off)"},
                ],
            },
            {
                "key": "max_gross_leverage",
                "label": "总毛杠杆上限",
                "hint": "范围 0.50 ~ 3.00（稳健档默认 1.75x）",
                "kind": "float",
                "min": 0.5,
                "max": 3.0,
                "step": 0.05,
            },
            {
                "key": "target_daily_vol",
                "label": "TSMOM/Chandelier 日波动率目标",
                "hint": "范围 0.010 ~ 0.060（默认 0.022）",
                "kind": "float",
                "min": 0.01,
                "max": 0.06,
                "step": 0.002,
            },
            {
                "key": "rebalance_every",
                "label": "再平衡周期 (小时)",
                "hint": "范围 6 ~ 72（默认 24h）",
                "kind": "int",
                "min": 6,
                "max": 72,
                "step": 6,
            },
            {
                "key": "turnover_buffer",
                "label": "换手滞回缓冲带",
                "hint": "范围 0.00 ~ 0.20（默认 0.06）",
                "kind": "float",
                "min": 0.0,
                "max": 0.20,
                "step": 0.01,
            },
        ],
    },
    {
        "id": "order-veto-gate",
        "title": "订单唯一出口硬风控闸门",
        "description": (
            "账户级不可绕过的开仓/加仓硬熔断护栏（永不拦截平仓、止损或严格降敞口订单）。"
            "保存后即时生效，无需等待信号周期。"
        ),
        "fields": [
            {
                "key": "max_order_notional_pct",
                "label": "单笔最大名义占比（占账户权益）",
                "hint": "范围 0.10 ~ 1.00（默认 0.60，下限 $500）",
                "kind": "float",
                "min": 0.10,
                "max": 1.00,
                "step": 0.05,
            },
            {
                "key": "max_gross_leverage",
                "label": "账户总毛杠杆硬上限",
                "hint": "范围 0.50 ~ 5.00（默认 2.50x）",
                "kind": "float",
                "min": 0.50,
                "max": 5.00,
                "step": 0.10,
            },
            {
                "key": "max_orders_per_min",
                "label": "60秒下单风暴熔断上限 (笔/分)",
                "hint": "范围 5 ~ 120（默认 30；CS50 自动放宽至 2x）",
                "kind": "int",
                "min": 5,
                "max": 120,
                "step": 5,
            },
        ],
    },
)


class AllocationRequest(BaseModel):
    allocation_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    allocated_capital: float | None = Field(default=None, ge=0.0)
    confirm_running: bool = False


class ExecutionLog(BaseModel):
    timestamp: str
    timestamp_ms: int = 0
    strategy_id: str
    strategy_name: str
    symbol: str
    side: Literal["BUY", "SELL"]
    price: float
    signal_price: float = 0.0
    qty: float
    notional_usdt: float = 0.0
    fee: float
    fee_rate_pct: float = 0.04
    slippage_usdt: float = 0.0
    slippage_bps: float = 0.0
    realized_pnl: float | None = None
    order_type: str = "MARKET"
    status: Literal["FILLED", "SIMULATED", "FAILED"]


class PositionItem(BaseModel):
    symbol: str
    side: Literal["LONG", "SHORT"]
    contracts: float
    entry_price: float
    mark_price: float
    liquidation_price: float
    leverage: int
    unrealized_pnl: float
    margin_usdt: float


class OpenOrderItem(BaseModel):
    order_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    order_type: str
    price: float
    amount: float
    filled: float
    remaining: float
    status: str
    timestamp: str
    timestamp_ms: int = 0


# Conditional (algo) order types the exchange counts against its per-symbol
# stop-order quota (Binance -4045 "Reach max stop order limit").
ALGO_ORDER_TYPES = frozenset(
    {
        "STOP",
        "STOP_MARKET",
        "TAKE_PROFIT",
        "TAKE_PROFIT_MARKET",
        "TRAILING_STOP_MARKET",
    }
)


class OrphanOrderItem(BaseModel):
    order_id: str
    symbol: str
    side: str
    order_type: str
    client_order_id: str
    stop_price: float
    amount: float
    reason: str


class OrphanOrderRef(BaseModel):
    order_id: str
    symbol: str


class OrphanCleanupRequest(BaseModel):
    orders: list[OrphanOrderRef]


class DashboardSnapshot(BaseModel):
    connection: ConnectionStatus
    pnl: PnLSummary
    equity_curve: list[EquityPoint]
    balances: list[BalanceItem]
    positions: list[PositionItem] = []
    open_orders: list[OpenOrderItem] = []
    markets: list[MarketTicker]
    strategies: list[StrategyItem]
    logs: list[ExecutionLog]
    portfolio_exposure: dict[str, object] = Field(default_factory=dict)
    drift_status: dict[str, object] = Field(default_factory=dict)
    radar_guard: dict[str, object] = Field(default_factory=dict)


def _mask_key(key: str) -> str:
    clean = key.strip()
    if len(clean) <= 8:
        return "*" * len(clean)
    return f"{clean[:4]}****{clean[-4:]}"


def _now_iso() -> str:
    return format_hms()


def _to_strategy_item(s: RuntimeStrategy) -> StrategyItem:
    return StrategyItem(
        id=s.id,
        name=s.name,
        strategy_type=s.strategy_type,
        tier=s.tier,
        symbol=s.symbol,
        status=s.status,
        allocated_capital=s.allocated_capital,
        allocation_pct=s.allocation_pct,
        pnl=s.total_pnl,
        pnl_pct=s.total_pnl_pct,
        trades_count=s.trades_count,
        position_summary=s.position_summary,
        signal_summary=s.signal_summary,
        last_updated=s.last_updated,
        notify_enabled=s.notify_enabled,
        enabled=s.enabled,
        shadow_only=s.shadow_only,
    )


class DashboardState:
    """Single-process state for local quant dashboard with real-time strategy engine."""

    def __init__(
        self,
        seed: int = 42,
        enable_public_market_fetch: bool = True,
        database_url: str | None = None,
        auto_load_saved: bool = True,
        enable_background_worker: bool = True,
        worker_interval_sec: float = 1.5,
        enable_ws_feed: bool = True,
    ) -> None:
        self._rng = random.Random(seed)
        self._enable_public_market_fetch = enable_public_market_fetch
        self._enable_background_worker = enable_background_worker
        self._worker_interval_sec = max(0.05, float(worker_interval_sec))
        self._enable_ws_feed = enable_ws_feed and enable_public_market_fetch
        self._saved_locally = False
        self._runtime_restored = False
        self._started_at_ts: float = time.time()
        self._started_at_iso: str = _now_iso()
        self._debug_key_lock = threading.Lock()
        self._database_url = database_url or resolve_database_url()
        self._db = Database(self._database_url)
        if database_url is None:
            self._migrate_legacy_state()
        self._lock = threading.Lock()
        self._mode: Literal["demo", "live"] = "demo"
        self._exchange_id: str = "binance"
        self._market_type: Literal["spot", "future"] = "future"
        self._leverage: int = 3
        self._sandbox: bool = True
        self._proxy: str | None = None
        self._api_key: str = ""
        self._api_secret: str = ""
        self._passphrase: str = ""
        self._last_error: str | None = None
        self._connect_notice: str = ""
        self._exchange: ccxt.Exchange | None = None

        # Public market data client cache (no API key needed for real-time tickers)
        self._public_exchange: ccxt.Exchange | None = None
        self._public_exchange_id: str | None = None
        self._futures_public_exchange: ccxt.Exchange | None = None
        self._futures_exchange_lock = threading.Lock()
        self._market_source: str = "离线模拟数据"
        self._cached_markets: list[MarketTicker] = []
        self._last_market_fetch_ts: float = 0.0
        self._market_cache_ttl_sec: float = 0.9
        self._public_retry_after_ts: float = 0.0
        self._history_seeded: bool = False
        self._funding_rates_pct: dict[str, float] = {s: 0.01 for s in DEFAULT_SYMBOLS}
        self._last_funding_fetch_ts: float = 0.0
        self._funding_fetching: bool = False
        self._futures_pro_targets: dict[str, float] = {}
        self._last_futures_pro_ts: float = 0.0
        self._last_futures_pro_closed_hour: int = -1
        self._futures_pro_fetching: bool = False
        self._fusion_targets: dict[str, float] = {}
        self._last_fusion_closed_hour: int = -1
        self._fusion_cfg = FusionConfig()
        self._futures_pro_cfg = _build_futures_pro_cfg_from_env()
        self._macro_trend_cfg: MacroTrendConfig = _build_macro_trend_cfg_from_env()
        self._macro_trend_targets: dict[str, float] = {}
        self._macro_trend_meta: dict[str, object] = {}
        self._last_macro_trend_closed_hour: int = -1
        self._dip_buyer_cfg: DipBuyerConfig = DipBuyerConfig()
        self._dip_buyer_targets: dict[str, float] = {}
        self._dip_buyer_meta: dict[str, object] = {}
        self._last_dip_buyer_closed_hour: int = -1
        self._cs_neutral_cfg: CSNeutralConfig = _build_cs_neutral_cfg_from_env()
        self._cs_neutral_targets: dict[str, float] = {}
        self._cs_neutral_meta: dict[str, object] = {}
        self._last_cs_neutral_ts: float = 0.0
        self._last_cs_neutral_closed_hour: int = -1
        self._cs_neutral_fetching: bool = False
        self._last_cs50_price_ts: float = 0.0
        self._cs50_price_fetching: bool = False
        self._last_intraday_persist_ts: float = 0.0
        self._last_intraday_prune_ts: float = 0.0
        self._liq_gate_usd: float = float(os.getenv("QUANT_LIQ_GATE_USD", "5000000"))
        self._spread_gate_bps: float = float(os.getenv("QUANT_SPREAD_GATE_BPS", "12.0"))
        self._liq_short_block_usd: float = float(
            os.getenv("QUANT_LIQ_SHORT_BLOCK_USD", "3000000")
        )
        self._liq_gate_until_mono: float = 0.0
        self._liq_gate_reason: str = ""
        self._liq_short_block_until_mono: float = 0.0
        self._cs50_ohlcv_cache: dict[str, pd.DataFrame] = {}
        self._cs50_prem_cache: dict[str, pd.Series] = {}
        self._cs50_fund_cache: dict[str, pd.Series] = {}
        self._deriv_1h_cache: dict[str, dict[str, pd.Series]] = {}
        self._deriv_funding_cache: dict[str, pd.Series] = {}
        self._futures_pro_crowding_info: dict[str, object] = {}
        self._futures_pro_stops: dict[str, dict[str, float]] = {}
        self._crowding_degraded_since: float = 0.0
        self._crowding_degraded_alert_active: bool = False
        self._crowding_degraded_alert_sec: float = 7200.0
        self._whale_signals: dict[str, WhaleSignal] = {}
        self._last_whale_ts: float = 0.0
        self._whale_fetching: bool = False
        self._micro_whale_cache: dict[str, tuple[tuple[int, float, float], WhaleSignal]] = {}

        # Live mode state (strictly separated from Demo mock equity)
        self._live_equity_history: deque[EquityPoint] = deque(maxlen=120)
        self._live_eq_stats_cache: dict[str, float] | None = None
        self._live_eq_stats_ts: float = 0.0
        self._live_eq_stats_day: str = ""
        self._live_available_capital: float = 10_000.0
        self._live_account_fees: float = 0.0
        self._live_account_logs: deque[ExecutionLog] = deque(maxlen=40)
        self._live_open_orders: list[OpenOrderItem] = []
        self._last_open_orders_ts: float = 0.0
        self._extra_price_cache: dict[str, float] = {}
        self._last_extra_price_ts: float = 0.0
        self._price_ts: dict[str, float] = {}
        self._price_ttl_sec: float = max(
            5.0, float(os.getenv("QUANT_PRICE_TTL_SEC", "30") or 30.0)
        )
        self._cs50_price_error: str | None = None
        self._last_trades_fetch_ts: float = 0.0
        self._trades_fetching: bool = False
        self._live_reset_epoch_ms: int = 0
        self._exchange_io_lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._public_futures_io_lock = threading.Lock()
        self._whale_thread_local = threading.local()
        self._resetting: bool = False
        self._last_saved_trade_count: int = 0
        self._last_runtime_save_ts: float = 0.0
        self._state_dirty: bool = False
        self._tick_error: str | None = None
        self._last_positions_fetch_ok: bool = True
        self._live_zero_eq_streak: int = 0
        self._worker_stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._worker_ticks: int = 0
        self._worker_last_tick_at: str = ""
        self._latest_snapshot: DashboardSnapshot | None = None
        self._snapshot_lock = threading.Lock()
        self._step_lock = threading.Lock()
        self._ohlcv_1h_cache: dict[str, pd.DataFrame] = {}
        self._ws_feed: BinanceWebSocketFeed | None = (
            BinanceWebSocketFeed(DEFAULT_SYMBOLS, proxy=self._proxy)
            if self._enable_ws_feed
            else None
        )
        # Major-coin order-flow microstructure feed (public streams, no keys needed).
        self._micro_symbols = _parse_micro_symbols()
        enable_micro_feed = (
            (os.getenv("QUANT_ENABLE_MICRO_FEED", "1") or "1").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self._micro_feed: MicroStructureFeed | None = (
            MicroStructureFeed(
                self._micro_symbols,
                proxy=self._proxy,
                on_bar_close=self._on_micro_bar_close,
            )
            if (self._enable_ws_feed and enable_micro_feed)
            else None
        )
        self._micro_bar_buffer: list[dict] = []
        self._micro_bar_buffer_lock = threading.Lock()
        self._rt_jobs_lock = threading.Lock()
        self._last_micro_flush_ts: float = 0.0
        self._last_ledger_ts: float = 0.0
        self._last_label_ts: float = 0.0
        self._last_micro_ledger_bar: dict[str, int] = {}
        self._last_whale_ledger_bar: dict[str, int] = {}
        self._whale_oi_cache: dict[str, tuple[float, float, float]] = {}
        self._last_micro_whale_ts: float = 0.0
        self._reconciler = PositionReconciler()
        self._last_reconcile_ts: float = 0.0
        self._last_reconcile_report: ReconcileReport | None = None
        self._reconcile_mismatch_streak: int = 0
        self._reconcile_alert_active: bool = False
        self._last_drift_check_ts: float = 0.0
        self._last_drift_alert_ts: float = 0.0
        self._cached_drift_status: dict[str, object] = {}
        self._liq_warn_dist_pct: float = max(
            5.0, float(os.getenv("QUANT_LIQ_WARN_DIST_PCT", "20.0") or 20.0)
        )
        self._liq_alert_dist_pct: float = max(
            2.0, float(os.getenv("QUANT_LIQ_ALERT_DIST_PCT", "12.0") or 12.0)
        )
        self._liq_proximity_halted: bool = False
        self._liq_risk_summary: dict[str, object] = {
            "status": "OK",
            "min_liq_dist_pct": None,
            "warn_dist_pct": self._liq_warn_dist_pct,
            "alert_dist_pct": self._liq_alert_dist_pct,
            "at_risk_positions": [],
            "last_liq_event": None,
        }
        self._risk_guard = AccountRiskGuard()
        self._collection_only = False
        self._notifier = WebhookNotifier(proxy=self._proxy)
        self._radar_guard = RadarGuardEngine()
        self._user_ws: BinanceUserDataStream | None = None
        self._cached_live_balances: list[BalanceItem] = []
        self._cached_live_total_eq: float = 0.0
        self._cached_live_positions: list[PositionItem] = []
        self._last_account_rest_ts: float = 0.0
        self._account_dirty: bool = True
        self._trades_dirty: bool = True
        self._open_orders_dirty: bool = True

        # Real-time tick-by-tick strategy engine
        self._engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
        self._engine.market_type = self._market_type
        self._engine.leverage = self._leverage
        self._engine.set_exchange_io_lock(self._exchange_io_lock)
        self._engine.set_order_error_callback(self._on_order_error)
        self._engine.set_maker_attempt_callback(self._record_maker_attempt)
        self._engine.set_fill_confirmed_callback(self._on_fill_confirmed)
        self._engine.set_trade_failed_callback(self._on_trade_failed)
        self._engine._on_trade_callback = self._on_engine_trade

        # Fallback prices & sparklines (used before first live fetch or in offline tests)
        self._prices: dict[str, float] = dict(_BASE_PRICES)
        self._changes_24h: dict[str, float] = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
        self._open_24h: dict[str, float] = {
            sym: p * (1.0 + self._rng.uniform(-0.025, 0.025)) for sym, p in _BASE_PRICES.items()
        }
        self._sparklines: dict[str, deque[float]] = {}
        for sym, p in self._prices.items():
            pts = [p * (1.0 + self._rng.uniform(-0.008, 0.008)) for _ in range(24)]
            pts[-1] = p
            self._sparklines[sym] = deque(pts, maxlen=36)
            if not enable_public_market_fetch:
                self._engine.seed_history(sym, pts)

        # Demo base equity curve (40 points)
        now = datetime.now(display_tz())
        self._initial_equity = 20_000.0
        self._equity_history: deque[EquityPoint] = deque(maxlen=90)
        eq = self._initial_equity
        for i in range(39, -1, -1):
            eq *= 1.0 + self._rng.uniform(-0.0015, 0.0020)
            ts = (now - timedelta(minutes=i * 15)).strftime("%H:%M")
            self._equity_history.append(EquityPoint(timestamp=ts, equity=round(eq, 2)))
        self._demo_base_equity = self._equity_history[-1].equity

        try:
            saved_reset = self._db.get_setting("live_reset_epoch_ms", 0)
            self._live_reset_epoch_ms = int(saved_reset or 0)
        except Exception:  # noqa: BLE001
            self._live_reset_epoch_ms = 0

        if auto_load_saved:
            # Mute before reconnecting the user stream, then pause restored strategies.
            self._collection_only = bool(self._db.get_setting("collection_only", False))
            self._notifier.muted = self._collection_only
            self._load_saved_credentials()
            self._load_runtime_state()
            self._load_strategy_params()
            self._load_radar_guard_config()
            if self._collection_only:
                self._apply_collection_only(True)

    def _save_runtime_state(self, force: bool = False) -> None:
        """Persist enabled strategies, allocations, positions, and logs to the database.

        ``force=True`` marks a critical state change (start/stop-all, reset, DB
        switch, risk trip…): the tick-loop throttle never applies to these direct
        calls, and on failure the dirty flag makes the next tick retry at once
        instead of waiting out the 10s window.
        """
        with self._save_lock:
            try:
                payload = self._engine.export_state()
                payload["risk_guard"] = self._risk_guard.export_state()
                self._db.save_runtime_state(payload)
                self._last_runtime_save_ts = time.monotonic()
                self._last_saved_trade_count = sum(
                    s.trades_count for s in self._engine.strategies
                )
                self._state_dirty = False
            except Exception as exc:  # noqa: BLE001
                # 持久化失败不能再被静默吞掉：至少让日志面板/日志文件可见
                self._state_dirty = True
                logger.error("策略运行状态持久化失败: %s", exc, exc_info=True)
                err_msg = f"状态持久化失败: {exc}"
                self._last_error = err_msg
                self._tick_error = err_msg

    def _force_save_runtime_state(self) -> None:
        """Critical state change: save now (never wait for the tick throttle) and
        keep the dirty flag set on failure so the next tick retries immediately."""
        self._state_dirty = True
        self._save_runtime_state(force=True)


    def _load_runtime_state(self) -> None:
        try:
            raw = self._db.load_runtime_state()
            if isinstance(raw, dict):
                self._engine.import_state(raw)
                raw_risk = raw.get("risk_guard")
                if isinstance(raw_risk, dict):
                    self._risk_guard.import_state(raw_risk)
                    self._engine.risk_halted = self._risk_guard.status().tripped
                self._runtime_restored = True
                self._last_saved_trade_count = sum(
                    s.trades_count for s in self._engine.strategies
                )
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"恢复策略运行状态失败: {exc}"

    def _save_credentials(self, req: ConnectRequest) -> None:
        payload = {
            "exchange_id": req.exchange_id,
            "market_type": req.market_type,
            "leverage": req.leverage,
            "api_key": req.api_key.strip(),
            "api_secret": req.api_secret.strip(),
            "passphrase": req.passphrase.strip(),
            "proxy": req.proxy.strip() if req.proxy and req.proxy.strip() else None,
            "sandbox": req.sandbox,
        }
        self._db.set_setting("api_credentials", payload)
        self._saved_locally = True

    def _delete_saved_credentials(self) -> None:
        self._db.delete_setting("api_credentials")
        self._saved_locally = False

    def _load_saved_credentials(self) -> None:
        try:
            raw = self._db.get_setting("api_credentials")
            if isinstance(raw, dict) and raw.get("api_key") and raw.get("api_secret"):
                req = ConnectRequest(**raw, remember=True)
                self._saved_locally = True
                self.connect(req)
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"读取数据库保存的 API 配置失败: {exc}"

    def _migrate_legacy_state(self) -> None:
        """One-time migration of legacy JSON files (pre-database) into the database."""
        state_dir = Path(os.environ.get("QUANT_STATE_DIR", ".")).expanduser()
        cred_file = state_dir / ".env.api.json"
        if self._db.get_setting("api_credentials") is None and cred_file.exists():
            try:
                raw = json.loads(cred_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("api_key") and raw.get("api_secret"):
                    self._db.set_setting("api_credentials", raw)
            except Exception:  # noqa: BLE001
                pass

        runtime_file = state_dir / ".env.runtime_state.json"
        if self._db.load_runtime_state() is None and runtime_file.exists():
            try:
                raw = json.loads(runtime_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._db.save_runtime_state(raw)
            except Exception:  # noqa: BLE001
                pass

    def connect(self, req: ConnectRequest) -> ConnectionStatus:
        """Store API credentials in memory/disk and verify connectivity with ccxt."""
        with self._step_lock:
            prev_mode = self._mode
            prev_exchange_id = self._exchange_id
            prev_market_type = self._market_type
            prev_leverage = self._leverage
            prev_sandbox = self._sandbox
            prev_proxy = self._proxy
            prev_api_key = self._api_key
            prev_api_secret = self._api_secret
            prev_passphrase = self._passphrase
            prev_futures_public = self._futures_public_exchange

            self._connect_notice = ""
            self._exchange_id = req.exchange_id
            self._market_type = req.market_type
            self._leverage = req.leverage
            self._sandbox = req.sandbox
            self._proxy = req.proxy.strip() if req.proxy and req.proxy.strip() else None
            self._api_key = req.api_key.strip()
            self._api_secret = req.api_secret.strip()
            self._passphrase = req.passphrase.strip()
            self._futures_public_exchange = None
            self._engine.market_type = req.market_type
            self._engine.leverage = req.leverage

            if not self._api_key or not self._api_secret:
                self._mode = "demo"
                self._exchange = None
                self._public_exchange = None
                self._public_exchange_id = None
                self._public_retry_after_ts = 0.0
                self._last_error = "请填写完整的 API Key 和 API Secret（当前保持演示模式）"
                return self._connection_status()

            try:
                exchange_cls = getattr(ccxt, self._exchange_id)
                default_type = (
                    ("future" if self._exchange_id == "binance" else "swap")
                    if self._market_type == "future"
                    else "spot"
                )
                params: dict[str, object] = {
                    "apiKey": self._api_key,
                    "secret": self._api_secret,
                    "enableRateLimit": True,
                    "timeout": 15000,
                    "options": {
                        "defaultType": default_type,
                        "warnOnFetchOpenOrdersWithoutSymbol": False,
                    },
                }
                if self._passphrase:
                    params["password"] = self._passphrase
                if self._proxy:
                    params["proxies"] = {"http": self._proxy, "https": self._proxy}

                ex: ccxt.Exchange = exchange_cls(params)
                if self._sandbox:
                    if (
                        self._exchange_id == "binance"
                        and self._market_type == "future"
                        and hasattr(ex, "enable_demo_trading")
                    ):
                        ex.enable_demo_trading(True)
                    elif hasattr(ex, "set_sandbox_mode"):
                        try:
                            ex.set_sandbox_mode(True)
                        except Exception:  # noqa: BLE001
                            if hasattr(ex, "enable_demo_trading"):
                                ex.enable_demo_trading(True)
                            else:
                                raise

                with self._exchange_io_lock:
                    ex.fetch_balance()
                    if hasattr(ex, "load_markets"):
                        try:
                            ex.load_markets()
                        except Exception:  # noqa: BLE001
                            pass
                self._exchange = ex
                self._mode = "live"
                self._last_error = None

                # 账户级写设置（单向持仓模式）
                if self._market_type == "future" and hasattr(ex, "set_position_mode"):
                    try:
                        with self._exchange_io_lock:
                            ex.set_position_mode(False)
                    except Exception as exc:  # noqa: BLE001
                        err_txt = str(exc)
                        if (
                            "no need to change" not in err_txt.lower()
                            and "-4059" not in err_txt
                        ):
                            self._last_error = (
                                f"提示: 自动切换单向持仓模式未完成 ({err_txt})，"
                                "请确认账户非双向持仓或先平仓"
                            )

                # Leverage-change flattening (user-confirmed). The reset below wipes the
                # strategy ledger while exchange positions remain, which used to orphan
                # them: close ledger legs first, then sweep the leftover exchange book.
                if req.flatten_on_leverage_change and self._market_type == "future":
                    n_ledger = self._engine.flatten_all_positions(
                        self._prices, exchange=ex, is_sandbox=self._sandbox
                    )
                    closed_syms, canceled, errs = self._flatten_exchange_book(ex)
                    parts = [
                        f"杠杆 {prev_leverage}x→{req.leverage}x: 已平掉 {n_ledger} 个策略仓位"
                    ]
                    if closed_syms:
                        parts.append(f"另平掉 {len(closed_syms)} 个交易所遗留持仓")
                    if canceled:
                        parts.append(f"撤销 {canceled} 笔挂单")
                    if errs:
                        parts.append(f"部分操作异常: {'; '.join(errs[:3])}")
                    self._connect_notice = "；".join(parts)
                    if errs:
                        self._last_error = f"杠杆变更自动平仓异常: {'; '.join(errs)}"

                # Cleanly reset live account history, risk baseline & strategy PnL on connect
                self._live_equity_history.clear()
                self._invalidate_live_eq_stats()
                if prev_mode != "live":
                    # A reconnect must never clear a tripped breaker or the equity peak.
                    self._risk_guard.reset_breaker(0.0)
                    self._engine.risk_halted = False
                self._live_account_fees = 0.0
                self._live_account_logs.clear()
                self._live_open_orders = []
                self._extra_price_cache.clear()
                self._last_extra_price_ts = 0.0
                self._last_trades_fetch_ts = 0.0
                self._last_open_orders_ts = 0.0
                self._live_zero_eq_streak = 0
                self._last_positions_fetch_ok = True
                if prev_api_key and self._api_key != prev_api_key:
                    self._live_reset_epoch_ms = 0
                    try:
                        self._db.delete_setting("live_reset_epoch_ms")
                    except Exception:  # noqa: BLE001
                        pass
                self._engine.reset(clear_ticks=False)
                self._engine.clear_symbol_quarantine()
                self._engine.clear_leverage_cache()
                self._last_cs_neutral_closed_hour = -1
                with self._exchange_io_lock:
                    self._refresh_open_orders(ex)

                if req.remember:
                    self._save_credentials(req)
                else:
                    self._delete_saved_credentials()
            except Exception as exc:  # noqa: BLE001
                failed_ex_id = self._exchange_id
                self._exchange_id = prev_exchange_id
                self._market_type = prev_market_type
                self._leverage = prev_leverage
                self._sandbox = prev_sandbox
                self._proxy = prev_proxy
                self._api_key = prev_api_key
                self._api_secret = prev_api_secret
                self._passphrase = prev_passphrase
                self._futures_public_exchange = prev_futures_public
                self._engine.market_type = prev_market_type
                self._engine.leverage = prev_leverage
                self._exchange = None
                self._mode = "demo"
                self._last_error = f"连接 {failed_ex_id} 失败（已回退演示模式）: {exc}"

            if self._ws_feed is not None:
                self._ws_feed.set_proxy(self._proxy)
            if self._micro_feed is not None:
                self._micro_feed.set_proxy(self._proxy)
            self._notifier.set_proxy(self._proxy)
            self._stop_user_ws()
            if (
                self._mode == "live"
                and self._exchange is not None
                and self._exchange_id == "binance"
                and self._market_type == "future"
                and self._enable_ws_feed
            ):
                self._start_user_ws(self._exchange)
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._cached_live_balances = []
            self._cached_live_positions = []
            self._cached_live_total_eq = 0.0
            self._last_reconcile_report = None
            self._last_reconcile_ts = 0.0
            self._reconcile_mismatch_streak = 0
            self._reconcile_alert_active = False
            self._invalidate_snapshot_cache()
            return self._connection_status()

    def disconnect(self) -> ConnectionStatus:
        """Clear API credentials from memory and disk, and return to Demo mode."""
        with self._step_lock:
            self._stop_user_ws()
            with self._exchange_io_lock:
                self._exchange = None
            self._mode = "demo"
            self._api_key = ""
            self._api_secret = ""
            self._passphrase = ""
            self._futures_public_exchange = None
            self._live_equity_history.clear()
            self._invalidate_live_eq_stats()
            self._live_account_logs.clear()
            self._live_open_orders = []
            self._live_account_fees = 0.0
            self._live_reset_epoch_ms = 0
            try:
                self._db.delete_setting("live_reset_epoch_ms")
            except Exception:  # noqa: BLE001
                pass
            self._cached_live_balances = []
            self._cached_live_positions = []
            self._cached_live_total_eq = 0.0
            self._live_zero_eq_streak = 0
            self._last_positions_fetch_ok = True
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._last_error = None
            if self._ws_feed is not None:
                self._ws_feed.set_proxy(None)
            if self._micro_feed is not None:
                self._micro_feed.set_proxy(None)
            self._notifier.set_proxy(None)
            self._last_reconcile_report = None
            self._last_reconcile_ts = 0.0
            self._reconcile_mismatch_streak = 0
            self._reconcile_alert_active = False
            self._engine.reset(clear_ticks=False)
            self._engine.clear_symbol_quarantine()
            self._engine.clear_leverage_cache()
            self._last_cs_neutral_closed_hour = -1
            self._delete_saved_credentials()
            self._save_runtime_state()
            self._invalidate_snapshot_cache()
            return self._connection_status()

    def toggle_strategy(self, strategy_id: str) -> StrategyItem | None:
        with self._step_lock:
            if self._collection_only:
                raise ValueError("仅采集模式下不能切换策略")
            if self._radar_guard.get_config().guard_only_mode:
                target = next((s for s in self._engine.strategies if s.id == strategy_id), None)
                if target is not None and target.status != "running":
                    raise ValueError("辅助盯盘模式已开启，禁止启动自动策略；请先关闭辅助盯盘模式")
            updated = self._engine.toggle_strategy(
                strategy_id, self._prices, exchange=self._exchange, is_sandbox=self._sandbox
            )
            if updated:
                self._force_save_runtime_state()
                self._invalidate_snapshot_cache()
            return _to_strategy_item(updated) if updated else None

    def toggle_strategy_notify(self, strategy_id: str) -> StrategyItem | None:
        updated = self._engine.toggle_notify(strategy_id)
        if updated:
            self._save_runtime_state()
            self._invalidate_snapshot_cache()
        return _to_strategy_item(updated) if updated else None

    def toggle_strategy_shadow(self, strategy_id: str) -> StrategyItem | None:
        updated = self._engine.toggle_shadow(strategy_id)
        if updated:
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
        return _to_strategy_item(updated) if updated else None

    @staticmethod
    def _param_schema_by_id(group_id: str) -> dict[str, object] | None:
        for schema in _STRATEGY_PARAM_SCHEMAS:
            if schema["id"] == group_id:
                return schema
        return None

    @staticmethod
    def _default_group_values(group_id: str) -> dict[str, object]:
        if group_id == "cs-neutral-50":
            cfg = _build_cs_neutral_cfg_from_env()
            return {
                "factor_beta_mode": cfg.factor_beta_mode,
                "gross_target": cfg.gross_target,
                "max_single": cfg.max_single,
                "rebal_every": cfg.rebal_every,
                "stagger_slots": cfg.stagger_slots,
                "kf_beta_q": cfg.kf_beta_q,
                "kf_beta_huber_k": cfg.kf_beta_huber_k,
                "leg_hard_stop_pct": cfg.leg_hard_stop_pct,
            }
        if group_id == "macro-trend-majors":
            cfg_m = _build_macro_trend_cfg_from_env()
            return {
                "short_scale": cfg_m.short_scale,
                "target_daily_vol": cfg_m.target_daily_vol,
                "max_gross_leverage": cfg_m.max_gross_leverage,
                "rebalance_every": cfg_m.rebalance_every,
                "stagger_slots": cfg_m.stagger_slots,
                "turnover_buffer": cfg_m.turnover_buffer,
            }
        if group_id == "futures-pro-v4":
            cfg_f = _build_futures_pro_cfg_from_env()
            return {
                "crowding_scope": cfg_f.crowding_scope,
                "max_gross_leverage": cfg_f.max_gross_leverage,
                "target_daily_vol": cfg_f.target_daily_vol,
                "rebalance_every": cfg_f.rebalance_every,
                "turnover_buffer": cfg_f.turnover_buffer,
            }
        if group_id == "order-veto-gate":
            return {
                "max_order_notional_pct": max(
                    0.05,
                    float(os.getenv("QUANT_VETO_MAX_ORDER_NOTIONAL_PCT", "0.60") or 0.60),
                ),
                "max_gross_leverage": max(
                    0.25,
                    float(os.getenv("QUANT_VETO_MAX_GROSS_LEV", "2.5") or 2.5),
                ),
                "max_orders_per_min": max(
                    5,
                    int(os.getenv("QUANT_VETO_MAX_ORDERS_PER_MIN", "30") or 30),
                ),
            }
        return {}

    def _current_group_values(self, group_id: str) -> dict[str, object]:
        if group_id == "cs-neutral-50":
            cfg = self._cs_neutral_cfg
            return {
                "factor_beta_mode": cfg.factor_beta_mode,
                "gross_target": cfg.gross_target,
                "max_single": cfg.max_single,
                "rebal_every": cfg.rebal_every,
                "stagger_slots": cfg.stagger_slots,
                "kf_beta_q": cfg.kf_beta_q,
                "kf_beta_huber_k": cfg.kf_beta_huber_k,
                "leg_hard_stop_pct": cfg.leg_hard_stop_pct,
            }
        if group_id == "macro-trend-majors":
            cfg_m = self._macro_trend_cfg
            return {
                "short_scale": cfg_m.short_scale,
                "target_daily_vol": cfg_m.target_daily_vol,
                "max_gross_leverage": cfg_m.max_gross_leverage,
                "rebalance_every": cfg_m.rebalance_every,
                "stagger_slots": cfg_m.stagger_slots,
                "turnover_buffer": cfg_m.turnover_buffer,
            }
        if group_id == "futures-pro-v4":
            cfg_f = self._futures_pro_cfg
            return {
                "crowding_scope": cfg_f.crowding_scope,
                "max_gross_leverage": cfg_f.max_gross_leverage,
                "target_daily_vol": cfg_f.target_daily_vol,
                "rebalance_every": cfg_f.rebalance_every,
                "turnover_buffer": cfg_f.turnover_buffer,
            }
        if group_id == "order-veto-gate":
            with self._engine._lock:
                return {
                    "max_order_notional_pct": self._engine._veto_max_order_notional_pct,
                    "max_gross_leverage": self._engine._veto_max_gross_leverage,
                    "max_orders_per_min": self._engine._veto_max_orders_per_min,
                }
        return {}

    def _validate_and_coerce_group_params(
        self, schema: dict[str, object], raw_params: dict[str, object]
    ) -> dict[str, object]:
        fields = schema["fields"]
        assert isinstance(fields, list)
        by_key = {str(f["key"]): f for f in fields if isinstance(f, dict)}
        unknown = sorted(k for k in raw_params if k not in by_key)
        if unknown:
            raise ValueError(f"包含未定义的参数项: {', '.join(unknown)}")
        coerced: dict[str, object] = {}
        for k, v in raw_params.items():
            f = by_key[k]
            kind = str(f["kind"])
            label = str(f.get("label") or k)
            if kind == "enum":
                opts = f.get("options") or []
                allowed = {str(o["value"]) for o in opts if isinstance(o, dict)}
                sv = str(v).strip()
                if sv not in allowed:
                    raise ValueError(f"{label} 必须是 {sorted(allowed)} 之一")
                coerced[k] = sv
            elif kind == "int":
                if isinstance(v, bool):
                    raise ValueError(f"{label} 必须是整数")
                try:
                    fv = float(v)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{label} 必须是有效整数") from exc
                if not math.isfinite(fv) or not fv.is_integer():
                    raise ValueError(f"{label} 必须是整数")
                iv = int(fv)
                lo = int(f["min"])  # type: ignore[arg-type]
                hi = int(f["max"])  # type: ignore[arg-type]
                if iv < lo or iv > hi:
                    raise ValueError(f"{label} 超出允许范围 [{lo}, {hi}]")
                coerced[k] = iv
            elif kind == "float":
                if isinstance(v, bool):
                    raise ValueError(f"{label} 必须是数值")
                try:
                    fv = float(v)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{label} 必须是有效数值") from exc
                if not math.isfinite(fv):
                    raise ValueError(f"{label} 必须是有限数值")
                lo_f = float(f["min"])  # type: ignore[arg-type]
                hi_f = float(f["max"])  # type: ignore[arg-type]
                if fv < lo_f - 1e-12 or fv > hi_f + 1e-12:
                    raise ValueError(f"{label} 超出允许范围 [{lo_f}, {hi_f}]")
                coerced[k] = round(fv, 6)
        return coerced

    def _apply_group_params(self, group_id: str, updates: dict[str, object]) -> None:
        if not updates:
            return
        if group_id == "cs-neutral-50":
            merged = self._cs_neutral_cfg.model_dump()
            merged.update(updates)
            validated = CSNeutralConfig.model_validate(merged)
            with self._lock:
                self._cs_neutral_cfg = validated
                self._last_cs_neutral_closed_hour = -1
                self._last_cs_neutral_ts = 0.0
        elif group_id == "macro-trend-majors":
            merged = self._macro_trend_cfg.model_dump()
            merged.update(updates)
            validated_m = MacroTrendConfig.model_validate(merged)
            with self._lock:
                self._macro_trend_cfg = validated_m
                self._last_macro_trend_closed_hour = -1
                self._last_futures_pro_ts = 0.0
        elif group_id == "futures-pro-v4":
            merged = self._futures_pro_cfg.model_dump()
            merged.update(updates)
            validated_f = FuturesProConfig.model_validate(merged)
            with self._lock:
                self._futures_pro_cfg = validated_f
                self._last_futures_pro_closed_hour = -1
                self._last_futures_pro_ts = 0.0
        elif group_id == "order-veto-gate":
            with self._engine._lock:
                if "max_order_notional_pct" in updates:
                    self._engine._veto_max_order_notional_pct = float(
                        updates["max_order_notional_pct"]  # type: ignore[arg-type]
                    )
                if "max_gross_leverage" in updates:
                    self._engine._veto_max_gross_leverage = float(
                        updates["max_gross_leverage"]  # type: ignore[arg-type]
                    )
                if "max_orders_per_min" in updates:
                    self._engine._veto_max_orders_per_min = int(
                        updates["max_orders_per_min"]  # type: ignore[arg-type]
                    )

    def _build_param_group_payload(self, schema: dict[str, object]) -> dict[str, object]:
        gid = str(schema["id"])
        cur = self._current_group_values(gid)
        defaults = self._default_group_values(gid)
        fields_out: list[dict[str, object]] = []
        customized = False
        raw_fields = schema["fields"]
        assert isinstance(raw_fields, list)
        for f in raw_fields:
            if not isinstance(f, dict):
                continue
            k = str(f["key"])
            val = cur.get(k)
            dval = defaults.get(k)
            if isinstance(val, float) and isinstance(dval, float):
                if abs(val - dval) > 1e-9:
                    customized = True
            elif val != dval:
                customized = True
            item = dict(f)
            item["value"] = val
            item["default"] = dval
            fields_out.append(item)
        return {
            "id": gid,
            "title": schema["title"],
            "description": schema["description"],
            "customized": customized,
            "fields": fields_out,
        }

    def _load_strategy_params(self) -> None:
        try:
            saved = self._db.get_setting("strategy_params")
            if not isinstance(saved, dict):
                return
            for gid, raw_vals in saved.items():
                schema = self._param_schema_by_id(str(gid))
                if schema is None or not isinstance(raw_vals, dict):
                    continue
                try:
                    coerced = self._validate_and_coerce_group_params(schema, raw_vals)
                    self._apply_group_params(str(gid), coerced)
                except ValueError as exc:
                    logger.warning("Skipping invalid saved strategy_params[%s]: %s", gid, exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load saved strategy_params: %s", exc)

    def get_strategy_params(self) -> dict[str, object]:
        return {
            "groups": [self._build_param_group_payload(s) for s in _STRATEGY_PARAM_SCHEMAS],
        }

    def update_strategy_params(
        self, strategy_id: str, params: dict[str, object]
    ) -> dict[str, object] | None:
        schema = self._param_schema_by_id(strategy_id)
        if schema is None:
            return None
        coerced = self._validate_and_coerce_group_params(schema, params)
        self._apply_group_params(strategy_id, coerced)
        saved = self._db.get_setting("strategy_params")
        store = dict(saved) if isinstance(saved, dict) else {}
        store[strategy_id] = self._current_group_values(strategy_id)
        self._db.set_setting("strategy_params", store)
        self._invalidate_snapshot_cache()
        return self._build_param_group_payload(schema)

    def reset_strategy_params(self, strategy_id: str) -> dict[str, object] | None:
        schema = self._param_schema_by_id(strategy_id)
        if schema is None:
            return None
        defaults = self._default_group_values(strategy_id)
        self._apply_group_params(strategy_id, defaults)
        saved = self._db.get_setting("strategy_params")
        if isinstance(saved, dict) and strategy_id in saved:
            store = dict(saved)
            store.pop(strategy_id, None)
            self._db.set_setting("strategy_params", store)
        self._invalidate_snapshot_cache()
        return self._build_param_group_payload(schema)

    def set_strategy_enabled(
        self, strategy_id: str, enabled: bool | None = None
    ) -> StrategyItem | None:
        updated = self._engine.set_strategy_enabled(
            strategy_id,
            enabled,
            self._prices,
            exchange=self._exchange,
            is_sandbox=self._sandbox,
        )
        if updated:
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
        return _to_strategy_item(updated) if updated else None

    # --- Radar & Manual Position Bodyguard (Guard-Only Mode) ---

    def _load_radar_guard_config(self) -> None:
        try:
            saved = self._db.get_setting("radar_guard_config")
            if isinstance(saved, dict):
                cfg = self._radar_guard.update_config(saved)
                self._engine.guard_only_mode = self._collection_only or cfg.guard_only_mode
            else:
                self._engine.guard_only_mode = self._collection_only
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load saved radar_guard_config: %s", exc)

    def _save_radar_guard_config(self) -> None:
        try:
            self._db.set_setting(
                "radar_guard_config", self._radar_guard.get_config().model_dump()
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save radar_guard_config: %s", exc)

    def get_radar_guard_snapshot(self) -> dict[str, object]:
        webhook_ok = bool(self._risk_guard.config.webhook_url.strip())
        snapshot = self._radar_guard.snapshot_dict(webhook_configured=webhook_ok)
        snapshot["collection_only"] = self._collection_only
        return snapshot

    def _apply_collection_only(self, enabled: bool) -> None:
        self._collection_only = enabled
        self._notifier.muted = enabled
        self._engine.guard_only_mode = enabled or self._radar_guard.get_config().guard_only_mode
        if enabled:
            self._engine.pause_all_without_close()
            self._notifier.clear_error()

    def set_collection_only(self, enabled: bool) -> dict[str, object]:
        # Serialize with the worker so no tick spans the mode change.
        with self._step_lock:
            if enabled != self._collection_only:
                if enabled and self._has_inflight_engine_orders():
                    raise ValueError("有策略订单正在执行，请在执行结束后重试")
                self._db.set_setting("collection_only", enabled)
                self._apply_collection_only(enabled)
                self._force_save_runtime_state()
                self._invalidate_snapshot_cache()
            return self.get_radar_guard_snapshot()

    def update_radar_guard_config(
        self, raw: RadarGuardConfig | dict[str, object]
    ) -> dict[str, object]:
        prev = self._radar_guard.get_config()
        cfg = self._radar_guard.update_config(raw)
        entered_guard_only = (not prev.guard_only_mode) and cfg.guard_only_mode
        exited_guard_only = prev.guard_only_mode and (not cfg.guard_only_mode)
        self._engine.guard_only_mode = self._collection_only or cfg.guard_only_mode
        if entered_guard_only:
            paused_n = self._engine.pause_all_without_close()
            self._connect_notice = (
                f"🛡️ 已开启辅助盯盘模式：已暂停 {paused_n} 个自动策略（不平仓），"
                "已停用自动对账与策略发单"
            )
            self._radar_guard.record_external_event(
                symbol="",
                category="guard_mode",
                severity="info",
                title="🛡️ 已开启辅助盯盘模式",
                detail=(
                    f"已暂停 {paused_n} 个运行中策略（保留现有交易所持仓），"
                    "后续策略不会自动开仓或对账修仓。"
                ),
            )
            self._force_save_runtime_state()
        elif exited_guard_only:
            self._connect_notice = "已退出辅助盯盘模式，策略自动运行与对账已恢复待命"
            self._radar_guard.record_external_event(
                symbol="",
                category="guard_mode",
                severity="info",
                title="已关闭辅助盯盘模式",
                detail="策略启停与常规仓位对账已恢复。",
            )
            self._force_save_runtime_state()
        self._save_radar_guard_config()
        self._invalidate_snapshot_cache()
        return self.get_radar_guard_snapshot()

    def set_guard_only_mode(self, enabled: bool) -> dict[str, object]:
        cfg = self._radar_guard.get_config()
        cfg.guard_only_mode = bool(enabled)
        return self.update_radar_guard_config(cfg)

    def add_radar_price_alert(self, rule: PriceAlertRule) -> dict[str, object]:
        self._radar_guard.add_price_alert(rule)
        self._save_radar_guard_config()
        self._invalidate_snapshot_cache()
        return self.get_radar_guard_snapshot()

    def delete_radar_price_alert(self, rule_id: str) -> dict[str, object]:
        deleted = self._radar_guard.delete_price_alert(rule_id)
        if not deleted:
            raise KeyError(f"Price alert '{rule_id}' not found")
        self._save_radar_guard_config()
        self._invalidate_snapshot_cache()
        return self.get_radar_guard_snapshot()

    def set_bodyguard_position_override(
        self, symbol: str, override: PositionRuleOverride | None
    ) -> dict[str, object]:
        self._radar_guard.set_position_override(symbol, override)
        self._save_radar_guard_config()
        self._invalidate_snapshot_cache()
        return self.get_radar_guard_snapshot()

    def clear_radar_events(self) -> dict[str, object]:
        self._radar_guard.clear_events()
        self._invalidate_snapshot_cache()
        return self.get_radar_guard_snapshot()

    def _notify_radar_event(self, ev: RadarEvent) -> None:
        cfg = self._risk_guard.config
        if not (cfg.notify_alerts and cfg.webhook_url.strip()):
            return
        level: Literal["INFO", "ALERT"] = "ALERT" if ev.severity in ("warn", "alert") else "INFO"
        self._notifier.notify_async(
            cfg,
            event_key=f"radar:{ev.category}:{ev.symbol}:{ev.id}",
            title=ev.title,
            message=ev.detail,
            level=level,
            min_interval_sec=2.0,
        )
        ev.notified = True

    def close_manual_position(
        self, symbol: str, reason: str = "手动一键平仓"
    ) -> dict[str, object]:
        """Strictly reduceOnly market close for a single exchange futures position."""
        norm_sym = normalize_symbol(symbol)
        if not norm_sym or norm_sym == "/USDT":
            return {"ok": False, "detail": f"无效合约标的: {symbol}"}
        exchange = self._exchange
        if self._mode != "live" or exchange is None or self._market_type != "future":
            return {"ok": False, "detail": "仅在连接 U本位永续实盘/模拟盘账户后可执行平仓"}
        if not hasattr(exchange, "fetch_positions"):
            return {"ok": False, "detail": "当前交易所接口不支持 fetch_positions"}

        with self._exchange_io_lock:
            try:
                raw_positions = exchange.fetch_positions() or []
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "detail": f"读取持仓失败: {exc}"}

            matched: dict[str, object] | None = None
            for p in raw_positions:
                p_sym = normalize_symbol(str(p.get("symbol") or ""))
                contracts = float(p.get("contracts") or 0.0)
                if p_sym == norm_sym and abs(contracts) > 1e-8:
                    matched = p
                    break

            if matched is None:
                return {"ok": False, "detail": f"未找到 {norm_sym} 活跃持仓"}

            contracts = float(matched.get("contracts") or 0.0)
            side_raw = str(matched.get("side") or "").lower()
            is_short = side_raw == "short" or contracts < 0
            close_side = "buy" if is_short else "sell"
            raw_sym = str(matched.get("symbol") or f"{norm_sym}:USDT")
            close_qty = LiveStrategyEngine._format_order_qty(
                exchange, raw_sym, abs(contracts)
            )
            if close_qty <= 1e-8:
                return {
                    "ok": False,
                    "detail": f"{norm_sym} 数量 {abs(contracts):.6f} 不符合交易所精度/最小下单量",
                }
            try:
                order = exchange.create_order(
                    raw_sym,
                    "market",
                    close_side,
                    close_qty,
                    None,
                    {"reduceOnly": True},
                )
            except Exception as exc:  # noqa: BLE001
                ev_err = self._radar_guard.record_external_event(
                    symbol=norm_sym,
                    category="bodyguard_close_error",
                    severity="alert",
                    title=f"❌ {norm_sym} reduceOnly 平仓失败",
                    detail=f"{reason} · {exc}",
                )
                self._notify_radar_event(ev_err)
                self._invalidate_snapshot_cache()
                return {"ok": False, "detail": f"平仓失败: {exc}"}

        self._account_dirty = True
        self._trades_dirty = True
        self._open_orders_dirty = True
        order_id = str(order.get("id") or "") if isinstance(order, dict) else ""
        ev_ok = self._radar_guard.record_external_event(
            symbol=norm_sym,
            category="bodyguard_closed",
            severity="info",
            title=f"✅ 已 reduceOnly 平仓 {norm_sym}",
            detail=(
                f"{reason} · 方向 {'买入平空' if is_short else '卖出平多'} "
                f"{close_qty:g} 币" + (f" · 单号 {order_id}" if order_id else "")
            ),
        )
        self._notify_radar_event(ev_ok)
        self._invalidate_snapshot_cache()
        return {
            "ok": True,
            "symbol": norm_sym,
            "side": close_side,
            "qty": close_qty,
            "order_id": order_id,
            "detail": f"已发送 reduceOnly 市价平仓 {norm_sym} {close_qty:g}",
        }

    def reset_radar_account_peak(self) -> dict[str, object]:
        cur_eq = (
            float(self._cached_live_total_eq)
            if self._mode == "live" and self._cached_live_total_eq > 0.0
            else (
                float(self._live_equity_history[-1].equity)
                if self._mode == "live" and self._live_equity_history
                else (
                    float(self._equity_history[-1].equity)
                    if self._equity_history
                    else 0.0
                )
            )
        )
        res = self._radar_guard.reset_account_peak(cur_eq if cur_eq > 0.0 else None)
        self._radar_guard.record_external_event(
            symbol="",
            category="peak_reset",
            severity="info",
            title="🔄 已重置账户最大回撤峰值基准",
            detail=f"新峰值基准：${res['peak_equity']:,.2f}",
        )
        self._invalidate_snapshot_cache()
        return self.get_radar_guard_snapshot()

    def send_test_radar_alert(self) -> dict[str, object]:
        if self._collection_only:
            return {"ok": False, "detail": "仅采集模式已禁止通知"}
        cfg = self._risk_guard.config
        if not cfg.webhook_url.strip():
            return {
                "ok": False,
                "detail": "尚未配置 Webhook / Telegram Bot Token，请先到「风控通知」填写",
            }
        ev = self._radar_guard.record_external_event(
            symbol="",
            category="test_alert",
            severity="info",
            title="🧪 雷达与保镖测试通知",
            detail="这是一条来自手动盯盘保镖的测试推送，收到即代表通知链路正常。",
        )
        self._notify_radar_event(ev)
        self._invalidate_snapshot_cache()
        return {
            "ok": True,
            "detail": "已发送测试通知到已配置的推送通道",
            "radar_guard": self.get_radar_guard_snapshot(),
        }

    def _evaluate_radar_and_bodyguard(
        self,
        positions: list[PositionItem] | None = None,
        daily_pnl_usd: float = 0.0,
        total_equity: float = 0.0,
    ) -> None:
        if self._collection_only:
            return
        now_mono = time.monotonic()
        cfg = self._radar_guard.get_config()
        micro_bars: dict[str, list[object]] = {}
        if self._micro_feed is not None:
            for sym in cfg.watch_symbols:
                try:
                    bars = self._micro_feed.get_closed_bars(sym, limit=16)
                    if bars:
                        micro_bars[sym] = bars
                except Exception:  # noqa: BLE001
                    continue

        now_utc = datetime.now(UTC)
        mins_in_cycle = (now_utc.hour % 8) * 60 + now_utc.minute + now_utc.second / 60.0
        mins_to_funding = max(0.0, 480.0 - mins_in_cycle)

        with self._lock:
            prices_copy = dict(self._prices)
            funding_copy = dict(self._funding_rates_pct)

        has_open_pos = bool(
            positions and any(abs(float(p.contracts)) > 1e-8 for p in positions)
        )
        radar_events, cfg_changed = self._radar_guard.evaluate_radar(
            now_mono=now_mono,
            prices=prices_copy,
            funding_rates_pct=funding_copy,
            micro_bars_by_sym=micro_bars,
            mins_to_funding=mins_to_funding,
            has_open_position=has_open_pos,
        )
        if cfg_changed:
            self._save_radar_guard_config()

        pos_events: list[RadarEvent] = []
        close_reqs: list[dict[str, object]] = []
        if positions is not None:
            _, pos_events, close_reqs = self._radar_guard.evaluate_positions(
                now_mono=now_mono,
                positions=positions,
                daily_pnl_usd=daily_pnl_usd,
                today_ymd=today_ymd(),
                total_equity=total_equity,
            )

        for ev in radar_events + pos_events:
            self._notify_radar_event(ev)

        if close_reqs and self._mode == "live" and self._exchange is not None:
            for req in close_reqs:
                self.close_manual_position(
                    str(req["symbol"]),
                    reason=str(req.get("reason") or "保镖自动风控平仓"),
                )

    def set_all_aggressive(self, running: bool) -> list[StrategyItem]:
        with self._step_lock:
            if self._collection_only:
                if running:
                    raise ValueError("仅采集模式下不能启动策略")
                return [_to_strategy_item(s) for s in self._engine.strategies]
            if running and self._radar_guard.get_config().guard_only_mode:
                raise ValueError("辅助盯盘模式已开启，禁止启动自动策略；请先关闭辅助盯盘模式")
            self._engine.set_all_aggressive(
                running, self._prices, exchange=self._exchange, is_sandbox=self._sandbox
            )
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
            return [_to_strategy_item(s) for s in self._engine.strategies]

    def set_all_strategies(self, running: bool) -> list[StrategyItem]:
        with self._step_lock:
            if self._collection_only:
                if running:
                    raise ValueError("仅采集模式下不能启动策略")
                return [_to_strategy_item(s) for s in self._engine.strategies]
            if running and self._radar_guard.get_config().guard_only_mode:
                raise ValueError("辅助盯盘模式已开启，禁止启动自动策略；请先关闭辅助盯盘模式")
            self._engine.set_all_strategies(
                running, self._prices, exchange=self._exchange, is_sandbox=self._sandbox
            )
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
            return [_to_strategy_item(s) for s in self._engine.strategies]

    def _has_inflight_engine_orders(self) -> bool:
        """True while an async engine order thread may still hit the exchange."""
        if self._engine.get_inflight_order_symbols(grace_sec=0.0):
            return True
        return bool(self._engine._close_inflight) or bool(self._engine._carry_inflight)

    def _drain_inflight_orders(self, timeout_sec: float = 5.0) -> None:
        """Wait out async order threads so a flatten cannot be raced by a late fill."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if not self._has_inflight_engine_orders():
                return
            time.sleep(0.05)

    def _flatten_exchange_book(
        self, exchange: ccxt.Exchange
    ) -> tuple[list[str], int, list[str]]:
        """Cancel all open orders, then market-close every position on the exchange.

        Returns (closed_symbols, canceled_orders, errors).
        """
        closed_positions: list[str] = []
        close_errors: list[str] = []
        canceled_orders = 0
        self._resetting = True
        try:
            self._drain_inflight_orders()
            with self._exchange_io_lock:
                self._refresh_open_orders(exchange)
                for o in list(self._live_open_orders):
                    target_sym = (
                        f"{o.symbol}:USDT"
                        if self._market_type == "future" and ":" not in o.symbol
                        else o.symbol
                    )
                    is_cond = (
                        o.order_type in ALGO_ORDER_TYPES
                        or "STOP" in o.order_type
                        or "TAKE_PROFIT" in o.order_type
                    )
                    try:
                        LiveStrategyEngine._cancel_order_compat(
                            exchange, o.order_id, target_sym, is_conditional=is_cond
                        )
                        canceled_orders += 1
                    except Exception as exc:  # noqa: BLE001
                        close_errors.append(f"撤单 {o.symbol}#{o.order_id}: {exc}")

                if self._market_type == "future" and hasattr(exchange, "fetch_positions"):
                    raw_positions: list[dict[str, object]] = []
                    for attempt in range(2):
                        try:
                            raw_positions = exchange.fetch_positions() or []
                            break
                        except Exception as exc:  # noqa: BLE001
                            if attempt == 0:
                                time.sleep(0.5)
                            else:
                                close_errors.append(f"读取持仓失败: {exc}")

                    for p in raw_positions:
                        contracts = float(p.get("contracts") or 0.0)
                        if abs(contracts) <= 1e-8:
                            continue
                        side_raw = str(p.get("side") or "").lower()
                        is_short = side_raw == "short" or contracts < 0
                        close_side = "buy" if is_short else "sell"
                        raw_sym = str(p.get("symbol") or "")
                        if not raw_sym:
                            continue
                        try:
                            exchange.create_order(
                                raw_sym,
                                "market",
                                close_side,
                                abs(contracts),
                                None,
                                {"reduceOnly": True},
                            )
                            closed_positions.append(raw_sym.replace(":USDT", ""))
                        except Exception as exc:  # noqa: BLE001
                            # Never retry without reduceOnly: the snapshot may be stale
                            # (position already gone) and the retry would open a naked leg.
                            close_errors.append(f"平仓 {raw_sym}: {exc}")
        finally:
            self._resetting = False
        return closed_positions, canceled_orders, close_errors

    def close_all_and_reset(self) -> dict[str, object]:
        """Close all exchange positions & orders, reset PnL/fees/logs, and restart clean."""
        with self._step_lock:
            exchange = self._exchange
            closed_positions: list[str] = []
            close_errors: list[str] = []
            canceled_orders = 0

            if self._mode == "live" and exchange is not None:
                closed_positions, canceled_orders, close_errors = self._flatten_exchange_book(
                    exchange
                )

            self._engine.reset(clear_ticks=False)
            self._live_equity_history.clear()
            self._invalidate_live_eq_stats()
            self._live_account_fees = 0.0
            self._live_account_logs.clear()
            self._live_open_orders = []
            self._live_reset_epoch_ms = int(time.time() * 1000) + 1500
            try:
                self._db.set_setting("live_reset_epoch_ms", self._live_reset_epoch_ms)
            except Exception:  # noqa: BLE001
                pass
            self._last_trades_fetch_ts = time.monotonic()
            self._last_open_orders_ts = 0.0
            self._last_error = f"部分平仓异常: {'; '.join(close_errors)}" if close_errors else None
            self._demo_base_equity = self._initial_equity
            self._equity_history = deque(
                [EquityPoint(timestamp=_now_iso(), equity=self._initial_equity)], maxlen=90
            )
            self._last_reconcile_report = None
            self._last_reconcile_ts = 0.0
            self._reconcile_mismatch_streak = 0
            self._reconcile_alert_active = False
            self._cached_live_balances = []
            self._cached_live_positions = []
            self._cached_live_total_eq = 0.0
            self._live_zero_eq_streak = 0
            self._last_positions_fetch_ok = True
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._risk_guard.reset_breaker(self._initial_equity if self._mode == "demo" else 0.0)
            self._engine.risk_halted = False
            self._db.clear_trading_history()
            self._connect_notice = (
                "🧹 已全平清零：持仓、挂单、净值曲线与成交账本已重置"
                "（保留 API/数据库/推送配置及后台采集数据）"
            )
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
            return {
                "ok": len(close_errors) == 0,
                "closed_positions": closed_positions,
                "canceled_orders": canceled_orders,
                "close_errors": close_errors,
            }

    def flat_and_rest(self) -> dict[str, object]:
        """Flatten all positions, cancel all orders, and pause strategies while keeping
        historical PnL, trade logs, DB collection, and live indicator evaluation running."""
        with self._step_lock:
            exchange = self._exchange
            closed_positions: list[str] = []
            close_errors: list[str] = []
            canceled_orders = 0

            closed_ledger = self._engine.flatten_all_positions(
                self._prices, exchange=exchange, is_sandbox=self._sandbox
            )
            self._engine.set_all_strategies(
                False, self._prices, exchange=exchange, is_sandbox=self._sandbox
            )
            if self._mode == "live" and exchange is not None:
                closed_positions, canceled_orders, close_errors = self._flatten_exchange_book(
                    exchange
                )

            paused_count = sum(1 for s in self._engine.strategies if s.status == "paused")
            self._live_open_orders = []
            self._last_open_orders_ts = 0.0
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._last_error = (
                f"一键躺平部分异常: {'; '.join(close_errors)}" if close_errors else None
            )
            total_closed = closed_ledger + len(closed_positions)
            self._connect_notice = (
                f"🛋️ 已一键躺平：停止 {paused_count} 个策略，平仓 {total_closed} 笔，"
                f"撤单 {canceled_orders} 笔（保留历史盈亏，后台行情与数据采集继续运行）"
            )
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
            return {
                "ok": len(close_errors) == 0,
                "paused_strategies": paused_count,
                "closed_ledger": closed_ledger,
                "closed_positions": closed_positions,
                "canceled_orders": canceled_orders,
                "close_errors": close_errors,
            }

    def flatten_all_positions_only(self) -> dict[str, object]:
        """Flatten all strategy & exchange positions and cancel open orders
        WITHOUT pausing running strategies."""
        with self._step_lock:
            exchange = self._exchange
            closed_positions: list[str] = []
            close_errors: list[str] = []
            canceled_orders = 0

            closed_ledger = self._engine.flatten_all_positions(
                self._prices, exchange=exchange, is_sandbox=self._sandbox
            )
            if self._mode == "live" and exchange is not None:
                closed_positions, canceled_orders, close_errors = self._flatten_exchange_book(
                    exchange
                )

            self._live_open_orders = []
            self._last_open_orders_ts = 0.0
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._last_error = (
                f"一键全平部分异常: {'; '.join(close_errors)}" if close_errors else None
            )
            total_closed = closed_ledger + len(closed_positions)
            self._connect_notice = (
                f"⚡ 已一键全平：平仓 {total_closed} 笔，"
                f"撤单 {canceled_orders} 笔（策略保持当前运行状态，未暂停）"
            )
            self._force_save_runtime_state()
            self._invalidate_snapshot_cache()
            return {
                "ok": len(close_errors) == 0,
                "closed_ledger": closed_ledger,
                "closed_positions": closed_positions,
                "canceled_orders": canceled_orders,
                "close_errors": close_errors,
            }

    def current_available_capital(self) -> float:
        if self._mode == "live":
            return max(0.0, float(self._live_available_capital))
        eq = (
            float(self._equity_history[-1].equity)
            if self._equity_history
            else self._initial_equity
        )
        return round(eq * 0.56 * 0.72, 2)

    def set_strategy_allocation(
        self, strategy_id: str, req: AllocationRequest
    ) -> StrategyItem | None:
        updated = self._engine.set_allocation(
            strategy_id=strategy_id,
            available_capital=self.current_available_capital(),
            allocation_pct=req.allocation_pct,
            allocated_capital=req.allocated_capital,
            confirm_running=req.confirm_running,
        )
        if updated:
            self._save_runtime_state()
            self._invalidate_snapshot_cache()
        return _to_strategy_item(updated) if updated else None

    def toggle_testnet_auto_order(self) -> ConnectionStatus:
        self._engine.testnet_order_enabled = not self._engine.testnet_order_enabled
        self._force_save_runtime_state()
        self._invalidate_snapshot_cache()
        return self._connection_status()

    def _invalidate_snapshot_cache(self) -> None:
        with self._snapshot_lock:
            self._latest_snapshot = None

    def _invalidate_live_eq_stats(self) -> None:
        self._live_eq_stats_cache = None
        self._live_eq_stats_ts = 0.0
        self._live_eq_stats_day = ""

    def equity_baseline_ts(self) -> int | None:
        """Epoch start for equity stats; deposits and the paper->live switch
        change account size without being PnL, so stats must not span them.

        ``QUANT_EQUITY_BASELINE_TS`` overrides the persisted
        ``equity_baseline_ts`` app setting; unset means "all history".
        """
        raw = os.getenv("QUANT_EQUITY_BASELINE_TS", "").strip()
        if raw:
            try:
                return int(float(raw))
            except ValueError:
                logger.warning("Ignoring invalid QUANT_EQUITY_BASELINE_TS=%r", raw)
        try:
            val = self._db.get_setting("equity_baseline_ts")
        except Exception:  # noqa: BLE001
            return None
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid equity_baseline_ts setting %r", val)
            return None

    def _get_live_equity_stats(self) -> dict[str, float]:
        today = today_ymd()
        now = time.monotonic()
        if (
            self._live_eq_stats_cache is not None
            and self._live_eq_stats_day == today
            and self._live_eq_stats_cache.get("today_start_equity", 0.0) > 0.0
            and (now - self._live_eq_stats_ts) < 30.0
        ):
            return self._live_eq_stats_cache
        try:
            stats = self._db.get_equity_stats("live", since_ts=self.equity_baseline_ts())
        except Exception:  # noqa: BLE001
            stats = {
                "first_equity": 0.0,
                "today_start_equity": 0.0,
                "peak_equity": 0.0,
                "max_drawdown_pct": 0.0,
                "points": 0.0,
                "since_ts": 0.0,
            }
        self._live_eq_stats_cache = stats
        self._live_eq_stats_ts = now
        self._live_eq_stats_day = today
        return stats

    def is_background_worker_running(self) -> bool:
        t = self._worker_thread
        return t is not None and t.is_alive() and not self._worker_stop_event.is_set()

    def start_background_loop(self) -> None:
        """Start independent 7x24 daemon worker & Binance WebSocket ticker feed."""
        if self._ws_feed is not None:
            self._ws_feed.start()
        if self._micro_feed is not None:
            self._micro_feed.start()
        if not self._enable_background_worker or self.is_background_worker_running():
            return
        self._worker_stop_event.clear()

        def _loop() -> None:
            while not self._worker_stop_event.is_set():
                try:
                    self.step_once(from_worker=True)
                except Exception as exc:  # noqa: BLE001
                    self._last_error = f"7x24 后台引擎单步异常（已自动恢复）: {exc}"
                self._worker_stop_event.wait(self._worker_interval_sec)

        t = threading.Thread(target=_loop, name="quant-7x24-engine", daemon=True)
        self._worker_thread = t
        t.start()

    def _lookup_asset_usd_price(self, asset: str) -> float:
        ccy = asset.strip().upper()
        if not ccy:
            return 0.0
        if ccy in {
            "USDT", "USDC", "BUSD", "USD", "FDUSD", "TUSD", "BFUSD", "BNFCR", "LDUSDT", "USDE"
        }:
            return 1.0
        p = float(self._prices.get(f"{ccy}/USDT") or 0.0)
        if p > 0.0:
            return p
        return float(self._extra_price_cache.get(ccy) or 0.0)

    def _start_user_ws(self, exchange: ccxt.Exchange) -> None:
        self._stop_user_ws()

        def _on_acc() -> None:
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._invalidate_snapshot_cache()

        def _on_fill(ev: dict[str, object]) -> None:
            side_raw = str(ev.get("side") or "BUY").upper()
            side: Literal["BUY", "SELL"] = "SELL" if side_raw == "SELL" else "BUY"
            fill = ExchangeFill(
                symbol=str(ev.get("symbol") or ""),
                side=side,
                avg_price=float(ev.get("avg_price") or 0.0),
                filled_qty=float(ev.get("filled_qty") or 0.0),
                fee_usdt=float(ev.get("fee_usdt") or 0.0),
                is_maker=bool(ev.get("is_maker", False)),
                order_id=str(ev.get("order_id") or ""),
                realized_pnl=(
                    float(ev["realized_pnl"]) if ev.get("realized_pnl") is not None else None
                ),
            )
            self._engine.apply_exchange_fill(fill)
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
            self._invalidate_snapshot_cache()

        self._user_ws = BinanceUserDataStream(
            exchange,
            sandbox=self._sandbox,
            proxy=self._proxy,
            on_account_event=_on_acc,
            on_order_fill=_on_fill,
            on_liquidation_event=self._on_liquidation_event,
            on_reconnect=_on_acc,
            exchange_lock=self._exchange_io_lock,
            asset_price_lookup=self._lookup_asset_usd_price,
        )
        self._user_ws.start()

    def _on_liquidation_event(self, ev: dict[str, object]) -> None:
        """Immediately halt new entries and lock reconcile buyback on liquidation/ADL/margin."""
        ev_type = str(ev.get("event_type") or "liquidation").lower()
        detail = str(ev.get("detail") or "检测到交易所强平/ADL事件")
        sym = str(ev.get("symbol") or "")
        self._liq_risk_summary["last_liq_event"] = {
            "event_type": ev_type,
            "symbol": sym,
            "detail": detail,
            "at": _now_iso(),
        }
        self._risk_guard.trip_external(detail, kind=ev_type)
        self._engine.risk_halted = True
        self._account_dirty = True
        self._trades_dirty = True
        self._open_orders_dirty = True
        self._last_error = f"⚠️ {detail}"
        self._cached_drift_status = {}
        self._last_drift_check_ts = 0.0
        self._force_save_runtime_state()
        self._invalidate_snapshot_cache()
        real_cfg = self._risk_guard.config
        if real_cfg.notify_alerts and real_cfg.webhook_url.strip():
            self._notifier.notify_async(
                real_cfg,
                event_key=f"risk:liq:{ev_type}:{sym}",
                title=f"🚨 交易所 {ev_type.upper()} 强平/减仓熔断",
                message=(
                    f"{detail}\n"
                    "已立即锁定新开仓/加仓并禁止对账反向补仓，请人工核查仓位后再解除熔断。"
                ),
                level="ALERT",
                min_interval_sec=30.0,
            )

    def _stop_user_ws(self) -> None:
        if self._user_ws is not None:
            self._user_ws.stop()
            self._user_ws = None

    def _on_order_error(self, message: str) -> None:
        self._last_error = message
        self._tick_error = message
        self._invalidate_snapshot_cache()
        cfg = self._risk_guard.config
        if cfg.notify_alerts and cfg.webhook_url.strip():
            norm_key = re.sub(r"\d+", "#", message[:40])
            self._notifier.notify_async(
                cfg,
                event_key=f"order_error:{norm_key}",
                title="交易下单失败告警",
                message=message,
                level="ALERT",
                min_interval_sec=5.0,
            )

    def _record_maker_attempt(self, ev: dict[str, object]) -> None:
        """Queue-model training data: every post-only attempt, fill or not."""
        try:
            self._db.record_maker_attempt(ev)
        except Exception as exc:  # noqa: BLE001
            logger.warning("record_maker_attempt failed: %s", exc)

    def _emit_trade_notification(self, rec: LiveLogRecord) -> None:
        """Send Telegram/Webhook alert for a confirmed fill with cost breakdown."""
        cfg = self._risk_guard.config
        if not (cfg.notify_trades and cfg.webhook_url.strip()):
            return
        strat = next((s for s in self._engine.strategies if s.id == rec.strategy_id), None)
        if strat is not None and not strat.notify_enabled:
            return
        action = rec.trade_action or ("CLOSE" if rec.realized_pnl is not None else "OPEN")
        side_cn = "买入(做多/平空)" if rec.side == "BUY" else "卖出(做空/平多)"

        def _fmt_u(v: float, signed: bool = False) -> str:
            av = abs(v)
            fmt = "+.4f" if signed else ".4f"
            if av == 0.0 or av >= 0.05:
                fmt = "+.2f" if signed else ".2f"
            return format(v, fmt)

        is_close_event = rec.realized_pnl is not None or (
            action in ("CLOSE", "REDUCE", "FLIP") and rec.closed_qty > 0.0
        )
        if is_close_event:
            gross_pnl = float(rec.realized_pnl or 0.0) + float(rec.fee)
            total_fees = float(rec.entry_fee) + float(rec.fee)
            total_slip = float(rec.entry_slippage_usdt) + float(rec.slippage_usdt)
            funding_pnl = float(rec.funding_pnl)
            net_all_in = gross_pnl - total_fees + funding_pnl
            icon = "🟢" if net_all_in > 0 else ("🔴" if net_all_in < 0 else "⚪")
            title = "策略平仓成交通知" if action != "FLIP" else "策略反手平仓成交通知"
            msg = (
                f"{icon} [{rec.strategy_name}] {side_cn} {rec.symbol}\n"
                f"成交价: ${rec.price:,.4f} | 数量: {rec.qty:g} | 名义: ${rec.notional_usdt:,.2f}\n"
                f"净盈亏(含全部损耗): {_fmt_u(net_all_in, signed=True)} USDT\n"
                f"明细: 价差 {_fmt_u(gross_pnl, signed=True)}U | "
                f"手续费 -{_fmt_u(total_fees)}U "
                f"(开{_fmt_u(rec.entry_fee)}/平{_fmt_u(rec.fee)}) | "
                f"滑点损耗 ${_fmt_u(total_slip)}U "
                f"(开{_fmt_u(rec.entry_slippage_usdt)}/平{_fmt_u(rec.slippage_usdt)}) | "
                f"资金费率 {_fmt_u(funding_pnl, signed=True)}U"
            )
        else:
            icon = "📈" if rec.side == "BUY" else "📉"
            title = "策略加仓成交通知" if action == "ADD" else "策略建仓成交通知"
            msg = (
                f"{icon} [{rec.strategy_name}] {side_cn} {rec.symbol}\n"
                f"成交价: ${rec.price:,.4f} | 数量: {rec.qty:g} | 名义: ${rec.notional_usdt:,.2f}\n"
                f"类型: {rec.order_type} | 手续费: -{rec.fee:.4f}U | "
                f"滑点: {rec.slippage_bps:+.1f}bps (${rec.slippage_usdt:.4f}U)"
            )
        evt_id = rec.order_id or rec.timestamp_ms
        self._notifier.notify_async(
            cfg,
            event_key=f"fill:{rec.strategy_id}:{rec.symbol}:{action}:{evt_id}",
            title=title,
            message=msg,
            level="INFO",
            min_interval_sec=1.0,
        )

    def _on_fill_confirmed(self, rec: LiveLogRecord) -> None:
        """Triggered once an exchange order reaches a confirmed non-partial fill."""
        self._account_dirty = True
        self._trades_dirty = True
        self._open_orders_dirty = True
        self._backfill_trade_record(rec)
        self._emit_trade_notification(rec)

    def _backfill_trade_record(self, rec: LiveLogRecord) -> None:
        """Overwrite the optimistic pre-fill trade row with the confirmed exchange
        fill (real price/qty/fee/slippage/order_type/maker flag)."""
        if rec.db_trade_id <= 0:
            return
        ot_up = (rec.order_type or "").upper()
        is_maker = 1 if ("MAKER" in ot_up or "POST-ONLY" in ot_up) else 0
        try:
            self._db.update_trade_record(
                rec.db_trade_id,
                price=rec.price,
                qty=rec.qty,
                fee=rec.fee,
                slippage_bps=rec.slippage_bps,
                order_type=rec.order_type,
                is_maker=is_maker,
            )
        except Exception:  # noqa: BLE001
            pass

    def _on_trade_failed(self, rec: LiveLogRecord) -> None:
        """An exchange order rolled back with zero fills: drop its optimistic DB row."""
        self._account_dirty = True
        self._trades_dirty = True
        self._open_orders_dirty = True
        if rec.db_trade_id > 0:
            try:
                self._db.delete_trade_record(rec.db_trade_id)
            except Exception:  # noqa: BLE001
                pass

    def _on_engine_trade(self, rec: LiveLogRecord) -> None:
        """Persist executed trades to the database; notify TG only for simulated fills
        (live exchange orders notify upon actual fill confirmation)."""
        if rec.status == "FILLED":
            self._account_dirty = True
            self._trades_dirty = True
            self._open_orders_dirty = True
        try:
            rec.db_trade_id = self._db.record_trade(
                strategy_id=rec.strategy_id,
                strategy_name=rec.strategy_name,
                symbol=rec.symbol,
                side=rec.side,
                price=rec.price,
                signal_price=rec.signal_price,
                qty=rec.qty,
                notional_usdt=rec.notional_usdt,
                fee=rec.fee,
                slippage_bps=rec.slippage_bps,
                realized_pnl=rec.realized_pnl,
                order_type=rec.order_type,
            )
        except Exception:  # noqa: BLE001
            rec.db_trade_id = 0

        if rec.status == "SIMULATED" and not rec.notified:
            rec.notified = True
            self._emit_trade_notification(rec)

    def _evaluate_risk_and_record(
        self, total_equity: float, total_fees: float
    ) -> None:
        if self._collection_only:
            self._record_equity(total_equity, total_fees)
            return
        if self._mode == "live":
            if total_equity <= 0.0:
                self._live_zero_eq_streak += 1
                risk_now = self._risk_guard.status()
                if self._live_zero_eq_streak < 2 or (
                    self._cached_live_total_eq <= 0.0 and risk_now.peak_equity <= 0.0
                ):
                    self._engine.risk_halted = bool(
                        risk_now.tripped or self._liq_proximity_halted
                    )
                    return
            else:
                self._live_zero_eq_streak = 0

        risk_st, newly_tripped = self._risk_guard.evaluate(total_equity)
        self._engine.risk_halted = bool(risk_st.tripped or self._liq_proximity_halted)
        if newly_tripped:
            # risk_st.config 里的 webhook_url 已脱敏，动作与推送必须取真实配置
            real_cfg = self._risk_guard.config
            action = real_cfg.effective_trip_action()
            should_flatten_pause = (
                risk_st.trip_kind == "zero_equity"
                or action == "flatten_and_pause"
                or (action == "tiered" and risk_st.trip_kind == "total_dd")
            )
            if should_flatten_pause:
                self._engine.set_all_strategies(
                    False, self._prices, exchange=self._exchange, is_sandbox=self._sandbox
                )
                if self._mode == "live" and self._exchange is not None:
                    _, _, flatten_errs = self._flatten_exchange_book(self._exchange)
                    self._account_dirty = True
                    self._trades_dirty = True
                    self._open_orders_dirty = True
                    if flatten_errs:
                        self._last_error = f"熔断全平部分异常: {'; '.join(flatten_errs)}"
                action_msg = "已立即市价全平所有策略持仓并暂停全部策略（需人工解除熔断后重启）"
            else:
                action_msg = "已进入软熔断：禁止新开仓/加仓，现有持仓保留并继续受止损保护"
            self._force_save_runtime_state()
            if real_cfg.notify_alerts:
                kind_key = risk_st.trip_kind or "trip"
                self._notifier.notify_async(
                    real_cfg,
                    event_key=f"risk:circuit_breaker:{kind_key}",
                    title="账户级风控熔断触发",
                    message=(
                        f"{risk_st.trip_reason}\n当前净值: ${total_equity:,.2f}\n{action_msg}"
                    ),
                    level="ALERT",
                    min_interval_sec=30.0,
                )
        self._record_equity(total_equity, total_fees)

    def _record_equity(self, total_equity: float, total_fees: float) -> None:
        try:
            wrote = self._db.record_equity(
                mode=self._mode,
                equity=total_equity,
                strategy_pnl=self._engine.total_strategy_pnl,
                total_fees=total_fees,
            )
            if wrote and self._mode == "live" and self._live_eq_stats_day != today_ymd():
                self._invalidate_live_eq_stats()
        except Exception:  # noqa: BLE001
            pass

    def get_risk_status(self) -> RiskStatus:
        return self._risk_guard.status()

    def get_database_settings(self) -> DatabaseSettings:
        info = split_database_url(self._database_url)
        return DatabaseSettings(
            url=_mask_db_url(self._database_url),
            dialect=info["dialect"],
            host=info["host"],
            port=info["port"],
            database=info["database"],
            user=info["user"],
            from_env=bool(os.environ.get("DATABASE_URL", "").strip()),
            password_configured=bool(_extract_db_password(self._database_url)),
        )

    def update_database_settings(self, req: DatabaseSettingsRequest) -> dict[str, object]:
        password = req.password
        # 前端可能原样回传 GET 接口的掩码占位，此时保留当前真实密码
        if password == _SECRET_MASK:
            password = _extract_db_password(self._database_url)
        url = build_database_url(
            dialect=req.dialect,
            host=req.host,
            port=req.port,
            database=req.database,
            user=req.user,
            password=password,
        )
        err = test_database_url(url)
        if err:
            return {"ok": False, "detail": err, "url": _mask_db_url(url)}

        migrated_rows = 0
        if url != self._database_url:
            with self._step_lock:
                with self._rt_jobs_lock:
                    old_db = self._db
                    new_db: Database | None = None
                    try:
                        new_db = Database(url)
                        if req.migrate:
                            migrated_rows = new_db.import_all(old_db.export_all())
                        # Live switch: take effect immediately, no restart required.
                        self._db = new_db
                        self._database_url = url
                        self._invalidate_live_eq_stats()
                        self._force_save_runtime_state()
                        old_db.close()
                    except Exception as exc:  # noqa: BLE001
                        if new_db is not None and self._db is not new_db:
                            try:
                                new_db.close()
                            except Exception:  # noqa: BLE001
                                pass
                        return {
                            "ok": False,
                            "detail": f"切换失败: {exc}",
                            "url": _mask_db_url(url),
                        }

        save_database_config(Path(os.environ.get("QUANT_STATE_DIR", ".")), url)
        return {
            "ok": True,
            "url": _mask_db_url(url),
            "requires_restart": False,
            "migrated_rows": migrated_rows,
        }

    def _ensure_debug_key(self, *, create_if_missing: bool = True) -> tuple[str, int]:
        """Return (debug_key, created_at); optionally persist a new or env-seeded key."""
        with self._debug_key_lock:
            raw = self._db.get_setting("debug_api_key")
            if isinstance(raw, dict):
                existing = raw.get("key")
                if isinstance(existing, str) and existing.strip():
                    return existing.strip(), int(raw.get("created_at") or 0)

            now = int(time.time())
            env_seed = os.getenv("QUANT_DEBUG_KEY", "").strip()
            if env_seed:
                self._db.set_setting("debug_api_key", {"key": env_seed, "created_at": now})
                return env_seed, now

            if not create_if_missing:
                return "", 0

            new_key = f"qdbg_{secrets.token_urlsafe(32)}"
            self._db.set_setting("debug_api_key", {"key": new_key, "created_at": now})
            return new_key, now

    def get_debug_key_settings(self) -> dict[str, object]:
        key, created_at = self._ensure_debug_key(create_if_missing=True)
        created_at_iso = (
            datetime.fromtimestamp(created_at, tz=display_tz()).strftime("%Y-%m-%d %H:%M:%S")
            if created_at
            else ""
        )
        return {
            "key": key,
            "created_at": created_at,
            "created_at_iso": created_at_iso,
            "enabled": True,
            "header_name": "X-Debug-Key",
        }

    def reset_debug_key(self) -> dict[str, object]:
        with self._debug_key_lock:
            now = int(time.time())
            new_key = f"qdbg_{secrets.token_urlsafe(32)}"
            self._db.set_setting("debug_api_key", {"key": new_key, "created_at": now})
        created_at_iso = datetime.fromtimestamp(now, tz=display_tz()).strftime("%Y-%m-%d %H:%M:%S")
        return {
            "key": new_key,
            "created_at": now,
            "created_at_iso": created_at_iso,
            "enabled": True,
            "header_name": "X-Debug-Key",
        }

    def verify_debug_key(self, candidate: str) -> bool:
        cand = (candidate or "").strip()
        if not cand:
            return False
        expected, _ = self._ensure_debug_key(create_if_missing=False)
        if not expected:
            return False
        return secrets.compare_digest(cand.encode("utf-8"), expected.encode("utf-8"))

    def update_risk_config(self, cfg: RiskConfig) -> RiskStatus:
        st = self._risk_guard.update_config(cfg)
        self._engine.risk_halted = st.tripped
        self._force_save_runtime_state()
        self._invalidate_snapshot_cache()
        return st

    def _current_risk_equity(self) -> float:
        if self._mode == "live":
            if self._live_equity_history:
                return self._live_equity_history[-1].equity
            if self._cached_live_total_eq > 0.0:
                return self._cached_live_total_eq
            return 0.0
        return self._equity_history[-1].equity if self._equity_history else self._initial_equity

    def reset_risk_breaker(self) -> RiskStatus:
        cur_eq = self._current_risk_equity()
        self._live_zero_eq_streak = 0
        self._liq_proximity_halted = False
        self._liq_risk_summary["last_liq_event"] = None
        st = self._risk_guard.reset_breaker(cur_eq)
        self._engine.risk_halted = False
        self._cached_drift_status = {}
        self._last_drift_check_ts = 0.0
        self._force_save_runtime_state()
        self._invalidate_snapshot_cache()
        return st

    def _evaluate_liquidation_proximity(
        self, positions: list[PositionItem]
    ) -> dict[str, object]:
        """Monitor distance-to-liquidation on open futures legs and auto-halt on ALERT."""
        min_dist: float | None = None
        at_risk: list[dict[str, object]] = []
        for p in positions:
            if p.contracts <= 0.0 or p.mark_price <= 0.0 or p.liquidation_price <= 0.0:
                continue
            if p.side == "LONG":
                dist_pct = max(0.0, ((p.mark_price - p.liquidation_price) / p.mark_price) * 100.0)
            else:
                dist_pct = max(0.0, ((p.liquidation_price - p.mark_price) / p.mark_price) * 100.0)
            if min_dist is None or dist_pct < min_dist:
                min_dist = dist_pct
            if dist_pct <= self._liq_warn_dist_pct:
                sev = "ALERT" if dist_pct <= self._liq_alert_dist_pct else "WARN"
                at_risk.append(
                    {
                        "symbol": p.symbol,
                        "side": p.side,
                        "mark_price": p.mark_price,
                        "liquidation_price": p.liquidation_price,
                        "dist_pct": round(dist_pct, 2),
                        "severity": sev,
                    }
                )

        at_risk.sort(key=lambda x: float(x["dist_pct"]))  # type: ignore[arg-type]
        if any(item["severity"] == "ALERT" for item in at_risk):
            status = "ALERT"
        elif any(item["severity"] == "WARN" for item in at_risk):
            status = "WARN"
        else:
            status = "OK"

        self._liq_proximity_halted = status == "ALERT"
        self._engine.risk_halted = bool(
            self._risk_guard.status().tripped or self._liq_proximity_halted
        )
        prev_liq_ev = self._liq_risk_summary.get("last_liq_event")
        self._liq_risk_summary = {
            "status": status,
            "min_liq_dist_pct": round(min_dist, 2) if min_dist is not None else None,
            "warn_dist_pct": self._liq_warn_dist_pct,
            "alert_dist_pct": self._liq_alert_dist_pct,
            "at_risk_positions": at_risk,
            "last_liq_event": prev_liq_ev,
        }
        if status in ("WARN", "ALERT"):
            real_cfg = self._risk_guard.config
            if real_cfg.notify_alerts and real_cfg.webhook_url.strip():
                top = at_risk[0]
                self._notifier.notify_async(
                    real_cfg,
                    event_key=f"risk:liq_prox:{status}",
                    title=f"{'🚨' if status == 'ALERT' else '⚠️'} 强平距离风险预警 ({status})",
                    message=(
                        f"{top['symbol']} ({top['side']}) 距离强平价仅剩 {top['dist_pct']}% "
                        f"(标记价 {top['mark_price']} / 强平价 {top['liquidation_price']})\n"
                        + (
                            "已触发强平近距停开新仓保护（禁止开/加仓）"
                            if status == "ALERT"
                            else "请关注账户保证金率并防范插针"
                        )
                    ),
                    level="ALERT" if status == "ALERT" else "WARN",
                    min_interval_sec=1800.0 if status == "ALERT" else 3600.0,
                )
        return self._liq_risk_summary

    def sync_risk_baseline(self) -> RiskStatus:
        cur_eq = self._current_risk_equity()
        st = self._risk_guard.sync_baseline(cur_eq)
        self._force_save_runtime_state()
        self._invalidate_snapshot_cache()
        return st

    def send_test_notification(self) -> tuple[bool, str]:
        if self._collection_only:
            return False, "仅采集模式已禁止通知"
        cfg = self._risk_guard.config
        norm_url, kind = self._notifier.normalize_url(cfg.webhook_url, cfg.webhook_type)
        if not norm_url:
            return False, "请先填写并保存 Webhook URL（Telegram 可直接填 Bot Token）"
        if kind == "telegram" and not cfg.telegram_chat_id.strip() and "chat_id=" not in norm_url:
            return (
                False,
                "Telegram 必须填写 Chat ID（请先在 Telegram 给你的机器人发 /start，"
                "再向 @userinfobot 获取数字 ID）",
            )
        payload = self._notifier.build_payload(
            title="Quant Monitor 推送测试",
            message="Webhook 通知通道配置成功，7×24 风控与交易通知已就绪。",
            level="INFO",
            webhook_url=norm_url,
            webhook_type=kind,
            chat_id=cfg.telegram_chat_id,
        )
        prev_err = self._notifier.last_error
        ok, detail = self._notifier.send_sync(norm_url, payload, kind=kind)
        if ok:
            self._notifier.clear_error()
            if self._last_error and (
                self._last_error == prev_err
                or "Webhook" in self._last_error
                or "Chat ID" in self._last_error
            ):
                self._last_error = None
        return ok, detail

    def get_equity_history(self, range_key: HistoryRange = "24h") -> list[EquityPoint]:
        rows = self._db.get_equity_history(self._mode, range_key)
        if not rows:
            pts = self._live_equity_history if self._mode == "live" else self._equity_history
            return list(pts)
        return [EquityPoint(timestamp=r.timestamp, equity=r.equity) for r in rows]

    def get_strategy_analytics(self, days: int = 30) -> list[StrategyAttribution]:
        return self._db.get_strategy_analytics(days=days)

    def flush_state(self) -> None:
        """Stop the background worker, persist runtime state, and close the DB engine."""
        self._worker_stop_event.set()
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._worker_thread = None
        with self._step_lock:
            with self._rt_jobs_lock:
                self._save_runtime_state()
                self._db.close()

    def stop_background_loop(self) -> None:
        """Gracefully stop the 7x24 worker and WebSocket streams, then flush state.

        Order matters: signal the worker to stop trading first, then tear down the
        network streams (each bounded by its own join timeout), and finally persist
        state + close the DB. State flush and DB close always run, even if stream
        teardown raises, so a graceful shutdown (SIGTERM) never loses the runtime
        state that strategies/positions need to recover on restart.
        """
        # 1. Stop the trading worker first.
        self._worker_stop_event.set()

        # 2. Tear down network streams (bounded; daemon threads also die on exit).
        try:
            self._stop_user_ws()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._ws_feed is not None:
                self._ws_feed.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._micro_feed is not None:
                self._micro_feed.stop()
        except Exception:  # noqa: BLE001
            pass

        # 3. Wait for the worker to finish its current step (bounded).
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        self._worker_thread = None

        # 4. Always persist state and close the DB.
        try:
            self._flush_micro_bars()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._save_runtime_state()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._db.close()
        except Exception:  # noqa: BLE001
            pass

    def _connection_status(self) -> ConnectionStatus:
        rep = self._last_reconcile_report
        risk_st = self._risk_guard.status()
        return ConnectionStatus(
            mode=self._mode,
            exchange_id=self._exchange_id,
            market_type=self._market_type,
            leverage=self._leverage,
            sandbox=self._sandbox,
            connected=(self._mode == "live" and self._exchange is not None),
            saved_locally=self._saved_locally,
            runtime_restored=self._runtime_restored,
            testnet_auto_order=self._engine.testnet_order_enabled,
            collection_only=self._collection_only,
            guard_only_mode=self._radar_guard.get_config().guard_only_mode,
            masked_api_key=_mask_key(self._api_key) if self._api_key else "",
            proxy=self._proxy,
            market_source=self._market_source,
            last_error=self._last_error,
            updated_at=format_hms(),
            updated_at_ms=now_epoch_ms(),
            worker_running=self.is_background_worker_running(),
            worker_ticks=self._worker_ticks,
            worker_last_tick_at=self._worker_last_tick_at,
            ws_connected=(self._ws_feed is not None and self._ws_feed.is_connected()),
            reconcile_status=(rep.status if rep else "IDLE"),
            reconcile_mismatches=(rep.mismatches if rep else 0),
            reconcile_detail=(rep.summary if rep else ""),
            reconcile_last_at=(rep.checked_at if rep else ""),
            user_ws_connected=(self._user_ws is not None and self._user_ws.is_connected()),
            risk_tripped=risk_st.tripped,
            risk_reason=risk_st.trip_reason,
            maker_fill_rate_pct=self._engine.maker_fill_rate_pct,
            notice=self._connect_notice,
        )

    def _build_public_exchange(self, exchange_id: str) -> ccxt.Exchange:
        exchange_cls = getattr(ccxt, exchange_id)
        params: dict[str, object] = {
            "enableRateLimit": True,
            "timeout": 4000,
        }
        if self._proxy:
            params["proxies"] = {"http": self._proxy, "https": self._proxy}
        return exchange_cls(params)

    def _call_public_futures(
        self, ex: ccxt.Exchange, fn_name: str, *args: object, **kwargs: object
    ) -> object:
        """Serialise calls on the shared public futures ccxt client across worker threads."""
        fn = getattr(ex, fn_name)
        with self._public_futures_io_lock:
            return fn(*args, **kwargs)

    def _get_futures_public_exchange(self) -> ccxt.Exchange:
        """Return a cached Binance USDT-M public ccxt client to avoid repeated load_markets()."""
        with self._futures_exchange_lock:
            if self._futures_public_exchange is None:
                params: dict[str, object] = {
                    "enableRateLimit": True,
                    "timeout": 5000,
                    "options": {"defaultType": "future"},
                }
                if self._proxy:
                    params["proxies"] = {"http": self._proxy, "https": self._proxy}
                ex = ccxt.binance(params)
                try:
                    ex.load_markets()
                except Exception:  # noqa: BLE001
                    pass
                self._futures_public_exchange = ex
            return self._futures_public_exchange

    def _seed_history_async(self, exchange_id: str) -> None:
        """Warm up rolling 1m close windows in background so indicators activate immediately."""
        if self._history_seeded:
            return
        self._history_seeded = True

        def _worker() -> None:
            try:
                ex = self._build_public_exchange(exchange_id)
                for sym in DEFAULT_SYMBOLS:
                    bars = ex.fetch_ohlcv(sym, timeframe="1m", limit=35)
                    closes = [float(b[4]) for b in bars if b and len(b) >= 5 and float(b[4]) > 0]
                    if closes:
                        self._engine.seed_history(sym, closes)
                        with self._lock:
                            self._sparklines[sym] = deque(
                                [round(c, 4) for c in closes[-36:]], maxlen=36
                            )
            except Exception:  # noqa: BLE001
                self._history_seeded = False

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_funding_rates_async(self) -> None:
        """Fetch real perpetual 8h funding rates every 30s in background (no API key needed)."""
        now = time.monotonic()
        if self._funding_fetching or (now - self._last_funding_fetch_ts) < 30.0:
            return
        self._funding_fetching = True

        def _worker() -> None:
            try:
                params: dict[str, object] = {
                    "enableRateLimit": True,
                    "timeout": 4000,
                    "options": {"defaultType": "future"},
                }
                if self._proxy:
                    params["proxies"] = {"http": self._proxy, "https": self._proxy}
                ex = ccxt.binance(params)
                perp_syms = [f"{s}:USDT" for s in DEFAULT_SYMBOLS]
                rates_raw = ex.fetch_funding_rates(perp_syms)
                updated: dict[str, float] = {}
                for sym in DEFAULT_SYMBOLS:
                    entry = rates_raw.get(f"{sym}:USDT") or rates_raw.get(sym)
                    if entry and entry.get("fundingRate") is not None:
                        updated[sym] = round(float(entry["fundingRate"]) * 100.0, 4)
                if updated:
                    with self._lock:
                        self._funding_rates_pct.update(updated)
                self._last_funding_fetch_ts = time.monotonic()
            except Exception:  # noqa: BLE001
                self._last_funding_fetch_ts = time.monotonic() - 15.0
            finally:
                self._funding_fetching = False

        threading.Thread(target=_worker, daemon=True).start()

    def _is_strategy_active(self, strategy_id: str) -> bool:
        for s in self._engine.strategies:
            if s.id == strategy_id:
                return bool(s.enabled and (s.status == "running" or s.allocated_capital > 0))
        return False

    @staticmethod
    def _merge_utc_series(
        existing: pd.Series | None,
        pairs: list[tuple[int, float]],
        max_len: int,
    ) -> pd.Series | None:
        if pairs:
            ts_idx = pd.to_datetime([p[0] for p in pairs], unit="ms", utc=True)
            fresh = pd.Series([p[1] for p in pairs], index=ts_idx, dtype=float)
            fresh = fresh[np.isfinite(fresh)]
            if existing is not None and not existing.empty:
                combined = pd.concat([existing, fresh])
            else:
                combined = fresh
        else:
            combined = existing
        if combined is None or combined.empty:
            return None
        combined = combined.loc[~combined.index.duplicated(keep="last")].sort_index()
        return combined.tail(max_len)

    def _fetch_major_crowding_scores(
        self,
        ex: ccxt.Exchange | None,
        ohlcv_1h: dict[str, pd.DataFrame],
        common_end: pd.Timestamp,
        now_utc: pd.Timestamp,
    ) -> tuple[dict[str, pd.Series] | None, dict[str, object]]:
        """Fetch strictly causal 1h derivative inputs for the 5 majors only."""
        cfg = self._futures_pro_cfg
        if cfg.crowding_scope == "off":
            return None, _inactive_crowding_summary(cfg, "off")

        majors = [c for c in cfg.crowding_major_coins if c in ohlcv_1h]
        if len(majors) < 3:
            return None, _inactive_crowding_summary(cfg, "insufficient_majors", majors)

        ref_idx = ohlcv_1h[majors[0]].index
        if ref_idx.empty:
            return None, _inactive_crowding_summary(cfg, "empty_index", majors)

        common_utc = (
            common_end.tz_localize("UTC")
            if common_end.tzinfo is None
            else common_end.tz_convert("UTC")
        )
        now_u = now_utc.tz_localize("UTC") if now_utc.tzinfo is None else now_utc.tz_convert("UTC")
        ref_idx_utc = (
            ref_idx.tz_localize("UTC") if ref_idx.tz is None else ref_idx.tz_convert("UTC")
        )
        bar_close_max = min(now_u, common_utc + pd.Timedelta(hours=1))
        bar_close_idx = ref_idx_utc + pd.Timedelta(hours=1)
        bars_df = pd.DataFrame(
            {"open_time": ref_idx_utc, "bar_close_time": bar_close_idx}
        ).sort_values("bar_close_time")

        valid_deriv: dict[str, pd.DataFrame] = {}
        funding_subset: dict[str, pd.Series] = {}

        for coin in majors:
            market_sym = f"{coin}USDT"
            cached = self._deriv_1h_cache.setdefault(coin, {})
            cached_fund = self._deriv_funding_cache.get(coin)

            oi_ser = cached.get("oi")
            ls_ser = cached.get("ls")
            prem_ser = cached.get("prem")

            ref_tails = [
                s.index[-1]
                for s in (oi_ser, ls_ser, prem_ser)
                if s is not None and not s.empty
            ]
            if len(ref_tails) == 3:
                oldest_tail = min(ref_tails)
                gap_hours = (
                    int(math.ceil(max(0.0, (now_u - oldest_tail).total_seconds()) / 3600.0)) + 4
                )
                fetch_limit = 500 if gap_hours > 450 else min(500, max(24, gap_hours))
            else:
                fetch_limit = 500
            fund_limit = 24 if (cached_fund is not None and len(cached_fund) >= 50) else 200

            oi_pairs: list[tuple[int, float]] = []
            ls_pairs: list[tuple[int, float]] = []
            prem_pairs: list[tuple[int, float]] = []
            fund_pairs: list[tuple[int, float]] = []

            if ex is not None:
                if hasattr(ex, "fapiDataGetOpenInterestHist"):
                    try:
                        rows = ex.fapiDataGetOpenInterestHist(
                            {"symbol": market_sym, "period": "1h", "limit": fetch_limit}
                        )
                        if isinstance(rows, list):
                            for row in rows:
                                if not isinstance(row, dict):
                                    continue
                                ts_ms = row.get("timestamp")
                                val = row.get("sumOpenInterest")
                                if ts_ms is not None and val is not None:
                                    oi_pairs.append((int(ts_ms), float(val)))
                    except Exception:  # noqa: BLE001
                        pass

                if hasattr(ex, "fapiDataGetGlobalLongShortAccountRatio"):
                    try:
                        rows = ex.fapiDataGetGlobalLongShortAccountRatio(
                            {"symbol": market_sym, "period": "1h", "limit": fetch_limit}
                        )
                        if isinstance(rows, list):
                            for row in rows:
                                if not isinstance(row, dict):
                                    continue
                                ts_ms = row.get("timestamp")
                                val = row.get("longShortRatio")
                                if ts_ms is not None and val is not None:
                                    ls_pairs.append((int(ts_ms), float(val)))
                    except Exception:  # noqa: BLE001
                        pass

                if hasattr(ex, "fapiPublicGetPremiumIndexKlines"):
                    try:
                        rows = ex.fapiPublicGetPremiumIndexKlines(
                            {"symbol": market_sym, "interval": "1h", "limit": fetch_limit}
                        )
                        if isinstance(rows, list):
                            for row in rows:
                                if isinstance(row, (list, tuple)) and len(row) >= 5:
                                    prem_pairs.append((int(row[0]), float(row[4])))
                    except Exception:  # noqa: BLE001
                        pass

                if hasattr(ex, "fapiPublicGetFundingRate"):
                    try:
                        rows = ex.fapiPublicGetFundingRate(
                            {"symbol": market_sym, "limit": fund_limit}
                        )
                        if isinstance(rows, list):
                            for row in rows:
                                if not isinstance(row, dict):
                                    continue
                                ts_ms = row.get("fundingTime")
                                val = row.get("fundingRate")
                                if ts_ms is not None and val is not None:
                                    fund_pairs.append((int(ts_ms), float(val)))
                    except Exception:  # noqa: BLE001
                        pass

            oi_ser = self._merge_utc_series(oi_ser, oi_pairs, 1000)
            ls_ser = self._merge_utc_series(ls_ser, ls_pairs, 1000)
            prem_ser = self._merge_utc_series(prem_ser, prem_pairs, 1000)
            fund_ser = self._merge_utc_series(cached_fund, fund_pairs, 500)

            if oi_ser is not None:
                cached["oi"] = oi_ser
            if ls_ser is not None:
                cached["ls"] = ls_ser
            if prem_ser is not None:
                cached["prem"] = prem_ser
            if fund_ser is not None:
                self._deriv_funding_cache[coin] = fund_ser

            if oi_ser is None or ls_ser is None or prem_ser is None:
                continue

            oi_c = oi_ser[oi_ser.index <= bar_close_max]
            ls_c = ls_ser[ls_ser.index <= bar_close_max]
            prem_c = prem_ser[prem_ser.index <= common_utc]
            if oi_c.empty or ls_c.empty or prem_c.empty:
                continue

            def _asof_to_bars(ser: pd.Series, col_name: str) -> pd.Series:
                df_raw = pd.DataFrame(
                    {
                        "ts": ser.index.astype(bars_df["bar_close_time"].dtype),
                        col_name: ser.to_numpy(dtype=float),
                    }
                ).sort_values("ts")
                joined = pd.merge_asof(
                    bars_df,
                    df_raw,
                    left_on="bar_close_time",
                    right_on="ts",
                    direction="backward",
                    allow_exact_matches=True,
                    tolerance=pd.Timedelta("2h"),
                )
                return pd.Series(
                    joined[col_name].to_numpy(dtype=float),
                    index=bars_df["open_time"].to_numpy(),
                ).reindex(ref_idx_utc)

            oi_aligned = _asof_to_bars(oi_c, "oi")
            ls_aligned = _asof_to_bars(ls_c, "ls")
            prem_aligned = prem_c.reindex(ref_idx_utc)

            if (
                int(oi_aligned.notna().sum()) < 18
                or int(ls_aligned.notna().sum()) < 36
                or int(prem_aligned.notna().sum()) < 18
                or not np.isfinite(float(oi_aligned.iloc[-1]))
                or not np.isfinite(float(ls_aligned.iloc[-1]))
            ):
                continue

            coin_df = pd.DataFrame(
                {
                    "sum_open_interest": oi_aligned.to_numpy(dtype=float),
                    "count_long_short_ratio": ls_aligned.to_numpy(dtype=float),
                    "premium_close": prem_aligned.to_numpy(dtype=float),
                },
                index=ref_idx,
            )
            valid_deriv[coin] = coin_df
            if fund_ser is not None and not fund_ser.empty:
                funding_subset[coin] = fund_ser[fund_ser.index <= common_utc]

        if len(valid_deriv) < 3:
            return None, _inactive_crowding_summary(
                cfg, "insufficient_majors", list(valid_deriv.keys())
            )

        scores = compute_crowding_scores(
            valid_deriv,
            ref_idx,
            funding_map=funding_subset,
            coins=list(valid_deriv.keys()),
        )
        return scores, {}

    def _refresh_futures_pro_targets_async(self) -> None:
        """Compute verified FuturesPro V5 target weights on closed 1h/6h/8h Futures candles."""
        if not self._enable_public_market_fetch:
            return
        expected_closed_hour = (int(time.time()) // 3600) - 1
        need_fusion = self._is_strategy_active("fusion-pro")
        need_macro = self._is_strategy_active("macro-trend-majors")
        with self._lock:
            has_fpro = bool(self._futures_pro_targets)
            fpro_hour = self._last_futures_pro_closed_hour
            has_fusion = bool(self._fusion_targets)
            fusion_hour = self._last_fusion_closed_hour
            has_macro = bool(self._macro_trend_targets)
            macro_hour = self._last_macro_trend_closed_hour
        if (
            has_fpro
            and fpro_hour >= expected_closed_hour
            and (not need_fusion or (has_fusion and fusion_hour >= expected_closed_hour))
            and (not need_macro or (has_macro and macro_hour >= expected_closed_hour))
        ):
            return
        now = time.monotonic()
        interval = 20.0 if has_fpro else 15.0
        if self._futures_pro_fetching or (
            self._last_futures_pro_ts > 0 and (now - self._last_futures_pro_ts) < interval
        ):
            return
        self._futures_pro_fetching = True

        def _worker() -> None:
            try:
                data_dir = Path("data/raw/futures")
                ohlcv_1h: dict[str, pd.DataFrame] = {}
                ex: ccxt.Exchange | None = None
                try:
                    ex = self._get_futures_public_exchange()
                except Exception:  # noqa: BLE001
                    ex = None

                now_utc = pd.Timestamp.now(tz="UTC")
                for sym in DEFAULT_SYMBOLS:
                    coin = sym.split("/")[0]
                    cache = data_dir / f"binance_{coin}_USDT_USDT_1h.parquet"
                    df: pd.DataFrame | None = self._ohlcv_1h_cache.get(coin)
                    if df is None and cache.exists():
                        # Dip-buyer needs the full 200d (4800 bars) window; others 2000.
                        keep_bars = 5200 if coin in DIP_BUYER_MAJORS else 2000
                        df = pd.read_parquet(cache).sort_index().tail(keep_bars)
                        df.index = pd.to_datetime(df.index, utc=True)

                    if df is not None and not df.empty:
                        gap_hours = (
                            int(
                                math.ceil(
                                    max(0.0, (now_utc - df.index[-1]).total_seconds()) / 3600.0
                                )
                            )
                            + 4
                        )
                        if gap_hours > 1500 and coin not in DIP_BUYER_MAJORS:
                            df = None
                            fetch_limit = 1500
                        else:
                            # Dip-buyer keeps its long local history even when the cache
                            # lags; the incremental fetch tops it up below.
                            fetch_limit = min(1500, max(24, gap_hours))
                    else:
                        fetch_limit = 1500

                    if ex is not None:
                        try:
                            bars = self._call_public_futures(
                                ex, "fetch_ohlcv", f"{sym}:USDT", timeframe="1h", limit=fetch_limit
                            )
                            if bars:
                                fresh = pd.DataFrame(
                                    bars,
                                    columns=["timestamp", "open", "high", "low", "close", "volume"],
                                )
                                fresh["timestamp"] = pd.to_datetime(
                                    fresh["timestamp"], unit="ms", utc=True
                                )
                                fresh = fresh.set_index("timestamp").sort_index()
                                if df is not None:
                                    df = pd.concat([df, fresh])
                                    df = df[~df.index.duplicated(keep="last")].sort_index()
                                    df = df.tail(2000)
                                else:
                                    df = fresh
                            # MacroTrend warm-up is 1080 bars, but its 2-slot hysteresis state
                            # only converges against the full history at >=2000 bars (measured
                            # 0.016/leg weight drift at 1450). ccxt caps fetch_ohlcv at 1000
                            # bars, so page backwards until the window is full.
                            backfill_target = (
                                5200
                                if coin in DIP_BUYER_MAJORS
                                else 2000 if coin in MACRO_TREND_MAJORS else 0
                            )
                            if backfill_target and df is not None and 0 < len(df) < backfill_target:
                                for _ in range((backfill_target // 1000) + 2):
                                    if len(df) >= backfill_target:
                                        break
                                    first_ms = int(df.index[0].timestamp() * 1000)
                                    older_bars = self._call_public_futures(
                                        ex,
                                        "fetch_ohlcv",
                                        f"{sym}:USDT",
                                        timeframe="1h",
                                        since=first_ms - 1000 * 3_600_000,
                                        limit=1000,
                                    )
                                    if not older_bars:
                                        break
                                    older_df = pd.DataFrame(
                                        older_bars,
                                        columns=[
                                            "timestamp",
                                            "open",
                                            "high",
                                            "low",
                                            "close",
                                            "volume",
                                        ],
                                    )
                                    older_df["timestamp"] = pd.to_datetime(
                                        older_df["timestamp"], unit="ms", utc=True
                                    )
                                    older_df = older_df.set_index("timestamp").sort_index()
                                    df = pd.concat([older_df, df])
                                    df = df[~df.index.duplicated(keep="last")].sort_index()
                                    df = df.tail(backfill_target)
                        except Exception:  # noqa: BLE001
                            pass

                    if df is not None and not df.empty:
                        self._ohlcv_1h_cache[coin] = df
                        # Drop the trailing incomplete 1h candle so intra-hour ticks never whip
                        closed_df = (
                            df.iloc[:-1]
                            if len(df) > 1 and (now_utc - df.index[-1]) < pd.Timedelta(hours=1)
                            else df
                        )
                        if not closed_df.empty:
                            ohlcv_1h[coin] = closed_df

                if len(ohlcv_1h) >= 4:
                    max_end = max(v.index[-1] for v in ohlcv_1h.values())
                    fresh_map = {
                        c: v
                        for c, v in ohlcv_1h.items()
                        if (max_end - v.index[-1]) <= pd.Timedelta(hours=2)
                    }
                    if len(fresh_map) >= 4:
                        ohlcv_1h = fresh_map
                    common_end = min(v.index[-1] for v in ohlcv_1h.values())
                    ohlcv_1h = {c: v[v.index <= common_end] for c, v in ohlcv_1h.items()}

                if len(ohlcv_1h) >= 4 and min(len(v) for v in ohlcv_1h.values()) >= 520:
                    bar_hour = int(common_end.timestamp()) // 3600
                    need_fusion_now = self._is_strategy_active("fusion-pro")
                    need_macro_now = self._is_strategy_active("macro-trend-majors")
                    need_dip_now = self._is_strategy_active("dip-buyer-swing")
                    with self._lock:
                        need_fpro = (
                            not self._futures_pro_targets
                            or bar_hour != self._last_futures_pro_closed_hour
                        )
                        need_fusion_calc = need_fusion_now and (
                            not self._fusion_targets
                            or bar_hour != self._last_fusion_closed_hour
                        )
                        need_macro_calc = (
                            need_macro_now or not self._macro_trend_meta
                        ) and (
                            not self._macro_trend_targets
                            or bar_hour != self._last_macro_trend_closed_hour
                        )
                        need_dip_calc = (need_dip_now or not self._dip_buyer_meta) and (
                            not self._dip_buyer_targets
                            or bar_hour != self._last_dip_buyer_closed_hour
                        )
                    targets: dict[str, float] | None = None
                    stops_new: dict[str, dict[str, float]] | None = None
                    crowding_info_new: dict[str, object] | None = None
                    if need_fpro:
                        crowding_info_new = {}
                        crowding_scores: dict[str, pd.Series] | None = None
                        if self._futures_pro_cfg.crowding_scope != "off":
                            try:
                                crowding_scores, fetch_info = self._fetch_major_crowding_scores(
                                    ex, ohlcv_1h, common_end, now_utc
                                )
                                if fetch_info:
                                    crowding_info_new.update(fetch_info)
                            except Exception:  # noqa: BLE001
                                crowding_scores = None
                                crowding_info_new = _inactive_crowding_summary(
                                    self._futures_pro_cfg, "fetch_error"
                                )
                        weights_df = generate_futures_pro_weights(
                            ohlcv_1h,
                            self._futures_pro_cfg,
                            crowding_scores=crowding_scores,
                            crowding_info_out=crowding_info_new,
                        )
                        raw_stops = compute_live_chandelier_stops(ohlcv_1h, self._futures_pro_cfg)
                        stops_new = {f"{coin}/USDT": dict(st) for coin, st in raw_stops.items()}
                        last_row = weights_df.iloc[-1]
                        targets = {
                            f"{coin}/USDT": round(float(val), 4)
                            for coin, val in last_row.items()
                        }
                    fusion_targets: dict[str, float] | None = None
                    if need_fusion_calc:
                        try:
                            fusion_df = generate_fusion_weights(ohlcv_1h, self._fusion_cfg)
                            fusion_row = fusion_df.iloc[-1]
                            fusion_targets = {
                                f"{coin}/USDT": round(float(val), 4)
                                for coin, val in fusion_row.items()
                            }
                        except Exception:  # noqa: BLE001
                            fusion_targets = {}
                    macro_targets_new: dict[str, float] | None = None
                    macro_meta_new: dict[str, object] | None = None
                    if need_macro_calc:
                        try:
                            majors_map = {
                                c: ohlcv_1h[c] for c in MACRO_TREND_MAJORS if c in ohlcv_1h
                            }
                            macro_targets_new, macro_meta_new = compute_live_macro_trend_targets(
                                majors_map,
                                self._macro_trend_cfg,
                                symbol_suffix="/USDT",
                            )
                        except Exception:  # noqa: BLE001
                            macro_targets_new = {}
                            macro_meta_new = {"reason": "compute_error"}
                    dip_targets_new: dict[str, float] | None = None
                    dip_meta_new: dict[str, object] | None = None
                    if need_dip_calc:
                        try:
                            dip_map = {
                                c: ohlcv_1h[c] for c in DIP_BUYER_MAJORS if c in ohlcv_1h
                            }
                            dip_targets_new, dip_meta_new = compute_live_dip_buyer_targets(
                                dip_map,
                                self._dip_buyer_cfg,
                                symbol_suffix="/USDT",
                            )
                        except Exception:  # noqa: BLE001
                            dip_targets_new = {}
                            dip_meta_new = {"reason": "compute_error"}
                    with self._lock:
                        if targets is not None:
                            self._futures_pro_targets = targets
                            self._last_futures_pro_closed_hour = bar_hour
                            if stops_new is not None:
                                self._futures_pro_stops = stops_new
                            if crowding_info_new is not None:
                                self._futures_pro_crowding_info = crowding_info_new
                        if fusion_targets is not None:
                            self._fusion_targets = fusion_targets
                            if fusion_targets:
                                self._last_fusion_closed_hour = bar_hour
                        elif not need_fusion_now:
                            self._fusion_targets = {}
                        if macro_targets_new is not None:
                            if macro_targets_new:
                                self._macro_trend_targets = macro_targets_new
                                self._last_macro_trend_closed_hour = bar_hour
                            if macro_meta_new is not None:
                                self._macro_trend_meta = macro_meta_new
                        if dip_targets_new is not None:
                            if dip_targets_new:
                                self._dip_buyer_targets = dip_targets_new
                                self._last_dip_buyer_closed_hour = bar_hour
                            if dip_meta_new is not None:
                                self._dip_buyer_meta = dip_meta_new
                    if crowding_info_new is not None:
                        self._check_crowding_health_alert(crowding_info_new)
                self._last_futures_pro_ts = time.monotonic()
            except Exception:  # noqa: BLE001
                with self._futures_exchange_lock:
                    self._futures_public_exchange = None
                self._last_futures_pro_ts = time.monotonic()
            finally:
                self._futures_pro_fetching = False

        threading.Thread(target=_worker, daemon=True).start()

    def _get_tradable_cs50_coins(
        self, public_ex: ccxt.Exchange | None
    ) -> tuple[list[str], int]:
        """Filter CS50 coins against live exchange markets (fallback public) & quarantine."""
        ref_ex = (
            self._exchange
            if (
                self._mode == "live"
                and self._exchange is not None
                and isinstance(getattr(self._exchange, "markets", None), dict)
                and len(self._exchange.markets) >= 10
            )
            else public_ex
        )
        tradable: list[str] = []
        for coin in CS_NEUTRAL_50_COINS:
            sym = f"{coin}/USDT"
            if self._engine.is_symbol_quarantined(sym):
                continue
            if not LiveStrategyEngine._is_exchange_symbol_tradable(ref_ex, sym, "future"):
                continue
            tradable.append(coin)
        return tradable, len(CS_NEUTRAL_50_COINS) - len(tradable)

    def _compute_micro_execution_gate(self) -> dict[str, object]:
        """Compute & latch liquidity-vacuum and post-liquidation short-block gates."""
        now = time.monotonic()
        liq_buy = 0.0
        liq_sell = 0.0
        max_spread = 0.0
        spread_seen = False
        if self._micro_feed is not None:
            try:
                snaps = self._micro_feed.snapshot(max_age_sec=15.0)
            except Exception:  # noqa: BLE001
                snaps = {}
            for snap in snaps.values():
                liq_buy += max(0.0, float(getattr(snap, "liq_buy_usd_300s", 0.0) or 0.0))
                liq_sell += max(0.0, float(getattr(snap, "liq_sell_usd_300s", 0.0) or 0.0))
                spr = float(getattr(snap, "spread_bps", 0.0) or 0.0)
                if math.isfinite(spr) and spr > 0.0:
                    spread_seen = True
                    if spr > max_spread:
                        max_spread = spr
        liq_total = liq_buy + liq_sell
        book_expected = bool(
            self._micro_feed is not None
            and getattr(self._micro_feed, "heavy_streams_enabled", False)
        )

        reasons: list[str] = []
        if liq_total >= self._liq_gate_usd and self._liq_gate_usd > 0.0:
            reasons.append(f"强平${liq_total / 1e6:.1f}M")
        if self._spread_gate_bps > 0.0:
            if book_expected and not spread_seen:
                # Book stream is subscribed but every reading is stale/absent:
                # 0.0 here means "unknown", not "tightest".
                reasons.append("盘口缺失")
            elif max_spread >= self._spread_gate_bps:
                reasons.append(f"点差{max_spread:.1f}bps")
        if reasons:
            self._liq_gate_until_mono = max(self._liq_gate_until_mono, now + 900.0)
            self._liq_gate_reason = "/".join(reasons)
        elif now >= self._liq_gate_until_mono:
            self._liq_gate_reason = ""

        if liq_sell >= self._liq_short_block_usd and self._liq_short_block_usd > 0.0:
            self._liq_short_block_until_mono = max(self._liq_short_block_until_mono, now + 1800.0)

        defer_rem = max(0.0, self._liq_gate_until_mono - now)
        short_rem = max(0.0, self._liq_short_block_until_mono - now)
        return {
            "defer_rebalance": defer_rem > 0.0,
            "block_new_shorts": short_rem > 0.0,
            "reason": self._liq_gate_reason if defer_rem > 0.0 else "",
            "liq_total_usd_300s": round(liq_total, 2),
            "liq_sell_usd_300s": round(liq_sell, 2),
            "liq_buy_usd_300s": round(liq_buy, 2),
            "max_spread_bps": round(max_spread, 2),
            "spread_book_ok": (not book_expected) or spread_seen,
            "defer_remaining_sec": round(defer_rem, 1),
            "short_block_remaining_sec": round(short_rem, 1),
        }

    def _refresh_cs50_prices_async(self) -> None:
        """Keep 50-coin mark/funding fresh (~8s) & persist 5m intraday basis/funding telemetry."""
        if not self._enable_public_market_fetch:
            return
        cs50_active = self._is_strategy_active("cs-neutral-50") or any(
            s.id == "cs-neutral-50" and bool(s.pro_legs) for s in self._engine.strategies
        )
        now = time.monotonic()
        need_persist = (self._last_intraday_persist_ts <= 0.0) or (
            (now - self._last_intraday_persist_ts) >= 300.0
        )
        if not cs50_active and not need_persist:
            return
        min_gap = 8.0 if cs50_active else 300.0
        if self._cs50_price_fetching or (
            self._last_cs50_price_ts > 0 and (now - self._last_cs50_price_ts) < min_gap
        ):
            return
        self._cs50_price_fetching = True
        gate_snap = self._compute_micro_execution_gate() if need_persist else {}

        def _worker() -> None:
            try:
                ex = self._get_futures_public_exchange()
                if hasattr(ex, "fapiPublicGetPremiumIndex"):
                    prem_rows = self._call_public_futures(ex, "fapiPublicGetPremiumIndex")
                    if isinstance(prem_rows, list):
                        wanted = {f"{c}USDT": f"{c}/USDT" for c in CS_NEUTRAL_50_COINS}
                        price_updates: dict[str, float] = {}
                        funding_updates: dict[str, float] = {}
                        intraday_rows: list[dict[str, object]] = []
                        ts_ms = int(time.time() * 1000)
                        liq_300 = float(gate_snap.get("liq_total_usd_300s", 0.0) or 0.0)
                        spr_max = float(gate_snap.get("max_spread_bps", 0.0) or 0.0)

                        for row in prem_rows:
                            if not isinstance(row, dict):
                                continue
                            key = wanted.get(str(row.get("symbol", "")))
                            if not key:
                                continue
                            mark_val = 0.0
                            mp = row.get("markPrice")
                            if mp is not None:
                                try:
                                    val = float(mp)
                                    if math.isfinite(val) and val > 0.0:
                                        mark_val = val
                                        price_updates[key] = val
                                except (TypeError, ValueError):
                                    pass
                            fr_pct = 0.0
                            has_fr = False
                            fr = row.get("lastFundingRate")
                            if fr is not None:
                                try:
                                    f_val = float(fr) * 100.0
                                    if math.isfinite(f_val):
                                        fr_pct = round(f_val, 5)
                                        funding_updates[key] = fr_pct
                                        has_fr = True
                                except (TypeError, ValueError):
                                    pass

                            if need_persist and mark_val > 0.0:
                                idx_val = mark_val
                                ip = row.get("indexPrice")
                                if ip is not None:
                                    try:
                                        ip_f = float(ip)
                                        if math.isfinite(ip_f) and ip_f > 0.0:
                                            idx_val = ip_f
                                    except (TypeError, ValueError):
                                        pass
                                basis_bps = (
                                    ((mark_val - idx_val) / idx_val) * 10_000.0
                                    if idx_val > 0.0
                                    else 0.0
                                )
                                mins_to = 0.0
                                nft = row.get("nextFundingTime")
                                if nft is not None:
                                    try:
                                        mins_to = max(0.0, (float(nft) - float(ts_ms)) / 60_000.0)
                                    except (TypeError, ValueError):
                                        pass
                                intraday_rows.append(
                                    {
                                        "symbol": key,
                                        "ts_ms": ts_ms,
                                        "mark_price": mark_val,
                                        "index_price": idx_val,
                                        "basis_bps": round(basis_bps, 4),
                                        "funding_rate_pct": fr_pct if has_fr else 0.0,
                                        "mins_to_funding": round(mins_to, 2),
                                        "liq_total_usd_300s": liq_300,
                                        "max_spread_bps": spr_max,
                                    }
                                )

                        if price_updates or funding_updates:
                            fetched_mono = time.monotonic()
                            with self._lock:
                                if price_updates:
                                    self._prices.update(price_updates)
                                    for k in price_updates:
                                        self._price_ts[k] = fetched_mono
                                if funding_updates:
                                    self._funding_rates_pct.update(funding_updates)
                        self._cs50_price_error = None

                        if need_persist and intraday_rows:
                            try:
                                self._db.record_intraday_funding_batch(intraday_rows)
                                now_p = time.monotonic()
                                self._last_intraday_persist_ts = now_p
                                if (
                                    self._last_intraday_prune_ts <= 0.0
                                    or (now_p - self._last_intraday_prune_ts) >= 86_400.0
                                ):
                                    try:
                                        keep_days = int(
                                            os.environ.get("QUANT_INTRADAY_KEEP_DAYS", "365")
                                        )
                                    except ValueError:
                                        keep_days = 365
                                    if keep_days > 0:
                                        self._db.prune_intraday_funding_snapshots(
                                            keep_days=keep_days
                                        )
                                    self._last_intraday_prune_ts = now_p
                            except Exception:  # noqa: BLE001
                                pass
            except Exception as exc:  # noqa: BLE001
                # A swallowed failure used to look identical to a healthy poll; the
                # stale-price TTL below is what actually stops the book from trading.
                self._cs50_price_error = str(exc)
                logger.warning("CS50 mark/funding refresh failed: %s", exc)
            finally:
                self._last_cs50_price_ts = time.monotonic()
                self._cs50_price_fetching = False

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_cs_neutral_targets_async(self) -> None:
        """Compute 50-coin beta-neutral targets on closed 1h OHLCV, premium, and funding."""
        if not self._enable_public_market_fetch or not self._is_strategy_active("cs-neutral-50"):
            return
        expected_closed_hour = (int(time.time()) // 3600) - 1
        quarantined = self._engine.quarantined_symbols()
        with self._lock:
            has_targets = bool(self._cs_neutral_targets)
            last_hour = self._last_cs_neutral_closed_hour
            stale_quarantined = bool(quarantined & set(self._cs_neutral_targets.keys()))
        if has_targets and last_hour >= expected_closed_hour and not stale_quarantined:
            return
        now = time.monotonic()
        if self._cs_neutral_fetching or (
            self._last_cs_neutral_ts > 0 and (now - self._last_cs_neutral_ts) < 30.0
        ):
            return
        self._cs_neutral_fetching = True

        def _worker() -> None:
            try:
                ex: ccxt.Exchange | None = None
                try:
                    ex = self._get_futures_public_exchange()
                except Exception:  # noqa: BLE001
                    ex = None

                # 1. Single batch /fapi/v1/premiumIndex updates mark prices & funding for 50 coins
                if ex is not None and hasattr(ex, "fapiPublicGetPremiumIndex"):
                    try:
                        prem_rows = self._call_public_futures(ex, "fapiPublicGetPremiumIndex")
                        if isinstance(prem_rows, list):
                            wanted = {f"{c}USDT": f"{c}/USDT" for c in CS_NEUTRAL_50_COINS}
                            price_updates: dict[str, float] = {}
                            funding_updates: dict[str, float] = {}
                            for row in prem_rows:
                                if not isinstance(row, dict):
                                    continue
                                sym_u = str(row.get("symbol", ""))
                                key = wanted.get(sym_u)
                                if not key:
                                    continue
                                mp = row.get("markPrice")
                                if mp is not None:
                                    try:
                                        val = float(mp)
                                        if math.isfinite(val) and val > 0:
                                            price_updates[key] = val
                                    except (TypeError, ValueError):
                                        pass
                                fr = row.get("lastFundingRate")
                                if fr is not None:
                                    try:
                                        f_val = float(fr) * 100.0
                                        if math.isfinite(f_val):
                                            funding_updates[key] = round(f_val, 5)
                                    except (TypeError, ValueError):
                                        pass
                            if price_updates or funding_updates:
                                fetched_mono = time.monotonic()
                                with self._lock:
                                    if price_updates:
                                        self._prices.update(price_updates)
                                        for k in price_updates:
                                            self._price_ts[k] = fetched_mono
                                    if funding_updates:
                                        self._funding_rates_pct.update(funding_updates)
                    except Exception:  # noqa: BLE001
                        pass

                now_utc = pd.Timestamp.now(tz="UTC")
                vision_dir = Path("data/raw/binance_vision")
                fut_dir = Path("data/raw/futures")
                ohlcv_1h: dict[str, pd.DataFrame] = {}
                prem_map: dict[str, pd.Series] = {}
                fund_map: dict[str, pd.Series] = {}

                tradable_coins, excluded_cnt = self._get_tradable_cs50_coins(ex)
                for coin in tradable_coins:
                    try:
                        df = self._cs50_ohlcv_cache.get(coin)
                        if df is None:
                            vpath = vision_dir / f"{coin}_1h_merged.parquet"
                            fpath = fut_dir / f"binance_{coin}_USDT_USDT_1h.parquet"
                            src = vpath if vpath.exists() else fpath
                            if src.exists():
                                df = pd.read_parquet(src).sort_index().tail(720)
                                df.index = pd.to_datetime(df.index, utc=True)

                        if df is not None and not df.empty:
                            gap_h = (
                                int(
                                    math.ceil(
                                        max(0.0, (now_utc - df.index[-1]).total_seconds()) / 3600.0
                                    )
                                )
                                + 4
                            )
                            if gap_h > 480:
                                df = None
                                k_limit = 720
                            else:
                                k_limit = min(480, max(24, gap_h))
                        else:
                            k_limit = 720

                        if ex is not None:
                            try:
                                bars = self._call_public_futures(
                                    ex,
                                    "fetch_ohlcv",
                                    f"{coin}/USDT:USDT",
                                    timeframe="1h",
                                    limit=k_limit,
                                )
                                if bars:
                                    fresh = pd.DataFrame(
                                        bars,
                                        columns=[
                                            "timestamp",
                                            "open",
                                            "high",
                                            "low",
                                            "close",
                                            "volume",
                                        ],
                                    )
                                    fresh["timestamp"] = pd.to_datetime(
                                        fresh["timestamp"], unit="ms", utc=True
                                    )
                                    fresh = fresh.set_index("timestamp").sort_index()
                                    if df is not None and not df.empty:
                                        df = pd.concat(
                                            [df[["open", "high", "low", "close", "volume"]], fresh]
                                        )
                                        df = (
                                            df[~df.index.duplicated(keep="last")]
                                            .sort_index()
                                            .tail(720)
                                        )
                                    else:
                                        df = fresh.tail(720)
                            except Exception:  # noqa: BLE001
                                pass

                        if df is not None and not df.empty:
                            self._cs50_ohlcv_cache[coin] = df
                            closed_df = (
                                df.iloc[:-1]
                                if len(df) > 1 and (now_utc - df.index[-1]) < pd.Timedelta(hours=1)
                                else df
                            )
                            if not closed_df.empty:
                                ohlcv_1h[coin] = closed_df

                        mkt_sym = f"{coin}USDT"
                        c_prem = self._cs50_prem_cache.get(coin)
                        p_pairs: list[tuple[int, float]] = []
                        if ex is not None and hasattr(ex, "fapiPublicGetPremiumIndexKlines"):
                            try:
                                p_lim = 24 if (c_prem is not None and not c_prem.empty) else 480
                                rows = self._call_public_futures(
                                    ex,
                                    "fapiPublicGetPremiumIndexKlines",
                                    {"symbol": mkt_sym, "interval": "1h", "limit": p_lim},
                                )
                                if isinstance(rows, list):
                                    for r in rows:
                                        if isinstance(r, (list, tuple)) and len(r) >= 5:
                                            p_pairs.append((int(r[0]), float(r[4])))
                            except Exception:  # noqa: BLE001
                                pass
                        m_prem = self._merge_utc_series(c_prem, p_pairs, 720)
                        if m_prem is not None:
                            self._cs50_prem_cache[coin] = m_prem
                            prem_map[coin] = m_prem

                        c_fund = self._cs50_fund_cache.get(coin)
                        f_pairs: list[tuple[int, float]] = []
                        if ex is not None and hasattr(ex, "fapiPublicGetFundingRate"):
                            try:
                                f_lim = 15 if (c_fund is not None and not c_fund.empty) else 200
                                rows = self._call_public_futures(
                                    ex,
                                    "fapiPublicGetFundingRate",
                                    {"symbol": mkt_sym, "limit": f_lim},
                                )
                                if isinstance(rows, list):
                                    for r in rows:
                                        if isinstance(r, dict):
                                            ts_ms = r.get("fundingTime")
                                            val = r.get("fundingRate")
                                            if ts_ms is not None and val is not None:
                                                f_pairs.append((int(ts_ms), float(val)))
                            except Exception:  # noqa: BLE001
                                pass
                        m_fund = self._merge_utc_series(c_fund, f_pairs, 200)
                        if m_fund is not None:
                            self._cs50_fund_cache[coin] = m_fund
                            fund_map[coin] = m_fund

                    except Exception as exc:  # noqa: BLE001
                        logger.warning("CS50 coin %s sync failed: %s", coin, exc)
                        continue
                if len(ohlcv_1h) >= self._cs_neutral_cfg.min_valid_coins:
                    max_end = max(v.index[-1] for v in ohlcv_1h.values())
                    fresh_map = {
                        c: v
                        for c, v in ohlcv_1h.items()
                        if (max_end - v.index[-1]) <= pd.Timedelta(hours=2)
                    }
                    if len(fresh_map) >= self._cs_neutral_cfg.min_valid_coins:
                        common_end = min(v.index[-1] for v in fresh_map.values())
                        aligned_map = {c: v[v.index <= common_end] for c, v in fresh_map.items()}
                        if min(len(v) for v in aligned_map.values()) >= self._cs_neutral_cfg.warmup:
                            bar_hour = int(common_end.timestamp()) // 3600
                            new_targets, new_meta = compute_live_cs_neutral_targets(
                                aligned_map,
                                self._cs_neutral_cfg,
                                premium_map=prem_map,
                                funding_map=fund_map,
                                symbol_suffix="/USDT",
                            )
                            if excluded_cnt > 0:
                                new_meta["excluded_coins"] = excluded_cnt
                            with self._lock:
                                if new_targets:
                                    self._cs_neutral_targets = new_targets
                                    self._last_cs_neutral_closed_hour = bar_hour
                                self._cs_neutral_meta = new_meta
                self._last_cs_neutral_ts = time.monotonic()
            except Exception:  # noqa: BLE001
                with self._lock:
                    self._cs_neutral_meta = {"reason": "fetch_error"}
                self._last_cs_neutral_ts = time.monotonic()
            finally:
                self._cs_neutral_fetching = False

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_whale_flow_async(self) -> None:
        """Scan 5m closed CVD, volume surge, OI expansion, and whale L/S ratio every 45-90s."""
        if not self._enable_public_market_fetch:
            return
        if not self._is_strategy_active("whale-flow-pro"):
            return
        now = time.monotonic()
        interval = (90.0 if len(DEFAULT_SYMBOLS) > 10 else 45.0) if self._whale_signals else 3.0
        if self._whale_fetching or (
            self._last_whale_ts > 0 and (now - self._last_whale_ts) < interval
        ):
            return
        self._whale_fetching = True

        def _worker() -> None:
            try:
                ex = self._get_futures_public_exchange()
                with self._lock:
                    prev_signals = dict(self._whale_signals)
                now_ms = int(time.time() * 1000)
                is_real_binance = isinstance(ex, ccxt.binance)
                shared_markets = getattr(ex, "markets", None) if is_real_binance else None
                proxy_snap = self._proxy

                def _thread_exchange() -> ccxt.Exchange:
                    if not is_real_binance:
                        return ex
                    local_ex: ccxt.Exchange | None = getattr(
                        self._whale_thread_local, "ex", None
                    )
                    local_proxy = getattr(self._whale_thread_local, "proxy", None)
                    if local_ex is None or local_proxy != proxy_snap:
                        params: dict[str, object] = {
                            "enableRateLimit": True,
                            "timeout": 5000,
                            "options": {"defaultType": "future"},
                        }
                        if proxy_snap:
                            params["proxies"] = {"http": proxy_snap, "https": proxy_snap}
                        local_ex = ccxt.binance(params)
                        if isinstance(shared_markets, dict) and shared_markets:
                            local_ex.markets = shared_markets
                        self._whale_thread_local.ex = local_ex
                        self._whale_thread_local.proxy = proxy_snap
                    return local_ex

                def _scan_one(sym: str) -> tuple[str, WhaleSignal | None, bool]:
                    perp_sym = f"{sym}:USDT"
                    market_sym = sym.replace("/", "")
                    t0 = time.monotonic()
                    scan_ex = _thread_exchange()

                    def _call(fn_name: str, *args: object, **kwargs: object) -> object:
                        fn = getattr(scan_ex, fn_name)
                        if is_real_binance:
                            return fn(*args, **kwargs)
                        with self._public_futures_io_lock:
                            return fn(*args, **kwargs)

                    oi_chg_pct = 0.0
                    try:
                        oi_hist = _call(
                            "fapiDataGetOpenInterestHist",
                            {"symbol": market_sym, "period": "5m", "limit": 6},
                        )
                        if isinstance(oi_hist, list) and len(oi_hist) >= 2:
                            oi_0 = float(oi_hist[0].get("sumOpenInterest") or 0.0)
                            oi_1 = float(oi_hist[-1].get("sumOpenInterest") or 0.0)
                            if oi_0 > 0:
                                oi_chg_pct = ((oi_1 / oi_0) - 1.0) * 100.0
                    except Exception:  # noqa: BLE001
                        pass

                    top_ls_delta = 0.0
                    try:
                        top_pos = _call(
                            "fapiDataGetTopLongShortPositionRatio",
                            {"symbol": market_sym, "period": "5m", "limit": 6},
                        )
                        if isinstance(top_pos, list) and len(top_pos) >= 2:
                            r_0 = float(top_pos[0].get("longShortRatio") or 1.0)
                            r_1 = float(top_pos[-1].get("longShortRatio") or 1.0)
                            top_ls_delta = r_1 - r_0
                    except Exception:  # noqa: BLE001
                        pass

                    with self._lock:
                        self._whale_oi_cache[sym] = (
                            round(oi_chg_pct, 2),
                            round(top_ls_delta, 4),
                            time.monotonic(),
                        )

                    if sym in self._micro_symbols:
                        micro_sig = self._build_whale_signal_from_micro(sym)
                        if micro_sig is not None:
                            return sym, micro_sig, False

                    try:
                        klines = _call(
                            "fapiPublicGetKlines",
                            {"symbol": market_sym, "interval": "5m", "limit": 37},
                        )
                        ob = _call("fetch_order_book", perp_sym, limit=20)
                    except Exception:  # noqa: BLE001
                        if is_real_binance:
                            self._whale_thread_local.ex = None
                        return sym, None, True

                    latency_ms = (time.monotonic() - t0) * 1000.0
                    if not klines:
                        return sym, None, False
                    bars = list(klines[:-1]) if now_ms < int(klines[-1][6]) else list(klines)
                    bars = bars[-36:]
                    if len(bars) < 6:
                        return sym, None, False

                    win15 = bars[-3:]
                    tot_usd = sum(float(b[7]) for b in win15)
                    buy_usd = sum(float(b[10]) for b in win15)
                    tbr = buy_usd / tot_usd if tot_usd > 0 else 0.5
                    cvd_15m = 2.0 * buy_usd - tot_usd
                    c_now = float(bars[-1][4])
                    c_prev = float(bars[max(0, len(bars) - 4)][4])
                    ret_15m_pct = ((c_now / c_prev) - 1.0) * 100.0 if c_prev > 0 else 0.0
                    bar_close_ts = int(bars[-1][6])
                    closes_5m = [float(b[4]) for b in bars if float(b[4]) > 0]
                    trend_dir = 0
                    if len(closes_5m) >= 12:
                        ema7_5m = _ema_series(closes_5m, 7)
                        ema25_5m = _ema_series(closes_5m, 25)
                        trend_dir = 1 if ema7_5m[-1] >= ema25_5m[-1] else -1

                    vwap_q = sum(float(b[7]) for b in bars)
                    vwap_b = sum(float(b[5]) for b in bars)
                    vwap_3h = vwap_q / vwap_b if vwap_b > 0 else c_now

                    vols_15m = [
                        sum(float(bars[j][7]) for j in range(i - 2, i + 1))
                        for i in range(2, len(bars))
                    ]
                    cvds_15m = [
                        abs(
                            sum(
                                2.0 * float(bars[j][10]) - float(bars[j][7])
                                for j in range(i - 2, i + 1)
                            )
                        )
                        for i in range(2, len(bars))
                    ]
                    hist_vols = vols_15m[:-1] if len(vols_15m) > 1 else vols_15m
                    sorted_v = sorted(hist_vols)
                    med_vol = sorted_v[len(sorted_v) // 2] if sorted_v else tot_usd
                    vol_ratio = tot_usd / med_vol if med_vol > 0 else 1.0
                    hist_cvds = cvds_15m[:-1] if len(cvds_15m) > 4 else cvds_15m
                    cvd_std = float(np.std(hist_cvds)) if len(hist_cvds) > 1 else 0.0

                    bids = ob.get("bids") or []
                    asks = ob.get("asks") or []
                    bid_usd = sum(float(p) * float(q) for p, q in bids[:20])
                    ask_usd = sum(float(p) * float(q) for p, q in asks[:20])
                    tot_ob = bid_usd + ask_usd
                    raw_obi = (bid_usd - ask_usd) / tot_ob if tot_ob > 0 else 0.0
                    prev = prev_signals.get(sym)
                    obi = (0.45 * raw_obi + 0.55 * prev.obi) if prev is not None else raw_obi

                    scored = score_whale_signal(
                        symbol=sym,
                        cvd_15m=cvd_15m,
                        tot_usd_15m=tot_usd,
                        tbr=tbr,
                        vol_ratio=vol_ratio,
                        oi_chg_pct=oi_chg_pct,
                        ret_15m_pct=ret_15m_pct,
                        c_now=c_now,
                        vwap_3h=vwap_3h,
                        top_ls_delta=top_ls_delta,
                        obi=obi,
                        med_vol_15m=med_vol,
                        hist_cvd_abs_std=cvd_std,
                        use_dynamic_threshold=True,
                    )
                    tone = scored.tone
                    confidence = scored.confidence
                    if tone == "bull":
                        streak = compute_whale_streak(prev, tone, confidence, bar_close_ts)
                        label = (
                            f"🐳 主力确认吸筹({confidence}分)"
                            if (confidence >= 85 and streak >= 2)
                            else f"👀 疑似主力({confidence}分·观望)"
                        )
                    elif tone == "bear":
                        streak = compute_whale_streak(prev, tone, confidence, bar_close_ts)
                        label = (
                            f"🩸 主力确认砸盘({confidence}分)"
                            if (confidence >= 85 and streak >= 2)
                            else f"👀 疑似主力({confidence}分·观望)"
                        )
                    else:
                        streak = 0
                        label = f"🐟 观望({confidence}分)"

                    detail = (
                        f"置信度 {confidence}/100 | 15m净主动买(CVD)={cvd_15m / 1000:+.0f}K "
                        f"(买比{tbr:.0%} · Z={scored.cvd_z:.1f} · "
                        f"动态门槛{scored.dyn_min_cvd / 1000:.0f}K) | "
                        f"量能={vol_ratio:.1f}x | OI变化={oi_chg_pct:+.2f}% | "
                        f"15m涨跌={ret_15m_pct:+.2f}% | 大户多空={top_ls_delta:+.3f} | "
                        f"持续={streak}/2 | 延时={latency_ms:.0f}ms"
                    )
                    sig = WhaleSignal(
                        symbol=sym,
                        obi=obi,
                        taker_buy_ratio=tbr,
                        whale_net_usd=cvd_15m,
                        label=label,
                        tone=tone,
                        detail=detail,
                        sample_ts=time.monotonic(),
                        latency_ms=round(latency_ms, 1),
                        streak=streak,
                        confidence=confidence,
                        oi_chg_pct=round(oi_chg_pct, 2),
                        vol_ratio=round(vol_ratio, 2),
                        ret_15m_pct=round(ret_15m_pct, 2),
                        top_ls_delta=round(top_ls_delta, 4),
                        bar_close_ts=bar_close_ts,
                        trend_dir=trend_dir,
                    )
                    return sym, sig, False

                updated: dict[str, WhaleSignal] = {}
                had_conn_err = False
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for sym, sig, err in pool.map(_scan_one, DEFAULT_SYMBOLS):
                        if err:
                            had_conn_err = True
                        elif sig is not None:
                            updated[sym] = sig

                if had_conn_err and not updated:
                    with self._futures_exchange_lock:
                        self._futures_public_exchange = None
                if updated:
                    with self._lock:
                        self._whale_signals.update(updated)
                self._last_whale_ts = time.monotonic()
            except Exception:  # noqa: BLE001
                self._last_whale_ts = time.monotonic()
            finally:
                self._whale_fetching = False

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------- realtime (BTC/ETH)

    def _build_whale_signal_from_micro(self, sym: str) -> WhaleSignal | None:
        """Compute real-time dynamic-threshold WhaleSignal from WebSocket MicroStructureFeed."""
        if self._micro_feed is None:
            return None
        try:
            snaps = self._micro_feed.snapshot(max_age_sec=10.0)
        except Exception:  # noqa: BLE001
            return None
        snap = snaps.get(sym)
        if snap is None:
            return None
        last_bar = self._micro_feed.last_closed_bar(sym)
        if not last_bar:
            return None
        now_mono = time.monotonic()
        with self._lock:
            oi_entry = self._whale_oi_cache.get(sym)
            cache_key = (
                int(last_bar.get("ts_ms") or 0),
                round(oi_entry[2], 3) if oi_entry else 0.0,
                round(snap.depth_imbalance, 4),
            )
            cached = self._micro_whale_cache.get(sym)
            if cached is not None and cached[0] == cache_key:
                return dataclasses.replace(cached[1], sample_ts=now_mono)
        bars_1m = self._micro_feed.get_closed_bars(sym, limit=180)
        if len(bars_1m) < 20:
            return None

        win15 = bars_1m[-15:]
        tot_usd = sum(float(b.get("quote_volume") or 0.0) for b in win15)
        buy_usd = sum(float(b.get("taker_buy_quote") or 0.0) for b in win15)
        if tot_usd <= 0.0:
            return None
        tbr = buy_usd / tot_usd
        cvd_15m = 2.0 * buy_usd - tot_usd
        c_now = float(bars_1m[-1].get("close") or snap.price or 0.0)
        c_prev = float(bars_1m[max(0, len(bars_1m) - 16)].get("close") or 0.0)
        if c_now <= 0.0:
            return None
        ret_15m_pct = ((c_now / c_prev) - 1.0) * 100.0 if c_prev > 0.0 else 0.0

        vwap_q = sum(float(b.get("quote_volume") or 0.0) for b in bars_1m)
        vwap_b = sum(float(b.get("volume") or 0.0) for b in bars_1m)
        vwap_3h = vwap_q / vwap_b if vwap_b > 0.0 else c_now

        vols_15m = [
            sum(float(bars_1m[j].get("quote_volume") or 0.0) for j in range(i - 14, i + 1))
            for i in range(14, len(bars_1m))
        ]
        cvds_15m = [
            abs(
                sum(
                    2.0 * float(bars_1m[j].get("taker_buy_quote") or 0.0)
                    - float(bars_1m[j].get("quote_volume") or 0.0)
                    for j in range(i - 14, i + 1)
                )
            )
            for i in range(14, len(bars_1m))
        ]
        hist_vols = vols_15m[:-1] if len(vols_15m) > 1 else vols_15m
        sorted_v = sorted(hist_vols)
        med_vol = sorted_v[len(sorted_v) // 2] if sorted_v else tot_usd
        vol_ratio = tot_usd / med_vol if med_vol > 0.0 else 1.0
        hist_cvds = cvds_15m[:-1] if len(cvds_15m) > 4 else cvds_15m
        cvd_std = float(np.std(hist_cvds)) if len(hist_cvds) > 1 else 0.0

        now_mono = time.monotonic()
        with self._lock:
            prev = self._whale_signals.get(sym)
            oi_entry = self._whale_oi_cache.get(sym)
        oi_chg_pct = 0.0
        top_ls_delta = 0.0
        if oi_entry is not None and (now_mono - oi_entry[2]) <= 180.0:
            oi_chg_pct, top_ls_delta = oi_entry[0], oi_entry[1]

        obi = (
            0.45 * snap.depth_imbalance + 0.55 * prev.obi
            if prev is not None
            else snap.depth_imbalance
        )
        scored = score_whale_signal(
            symbol=sym,
            cvd_15m=cvd_15m,
            tot_usd_15m=tot_usd,
            tbr=tbr,
            vol_ratio=vol_ratio,
            oi_chg_pct=oi_chg_pct,
            ret_15m_pct=ret_15m_pct,
            c_now=c_now,
            vwap_3h=vwap_3h,
            top_ls_delta=top_ls_delta,
            obi=obi,
            med_vol_15m=med_vol,
            hist_cvd_abs_std=cvd_std,
            use_dynamic_threshold=True,
        )
        # Quantize to 5m bar-close buckets so 2s micro refreshes never double-count streak
        bar_close_ts = (int(bars_1m[-1]["ts_ms"]) // 300_000) * 300_000 + 300_000
        tone = scored.tone
        confidence = scored.confidence
        if tone == "bull":
            streak = compute_whale_streak(prev, tone, confidence, bar_close_ts)
            label = (
                f"🐳 主力确认吸筹({confidence}分)"
                if (confidence >= 85 and streak >= 2)
                else f"👀 疑似主力({confidence}分·观望)"
            )
        elif tone == "bear":
            streak = compute_whale_streak(prev, tone, confidence, bar_close_ts)
            label = (
                f"🩸 主力确认砸盘({confidence}分)"
                if (confidence >= 85 and streak >= 2)
                else f"👀 疑似主力({confidence}分·观望)"
            )
        else:
            streak = 0
            label = f"🐟 观望({confidence}分)"

        detail = (
            f"[WS微结构实时 · 动态阈值] 置信度 {confidence}/100 | "
            f"15m CVD={cvd_15m / 1000:+.0f}K (买比{tbr:.0%} · Z={scored.cvd_z:.1f} · "
            f"门槛{scored.dyn_min_cvd / 1000:.0f}K) | 量能={vol_ratio:.1f}x | "
            f"OFI60s={snap.ofi_60s:+.1f} | 点差={snap.spread_bps:.2f}bp | "
            f"OI={oi_chg_pct:+.2f}% | 持续={streak}/2"
        )
        result = WhaleSignal(
            symbol=sym,
            obi=obi,
            taker_buy_ratio=tbr,
            whale_net_usd=cvd_15m,
            label=label,
            tone=tone,
            detail=detail,
            sample_ts=now_mono,
            latency_ms=1.0,
            streak=streak,
            confidence=confidence,
            oi_chg_pct=round(oi_chg_pct, 2),
            vol_ratio=round(vol_ratio, 2),
            ret_15m_pct=round(ret_15m_pct, 2),
            top_ls_delta=round(top_ls_delta, 4),
            bar_close_ts=bar_close_ts,
            trend_dir=snap.ema_trend_1m,
        )
        with self._lock:
            self._micro_whale_cache[sym] = (cache_key, result)
        return result

    def _refresh_whale_from_micro(self) -> None:
        if self._micro_feed is None:
            return
        now = time.monotonic()
        if (now - self._last_micro_whale_ts) < 2.0:
            return
        self._last_micro_whale_ts = now
        updates: dict[str, WhaleSignal] = {}
        for sym in self._micro_symbols:
            sig = self._build_whale_signal_from_micro(sym)
            if sig is not None:
                updates[sym] = sig
        if updates:
            with self._lock:
                self._whale_signals.update(updates)

    def _collect_micro_closes_1m(self) -> dict[str, list[float]]:
        if self._micro_feed is None:
            return {}
        out: dict[str, list[float]] = {}
        for sym in self._micro_symbols:
            bars = self._micro_feed.get_closed_bars(sym, limit=60)
            closes = [
                float(b.get("close") or 0.0)
                for b in bars
                if float(b.get("close") or 0.0) > 0.0
            ]
            if len(closes) >= 26:
                out[sym] = closes
        return out

    def _on_micro_bar_close(self, symbol: str, bar: dict) -> None:
        """Buffer an enriched closed 1m bar for the worker to flush to the DB."""
        with self._micro_bar_buffer_lock:
            self._micro_bar_buffer.append({"symbol": symbol, **bar})

    def _flush_micro_bars(self) -> int:
        with self._micro_bar_buffer_lock:
            buf = self._micro_bar_buffer
            self._micro_bar_buffer = []
        if not buf:
            return 0
        try:
            return self._db.upsert_micro_bars(buf)
        except Exception as exc:  # noqa: BLE001
            logger.debug("micro_bars flush failed: %s", exc)
            return 0

    def _micro_atr(self, symbol: str, entry_ts_ms: int, period: int = 14) -> float:
        bars = self._db.get_micro_bars(
            symbol, start_ms=entry_ts_ms - (period + 30) * 60_000, end_ms=entry_ts_ms
        )
        if len(bars) < period + 1:
            return 0.0
        return atr_1m(pd.DataFrame(bars), period)

    def _run_realtime_jobs(self) -> None:
        """Throttled microstructure jobs: flush bars, record ledger, label outcomes.

        Runs off the snapshot lock so DB I/O never blocks the dashboard tick."""
        if self._micro_feed is None:
            return
        now = time.monotonic()
        if not self._rt_jobs_lock.acquire(blocking=False):
            return
        try:
            if now - self._last_micro_flush_ts >= 5.0:
                self._flush_micro_bars()
                self._last_micro_flush_ts = now
            if now - self._last_ledger_ts >= 60.0:
                self._record_micro_ledger()
                self._record_whale_ledger()
                self._last_ledger_ts = now
            if now - self._last_label_ts >= 120.0:
                self._label_signal_ledger()
                self._last_label_ts = now
        except Exception as exc:  # noqa: BLE001
            logger.debug("realtime job error: %s", exc)
        finally:
            self._rt_jobs_lock.release()

    def _record_micro_ledger(self) -> None:
        try:
            snaps = self._micro_feed.snapshot(max_age_sec=10.0)
        except Exception:  # noqa: BLE001
            return
        for sym, s in snaps.items():
            bar = self._micro_feed.last_closed_bar(sym)
            if not bar:
                continue
            entry_ts = int(bar["ts_ms"])
            if self._last_micro_ledger_bar.get(sym) == entry_ts:
                continue
            direction = s.ema_trend_1m
            if direction == 0:
                direction = 1 if s.cvd_usd_60s > 0 else (-1 if s.cvd_usd_60s < 0 else 0)
            atr = self._micro_atr(sym, entry_ts)
            try:
                self._db.record_signal(
                    ts_ms=entry_ts,
                    symbol=sym,
                    source="micro-snapshot",
                    direction=direction,
                    score=None,
                    features=dataclasses.asdict(s),
                    atr=atr,
                    k_atr=1.5,
                    horizon_min=15,
                )
                self._last_micro_ledger_bar[sym] = entry_ts
            except Exception as exc:  # noqa: BLE001
                logger.debug("micro ledger record failed: %s", exc)

    def _record_whale_ledger(self) -> None:
        with self._lock:
            sigs = {k: v for k, v in self._whale_signals.items() if k in self._micro_symbols}
        for sym, w in sigs.items():
            direction = 1 if w.tone == "bull" else (-1 if w.tone == "bear" else 0)
            if direction == 0:
                continue
            bar = self._micro_feed.last_closed_bar(sym) if self._micro_feed else None
            entry_ts = int(bar["ts_ms"]) if bar else int(time.time() * 1000) // 60_000 * 60_000
            if self._last_whale_ledger_bar.get(sym) == entry_ts:
                continue
            atr = self._micro_atr(sym, entry_ts)
            feats = {
                "confidence": w.confidence,
                "tone": w.tone,
                "cvd_15m": w.whale_net_usd,
                "taker_buy_ratio": w.taker_buy_ratio,
                "vol_ratio": w.vol_ratio,
                "oi_chg_pct": w.oi_chg_pct,
                "ret_15m_pct": w.ret_15m_pct,
                "top_ls_delta": w.top_ls_delta,
                "obi": w.obi,
                "streak": w.streak,
                "trend_dir": w.trend_dir,
            }
            try:
                self._db.record_signal(
                    ts_ms=entry_ts,
                    symbol=sym,
                    source="whale-radar",
                    direction=direction,
                    score=float(w.confidence),
                    features=feats,
                    atr=atr,
                    k_atr=1.5,
                    horizon_min=15,
                )
                self._last_whale_ledger_bar[sym] = entry_ts
            except Exception as exc:  # noqa: BLE001
                logger.debug("whale ledger record failed: %s", exc)

    def _label_signal_ledger(self) -> None:
        now_ms = int(time.time() * 1000)
        cutoff = now_ms - (60 + 15) * 60_000
        expire_cutoff = cutoff - 2 * 3600 * 1000
        try:
            rows = self._db.get_unlabeled_signals(cutoff, limit=200)
        except Exception:  # noqa: BLE001
            return
        expired_ids: list[int] = []
        for r in rows:
            sym = str(r["symbol"])
            ts = int(r["ts_ms"])
            rid = int(r["id"])
            bars = self._db.get_micro_bars(
                sym, start_ms=ts - 40 * 60_000, end_ms=ts + 70 * 60_000
            )
            if len(bars) < 20:
                if ts <= expire_cutoff:
                    expired_ids.append(rid)
                continue
            dfi = pd.DataFrame(bars).sort_values("ts_ms").set_index("ts_ms")
            ms = dfi.index.to_numpy()
            pos = int(np.searchsorted(ms, ts, side="right")) - 1
            if pos < 0:
                if ts <= expire_cutoff:
                    expired_ids.append(rid)
                continue
            entry_ts = int(ms[pos])
            atr = atr_1m(dfi.iloc[: pos + 1], 14)
            if atr <= 0.0:
                if ts <= expire_cutoff:
                    expired_ids.append(rid)
                continue
            lbl = label_triple_barrier(
                dfi,
                entry_ts,
                atr=atr,
                k_atr=float(r["k_atr"]),
                horizon_min=int(r["horizon_min"]),
            )
            if lbl is None:
                if ts <= expire_cutoff:
                    expired_ids.append(rid)
                continue
            try:
                self._db.update_signal_labels(
                    rid,
                    {
                        "label": lbl.label,
                        "label_touched": lbl.touched,
                        "label_offset_min": lbl.exit_offset_min,
                        "ret_5m": lbl.ret_5m,
                        "ret_15m": lbl.ret_15m,
                        "ret_30m": lbl.ret_30m,
                        "ret_60m": lbl.ret_60m,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("label update failed: %s", exc)
        if expired_ids:
            try:
                self._db.mark_signals_expired(expired_ids)
            except Exception as exc:  # noqa: BLE001
                logger.debug("mark_signals_expired failed: %s", exc)

    def get_micro_snapshot(self) -> dict[str, object]:
        with self._lock:
            crowding_copy = dict(self._futures_pro_crowding_info)
            stops_copy = {k: dict(v) for k, v in self._futures_pro_stops.items()}
        gate_copy = self._compute_micro_execution_gate()
        if self._micro_feed is None:
            return {
                "ok": False,
                "enabled": False,
                "symbols": [],
                "crowding_throttle": crowding_copy,
                "chandelier_stops": stops_copy,
                "execution_gate": gate_copy,
            }
        try:
            snaps = self._micro_feed.snapshot(max_age_sec=10.0)
        except Exception:  # noqa: BLE001
            snaps = {}
        return {
            "ok": True,
            "enabled": True,
            "connected": self._micro_feed.is_connected(),
            "rest_active": self._micro_feed.rest_active,
            "streams": self._micro_feed.stream_health(),
            "symbols": {s: dataclasses.asdict(v) for s, v in snaps.items()},
            "crowding_throttle": crowding_copy,
            "chandelier_stops": stops_copy,
            "execution_gate": gate_copy,
        }

    def get_signal_ledger(
        self, symbol: str | None = None, source: str | None = None, limit: int = 200
    ) -> dict[str, object]:
        rows = self._db.get_signal_ledger(
            symbol=symbol, source=source, labeled_only=False, limit=limit
        )
        return {"ok": True, "count": len(rows), "rows": rows}

    def get_calibration(
        self,
        taker_rt_bps: float = 16.0,
        maker_rt_bps: float = 6.0,
        days: int = 90,
        limit: int = 20_000,
    ) -> dict[str, object]:
        since_ts = (
            int(time.time() * 1000) - max(1, int(days)) * 86_400_000 if days else None
        )
        rows = self._db.get_signal_ledger(
            labeled_only=True, since_ts=since_ts, limit=int(limit)
        )
        truncated = len(rows) >= int(limit)
        taker_rt = float(taker_rt_bps) / 10_000.0
        maker_rt = float(maker_rt_bps) / 10_000.0

        def _empty_acc() -> dict[str, float]:
            return {
                "n": 0.0,
                "hit": 0.0,
                "r5_sum": 0.0,
                "r5_n": 0.0,
                "r15_sum": 0.0,
                "r15_sq_sum": 0.0,
                "r15_n": 0.0,
                "r30_sum": 0.0,
                "r30_n": 0.0,
                "r60_sum": 0.0,
                "r60_n": 0.0,
            }

        def _accum(acc: dict[str, float], r: dict, direction: int, label: int) -> None:
            acc["n"] += 1.0
            if label == direction:
                acc["hit"] += 1.0
            for horizon, key_sum, key_n in (
                ("ret_5m", "r5_sum", "r5_n"),
                ("ret_15m", "r15_sum", "r15_n"),
                ("ret_30m", "r30_sum", "r30_n"),
                ("ret_60m", "r60_sum", "r60_n"),
            ):
                val = r.get(horizon)
                if val is not None:
                    signed = float(val) * direction
                    acc[key_sum] += signed
                    acc[key_n] += 1.0
                    if horizon == "ret_15m":
                        acc["r15_sq_sum"] += signed * signed

        def _format_acc(acc: dict[str, float]) -> dict[str, object]:
            n = int(acc["n"])
            avg_5 = round(acc["r5_sum"] / acc["r5_n"], 6) if acc["r5_n"] else None
            avg_15 = round(acc["r15_sum"] / acc["r15_n"], 6) if acc["r15_n"] else None
            avg_30 = round(acc["r30_sum"] / acc["r30_n"], 6) if acc["r30_n"] else None
            avg_60 = round(acc["r60_sum"] / acc["r60_n"], 6) if acc["r60_n"] else None
            n15 = int(acc["r15_n"])
            se_15: float | None = None
            if n15 > 1:
                mean = acc["r15_sum"] / n15
                ss = max(0.0, acc["r15_sq_sum"] - n15 * mean * mean)
                se_15 = round(math.sqrt(ss / (n15 * (n15 - 1))), 6)
            net_taker = round(avg_15 - taker_rt, 6) if avg_15 is not None else None
            net_maker = round(avg_15 - maker_rt, 6) if avg_15 is not None else None
            ci_lower_taker = (
                round(avg_15 - 1.96 * se_15 - taker_rt, 6)
                if avg_15 is not None and se_15 is not None
                else None
            )
            return {
                "n": n,
                "hit_rate": round(acc["hit"] / n, 4) if n else 0.0,
                "avg_dir_ret_5m": avg_5,
                "avg_dir_ret_15m": avg_15,
                "avg_dir_ret_30m": avg_30,
                "avg_dir_ret_60m": avg_60,
                "se_dir_ret_15m": se_15,
                "net_ret_15m_taker": net_taker,
                "net_ret_15m_maker": net_maker,
                "ci95_lower_net_taker": ci_lower_taker,
                "positive_ev_taker": bool(net_taker is not None and net_taker > 0.0),
                "positive_ev_maker": bool(net_maker is not None and net_maker > 0.0),
            }

        agg: dict[str, dict[str, float]] = {}
        scored_agg: dict[tuple[str, str], dict[str, float]] = {}
        for r in rows:
            direction = r.get("direction")
            label = r.get("label")
            if direction in (None, 0) or label is None:
                continue
            d_int = int(direction)
            l_int = int(label)
            src = str(r["source"])
            _accum(agg.setdefault(src, _empty_acc()), r, d_int, l_int)
            if r.get("score") is not None:
                band = score_band(float(r["score"]))
                _accum(scored_agg.setdefault((src, band), _empty_acc()), r, d_int, l_int)

        buckets = [{"source": k, **_format_acc(a)} for k, a in agg.items()]
        band_rank = {b: idx for idx, b in enumerate(SCORE_BAND_ORDER)}
        score_buckets = []
        for (src, band), a in sorted(
            scored_agg.items(), key=lambda kv: (kv[0][0], band_rank.get(kv[0][1], 99))
        ):
            stats = _format_acc(a)
            n = int(stats["n"])  # type: ignore[arg-type]
            ci_lower = stats["ci95_lower_net_taker"]
            verdict = (
                "INSUFFICIENT_DATA"
                if n < 30 or ci_lower is None
                else ("PASS" if float(ci_lower) > 0.0 else "FAIL")
            )
            score_buckets.append({"source": src, "score_band": band, **stats, "verdict": verdict})

        return {
            "ok": True,
            "total_labeled": len(rows),
            "window_days": days,
            "since_ts_ms": since_ts,
            "limit": int(limit),
            "truncated": truncated,
            "friction_assumptions": {
                "taker_rt_bps": taker_rt_bps,
                "maker_rt_bps": maker_rt_bps,
            },
            "buckets": buckets,
            "score_buckets": score_buckets,
        }

    def get_execution_diagnostics(
        self, days: int = 30, strategy_id: str | None = None
    ) -> dict[str, object]:
        diag = self._db.get_execution_diagnostics(days=days, strategy_id=strategy_id)
        diag["execution_gate"] = self._compute_micro_execution_gate()
        diag["intraday_snapshots_count"] = self._db.count_intraday_funding_snapshots()
        return diag

    def get_portfolio_exposure(self, account_equity: float | None = None) -> dict[str, object]:
        """Compute account-wide live exposure (gross/net dollar, net beta, netting, vetoes)."""
        with self._lock:
            prices = dict(self._prices)
            raw_betas = self._cs_neutral_meta.get("betas")
            symbol_betas = dict(raw_betas) if isinstance(raw_betas, dict) else {}
        eq = account_equity
        if eq is None or eq <= 0.0:
            eq = self.current_available_capital()
        out = self._engine.compute_portfolio_exposure(
            prices,
            symbol_betas=symbol_betas,
            account_equity=eq if eq > 0.0 else None,
        )
        out["min_liq_dist_pct"] = self._liq_risk_summary.get("min_liq_dist_pct")
        out["liq_risk_status"] = self._liq_risk_summary.get("status", "OK")
        return out

    def get_drift_monitor(self, days: int = 14) -> dict[str, object]:
        """Evaluate live execution & strategy drawdown drift against backtest envelopes."""
        win_days = max(1, min(int(days), 90))
        diag = self._db.get_execution_diagnostics(days=win_days)
        summary = diag.get("summary") if isinstance(diag, dict) else {}
        if not isinstance(summary, dict):
            summary = {}

        trades = int(summary.get("trades", 0) or 0)
        avg_slip_bps = float(summary.get("avg_slip_bps", 0.0) or 0.0)
        maker_ratio_pct = float(summary.get("maker_trade_ratio_pct", 0.0) or 0.0)
        high_friction_count = int(summary.get("high_friction_count", 0) or 0)
        high_friction_symbols = list(diag.get("high_friction_symbols") or [])

        alerts: list[dict[str, object]] = []
        if trades >= 10:
            if avg_slip_bps > 20.0:
                alerts.append(
                    {
                        "code": "SLIPPAGE_HIGH",
                        "severity": "ALERT",
                        "detail": (
                            f"近{win_days}天均值滑点 {avg_slip_bps:.1f} bps "
                            "超告警线 (20.0 bps)"
                        ),
                    }
                )
            elif avg_slip_bps > 12.0:
                alerts.append(
                    {
                        "code": "SLIPPAGE_ELEVATED",
                        "severity": "WARN",
                        "detail": (
                            f"近{win_days}天均值滑点 {avg_slip_bps:.1f} bps "
                            "偏高 (预警线 12.0 bps)"
                        ),
                    }
                )

            if self._engine.use_maker_orders:
                if maker_ratio_pct < 40.0:
                    alerts.append(
                        {
                            "code": "MAKER_RATIO_LOW",
                            "severity": "ALERT",
                            "detail": f"Maker 成交占比跌至 {maker_ratio_pct:.1f}% (<40% 告警线)",
                        }
                    )
                elif maker_ratio_pct < 60.0:
                    alerts.append(
                        {
                            "code": "MAKER_RATIO_DEGRADED",
                            "severity": "WARN",
                            "detail": f"Maker 成交占比降至 {maker_ratio_pct:.1f}% (<60% 预警线)",
                        }
                    )

        if high_friction_count >= 5:
            alerts.append(
                {
                    "code": "HIGH_FRICTION_CLUSTER",
                    "severity": "ALERT",
                    "detail": f"{high_friction_count} 个币种触发高摩擦告警",
                }
            )
        elif high_friction_count >= 3:
            alerts.append(
                {
                    "code": "HIGH_FRICTION_COINS",
                    "severity": "WARN",
                    "detail": f"{high_friction_count} 个币种摩擦偏高",
                }
            )

        envelopes: dict[str, tuple[float, float]] = {
            "cs-neutral-50": (7.0, 10.0),
            "macro-trend-majors": (25.0, 38.0),
            "futures-pro-v4": (25.0, 38.0),
        }
        strategy_drawdowns: list[dict[str, object]] = []
        for s in self._engine.strategies:
            if s.status != "running" or s.allocated_capital <= 0.0 or s.shadow_only:
                continue
            dd_pct = round(max(0.0, -float(s.total_pnl_pct)), 2)
            warn_dd, alert_dd = envelopes.get(s.id, (20.0, 35.0))
            st_level = "OK"
            if dd_pct > alert_dd:
                st_level = "ALERT"
                alerts.append(
                    {
                        "code": f"STRATEGY_DD:{s.id}",
                        "severity": "ALERT",
                        "detail": (
                            f"{s.id} 实盘回撤 {dd_pct:.1f}% "
                            f"超出回测包络告警线 ({alert_dd:.0f}%)"
                        ),
                    }
                )
            elif dd_pct > warn_dd:
                st_level = "WARN"
                alerts.append(
                    {
                        "code": f"STRATEGY_DD:{s.id}",
                        "severity": "WARN",
                        "detail": f"{s.id} 实盘回撤 {dd_pct:.1f}% 触及预警线 ({warn_dd:.0f}%)",
                    }
                )
            strategy_drawdowns.append(
                {
                    "strategy_id": s.id,
                    "drawdown_pct": dd_pct,
                    "warn_pct": warn_dd,
                    "alert_pct": alert_dd,
                    "status": st_level,
                }
            )

        liq_summary = dict(self._liq_risk_summary)
        liq_status = str(liq_summary.get("status") or "OK")
        at_risk_pos = liq_summary.get("at_risk_positions")
        if liq_status in ("WARN", "ALERT") and isinstance(at_risk_pos, list) and at_risk_pos:
            top = at_risk_pos[0]
            if isinstance(top, dict):
                alerts.append(
                    {
                        "code": "LIQ_PROXIMITY",
                        "severity": liq_status,
                        "detail": (
                            f"{top.get('symbol')} ({top.get('side')}) 距强平价仅 "
                            f"{top.get('dist_pct')}% "
                            f"(预警线 {self._liq_warn_dist_pct:.0f}% / "
                            f"停开新仓线 {self._liq_alert_dist_pct:.0f}%)"
                        ),
                    }
                )
        risk_st_now = self._risk_guard.status()
        last_liq_ev = liq_summary.get("last_liq_event")
        if risk_st_now.tripped and risk_st_now.trip_kind in ("liquidation", "adl", "margin_call"):
            ev_detail = (
                str(last_liq_ev.get("detail"))
                if isinstance(last_liq_ev, dict) and last_liq_ev.get("detail")
                else risk_st_now.trip_reason
            )
            alerts.append(
                {
                    "code": f"LIQ_EVENT:{risk_st_now.trip_kind.upper()}",
                    "severity": "ALERT",
                    "detail": f"{ev_detail}（已锁定新开仓与对账补仓）",
                }
            )

        if any(a["severity"] == "ALERT" for a in alerts):
            overall = "ALERT"
        elif any(a["severity"] == "WARN" for a in alerts):
            overall = "WARN"
        else:
            overall = "OK"

        result: dict[str, object] = {
            "status": overall,
            "days": win_days,
            "checked_at": _now_iso(),
            "trades": trades,
            "avg_slip_bps": round(avg_slip_bps, 2),
            "maker_trade_ratio_pct": round(maker_ratio_pct, 1),
            "high_friction_count": high_friction_count,
            "high_friction_symbols": high_friction_symbols,
            "strategy_drawdowns": strategy_drawdowns,
            "liquidation_risk": liq_summary,
            "alerts": alerts,
        }
        self._cached_drift_status = result
        self._last_drift_check_ts = time.monotonic()
        return result

    def _get_cached_drift_status(self) -> dict[str, object]:
        now_m = time.monotonic()
        if not self._cached_drift_status or (now_m - self._last_drift_check_ts) >= 60.0:
            try:
                return self.get_drift_monitor(days=14)
            except Exception:  # noqa: BLE001
                return self._cached_drift_status or {"status": "OK", "alerts": []}
        return self._cached_drift_status

    def _maybe_alert_drift(self, now_mono: float | None = None) -> None:
        """Hourly drift check with 6h debounced webhook notification on WARN/ALERT."""
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        if self._last_drift_alert_ts > 0.0 and (now_m - self._last_drift_alert_ts) < 3600.0:
            return
        self._last_drift_alert_ts = now_m
        report = self.get_drift_monitor(days=14)
        status = str(report.get("status") or "OK")
        if status not in ("WARN", "ALERT"):
            return
        real_cfg = self._risk_guard.config
        if not (real_cfg.notify_alerts and real_cfg.webhook_url.strip()):
            return
        alerts = report.get("alerts") or []
        lines = [
            f"- [{a.get('severity')}] {a.get('detail')}"
            for a in alerts[:6]
            if isinstance(a, dict)
        ]
        self._notifier.notify_async(
            real_cfg,
            event_key="drift:monitor",
            title=f"实盘滑点/回撤漂移监控 ({status})",
            message="\n".join(lines) if lines else f"检测到实盘执行/绩效漂移状态: {status}",
            level="ALERT" if status == "ALERT" else "WARN",
            min_interval_sec=21600.0,
        )

    def get_intraday_funding_snapshots(
        self, symbol: str | None = None, limit: int = 200
    ) -> dict[str, object]:
        rows = self._db.get_intraday_funding_snapshots(symbol=symbol, limit=limit)
        total = self._db.count_intraday_funding_snapshots()
        return {
            "ok": True,
            "count": len(rows),
            "total_stored": total,
            "rows": rows,
        }

    def _fetch_public_markets(self) -> list[MarketTicker] | None:
        """Fetch real-time public tickers via Binance WebSocket first, with ccxt REST fallback."""
        if not self._enable_public_market_fetch:
            return None

        now = time.monotonic()
        if self._ws_feed is not None and self._ws_feed.is_fresh():
            ws_ticks = self._ws_feed.get_latest_tickers()
            ws_funding = self._ws_feed.get_latest_funding_rates()
            with self._lock:
                if ws_funding:
                    self._funding_rates_pct.update(ws_funding)
                rates_copy = dict(self._funding_rates_pct)
            ws_markets: list[MarketTicker] = []
            for sym in DEFAULT_SYMBOLS:
                tick = ws_ticks.get(sym)
                if tick is None or tick.price <= 0.0:
                    continue
                last_p = tick.price
                self._prices[sym] = last_p
                self._price_ts[sym] = now
                self._changes_24h[sym] = tick.change_24h_pct
                spark = self._sparklines[sym]
                if spark and abs(spark[-1] - last_p) / last_p > 0.12:
                    spark.clear()
                    for _ in range(12):
                        spark.append(round(last_p, 4))
                elif not spark or abs(spark[-1] - last_p) / last_p >= 0.0001:
                    spark.append(round(last_p, 4))

                digits = 4 if last_p < 10 else 2
                ws_markets.append(
                    MarketTicker(
                        symbol=sym,
                        price=round(last_p, digits),
                        change_24h_pct=tick.change_24h_pct,
                        high_24h=round(tick.high_24h, digits),
                        low_24h=round(tick.low_24h, digits),
                        quote_volume_24h=tick.quote_volume_24h,
                        funding_rate_pct=rates_copy.get(sym, 0.01),
                        sparkline=list(spark),
                    )
                )
            if ws_markets:
                self._cached_markets = ws_markets
                self._last_market_fetch_ts = now
                self._market_source = "BINANCE WebSocket 实时推送"
                self._seed_history_async("binance")
                if not ws_funding:
                    self._refresh_funding_rates_async()
                self._refresh_futures_pro_targets_async()
                self._refresh_whale_flow_async()
                return ws_markets

        if self._cached_markets and (now - self._last_market_fetch_ts) < self._market_cache_ttl_sec:
            return self._cached_markets
        if now < self._public_retry_after_ts:
            return self._cached_markets or None

        candidates = [self._exchange_id] + [
            ex_id for ex_id in ("binance", "okx", "bybit") if ex_id != self._exchange_id
        ]
        if self._public_exchange_id and self._public_exchange is not None:
            candidates = [self._public_exchange_id] + [
                ex_id for ex_id in candidates if ex_id != self._public_exchange_id
            ]

        for ex_id in candidates:
            try:
                if self._public_exchange_id == ex_id and self._public_exchange is not None:
                    ex = self._public_exchange
                else:
                    ex = self._build_public_exchange(ex_id)

                tickers_raw = ex.fetch_tickers(DEFAULT_SYMBOLS)
                markets: list[MarketTicker] = []
                for sym in DEFAULT_SYMBOLS:
                    t = tickers_raw.get(sym)
                    if not t:
                        continue
                    last_p = float(t.get("last") or t.get("close") or 0.0)
                    if last_p <= 0:
                        continue
                    chg_pct = round(float(t.get("percentage") or 0.0), 2)
                    self._prices[sym] = last_p
                    self._price_ts[sym] = now
                    self._changes_24h[sym] = chg_pct
                    spark = self._sparklines[sym]
                    if spark and abs(spark[-1] - last_p) / last_p > 0.12:
                        spark.clear()
                        for _ in range(12):
                            spark.append(round(last_p, 4))
                    else:
                        spark.append(round(last_p, 4))

                    with self._lock:
                        rates_copy = dict(self._funding_rates_pct)
                    markets.append(
                        MarketTicker(
                            symbol=sym,
                            price=round(last_p, 4 if last_p < 10 else 2),
                            change_24h_pct=chg_pct,
                            high_24h=round(
                                float(t.get("high") or last_p), 4 if last_p < 10 else 2
                            ),
                            low_24h=round(
                                float(t.get("low") or last_p), 4 if last_p < 10 else 2
                            ),
                            quote_volume_24h=round(float(t.get("quoteVolume") or 0.0), 0),
                            funding_rate_pct=rates_copy.get(sym, 0.01),
                            sparkline=list(spark),
                        )
                    )

                if markets:
                    self._public_exchange = ex
                    self._public_exchange_id = ex_id
                    self._cached_markets = markets
                    self._last_market_fetch_ts = now
                    self._market_source = f"{ex_id.upper()} 实时公开行情"
                    self._seed_history_async(ex_id)
                    self._refresh_funding_rates_async()
                    self._refresh_futures_pro_targets_async()
                    self._refresh_whale_flow_async()
                    return markets
            except Exception:  # noqa: BLE001
                if self._public_exchange_id == ex_id:
                    self._public_exchange = None
                    self._public_exchange_id = None
                continue

        self._public_retry_after_ts = now + 10.0
        self._market_source = "离线模拟数据（未连接外网行情）"
        return None

    @staticmethod
    def _find_market_leader(markets: list[MarketTicker]) -> str:
        if not markets:
            return "--"
        best = max(markets, key=lambda m: m.change_24h_pct)
        sign = "+" if best.change_24h_pct >= 0 else ""
        return f"{best.symbol.split('/')[0]} ({sign}{best.change_24h_pct:.2f}%)"

    def _merged_logs(self) -> list[ExecutionLog]:
        engine_logs = [
            ExecutionLog(
                timestamp=r.timestamp,
                timestamp_ms=r.timestamp_ms,
                strategy_id=r.strategy_id,
                strategy_name=r.strategy_name,
                symbol=r.symbol,
                side=r.side,
                price=r.price,
                signal_price=r.signal_price,
                qty=r.qty,
                notional_usdt=r.notional_usdt,
                fee=r.fee,
                fee_rate_pct=r.fee_rate_pct,
                slippage_usdt=r.slippage_usdt,
                slippage_bps=r.slippage_bps,
                realized_pnl=r.realized_pnl,
                order_type=r.order_type,
                status=r.status,
            )
            for r in self._engine.logs
        ]
        if self._mode == "live" and self._live_account_logs:
            combined = engine_logs + list(self._live_account_logs)
            combined.sort(key=lambda x: (x.timestamp_ms, x.timestamp), reverse=True)
            return combined[:50]
        return engine_logs[:50]

    def _fetch_live_markets_and_balances(
        self,
        exchange: ccxt.Exchange,
    ) -> tuple[list[MarketTicker], list[BalanceItem], float]:
        use_public_ws = (not self._sandbox) and self._exchange_id == "binance"
        markets = self._fetch_public_markets() if use_public_ws else None
        price_map: dict[str, float] = {}

        if markets is None:
            tickers_raw: dict[str, dict[str, object]] = {}
            try:
                tickers_raw = exchange.fetch_tickers(DEFAULT_SYMBOLS) or {}
            except Exception:  # noqa: BLE001
                if hasattr(exchange, "fetch_ticker"):
                    for sym in DEFAULT_SYMBOLS:
                        try:
                            t_one = exchange.fetch_ticker(sym)
                            if isinstance(t_one, dict):
                                tickers_raw[sym] = t_one
                        except Exception:  # noqa: BLE001
                            continue
            with self._lock:
                rates_copy = dict(self._funding_rates_pct)
            markets = []
            for sym in DEFAULT_SYMBOLS:
                t = tickers_raw.get(sym)
                if not t:
                    continue
                last_p = float(t.get("last") or t.get("close") or 0.0)
                chg_pct = round(float(t.get("percentage") or 0.0), 2)
                if last_p > 0:
                    self._prices[sym] = last_p
                    self._price_ts[sym] = time.monotonic()
                    self._changes_24h[sym] = chg_pct
                    self._sparklines[sym].append(round(last_p, 4))
                markets.append(
                    MarketTicker(
                        symbol=sym,
                        price=round(last_p, 4 if last_p < 10 else 2),
                        change_24h_pct=chg_pct,
                        high_24h=round(float(t.get("high") or last_p), 4 if last_p < 10 else 2),
                        low_24h=round(float(t.get("low") or last_p), 4 if last_p < 10 else 2),
                        quote_volume_24h=round(float(t.get("quoteVolume") or 0.0), 0),
                        funding_rate_pct=rates_copy.get(sym, 0.01),
                        sparkline=list(self._sparklines[sym]),
                    )
                )
            if markets:
                self._market_source = f"{self._exchange_id.upper()} 实时行情"
            else:
                pub_fallback = self._fetch_public_markets()
                if pub_fallback:
                    markets = pub_fallback

        for m in markets:
            price_map[m.symbol.split("/")[0]] = m.price

        now = time.monotonic()
        need_account_rest = (
            self._account_dirty
            or not self._cached_live_balances
            or not self._last_positions_fetch_ok
            or (now - self._last_account_rest_ts) >= 15.0
        )
        if not need_account_rest:
            return (
                markets,
                [b.model_copy() for b in self._cached_live_balances],
                self._cached_live_total_eq,
            )

        # Clear before the REST round-trip: a flag raised by the WS thread while we
        # fetch would otherwise be wiped at the end and the wakeup lost.
        self._account_dirty = False
        bal_raw = exchange.fetch_balance()
        totals = dict(bal_raw.get("total", {}) or {})
        frees = dict(bal_raw.get("free", {}) or {})
        useds = dict(bal_raw.get("used", {}) or {})

        bal_info = bal_raw.get("info") if isinstance(bal_raw, dict) else None
        has_binance_assets = isinstance(bal_info, dict) and isinstance(
            bal_info.get("assets"), list
        )
        if self._market_type == "future" and has_binance_assets:
            for item in bal_info["assets"]:  # type: ignore[index]
                if not isinstance(item, dict):
                    continue
                asset_name = str(item.get("asset") or "").strip().upper()
                if not asset_name:
                    continue
                if float(totals.get(asset_name) or 0.0) <= 1e-8:
                    raw_tot = item.get("marginBalance")
                    if raw_tot in (None, ""):
                        raw_tot = item.get("walletBalance")
                    if raw_tot not in (None, ""):
                        try:
                            tot_f = float(raw_tot)
                        except (TypeError, ValueError):
                            tot_f = 0.0
                        if tot_f > 1e-8:
                            totals[asset_name] = tot_f
                            if asset_name not in frees and item.get("availableBalance") not in (
                                None,
                                "",
                            ):
                                try:
                                    frees[asset_name] = float(item["availableBalance"])
                                except (TypeError, ValueError):
                                    pass
                            if asset_name not in useds and item.get("initialMargin") not in (
                                None,
                                "",
                            ):
                                try:
                                    useds[asset_name] = float(item["initialMargin"])
                                except (TypeError, ValueError):
                                    pass

        stablecoins = {
            "USDT",
            "USDC",
            "BUSD",
            "USD",
            "FDUSD",
            "TUSD",
            "BFUSD",
            "BNFCR",
            "LDUSDT",
            "USDE",
        }
        missing_assets = [
            asset
            for asset, val in totals.items()
            if float(val or 0.0) > 1e-8
            and asset not in stablecoins
            and asset not in price_map
        ]

        now = time.monotonic()
        if missing_assets and (now - self._last_extra_price_ts) > 15.0:
            pricing_ex = exchange if self._sandbox else (self._public_exchange or exchange)
            extra_syms = [f"{a}/USDT" for a in missing_assets[:30]]
            extra_tickers: dict[str, dict[str, object]] = {}
            try:
                extra_tickers = pricing_ex.fetch_tickers(extra_syms) or {}
            except Exception:  # noqa: BLE001
                if hasattr(pricing_ex, "fetch_ticker"):
                    for sym in extra_syms:
                        try:
                            t_one = pricing_ex.fetch_ticker(sym)
                            if isinstance(t_one, dict):
                                extra_tickers[sym] = t_one
                        except Exception:  # noqa: BLE001
                            continue
            for sym, t in extra_tickers.items():
                p = float(t.get("last") or t.get("close") or 0.0)
                if p > 0:
                    self._extra_price_cache[sym.split("/")[0]] = p
            self._last_extra_price_ts = now

        price_map.update(self._extra_price_cache)

        balances: list[BalanceItem] = []
        total_usd = 0.0
        usdt_usd = 0.0
        for asset, tot_val in totals.items():
            tot = float(tot_val or 0.0)
            if tot <= 1e-8:
                continue
            free_v = float(frees.get(asset, 0.0) or 0.0)
            used_v = float(useds.get(asset, 0.0) or 0.0)
            usd_val = tot if asset in stablecoins else tot * price_map.get(asset, 0.0)
            total_usd += usd_val
            if asset == "USDT":
                usdt_usd = usd_val
            balances.append(
                BalanceItem(
                    asset=asset,
                    free=round(free_v, 6),
                    used=round(used_v, 6),
                    total=round(tot, 6),
                    usd_value=round(usd_val, 2),
                    unrealized_pnl=0.0,
                )
            )

        free_usdt = float(frees.get("USDT", 0.0) or 0.0)
        if free_usdt > 1.0:
            self._live_available_capital = round(free_usdt, 2)
        else:
            free_stables = sum(float(frees.get(s, 0.0) or 0.0) for s in stablecoins)
            self._live_available_capital = round(free_stables, 2)

        fetched_positions = self._fetch_live_positions(exchange)
        if fetched_positions is None:
            self._last_positions_fetch_ok = False
            positions = list(self._cached_live_positions)
        else:
            self._last_positions_fetch_ok = True
            self._cached_live_positions = fetched_positions
            positions = fetched_positions

        if self._market_type == "future":
            margin_bal = 0.0
            if isinstance(bal_info, dict) and bal_info.get("totalMarginBalance"):
                try:
                    margin_bal = float(bal_info["totalMarginBalance"])
                except (TypeError, ValueError):
                    margin_bal = 0.0

            usdt_tot = float(totals.get("USDT", 0.0) or 0.0)
            non_usdt_usd = max(0.0, total_usd - usdt_usd)
            if margin_bal > 0.0:
                # Preserve multi-asset sums when info.totalMarginBalance is USDT-only
                # while separate non-USDT margin assets (e.g. USDC) exist in assets[].
                if has_binance_assets and non_usdt_usd > 1.0 and abs(usdt_tot - margin_bal) <= 1e-2:
                    pass
                else:
                    total_usd = max(0.0, margin_bal)
            elif positions and not has_binance_assets:
                total_usd = max(
                    0.0, total_usd + sum(float(p.unrealized_pnl) for p in positions)
                )

        balances.sort(key=lambda b: b.usd_value, reverse=True)
        trimmed = balances[:24]
        rounded_eq = round(total_usd, 2)
        if self._market_type == "future":
            # Keep total futures equity as the strategy budget pool instead of
            # post-margin free_usdt so open positions do not double-deduct margin.
            self._live_available_capital = rounded_eq
        self._cached_live_balances = [b.model_copy() for b in trimmed]
        self._cached_live_total_eq = rounded_eq
        self._last_account_rest_ts = now
        return markets, trimmed, rounded_eq

    def _convert_fee_to_usdt(
        self, fee_cost: float, fee_ccy: str, sym: str, trade_price: float
    ) -> float:
        if fee_cost <= 0.0:
            return 0.0
        ccy = fee_ccy.strip().upper()
        if not ccy or ccy in {
            "USDT", "USDC", "BUSD", "USD", "FDUSD", "TUSD", "BFUSD", "BNFCR", "LDUSDT", "USDE"
        }:
            return fee_cost
        base_asset = sym.split("/")[0] if "/" in sym else ""
        if ccy == base_asset and trade_price > 0.0:
            return fee_cost * trade_price
        px = self._lookup_asset_usd_price(ccy)
        return fee_cost * px if px > 0.0 else 0.0

    def _refresh_live_trades_async(self, exchange: ccxt.Exchange) -> None:
        now = time.monotonic()
        if self._trades_fetching:
            return
        should_run = (
            self._last_trades_fetch_ts <= 0.0
            or (self._trades_dirty and (now - self._last_trades_fetch_ts) > 3.0)
            or (now - self._last_trades_fetch_ts) > 300.0
        )
        if not should_run:
            return
        self._trades_fetching = True
        self._trades_dirty = False

        def _worker() -> None:
            try:
                self._refresh_live_trades(exchange)
                self._last_trades_fetch_ts = time.monotonic()
            except Exception:  # noqa: BLE001
                self._trades_dirty = True
                self._last_trades_fetch_ts = time.monotonic() - 15.0
            finally:
                self._trades_fetching = False

        threading.Thread(target=_worker, name="quant-trades-refresh", daemon=True).start()

    def _refresh_live_trades(self, exchange: ccxt.Exchange) -> None:
        logs: list[ExecutionLog] = []
        total_fee = 0.0
        seen_ids: set[str] = set()
        for sym in DEFAULT_SYMBOLS:
            query_sym = f"{sym}:USDT" if self._market_type == "future" else sym
            trades: list[dict[str, object]] = []
            try:
                with self._exchange_io_lock:
                    trades = exchange.fetch_my_trades(query_sym, limit=100) or []
            except Exception:  # noqa: BLE001
                if query_sym != sym:
                    try:
                        with self._exchange_io_lock:
                            trades = exchange.fetch_my_trades(sym, limit=100) or []
                    except Exception:  # noqa: BLE001
                        continue
                else:
                    continue
            for tr in trades:
                tid = str(tr.get("id") or "")
                if tid:
                    dedup_key = f"{sym}:{tid}"
                    if dedup_key in seen_ids:
                        continue
                    seen_ids.add(dedup_key)
                ts_ms = tr.get("timestamp")
                if ts_ms is not None and int(ts_ms) < self._live_reset_epoch_ms:
                    continue
                ts_int = int(ts_ms) if ts_ms else now_epoch_ms()
                ts_str = format_md_hms(ts_int)
                tr_price = float(tr.get("price") or 0.0)
                tr_qty = float(tr.get("amount") or 0.0)
                tr_notional = float(tr.get("cost") or (tr_price * tr_qty))
                fee_obj = tr.get("fee") or {}
                fee_cost_raw = float(fee_obj.get("cost") or 0.0)
                fee_ccy = str(fee_obj.get("currency") or "USDT")
                fee_cost = self._convert_fee_to_usdt(fee_cost_raw, fee_ccy, sym, tr_price)
                total_fee += fee_cost
                side_raw = str(tr.get("side") or "buy").upper()
                side: Literal["BUY", "SELL"] = "SELL" if side_raw == "SELL" else "BUY"
                fee_pct = round((fee_cost / tr_notional) * 100.0, 4) if tr_notional > 0 else 0.0
                logs.append(
                    ExecutionLog(
                        timestamp=ts_str,
                        timestamp_ms=ts_int,
                        strategy_id="exchange-account",
                        strategy_name=f"{self._exchange_id.upper()} 账户成交",
                        symbol=sym,
                        side=side,
                        price=round(tr_price, 4),
                        signal_price=round(tr_price, 4),
                        qty=round(tr_qty, 6),
                        notional_usdt=round(tr_notional, 2),
                        fee=round(fee_cost, 6),
                        fee_rate_pct=fee_pct,
                        slippage_usdt=0.0,
                        slippage_bps=0.0,
                        realized_pnl=None,
                        order_type=str(tr.get("type") or "MARKET").upper(),
                        status="FILLED",
                    )
                )
        logs.sort(key=lambda item: (item.timestamp_ms, item.timestamp), reverse=True)
        with self._lock:
            self._live_account_logs = deque(logs[:50], maxlen=50)
            self._live_account_fees = round(total_fee, 4)

    def _overlay_strategy_positions(
        self, balances: list[BalanceItem], prices: dict[str, float]
    ) -> list[BalanceItem]:
        """Overlay active strategy positions & unrealized PnL onto the asset balances table."""
        pos_by_asset: dict[str, float] = {}
        upnl_by_asset: dict[str, float] = {}
        for s in self._engine.strategies:
            if s.pro_legs:
                for sym, (signed_qty, entry_p) in s.pro_legs.items():
                    coin = sym.split("/")[0]
                    cur_p = prices.get(sym, entry_p)
                    pos_by_asset[coin] = pos_by_asset.get(coin, 0.0) + signed_qty
                    upnl_by_asset[coin] = upnl_by_asset.get(coin, 0.0) + (
                        signed_qty * (cur_p - entry_p)
                    )
            elif s.pos_side != 0 and s.pos_symbol and s.pos_qty > 0:
                coin = s.pos_symbol.split("/")[0]
                pos_by_asset[coin] = pos_by_asset.get(coin, 0.0) + s.pos_side * s.pos_qty
                upnl_by_asset[coin] = upnl_by_asset.get(coin, 0.0) + s.unrealized_pnl

        by_asset = {b.asset: b for b in balances}
        for coin, signed_qty in pos_by_asset.items():
            if coin in by_asset:
                by_asset[coin].strategy_pos = round(signed_qty, 5)
                by_asset[coin].unrealized_pnl = round(upnl_by_asset.get(coin, 0.0), 2)
            else:
                p = prices.get(f"{coin}/USDT", 0.0)
                balances.append(
                    BalanceItem(
                        asset=coin,
                        free=0.0,
                        used=0.0,
                        strategy_pos=round(signed_qty, 5),
                        total=round(abs(signed_qty), 5),
                        usd_value=round(abs(signed_qty) * p, 2),
                        unrealized_pnl=round(upnl_by_asset.get(coin, 0.0), 2),
                    )
                )
        balances.sort(key=lambda b: (abs(b.strategy_pos) > 0, b.usd_value), reverse=True)
        return balances[:24]

    def _fetch_live_positions(self, exchange: ccxt.Exchange) -> list[PositionItem] | None:
        """Fetch real open perpetual futures positions when connected in futures mode.

        Returns ``None`` on transient transport/API errors so callers preserve the
        cached positions and skip reconciliation rather than wiping ledgers.
        """
        if self._market_type != "future":
            return []
        if not hasattr(exchange, "fetch_positions"):
            return []
        items: list[PositionItem] = []
        try:
            raw_positions = exchange.fetch_positions()
        except Exception:  # noqa: BLE001
            return None

        for p in raw_positions or []:
            contracts = float(p.get("contracts") or 0.0)
            if abs(contracts) <= 1e-8:
                continue
            side_raw = str(p.get("side") or "").upper()
            side: Literal["LONG", "SHORT"] = "SHORT" if side_raw == "SHORT" else "LONG"
            sym = str(p.get("symbol") or "").replace(":USDT", "")
            items.append(
                PositionItem(
                    symbol=sym,
                    side=side,
                    contracts=round(abs(contracts), 5),
                    entry_price=round(float(p.get("entryPrice") or 0.0), 4),
                    mark_price=round(float(p.get("markPrice") or 0.0), 4),
                    liquidation_price=round(float(p.get("liquidationPrice") or 0.0), 4),
                    leverage=int(p.get("leverage") or self._leverage),
                    unrealized_pnl=round(float(p.get("unrealizedPnl") or 0.0), 2),
                    margin_usdt=round(
                        float(p.get("initialMargin") or p.get("collateral") or 0.0), 2
                    ),
                )
            )
        items.sort(key=lambda x: abs(x.unrealized_pnl), reverse=True)
        return items

    def _refresh_open_orders(self, exchange: ccxt.Exchange) -> None:
        """Recover existing open orders from exchange on startup and live polling."""
        # Clear before the fetch: a flag raised by the WS thread during the fetch
        # would otherwise be wiped at the end and the wakeup lost.
        self._open_orders_dirty = False
        items: list[OpenOrderItem] = []
        raw_orders: list[dict[str, object]] = []
        inc_cond = self._market_type == "future"
        try:
            merged = LiveStrategyEngine._fetch_open_orders_merged(
                exchange, None, include_conditional=inc_cond
            )
            raw_orders = [o for o, _ in merged]
        except Exception:  # noqa: BLE001
            seen_ids: set[str] = set()
            for sym in DEFAULT_SYMBOLS:
                target_sym = f"{sym}:USDT" if self._market_type == "future" else sym
                try:
                    merged_sym = LiveStrategyEngine._fetch_open_orders_merged(
                        exchange, target_sym, include_conditional=inc_cond
                    )
                    for o, _ in merged_sym:
                        oid = str(o.get("id") or "")
                        if oid and oid in seen_ids:
                            continue
                        if oid:
                            seen_ids.add(oid)
                        raw_orders.append(o)
                except Exception:  # noqa: BLE001
                    continue

        for o in raw_orders or []:
            info = o.get("info") if isinstance(o.get("info"), dict) else {}
            ts_ms = o.get("timestamp")
            ts_int = int(float(ts_ms)) if ts_ms else now_epoch_ms()
            ts_str = format_md_hms(ts_int)
            side_raw = str(o.get("side") or "buy").upper()
            side: Literal["BUY", "SELL"] = "SELL" if side_raw == "SELL" else "BUY"
            raw_p = (
                o.get("price")
                or o.get("triggerPrice")
                or o.get("stopPrice")
                or info.get("triggerPrice")
                or info.get("stopPrice")
                or 0.0
            )
            try:
                disp_price = round(float(raw_p), 4)
            except (TypeError, ValueError):
                disp_price = 0.0
            items.append(
                OpenOrderItem(
                    order_id=str(o.get("id") or ""),
                    symbol=str(o.get("symbol") or "").replace(":USDT", ""),
                    side=side,
                    order_type=str(
                        o.get("type") or info.get("orderType") or "LIMIT"
                    ).upper(),
                    price=disp_price,
                    amount=round(float(o.get("amount") or 0.0), 6),
                    filled=round(float(o.get("filled") or 0.0), 6),
                    remaining=round(float(o.get("remaining") or o.get("amount") or 0.0), 6),
                    status=str(o.get("status") or "open").upper(),
                    timestamp=ts_str,
                    timestamp_ms=ts_int,
                )
            )
        items.sort(key=lambda x: (x.timestamp_ms, x.timestamp), reverse=True)
        self._live_open_orders = items[:100]
        self._last_open_orders_ts = time.monotonic()

    def cancel_open_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an open order on the connected exchange and refresh open orders."""
        with self._step_lock:
            with self._exchange_io_lock:
                exchange = self._exchange
                if exchange is None or self._mode != "live":
                    return False
                target_sym = (
                    f"{symbol}:USDT"
                    if self._market_type == "future" and ":" not in symbol
                    else symbol
                )
                known = next(
                    (x for x in self._live_open_orders if x.order_id == order_id), None
                )
                is_cond = False
                if known is not None:
                    is_cond = (
                        known.order_type in ALGO_ORDER_TYPES
                        or "STOP" in known.order_type
                        or "TAKE_PROFIT" in known.order_type
                    )
                else:
                    try:
                        merged = LiveStrategyEngine._fetch_open_orders_merged(
                            exchange,
                            target_sym,
                            include_conditional=(self._market_type == "future"),
                        )
                        for o, flag_cond in merged:
                            if str(o.get("id") or "") == order_id:
                                info = (
                                    o.get("info") if isinstance(o.get("info"), dict) else {}
                                )
                                otype = str(
                                    o.get("type") or info.get("orderType") or ""
                                ).upper()
                                is_cond = bool(
                                    flag_cond
                                    or otype in ALGO_ORDER_TYPES
                                    or "STOP" in otype
                                    or "TAKE_PROFIT" in otype
                                )
                                break
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    LiveStrategyEngine._cancel_order_compat(
                        exchange, order_id, target_sym, is_conditional=is_cond
                    )
                    self._trades_dirty = True
                    self._open_orders_dirty = True
                    self._refresh_open_orders(exchange)
                    self._invalidate_snapshot_cache()
                    return True
                except Exception as exc:  # noqa: BLE001
                    self._last_error = f"撤单失败 ({symbol} #{order_id}): {exc}"
                    return False

    @staticmethod
    def _base_symbol(sym: str) -> str:
        head = str(sym or "").split(":")[0]
        return head if "/" in head else f"{head}/USDT"

    def _protected_stop_tags(self) -> dict[str, set[str]]:
        """symbol -> stop-order tags that legitimately have open orders.

        A qfl-* conditional order is NOT an orphan only while the owning
        strategy still holds a position on that exact symbol.
        """
        keep: dict[str, set[str]] = {}
        for s in self._engine.strategies:
            held: set[str] = set(s.pro_legs)
            if s.pos_side != 0:
                held.add(s.pos_symbol or s.symbol)
            tag = LiveStrategyEngine._stop_tag_for(s.id)
            for sym in held:
                keep.setdefault(self._base_symbol(sym), set()).add(tag)
        return keep

    def _fetch_all_open_orders(self, exchange: ccxt.Exchange) -> list[dict[str, object]]:
        inc_cond = self._market_type == "future"
        try:
            merged = LiveStrategyEngine._fetch_open_orders_merged(
                exchange,
                None,
                exchange_lock=self._exchange_io_lock,
                include_conditional=inc_cond,
            )
            return [o for o, _ in merged]
        except Exception:  # noqa: BLE001
            pass
        raw_orders: list[dict[str, object]] = []
        seen_ids: set[str] = set()
        for sym in DEFAULT_SYMBOLS:
            target = f"{sym}:USDT" if self._market_type == "future" else sym
            try:
                merged_sym = LiveStrategyEngine._fetch_open_orders_merged(
                    exchange,
                    target,
                    exchange_lock=self._exchange_io_lock,
                    include_conditional=inc_cond,
                )
                for o, _ in merged_sym:
                    oid = str(o.get("id") or "")
                    if oid and oid in seen_ids:
                        continue
                    if oid:
                        seen_ids.add(oid)
                    raw_orders.append(o)
            except Exception:  # noqa: BLE001
                continue
        return raw_orders

    def scan_orphan_stop_orders(self) -> dict[str, object]:
        """List open conditional orders that no longer correspond to a live
        panel position (un-tagged, or tagged to a strategy flat on that symbol).

        Purely read-only, allowed on any connected exchange (real accounts too)
        so the operator can inspect before cleaning via the sandbox path.
        """
        exchange = self._exchange
        if exchange is None or self._mode != "live":
            return {"ok": False, "error": "未连接交易所，无法扫描挂单", "orphans": []}
        raw_orders = self._fetch_all_open_orders(exchange)
        keep = self._protected_stop_tags()
        orphans: list[dict[str, object]] = []
        for o in raw_orders:
            info = o.get("info") if isinstance(o.get("info"), dict) else {}
            otype = str(o.get("type") or info.get("orderType") or "").upper()
            if otype not in ALGO_ORDER_TYPES:
                continue
            cid = str(
                o.get("clientOrderId")
                or info.get("clientOrderId")
                or info.get("origClientOrderId")
                or info.get("clientAlgoId")
                or ""
            )
            base = self._base_symbol(str(o.get("symbol") or ""))
            owned = cid.startswith(STOP_ORDER_ID_PREFIX) and any(
                cid.startswith(f"{tag}-") for tag in keep.get(base, ())
            )
            if owned:
                continue
            reason = (
                "非面板挂单（无 qfl- 前缀）"
                if not cid.startswith(STOP_ORDER_ID_PREFIX)
                else "对应仓位已平/不存在（残留保护单）"
            )
            stop_price = (
                o.get("triggerPrice")
                or info.get("triggerPrice")
                or info.get("stopPrice")
                or o.get("price")
                or 0.0
            )
            try:
                stop_price_f = round(float(stop_price), 6)
            except (TypeError, ValueError):
                stop_price_f = 0.0
            orphans.append(
                OrphanOrderItem(
                    order_id=str(o.get("id") or ""),
                    symbol=base,
                    side=str(o.get("side") or "").upper(),
                    order_type=otype,
                    client_order_id=cid,
                    stop_price=stop_price_f,
                    amount=round(float(o.get("amount") or 0.0), 6),
                    reason=reason,
                ).model_dump()
            )
        return {"ok": True, "checked": len(raw_orders), "orphans": orphans}

    def cleanup_orphan_stop_orders(
        self, refs: list[dict[str, str]]
    ) -> dict[str, object]:
        """Cancel operator-confirmed orphan conditional orders.

        Re-scans server-side so a stale UI list can never cancel an order that
        has become protected (position reopened) in the meantime.
        """
        exchange = self._exchange
        if exchange is None or self._mode != "live":
            return {"ok": False, "error": "未连接交易所", "canceled": 0, "errors": []}
        scan = self.scan_orphan_stop_orders()
        if not scan.get("ok"):
            return {"ok": False, "error": scan.get("error"), "canceled": 0, "errors": []}
        live_orphans = {
            f"{o['order_id']}|{o['symbol']}" for o in scan["orphans"]  # type: ignore[index]
        }
        canceled = 0
        errors: list[str] = []
        with self._exchange_io_lock:
            for ref in refs:
                oid = str(ref.get("order_id") or "")
                sym = str(ref.get("symbol") or "")
                if not oid or not sym:
                    continue
                if f"{oid}|{sym}" not in live_orphans:
                    errors.append(f"{sym} #{oid} 已非孤儿单（成交/撤销/仓位恢复），跳过")
                    continue
                target = (
                    f"{sym}:USDT" if self._market_type == "future" and ":" not in sym else sym
                )
                try:
                    LiveStrategyEngine._cancel_order_compat(
                        exchange, oid, target, is_conditional=True
                    )
                    canceled += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"撤销失败 {sym} #{oid}: {exc}")
        if canceled:
            self._trades_dirty = True
            self._open_orders_dirty = True
            try:
                self._refresh_open_orders(exchange)
            except Exception:  # noqa: BLE001
                pass
            self._invalidate_snapshot_cache()
            self._engine._push_notice(f"🧹 一键清理：已撤销 {canceled} 张孤儿条件单")
        return {"ok": not errors, "canceled": canceled, "errors": errors}

    def _attach_market_indicators(self, markets: list[MarketTicker]) -> list[MarketTicker]:
        with self._lock:
            whale_copy = dict(self._whale_signals)
        for m in markets:
            ind = self._engine.get_market_indicators(m.symbol)
            m.tech_signal = ind.signal_label
            m.tech_tone = ind.signal_tone
            m.tech_detail = ind.detail
            w = whale_copy.get(m.symbol)
            if w is not None:
                m.whale_signal = w.label
                m.whale_tone = w.tone
                m.whale_detail = w.detail
        return markets

    def _run_reconcile(
        self, positions: list[PositionItem], repair: bool = False
    ) -> ReconcileReport:
        """Reconcile strategy expected positions vs exchange positions; repair when enabled."""
        if self._collection_only or self._radar_guard.get_config().guard_only_mode:
            rep = ReconcileReport(
                status="OK",
                mismatches=0,
                summary=(
                    "仅采集模式，已停用对账与修仓" if self._collection_only
                    else "辅助盯盘模式：已停用策略自动对账与修仓（手动仓位由保镖接管）"
                ),
                checked_at=_now_iso(),
            )
            self._last_reconcile_report = rep
            self._last_reconcile_ts = time.monotonic()
            return rep
        # Protective STOP/TAKE_PROFIT conditional orders sit on the exchange alongside
        # open hedged legs; never treat them as in-flight fills that mask drift.
        open_syms = {
            o.symbol
            for o in self._live_open_orders
            if o.order_type not in ALGO_ORDER_TYPES
            and "STOP" not in o.order_type
            and "TAKE_PROFIT" not in o.order_type
        }
        open_syms |= self._engine.get_inflight_order_symbols(grace_sec=60.0)
        report = self._reconciler.reconcile(
            self._engine.strategies,
            positions,
            self._prices,
            open_order_symbols=open_syms,
            order_scale=self._engine.order_qty_scale,
        )
        if report.confirmed_missing_symbols:
            actions = self._engine.sync_missing_exchange_positions(
                report.confirmed_missing_symbols, self._prices
            )
            if actions:
                report.repaired_actions.extend(actions)
                report.status = "REPAIRED"
                report.summary = "; ".join(actions)
                self._save_runtime_state()

        if (
            repair
            and self._engine.testnet_order_enabled
            and self._exchange is not None
        ):
            running_syms: set[str] = set()
            for s in self._engine.strategies:
                if s.status != "running":
                    continue
                running_syms.update(s.pro_legs.keys())
                if s.pos_side != 0 and s.pos_symbol:
                    running_syms.add(s.pos_symbol)

            repair_msgs: list[str] = []
            for drift in report.drifts:
                if drift.drift_type == "ORPHAN_EXCHANGE":
                    # Exchange position no strategy expects (e.g. left behind by a
                    # paused strategy): close it reduce-only. Short -> buy, long -> sell.
                    side = "sell" if drift.actual_qty > 0 else "buy"
                    target_sym = f"{drift.symbol}:USDT"
                    close_qty = LiveStrategyEngine._format_order_qty(
                        self._exchange, target_sym, abs(drift.actual_qty)
                    )
                    if close_qty <= 1e-8:
                        repair_msgs.append(
                            f"平掉孤儿仓 {drift.symbol} 失败: 数量 {abs(drift.actual_qty):.4f} "
                            "不符合交易所精度/最小下单量"
                        )
                        continue
                    try:
                        with self._exchange_io_lock:
                            self._exchange.create_order(
                                target_sym,
                                "market",
                                side,
                                close_qty,
                                None,
                                {"reduceOnly": True},
                            )
                        repair_msgs.append(
                            f"已平掉孤儿仓 {drift.symbol} {drift.actual_qty:+.4f} 币"
                        )
                    except Exception as exc:  # noqa: BLE001
                        repair_msgs.append(f"平掉孤儿仓 {drift.symbol} 失败: {exc}")
                    continue
                if drift.drift_type != "QTY_OR_SIDE_DRIFT" or drift.symbol not in running_syms:
                    continue
                delta = round(drift.expected_qty - drift.actual_qty, 4)
                if abs(delta) <= 1e-6:
                    continue
                if self._risk_guard.status().tripped or self._liq_proximity_halted:
                    repair_msgs.append(
                        f"熔断/强平保护生效中，已禁止对账反向补仓 {drift.symbol} "
                        f"(差额 {delta:+.4f})"
                    )
                    continue
                side = "buy" if delta > 0 else "sell"
                target_sym = f"{drift.symbol}:USDT"
                repair_qty = LiveStrategyEngine._format_order_qty(
                    self._exchange, target_sym, abs(delta)
                )
                if repair_qty <= 1e-8:
                    repair_msgs.append(
                        f"补齐 {drift.symbol} 失败: 差额 {delta:+.4f} "
                        "不符合交易所精度/最小下单量"
                    )
                    continue
                # A pure de-risking repair must be reduce-only; otherwise a stale
                # position snapshot lets it overshoot into an unmanaged naked leg.
                order_params: dict[str, object] = {}
                if delta * drift.actual_qty < 0 and repair_qty <= abs(drift.actual_qty) + 1e-8:
                    order_params = {"reduceOnly": True}
                try:
                    with self._exchange_io_lock:
                        self._exchange.create_order(
                            target_sym, "market", side, repair_qty, None, order_params
                        )
                    repair_msgs.append(f"已对账补齐 {drift.symbol} {delta:+.4f} 币")
                except Exception as exc:  # noqa: BLE001
                    repair_msgs.append(f"补齐 {drift.symbol} 失败: {exc}")

            if repair_msgs:
                report.repaired_actions.extend(repair_msgs)
                report.status = "REPAIRED"
                report.summary = "; ".join(report.repaired_actions)
                self._save_runtime_state()

        real_cfg = self._risk_guard.config
        if report.status == "DRIFT" and report.mismatches > 0:
            self._reconcile_mismatch_streak += 1
            if self._reconcile_mismatch_streak >= 2:
                self._reconcile_alert_active = True
                if real_cfg.notify_alerts and real_cfg.webhook_url.strip():
                    lines = [
                        (
                            f"- {d.symbol} [{d.drift_type}]: "
                            f"账本 {d.expected_qty:+.4f} vs 实盘 {d.actual_qty:+.4f}"
                        )
                        for d in report.drifts[:6]
                    ]
                    if len(report.drifts) > 6:
                        lines.append(f"... 共 {len(report.drifts)} 项差异")
                    self._notifier.notify_async(
                        real_cfg,
                        event_key="reconcile:drift",
                        title="仓位对账异常告警",
                        message=(
                            f"连续 {self._reconcile_mismatch_streak} 次检测到账本与交易所持仓不一致"
                            f"（{report.mismatches} 项）:\n" + "\n".join(lines)
                        ),
                        level="ALERT",
                        min_interval_sec=1800.0,
                    )
        else:
            if self._reconcile_alert_active:
                if real_cfg.notify_alerts and real_cfg.webhook_url.strip():
                    self._notifier.notify_async(
                        real_cfg,
                        event_key="reconcile:recovered",
                        title="仓位对账已恢复正常",
                        message=report.summary or "账本与交易所持仓已重新对齐",
                        level="INFO",
                        min_interval_sec=60.0,
                    )
            self._reconcile_mismatch_streak = 0
            self._reconcile_alert_active = False

        self._last_reconcile_report = report
        self._last_reconcile_ts = time.monotonic()
        return report

    def _check_crowding_health_alert(
        self, crowding_info: dict[str, object], now_mono: float | None = None
    ) -> None:
        """Emit an active alert if crowding throttle stays degraded (1.0x) beyond threshold."""
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        scope = str(crowding_info.get("scope") or "")
        if not crowding_info or scope == "off":
            self._crowding_degraded_since = 0.0
            self._crowding_degraded_alert_active = False
            return

        real_cfg = self._risk_guard.config
        if bool(crowding_info.get("active")):
            if self._crowding_degraded_alert_active:
                if real_cfg.notify_alerts and real_cfg.webhook_url.strip():
                    majors = crowding_info.get("majors_used") or []
                    n_maj = len(majors) if isinstance(majors, (list, tuple, set)) else 0
                    self._notifier.notify_async(
                        real_cfg,
                        event_key="crowding:recovered",
                        title="拥挤度风控已恢复正常",
                        message=(
                            f"模式 {scope} 已恢复生效（有效主流币 {n_maj} 个，"
                            f"mkt_cs_5m={crowding_info.get('mkt_cs_5m')}）"
                        ),
                        level="INFO",
                        min_interval_sec=60.0,
                    )
            self._crowding_degraded_since = 0.0
            self._crowding_degraded_alert_active = False
            return

        if self._crowding_degraded_since <= 0.0:
            self._crowding_degraded_since = now_m
        elapsed = now_m - self._crowding_degraded_since
        if elapsed >= self._crowding_degraded_alert_sec:
            self._crowding_degraded_alert_active = True
            if real_cfg.notify_alerts and real_cfg.webhook_url.strip():
                hrs = elapsed / 3600.0
                reason = str(crowding_info.get("reason") or "unknown")
                majors = crowding_info.get("majors_used") or []
                n_maj = len(majors) if isinstance(majors, (list, tuple, set)) else 0
                self._notifier.notify_async(
                    real_cfg,
                    event_key="crowding:degraded",
                    title="拥挤度风控持续降级告警",
                    message=(
                        f"FuturesPro V5 拥挤度风控（{scope}）已持续降级 1.0x 达 {hrs:.1f} 小时\n"
                        f"原因: {reason} | 有效主流币: {n_maj} 个\n"
                        f"请检查 Binance 衍生品 REST 接口连通性或限流状态。"
                    ),
                    level="ALERT",
                    min_interval_sec=7200.0,
                )

    def reconcile_now(self, repair: bool = False) -> ReconcileReport:
        """Run immediate position reconciliation against connected futures account."""
        if self._collection_only or self._radar_guard.get_config().guard_only_mode:
            rep = ReconcileReport(
                status="OK",
                mismatches=0,
                summary=(
                    "仅采集模式，已停用对账与修仓" if self._collection_only
                    else "辅助盯盘模式：已停用策略自动对账与修仓（手动仓位由保镖接管）"
                ),
                checked_at=_now_iso(),
            )
            self._last_reconcile_report = rep
            self._last_reconcile_ts = time.monotonic()
            self._invalidate_snapshot_cache()
            return rep
        if self._mode != "live" or self._market_type != "future" or self._exchange is None:
            rep = ReconcileReport(
                status="IDLE",
                summary="仅在连接 U本位永续合约账户后支持实盘对账",
                checked_at=_now_iso(),
            )
            self._last_reconcile_report = rep
            return rep

        with self._step_lock:
            with self._exchange_io_lock:
                positions = self._fetch_live_positions(self._exchange)
                if positions is None:
                    self._last_positions_fetch_ok = False
                    rep = ReconcileReport(
                        status="ERROR",
                        summary="读取交易所持仓失败（已跳过对账以保护策略账本）",
                        checked_at=_now_iso(),
                    )
                    self._last_reconcile_report = rep
                    self._invalidate_snapshot_cache()
                    return rep
                self._last_positions_fetch_ok = True
                self._cached_live_positions = positions
                self._refresh_open_orders(self._exchange)
            report = self._run_reconcile(positions, repair=repair)
            self._invalidate_snapshot_cache()
            return report

    def get_snapshot(self) -> DashboardSnapshot:
        """Return latest snapshot; 7x24 background worker drives ticks autonomously when active."""
        if self.is_background_worker_running():
            with self._snapshot_lock:
                cached = self._latest_snapshot
            if cached is not None:
                return cached
        return self.step_once(from_worker=False)

    def step_once(self, from_worker: bool = False) -> DashboardSnapshot:
        """Advance market data & strategies by one tick and cache the resulting snapshot."""
        with self._step_lock:
            if from_worker:
                self._worker_ticks += 1
                self._worker_last_tick_at = _now_iso()
            snap = self._step_once_locked()
            with self._snapshot_lock:
                self._latest_snapshot = snap
        self._run_realtime_jobs()
        return snap

    def _render_live_snapshot(
        self,
        markets: list[MarketTicker],
        balances: list[BalanceItem],
        positions: list[PositionItem],
        total_eq: float,
    ) -> DashboardSnapshot:
        avail_cap = self.current_available_capital()
        eq_values = [pt.equity for pt in self._live_equity_history]
        eq_stats = self._get_live_equity_stats()
        risk_st = self._risk_guard.status()
        first_eq = (
            eq_stats["first_equity"]
            if eq_stats["first_equity"] > 0.0
            else (eq_values[0] if eq_values else total_eq)
        )
        total_ret_pct = (
            round(((total_eq / first_eq) - 1.0) * 100.0, 2) if first_eq > 0.0 else 0.0
        )
        peak_eq = max(
            eq_stats["peak_equity"],
            risk_st.peak_equity,
            max(eq_values) if eq_values else 0.0,
            total_eq,
        )
        current_dd_pct = (
            round(((peak_eq - total_eq) / peak_eq) * 100.0, 2) if peak_eq > 0.0 else 0.0
        )
        max_dd_pct = round(
            max(eq_stats["max_drawdown_pct"], current_dd_pct, self._calc_max_dd(eq_values)),
            2,
        )
        today_start_eq = (
            eq_stats["today_start_equity"]
            if eq_stats["today_start_equity"] > 0.0
            else (
                risk_st.daily_start_equity
                if risk_st.daily_start_equity > 0.0
                else (eq_values[0] if eq_values else total_eq)
            )
        )
        daily_pnl = round(total_eq - today_start_eq, 2)
        daily_pct = (
            round((daily_pnl / today_start_eq) * 100.0, 2) if today_start_eq > 0.0 else 0.0
        )
        positions_upnl = round(sum(float(p.unrealized_pnl) for p in positions), 2)
        strat_items = [_to_strategy_item(s) for s in self._engine.strategies]
        alloc_total = round(sum(s.allocated_capital for s in strat_items), 2)
        rem_cap = round(max(0.0, avail_cap - alloc_total), 2)
        total_fees = round(self._live_account_fees + self._engine.total_strategy_fees, 2)

        return DashboardSnapshot(
            connection=self._connection_status(),
            pnl=PnLSummary(
                total_equity=total_eq,
                available_capital=avail_cap,
                allocated_capital_total=alloc_total,
                remaining_capital=rem_cap,
                daily_pnl=daily_pnl,
                daily_pnl_pct=daily_pct,
                total_return_pct=total_ret_pct,
                strategy_pnl=self._engine.active_strategy_pnl,
                strategy_pnl_all=self._engine.total_strategy_pnl,
                strategy_unrealized_pnl=self._engine.active_strategy_unrealized_pnl,
                active_strategies_count=self._engine.active_strategies_count,
                positions_unrealized_pnl=positions_upnl,
                market_leader=self._find_market_leader(markets),
                max_drawdown_pct=max_dd_pct,
                sharpe_ratio=self._calc_sharpe(eq_values),
                total_fees=total_fees,
            ),
            equity_curve=list(self._live_equity_history),
            balances=balances,
            positions=positions,
            open_orders=list(self._live_open_orders),
            markets=markets,
            strategies=strat_items,
            logs=self._merged_logs(),
            portfolio_exposure=self.get_portfolio_exposure(account_equity=total_eq),
            drift_status=self._get_cached_drift_status(),
            radar_guard=self.get_radar_guard_snapshot(),
        )

    def _build_cached_live_snapshot(self) -> DashboardSnapshot:
        """Build a live-mode fallback snapshot from cached live state (never Demo $20k)."""
        markets = [m.model_copy() for m in self._cached_markets] if self._cached_markets else []
        if not markets:
            for sym in DEFAULT_SYMBOLS:
                p = float(self._prices.get(sym, 0.0))
                chg = float(self._changes_24h.get(sym, 0.0))
                spark = list(self._sparklines.get(sym, ()))
                markets.append(
                    MarketTicker(
                        symbol=sym,
                        price=round(p, 4 if p < 10 else 2),
                        change_24h_pct=round(chg, 2),
                        high_24h=round(max(spark) if spark else p, 4 if p < 10 else 2),
                        low_24h=round(min(spark) if spark else p, 4 if p < 10 else 2),
                        quote_volume_24h=0.0,
                        funding_rate_pct=0.01,
                        sparkline=spark,
                    )
                )
        markets = self._attach_market_indicators(markets)
        balances = [b.model_copy() for b in self._cached_live_balances]
        positions = list(self._cached_live_positions)
        total_eq = (
            self._cached_live_total_eq
            if self._cached_live_total_eq > 0.0
            else (self._live_equity_history[-1].equity if self._live_equity_history else 0.0)
        )
        return self._render_live_snapshot(markets, balances, positions, total_eq)

    def _stale_price_symbols(self) -> set[str]:
        """Symbols whose last price write is older than the TTL (or never written)."""
        now = time.monotonic()
        return {
            sym
            for sym in self._prices
            if (now - self._price_ts.get(sym, 0.0)) > self._price_ttl_sec
        }

    def _step_once_locked(self) -> DashboardSnapshot:
        exchange = self._exchange
        if self._resetting:
            if self._mode == "live":
                return self._build_cached_live_snapshot()
            return self._build_demo_snapshot(advance=False)
        if self._mode == "live" and exchange is not None:
            self._tick_error = None
            try:
                now = time.monotonic()
                with self._exchange_io_lock:
                    markets, balances, total_eq = self._fetch_live_markets_and_balances(exchange)
                    positions = list(self._cached_live_positions)
                    if (
                        self._open_orders_dirty
                        or self._last_open_orders_ts <= 0.0
                        or (now - self._last_open_orders_ts) > 15.0
                    ):
                        self._refresh_open_orders(exchange)
                if (
                    self._market_type == "future"
                    and self._last_positions_fetch_ok
                    and (now - self._last_reconcile_ts) >= 30.0
                ):
                    self._run_reconcile(positions, repair=False)
                avail_cap = self.current_available_capital()
                self._engine.sync_capital_pool(avail_cap)
                # Drive real-time strategies against live market prices!
                self._refresh_live_trades_async(exchange)
                self._refresh_futures_pro_targets_async()
                self._refresh_cs_neutral_targets_async()
                self._refresh_cs50_prices_async()
                self._refresh_whale_from_micro()
                self._refresh_whale_flow_async()
                with self._lock:
                    funding_copy = dict(self._funding_rates_pct)
                    fpro_copy = dict(self._futures_pro_targets)
                    fpro_crowding_copy = dict(self._futures_pro_crowding_info)
                    fpro_stops_copy = {k: dict(v) for k, v in self._futures_pro_stops.items()}
                    fusion_copy = dict(self._fusion_targets)
                    macro_copy = dict(self._macro_trend_targets)
                    macro_meta_copy = dict(self._macro_trend_meta)
                    dip_copy = dict(self._dip_buyer_targets)
                    dip_meta_copy = dict(self._dip_buyer_meta)
                    cs50_copy = dict(self._cs_neutral_targets)
                    cs50_meta_copy = dict(self._cs_neutral_meta)
                    whale_copy = dict(self._whale_signals)
                stale_px = self._stale_price_symbols()
                # A frozen price must never drive a rebalance or a stop: pass 0.0 so the
                # engine's "no ticker" path applies (entries skipped, stops suspended).
                tick_prices = dict(self._prices)
                for sym in stale_px:
                    tick_prices[sym] = 0.0
                cs50_meta_copy["stale_price_symbols"] = sorted(stale_px)
                if self._cs50_price_error:
                    cs50_meta_copy["price_error"] = self._cs50_price_error
                total_fees = round(self._live_account_fees + self._engine.total_strategy_fees, 2)
                # Risk must be evaluated BEFORE the tick: otherwise the very tick that
                # breaches a limit still emits new opening orders.
                self._evaluate_risk_and_record(total_eq, total_fees)
                if not self._collection_only:
                    self._engine.on_market_tick(
                        tick_prices,
                        self._changes_24h,
                        funding_rates_pct=funding_copy,
                        futures_pro_targets=fpro_copy,
                        futures_pro_crowding=fpro_crowding_copy,
                        futures_pro_stops=fpro_stops_copy,
                        fusion_targets=fusion_copy,
                        macro_trend_targets=macro_copy,
                        macro_trend_meta=macro_meta_copy,
                        dip_buyer_targets=dip_copy,
                        dip_buyer_meta=dip_meta_copy,
                        cs_neutral_targets=cs50_copy,
                        cs_neutral_meta=cs50_meta_copy,
                        whale_signals=whale_copy,
                        micro_closes_1m=self._collect_micro_closes_1m(),
                        exchange=exchange,
                        is_sandbox=self._sandbox,
                        execution_gate=self._compute_micro_execution_gate(),
                    )
                if self._market_type == "future":
                    pos_upnl_total = round(sum(float(p.unrealized_pnl) for p in positions), 2)
                    for b in balances:
                        if b.asset == "USDT":
                            b.unrealized_pnl = pos_upnl_total
                            break
                else:
                    balances = self._overlay_strategy_positions(balances, self._prices)
                markets = self._attach_market_indicators(markets)
                self._live_equity_history.append(
                    EquityPoint(timestamp=_now_iso(), equity=total_eq)
                )
                cur_trades = sum(s.trades_count for s in self._engine.strategies)
                if self._state_dirty or (
                    cur_trades != self._last_saved_trade_count
                    and (now - self._last_runtime_save_ts) >= 10.0
                ):
                    # _state_dirty：关键状态变更/上次持久化失败，绕过 10s 节流立即重试
                    self._save_runtime_state()
                if not self._collection_only and self._market_type == "future":
                    self._evaluate_liquidation_proximity(positions)
                risk_st_cur = self._risk_guard.status()
                daily_base_cur = (
                    risk_st_cur.daily_start_equity
                    if risk_st_cur.daily_start_equity > 0.0
                    else total_eq
                )
                self._evaluate_radar_and_bodyguard(
                    positions=positions if self._market_type == "future" else [],
                    daily_pnl_usd=(total_eq - daily_base_cur),
                    total_equity=total_eq,
                )
                if not self._collection_only:
                    self._maybe_alert_drift(now)
                if self._tick_error is not None:
                    self._last_error = self._tick_error
                elif self._notifier.last_error:
                    # Webhook 发送失败/缺 Chat ID 让其在状态里可见
                    self._last_error = self._notifier.last_error
                else:
                    self._last_error = None
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"实时刷新异常（保留最近数据）: {exc}"
                return self._build_cached_live_snapshot()

            return self._render_live_snapshot(markets, balances, positions, total_eq)

        return self._build_demo_snapshot(advance=True)

    def _build_demo_snapshot(self, advance: bool) -> DashboardSnapshot:
        live_markets = self._fetch_public_markets()
        if advance:
            if live_markets is None:
                # Offline synthetic price drift when no external internet
                for sym in DEFAULT_SYMBOLS:
                    drift = self._rng.uniform(-0.0035, 0.0038)
                    self._prices[sym] = max(0.01, self._prices[sym] * (1.0 + drift))
                    chg = ((self._prices[sym] / self._open_24h[sym]) - 1.0) * 100.0
                    self._changes_24h[sym] = round(chg, 2)
                    self._sparklines[sym].append(round(self._prices[sym], 4))

            self._refresh_cs_neutral_targets_async()
            self._refresh_cs50_prices_async()
            self._refresh_whale_from_micro()
            with self._lock:
                funding_copy = dict(self._funding_rates_pct)
                fpro_copy = dict(self._futures_pro_targets)
                fpro_crowding_copy = dict(self._futures_pro_crowding_info)
                fpro_stops_copy = {k: dict(v) for k, v in self._futures_pro_stops.items()}
                fusion_copy = dict(self._fusion_targets)
                macro_copy = dict(self._macro_trend_targets)
                macro_meta_copy = dict(self._macro_trend_meta)
                dip_copy = dict(self._dip_buyer_targets)
                dip_meta_copy = dict(self._dip_buyer_meta)
                cs50_copy = dict(self._cs_neutral_targets)
                cs50_meta_copy = dict(self._cs_neutral_meta)
                whale_copy = dict(self._whale_signals)
            if not self._collection_only:
                self._engine.on_market_tick(
                    self._prices,
                    self._changes_24h,
                    funding_rates_pct=funding_copy,
                    futures_pro_targets=fpro_copy,
                    futures_pro_crowding=fpro_crowding_copy,
                    futures_pro_stops=fpro_stops_copy,
                    fusion_targets=fusion_copy,
                    macro_trend_targets=macro_copy,
                    macro_trend_meta=macro_meta_copy,
                    dip_buyer_targets=dip_copy,
                    dip_buyer_meta=dip_meta_copy,
                    cs_neutral_targets=cs50_copy,
                    cs_neutral_meta=cs50_meta_copy,
                    whale_signals=whale_copy,
                    micro_closes_1m=self._collect_micro_closes_1m(),
                    exchange=None,
                    is_sandbox=False,
                    execution_gate=self._compute_micro_execution_gate(),
                )
            cur_trades = sum(s.trades_count for s in self._engine.strategies)
            if self._state_dirty or (
                cur_trades != self._last_saved_trade_count
                and (time.monotonic() - self._last_runtime_save_ts) >= 10.0
            ):
                self._save_runtime_state()
            new_eq = round(max(100.0, self._demo_base_equity + self._engine.total_strategy_pnl), 2)
            self._equity_history.append(EquityPoint(timestamp=_now_iso(), equity=new_eq))
            self._evaluate_risk_and_record(new_eq, self._engine.total_strategy_fees)
            self._evaluate_radar_and_bodyguard(
                positions=None, daily_pnl_usd=0.0, total_equity=new_eq
            )

        eq_values = [pt.equity for pt in self._equity_history]
        total_eq = eq_values[-1]
        risk_st = self._risk_guard.status()
        daily_base = (
            risk_st.daily_start_equity
            if risk_st.daily_start_equity > 0.0
            else self._initial_equity
        )
        daily_pnl = round(total_eq - daily_base, 2)
        daily_pct = round((daily_pnl / daily_base) * 100.0, 2) if daily_base > 0 else 0.0
        total_ret_pct = round(((total_eq / self._initial_equity) - 1.0) * 100.0, 2)

        if live_markets is not None:
            markets = live_markets
        else:
            markets = []
            for sym in DEFAULT_SYMBOLS:
                p = self._prices[sym]
                chg = self._changes_24h[sym]
                spark = list(self._sparklines[sym])
                markets.append(
                    MarketTicker(
                        symbol=sym,
                        price=round(p, 4 if p < 10 else 2),
                        change_24h_pct=round(chg, 2),
                        high_24h=round(max(spark) * 1.008, 4 if p < 10 else 2),
                        low_24h=round(min(spark) * 0.992, 4 if p < 10 else 2),
                        quote_volume_24h=round(self._rng.uniform(8.0e7, 2.4e9), 0),
                        funding_rate_pct=round(self._rng.uniform(-0.005, 0.018), 4),
                        sparkline=spark,
                    )
                )

        eth_p = self._prices["ETH/USDT"]
        btc_p = self._prices["BTC/USDT"]
        usdt_bal = round(total_eq * 0.56, 2)
        eth_qty = round((total_eq * 0.28) / eth_p, 4)
        btc_qty = round((total_eq * 0.16) / btc_p, 5)

        balances = [
            BalanceItem(
                asset="USDT",
                free=round(usdt_bal * 0.72, 2),
                used=round(usdt_bal * 0.28, 2),
                total=usdt_bal,
                usd_value=usdt_bal,
                unrealized_pnl=0.0,
            ),
            BalanceItem(
                asset="ETH",
                free=round(eth_qty * 0.35, 4),
                used=round(eth_qty * 0.65, 4),
                total=eth_qty,
                usd_value=round(eth_qty * eth_p, 2),
                unrealized_pnl=0.0,
            ),
            BalanceItem(
                asset="BTC",
                free=round(btc_qty * 0.5, 5),
                used=round(btc_qty * 0.5, 5),
                total=btc_qty,
                usd_value=round(btc_qty * btc_p, 2),
                unrealized_pnl=0.0,
            ),
        ]

        balances = self._overlay_strategy_positions(balances, self._prices)
        markets = self._attach_market_indicators(markets)
        avail_cap = self.current_available_capital()
        self._engine.sync_capital_pool(avail_cap)
        strat_items = [_to_strategy_item(s) for s in self._engine.strategies]
        alloc_total = round(sum(s.allocated_capital for s in strat_items), 2)
        rem_cap = round(max(0.0, avail_cap - alloc_total), 2)

        return DashboardSnapshot(
            connection=self._connection_status(),
            pnl=PnLSummary(
                total_equity=total_eq,
                available_capital=avail_cap,
                allocated_capital_total=alloc_total,
                remaining_capital=rem_cap,
                daily_pnl=daily_pnl,
                daily_pnl_pct=daily_pct,
                total_return_pct=total_ret_pct,
                strategy_pnl=self._engine.active_strategy_pnl,
                strategy_pnl_all=self._engine.total_strategy_pnl,
                strategy_unrealized_pnl=self._engine.active_strategy_unrealized_pnl,
                active_strategies_count=self._engine.active_strategies_count,
                positions_unrealized_pnl=self._engine.active_strategy_unrealized_pnl,
                market_leader=self._find_market_leader(markets),
                max_drawdown_pct=self._calc_max_dd(eq_values),
                sharpe_ratio=self._calc_sharpe(eq_values),
                total_fees=self._engine.total_strategy_fees,
            ),
            equity_curve=list(self._equity_history),
            balances=balances,
            markets=markets,
            strategies=strat_items,
            logs=self._merged_logs(),
            portfolio_exposure=self.get_portfolio_exposure(account_equity=total_eq),
            drift_status=self._get_cached_drift_status(),
            radar_guard=self.get_radar_guard_snapshot(),
        )

    @staticmethod
    def _calc_max_dd(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0
        peak = values[0]
        max_dd = 0.0
        for v in values:
            if v > peak:
                peak = v
            if peak > 0:
                dd = (peak - v) / peak
                if dd > max_dd:
                    max_dd = dd
        return round(max_dd * 100.0, 2)

    @staticmethod
    def _calc_sharpe(values: list[float]) -> float:
        if len(values) < 3:
            return 0.0
        rets = [
            (values[i] / values[i - 1]) - 1.0
            for i in range(1, len(values))
            if values[i - 1] > 0
        ]
        if len(rets) < 2:
            return 0.0
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std = math.sqrt(var)
        if std <= 1e-12:
            return 0.0
        return round((mean_r / std) * math.sqrt(365 * 24), 2)
