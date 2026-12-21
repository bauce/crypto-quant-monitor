"""Secret-key-authenticated read-only Debug & Post-Mortem API builders."""

from __future__ import annotations

import dataclasses
import os
import platform
import resource
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import Request
from pydantic import BaseModel, Field

from quant.web.database import _sanitize_json_obj, split_database_url
from quant.web.timeutil import display_tz

if TYPE_CHECKING:
    from quant.web.state import DashboardState


class DebugKeySettings(BaseModel):
    key: str
    created_at: int
    created_at_iso: str
    enabled: bool = True
    header_name: str = "X-Debug-Key"


class DebugSqlQueryRequest(BaseModel):
    sql: str
    limit: int = Field(default=200, ge=1, le=1000)


def extract_debug_key(request: Request) -> str:
    """Extract debug API key from X-Debug-Key header, Bearer auth, or ?key= query param."""
    hdr = (request.headers.get("X-Debug-Key") or "").strip()
    if hdr:
        return hdr
    auth = (request.headers.get("Authorization") or "").strip()
    if len(auth) > 7 and auth[:7].lower() == "bearer ":
        token = auth[7:].strip()
        if token:
            return token
    qkey = (request.query_params.get("key") or "").strip()
    if qkey:
        return qkey
    return ""


def _time_headers() -> tuple[str, str]:
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    now_local = datetime.now(display_tz()).strftime("%Y-%m-%d %H:%M:%S")
    return now_utc, now_local


def _memory_rss_mb() -> float | None:
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001
        return None
    if rss <= 0:
        return None
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def _sqlite_size_mb(database_url: str) -> float | None:
    info = split_database_url(database_url)
    if info.get("dialect") != "sqlite":
        return None
    db_path_str = str(info.get("database") or "").strip()
    if not db_path_str or db_path_str == ":memory:":
        return None
    try:
        p = Path(db_path_str).expanduser()
        if p.exists() and p.is_file():
            return round(p.stat().st_size / (1024.0 * 1024.0), 4)
    except Exception:  # noqa: BLE001
        pass
    return None


def build_debug_index(state: DashboardState) -> dict[str, object]:
    """Return an overview of available read-only debug endpoints."""
    utc_str, local_str = _time_headers()
    db_info = split_database_url(state._database_url)
    return {
        "ok": True,
        "server_time_utc": utc_str,
        "server_time_local": local_str,
        "mode": state._mode,
        "db_dialect": db_info.get("dialect", "sqlite"),
        "endpoints": [
            {
                "method": "GET",
                "path": "/api/debug/postmortem?days=7&trade_limit=200&log_limit=100",
                "description": (
                    "一站式复盘包：系统健康、运行态、策略/币种/订单类型亏损拆解、"
                    "最差成交与近期成交"
                ),
            },
            {
                "method": "GET",
                "path": "/api/debug/system",
                "description": (
                    "进程、线程、内存、Feed 状态、风控熔断、对账、拥挤度、"
                    "执行闸门与数据库概览"
                ),
            },
            {
                "method": "GET",
                "path": "/api/debug/runtime?log_limit=100",
                "description": (
                    "各策略实时状态/持仓/未实现盈亏、模型目标权重、策略参数、敞口与执行日志"
                ),
            },
            {
                "method": "GET",
                "path": "/api/debug/db/overview",
                "description": "数据库配置（脱敏）及全部表行数、字段结构与时间范围",
            },
            {
                "method": "GET",
                "path": "/api/debug/db/table/{table_name}?limit=100&offset=0&order=desc",
                "description": (
                    "分页查看指定表（支持 symbol/strategy_id/side/mode/"
                    "since_ts/until_ts 过滤，凭据自动脱敏）"
                ),
            },
            {
                "method": "POST",
                "path": "/api/debug/db/query",
                "description": "执行只读 SQL (SELECT/WITH/EXPLAIN)，禁止 DML/DDL 与凭据表直查",
            },
        ],
    }


def build_debug_system(state: DashboardState) -> dict[str, object]:
    """Build non-blocking system health, feeds, risk gates, and DB overview."""
    utc_str, local_str = _time_headers()
    threads = threading.enumerate()
    with state._lock:
        mode = state._mode
        exchange_id = state._exchange_id
        market_type = state._market_type
        leverage = state._leverage
        sandbox = state._sandbox
        connected = state._exchange is not None
        saved_locally = state._saved_locally
        runtime_restored = state._runtime_restored
        market_source = state._market_source
        last_error = state._last_error
        tick_error = state._tick_error
        connect_notice = state._connect_notice
        resetting = state._resetting
        last_positions_fetch_ok = state._last_positions_fetch_ok
        live_zero_eq_streak = state._live_zero_eq_streak
        reconcile_mismatch_streak = state._reconcile_mismatch_streak
        reconcile_alert_active = state._reconcile_alert_active
        last_reconcile_ts = state._last_reconcile_ts
        last_reconcile_report = state._last_reconcile_report
        crowding_degraded_since = state._crowding_degraded_since
        crowding_alert_active = state._crowding_degraded_alert_active
        crowding_info = dict(state._futures_pro_crowding_info)
        liq_summary = dict(state._liq_risk_summary)
        liq_proximity_halted = state._liq_proximity_halted

    ws_feed = state._ws_feed
    micro_feed = state._micro_feed
    user_ws = state._user_ws

    out = {
        "process": {
            "pid": os.getpid(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "started_at": state._started_at_iso,
            "uptime_sec": round(max(0.0, time.time() - state._started_at_ts), 2),
            "server_time_utc": utc_str,
            "server_time_local": local_str,
            "active_threads_count": len(threads),
            "active_threads": [t.name for t in threads],
            "memory_rss_mb": _memory_rss_mb(),
        },
        "engine_health": {
            "mode": mode,
            "exchange_id": exchange_id,
            "market_type": market_type,
            "leverage": leverage,
            "sandbox": sandbox,
            "connected": connected,
            "saved_locally": saved_locally,
            "runtime_restored": runtime_restored,
            "market_source": market_source,
            "worker_running": state.is_background_worker_running(),
            "worker_interval_sec": state._worker_interval_sec,
            "worker_ticks": state._worker_ticks,
            "worker_last_tick_at": state._worker_last_tick_at,
            "last_error": last_error,
            "tick_error": tick_error,
            "connect_notice": connect_notice,
            "resetting": resetting,
            "last_positions_fetch_ok": last_positions_fetch_ok,
            "live_zero_eq_streak": live_zero_eq_streak,
            "testnet_order_enabled": state._engine.testnet_order_enabled,
            "use_maker_orders": state._engine.use_maker_orders,
            "hard_stop_enabled": state._engine.hard_stop_enabled,
            "risk_halted": state._engine.risk_halted,
            "maker_fills_count": state._engine.maker_fills_count,
            "taker_fills_count": state._engine.taker_fills_count,
        },
        "feeds": {
            "ws_feed": {
                "enabled": ws_feed is not None,
                "running": ws_feed.is_running() if ws_feed is not None else False,
                "connected": ws_feed.is_connected() if ws_feed is not None else False,
                "fresh": ws_feed.is_fresh() if ws_feed is not None else False,
            },
            "micro_feed": {
                "enabled": micro_feed is not None,
                "running": micro_feed.is_running() if micro_feed is not None else False,
                "connected": micro_feed.is_connected() if micro_feed is not None else False,
                "symbols": list(state._micro_symbols),
            },
            "user_ws": {
                "enabled": user_ws is not None,
                "running": user_ws.is_running() if user_ws is not None else False,
                "connected": user_ws.is_connected() if user_ws is not None else False,
            },
        },
        "database": {
            "settings": state.get_database_settings().model_dump(),
            "sqlite_size_mb": _sqlite_size_mb(state._database_url),
            "tables": state._db.get_tables_overview(),
        },
        "risk": {
            "risk_status": state.get_risk_status().model_dump(),
            "liq_risk": {
                **liq_summary,
                "proximity_halted": liq_proximity_halted,
            },
            "execution_gate": state._compute_micro_execution_gate(),
            "reconcile": {
                "last_reconcile_ts": last_reconcile_ts,
                "mismatch_streak": reconcile_mismatch_streak,
                "alert_active": reconcile_alert_active,
                "last_report": last_reconcile_report.model_dump()
                if last_reconcile_report is not None
                else None,
            },
            "crowding": {
                "degraded_since": crowding_degraded_since,
                "alert_active": crowding_alert_active,
                "info": crowding_info,
            },
        },
    }
    return _sanitize_json_obj(out)


def build_debug_runtime(state: DashboardState, *, log_limit: int = 100) -> dict[str, object]:
    """Build non-blocking runtime snapshot of strategies, targets, params, exposure, and logs."""
    lim = max(1, min(int(log_limit), 500))

    with state._snapshot_lock:
        cached_snap = state._latest_snapshot

    snapshot_summary: dict[str, Any] | None = None
    if cached_snap is not None:
        snapshot_summary = {
            "updated_at": cached_snap.connection.updated_at,
            "connection": cached_snap.connection.model_dump(),
            "pnl": cached_snap.pnl.model_dump(),
            "balances": [b.model_dump() for b in cached_snap.balances],
            "positions": [p.model_dump() for p in cached_snap.positions],
            "open_orders": [o.model_dump() for o in cached_snap.open_orders],
        }

    exported_engine = state._engine.export_state()
    with state._engine._lock:
        live_by_id = {
            s.id: {
                "name": s.name,
                "strategy_type": s.strategy_type,
                "tier": s.tier,
                "symbol": s.symbol,
                "unrealized_pnl": s.unrealized_pnl,
                "total_pnl": s.total_pnl,
                "total_pnl_pct": s.total_pnl_pct,
                "signal_summary": s.signal_summary,
                "position_summary": s.position_summary,
                "last_updated": s.last_updated,
            }
            for s in state._engine._strategies
        }
    enriched_strategies = []
    raw_strats = exported_engine.get("strategies")
    if isinstance(raw_strats, list):
        for item in raw_strats:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("id") or "")
            merged = dict(item)
            if sid in live_by_id:
                merged.update(live_by_id[sid])
            enriched_strategies.append(merged)

    engine_logs = [dataclasses.asdict(r) for r in state._engine.logs[:lim]]

    with state._lock:
        account_logs = [log.model_dump() for log in list(state._live_account_logs)[:lim]]
        model_targets = {
            "futures_pro_targets": dict(state._futures_pro_targets),
            "futures_pro_stops": dict(state._futures_pro_stops),
            "futures_pro_crowding_info": dict(state._futures_pro_crowding_info),
            "last_futures_pro_closed_hour": state._last_futures_pro_closed_hour,
            "fusion_targets": dict(state._fusion_targets),
            "last_fusion_closed_hour": state._last_fusion_closed_hour,
            "macro_trend_targets": dict(state._macro_trend_targets),
            "macro_trend_meta": dict(state._macro_trend_meta),
            "last_macro_trend_closed_hour": state._last_macro_trend_closed_hour,
            "cs_neutral_targets": dict(state._cs_neutral_targets),
            "cs_neutral_meta": dict(state._cs_neutral_meta),
            "last_cs_neutral_closed_hour": state._last_cs_neutral_closed_hour,
            "funding_rates_pct": dict(state._funding_rates_pct),
            "prices": dict(state._prices),
        }

    out = {
        "snapshot_cached": snapshot_summary is not None,
        "snapshot": snapshot_summary,
        "engine": {
            "testnet_order_enabled": exported_engine.get("testnet_order_enabled"),
            "use_maker_orders": exported_engine.get("use_maker_orders"),
            "hard_stop_enabled": exported_engine.get("hard_stop_enabled"),
            "maker_fills_count": exported_engine.get("maker_fills_count"),
            "taker_fills_count": exported_engine.get("taker_fills_count"),
            "strategies": enriched_strategies,
        },
        "model_targets": model_targets,
        "strategy_params": state.get_strategy_params(),
        "portfolio_exposure": state.get_portfolio_exposure(),
        "radar_guard": state.get_radar_guard_snapshot(),
        "engine_logs": engine_logs,
        "account_logs": account_logs,
    }
    return _sanitize_json_obj(out)


def build_debug_postmortem(
    state: DashboardState,
    *,
    days: int = 7,
    trade_limit: int = 200,
    log_limit: int = 100,
) -> dict[str, object]:
    """Build a complete post-mortem bundle for diagnosing losses."""
    win_days = max(1, min(int(days), 365))
    tr_lim = max(1, min(int(trade_limit), 2000))
    lg_lim = max(1, min(int(log_limit), 500))
    utc_str, local_str = _time_headers()

    if win_days <= 1:
        range_key = "24h"
    elif win_days <= 7:
        range_key = "7d"
    else:
        range_key = "30d"

    out = {
        "generated_at_utc": utc_str,
        "generated_at_local": local_str,
        "window_days": win_days,
        "mode": state._mode,
        "system": build_debug_system(state),
        "runtime": build_debug_runtime(state, log_limit=lg_lim),
        "equity_stats": state._db.get_equity_stats(
            state._mode, since_ts=state.equity_baseline_ts()
        ),
        "equity_history": [
            p.model_dump() for p in state.get_equity_history(range_key)  # type: ignore[arg-type]
        ],
        "strategy_attribution": [
            a.model_dump() for a in state.get_strategy_analytics(days=win_days)
        ],
        "execution_diagnostics": state.get_execution_diagnostics(days=win_days),
        "drift_monitor": state.get_drift_monitor(days=min(win_days, 90)),
        "loss_breakdown": state._db.get_loss_breakdown(days=win_days, recent_limit=tr_lim),
    }
    return _sanitize_json_obj(out)
