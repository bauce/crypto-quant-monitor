"""FastAPI server for the local Crypto quant monitoring dashboard."""

from __future__ import annotations

import asyncio
import base64
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from quant.web.debug_api import (
    DebugKeySettings,
    DebugSqlQueryRequest,
    build_debug_index,
    build_debug_postmortem,
    build_debug_runtime,
    build_debug_system,
    extract_debug_key,
)
from quant.web.radar_guard import PositionRuleOverride, PriceAlertRule, RadarGuardConfig
from quant.web.reconciler import ReconcileReport
from quant.web.risk_notify import RiskConfig, RiskStatus
from quant.web.state import (
    AllocationRequest,
    ConnectionStatus,
    ConnectRequest,
    DashboardSnapshot,
    DashboardState,
    DatabaseSettings,
    DatabaseSettingsRequest,
    EquityPoint,
    OrphanCleanupRequest,
    StrategyEnabledRequest,
    StrategyItem,
    StrategyParamsUpdateRequest,
)
from quant.web.storage import HistoryRange, StrategyAttribution

STATIC_DIR = Path(__file__).parent / "static"

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class CollectionModeRequest(BaseModel):
    enabled: bool


class GuardModeRequest(BaseModel):
    guard_only_mode: bool


class PositionOverrideRequest(BaseModel):
    symbol: str
    override: PositionRuleOverride | None = None


class ClosePositionRequest(BaseModel):
    symbol: str
    reason: str = "手动一键平仓"

# Read-only dashboard data is public; these GET paths still expose sensitive
# configuration and are password-gated like the state-changing (POST) endpoints.
_SENSITIVE_GET_PATHS = frozenset(
    {"/api/settings/database", "/api/settings/debug", "/api/orders/orphans/scan"}
)


def _password_enabled() -> bool:
    return bool(os.getenv("DASHBOARD_PASSWORD", "").strip())


def _public_bind_warning() -> str:
    """Warn (and expose via /api/status) when a likely public bind has no password."""
    if _password_enabled():
        return ""
    host = (os.getenv("HOST", "") or "").strip()
    # run_web.py: explicit non-loopback HOST, or PORT set without HOST (defaults 0.0.0.0,
    # e.g. the Dockerfile deployment). We cannot see uvicorn CLI args from here, so this
    # is best-effort per README guidance: warn loudly instead of hard-refusing startup.
    if (host and host not in _LOOPBACK_HOSTS) or (not host and os.getenv("PORT")):
        return (
            "安全警告: 服务疑似监听公网地址且未设置 DASHBOARD_PASSWORD，"
            "任何人不仅能查看面板、还能修改设置（API 密钥/数据库/风控/资金分配）。"
            "请设置环境变量 DASHBOARD_PASSWORD 后重启。"
        )
    return ""


def _is_basic_auth_valid(auth_header: str) -> bool:
    expected_pw = os.getenv("DASHBOARD_PASSWORD", "").strip()
    if not expected_pw:
        return True
    expected_user = os.getenv("DASHBOARD_USER", "admin").strip() or "admin"
    if auth_header.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
            user, _, pw = decoded.partition(":")
            return secrets.compare_digest(
                user.encode("utf-8"), expected_user.encode("utf-8")
            ) and secrets.compare_digest(pw.encode("utf-8"), expected_pw.encode("utf-8"))
        except Exception:  # noqa: BLE001
            return False
    return False


def _unauthorized_response() -> Response:
    return Response(
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="Quant Monitor"'},
        content="Unauthorized",
    )


def _ws_auth_result(websocket: WebSocket) -> tuple[bool, str | None]:
    """Authorize a WS handshake; returns (ok, subprotocol_to_echo).

    The snapshot WebSocket only broadcasts read-only dashboard data (same payload
    as the public GET /api/snapshot), so it is public like the other GET endpoints.
    """
    return True, None


def create_app(state: DashboardState | None = None) -> FastAPI:
    if state is None:
        worker_interval_sec = max(
            0.5, float(os.getenv("QUANT_WORKER_INTERVAL_SEC", "5.0") or 5.0)
        )
        dashboard_state = DashboardState(worker_interval_sec=worker_interval_sec)
    else:
        dashboard_state = state

    startup_warning = _public_bind_warning()
    if startup_warning:
        print(f"\n{'=' * 72}\n⚠️  {startup_warning}\n{'=' * 72}\n", file=sys.stderr, flush=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        dashboard_state.start_background_loop()
        try:
            yield
        finally:
            dashboard_state.stop_background_loop()

    app = FastAPI(title="Quant Local Monitor", version="0.4.0", lifespan=lifespan)

    @app.middleware("http")
    async def optional_basic_auth(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        # /health stays exempt for cloud liveness probes.
        if request.url.path == "/health":
            return await call_next(request)

        # Debug endpoints use their own secret debug key (independent of Basic Auth).
        if request.url.path == "/api/debug" or request.url.path.startswith("/api/debug/"):
            if request.method == "OPTIONS":
                return await call_next(request)
            token = extract_debug_key(request)
            if not dashboard_state.verify_debug_key(token):
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": (
                            "Invalid or missing debug key. "
                            "Provide X-Debug-Key header, Authorization: Bearer <key>, "
                            "or ?key=<key>."
                        )
                    },
                    headers={"Cache-Control": "no-store"},
                )
            resp = await call_next(request)
            resp.headers["Cache-Control"] = "no-store"
            return resp

        auth_header = request.headers.get("Authorization", "")
        # Public read access: GET/HEAD/OPTIONS are open for the dashboard view,
        # except sensitive settings reads (database config, debug key, orphan-order scan).
        if request.method in ("GET", "HEAD", "OPTIONS"):
            if request.url.path in _SENSITIVE_GET_PATHS and not _is_basic_auth_valid(
                auth_header
            ):
                return _unauthorized_response()
            resp = await call_next(request)
            if request.url.path == "/api/settings/debug":
                resp.headers["Cache-Control"] = "no-store"
            return resp

        # Everything else (POST/PUT/DELETE/PATCH) mutates state or settings and
        # requires the dashboard password when DASHBOARD_PASSWORD is configured.
        if not _is_basic_auth_valid(auth_header):
            return _unauthorized_response()
        resp = await call_next(request)
        if request.url.path in ("/api/settings/debug", "/api/settings/debug/reset"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def api_status() -> dict[str, object]:
        warning = _public_bind_warning()
        return {
            "status": "ok",
            "auth_enabled": _password_enabled(),
            "warning": warning,
        }

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/manifest.webmanifest", include_in_schema=False)
    def manifest() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json"
        )

    @app.get("/service-worker.js", include_in_schema=False)
    def service_worker() -> FileResponse:
        # no-cache so an updated service worker is picked up on reload.
        return FileResponse(
            STATIC_DIR / "service-worker.js",
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/snapshot", response_model=DashboardSnapshot)
    def get_snapshot() -> DashboardSnapshot:
        return dashboard_state.get_snapshot()

    @app.websocket("/ws/snapshot")
    async def ws_snapshot(websocket: WebSocket) -> None:
        ok, subprotocol = _ws_auth_result(websocket)
        if not ok:
            await websocket.close(code=1008)
            return
        await websocket.accept(subprotocol=subprotocol)
        ws_push_sec = max(0.5, float(os.getenv("QUANT_WS_PUSH_SEC", "2.5") or 2.5))
        try:
            while True:
                snap = await asyncio.to_thread(dashboard_state.get_snapshot)
                await websocket.send_json(snap.model_dump())
                await asyncio.sleep(ws_push_sec)
        except (WebSocketDisconnect, RuntimeError):
            pass

    @app.get("/api/risk", response_model=RiskStatus)
    def get_risk_status() -> RiskStatus:
        return dashboard_state.get_risk_status()

    @app.post("/api/risk", response_model=RiskStatus)
    def update_risk_config(cfg: RiskConfig) -> RiskStatus:
        return dashboard_state.update_risk_config(cfg)

    @app.post("/api/risk/reset", response_model=RiskStatus)
    def reset_risk_breaker() -> RiskStatus:
        return dashboard_state.reset_risk_breaker()

    @app.post("/api/risk/sync-baseline", response_model=RiskStatus)
    def sync_risk_baseline() -> RiskStatus:
        return dashboard_state.sync_risk_baseline()

    @app.get("/api/settings/database", response_model=DatabaseSettings)
    def get_database_settings() -> DatabaseSettings:
        return dashboard_state.get_database_settings()

    @app.post("/api/settings/database")
    def update_database_settings(req: DatabaseSettingsRequest) -> dict[str, object]:
        return dashboard_state.update_database_settings(req)

    @app.get("/api/settings/debug", response_model=DebugKeySettings)
    def get_debug_settings() -> dict[str, object]:
        return dashboard_state.get_debug_key_settings()

    @app.post("/api/settings/debug/reset", response_model=DebugKeySettings)
    def reset_debug_settings() -> dict[str, object]:
        return dashboard_state.reset_debug_key()

    @app.get("/api/debug")
    def debug_index() -> dict[str, object]:
        return build_debug_index(dashboard_state)

    @app.get("/api/debug/system")
    def debug_system() -> dict[str, object]:
        return build_debug_system(dashboard_state)

    @app.get("/api/debug/runtime")
    def debug_runtime(log_limit: int = 100) -> dict[str, object]:
        return build_debug_runtime(dashboard_state, log_limit=log_limit)

    @app.get("/api/debug/postmortem")
    def debug_postmortem(
        days: int = 7, trade_limit: int = 200, log_limit: int = 100
    ) -> dict[str, object]:
        return build_debug_postmortem(
            dashboard_state, days=days, trade_limit=trade_limit, log_limit=log_limit
        )

    @app.get("/api/debug/db/overview")
    def debug_db_overview() -> dict[str, object]:
        return {
            "database": dashboard_state.get_database_settings().model_dump(),
            "tables": dashboard_state._db.get_tables_overview(),
        }

    @app.get("/api/debug/db/table/{table_name}")
    def debug_db_table(
        table_name: str,
        limit: int = 100,
        offset: int = 0,
        order: Literal["desc", "asc"] = "desc",
        symbol: str | None = None,
        strategy_id: str | None = None,
        side: str | None = None,
        mode: str | None = None,
        since_ts: int | None = None,
        until_ts: int | None = None,
    ) -> dict[str, object]:
        try:
            return dashboard_state._db.query_table(
                table_name,
                limit=limit,
                offset=offset,
                order=order,
                symbol=symbol,
                strategy_id=strategy_id,
                side=side,
                mode=mode,
                since_ts=since_ts,
                until_ts=until_ts,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found") from exc

    @app.post("/api/debug/db/query")
    def debug_db_query(req: DebugSqlQueryRequest) -> dict[str, object]:
        try:
            return dashboard_state._db.execute_readonly_sql(req.sql, limit=req.limit)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail=f"SQL query failed: {type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/notifications/test")
    def test_notification() -> dict[str, object]:
        ok, detail = dashboard_state.send_test_notification()
        return {"ok": ok, "detail": detail}

    @app.get("/api/history/equity", response_model=list[EquityPoint])
    def get_equity_history(range: HistoryRange = "24h") -> list[EquityPoint]:  # noqa: A002
        return dashboard_state.get_equity_history(range)

    @app.get("/api/analytics/strategies", response_model=list[StrategyAttribution])
    def get_strategy_analytics(days: int = 30) -> list[StrategyAttribution]:
        return dashboard_state.get_strategy_analytics(days=days)

    @app.get("/api/analytics/execution")
    def get_execution_diagnostics(
        days: int = 30, strategy_id: str | None = None
    ) -> dict[str, object]:
        return dashboard_state.get_execution_diagnostics(
            days=max(1, min(int(days), 365)), strategy_id=strategy_id
        )

    @app.get("/api/analytics/portfolio-exposure")
    def get_portfolio_exposure() -> dict[str, object]:
        return dashboard_state.get_portfolio_exposure()

    @app.get("/api/analytics/drift")
    def get_drift_monitor(days: int = 14) -> dict[str, object]:
        return dashboard_state.get_drift_monitor(days=max(1, min(int(days), 90)))

    @app.post("/api/connect", response_model=ConnectionStatus)
    def connect_api(req: ConnectRequest) -> ConnectionStatus:
        return dashboard_state.connect(req)

    @app.post("/api/disconnect", response_model=ConnectionStatus)
    def disconnect_api() -> ConnectionStatus:
        return dashboard_state.disconnect()

    @app.get("/api/strategies/params")
    def get_strategy_params() -> dict[str, object]:
        return dashboard_state.get_strategy_params()

    @app.post("/api/strategies/{strategy_id}/params")
    def update_strategy_params(
        strategy_id: str, req: StrategyParamsUpdateRequest
    ) -> dict[str, object]:
        try:
            updated = dashboard_state.update_strategy_params(strategy_id, req.params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy group '{strategy_id}' not found")
        return updated

    @app.post("/api/strategies/{strategy_id}/params/reset")
    def reset_strategy_params(strategy_id: str) -> dict[str, object]:
        updated = dashboard_state.reset_strategy_params(strategy_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy group '{strategy_id}' not found")
        return updated

    @app.post("/api/strategies/all/start", response_model=list[StrategyItem])
    def start_all_strategies() -> list[StrategyItem]:
        try:
            return dashboard_state.set_all_strategies(True)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/strategies/all/stop", response_model=list[StrategyItem])
    def stop_all_strategies() -> list[StrategyItem]:
        return dashboard_state.set_all_strategies(False)

    @app.post("/api/strategies/aggressive/start", response_model=list[StrategyItem])
    def start_all_aggressive() -> list[StrategyItem]:
        try:
            return dashboard_state.set_all_aggressive(True)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/strategies/aggressive/stop", response_model=list[StrategyItem])
    def stop_all_aggressive() -> list[StrategyItem]:
        return dashboard_state.set_all_aggressive(False)

    @app.post("/api/reset")
    def reset_all() -> dict[str, object]:
        return dashboard_state.close_all_and_reset()

    @app.post("/api/flat-and-rest")
    def flat_and_rest() -> dict[str, object]:
        return dashboard_state.flat_and_rest()

    @app.post("/api/positions/flatten")
    def flatten_positions_only() -> dict[str, object]:
        return dashboard_state.flatten_all_positions_only()

    @app.post("/api/execution/testnet-order/toggle", response_model=ConnectionStatus)
    def toggle_testnet_order() -> ConnectionStatus:
        return dashboard_state.toggle_testnet_auto_order()

    @app.post("/api/reconcile", response_model=ReconcileReport)
    def reconcile_positions(repair: bool = False) -> ReconcileReport:
        return dashboard_state.reconcile_now(repair=repair)

    @app.post("/api/orders/{order_id}/cancel")
    def cancel_open_order(order_id: str, symbol: str) -> dict[str, object]:
        ok = dashboard_state.cancel_open_order(order_id, symbol)
        if not ok:
            raise HTTPException(status_code=400, detail=f"Failed to cancel order {order_id}")
        return {"ok": True, "order_id": order_id, "symbol": symbol}

    @app.get("/api/orders/orphans/scan")
    def scan_orphan_orders() -> dict[str, object]:
        return dashboard_state.scan_orphan_stop_orders()

    @app.post("/api/orders/orphans/cleanup")
    def cleanup_orphan_orders(req: OrphanCleanupRequest) -> dict[str, object]:
        return dashboard_state.cleanup_orphan_stop_orders(
            [o.model_dump() for o in req.orders]
        )

    @app.get("/api/realtime/micro")
    def realtime_micro() -> dict[str, object]:
        return dashboard_state.get_micro_snapshot()

    @app.get("/api/realtime/ledger")
    def realtime_ledger(
        symbol: str | None = None, source: str | None = None, limit: int = 200
    ) -> dict[str, object]:
        return dashboard_state.get_signal_ledger(
            symbol=symbol, source=source, limit=max(1, min(int(limit), 2000))
        )

    @app.get("/api/realtime/calibration")
    def realtime_calibration() -> dict[str, object]:
        return dashboard_state.get_calibration()

    @app.get("/api/realtime/intraday-funding")
    def realtime_intraday_funding(
        symbol: str | None = None, limit: int = 200
    ) -> dict[str, object]:
        return dashboard_state.get_intraday_funding_snapshots(
            symbol=symbol, limit=max(1, min(int(limit), 2000))
        )

    @app.get("/api/radar-guard")
    def get_radar_guard() -> dict[str, object]:
        return dashboard_state.get_radar_guard_snapshot()

    @app.post("/api/radar-guard/config")
    def update_radar_guard_config(cfg: RadarGuardConfig) -> dict[str, object]:
        return dashboard_state.update_radar_guard_config(cfg)

    @app.post("/api/radar-guard/collection-only")
    def set_collection_only(req: CollectionModeRequest) -> dict[str, object]:
        try:
            return dashboard_state.set_collection_only(req.enabled)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/radar-guard/mode")
    def set_guard_only_mode(req: GuardModeRequest) -> dict[str, object]:
        return dashboard_state.set_guard_only_mode(req.guard_only_mode)

    @app.post("/api/radar-guard/price-alerts")
    def add_radar_price_alert(rule: PriceAlertRule) -> dict[str, object]:
        return dashboard_state.add_radar_price_alert(rule)

    @app.delete("/api/radar-guard/price-alerts/{rule_id}")
    def delete_radar_price_alert(rule_id: str) -> dict[str, object]:
        try:
            return dashboard_state.delete_radar_price_alert(rule_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/radar-guard/position-override")
    def set_bodyguard_position_override(req: PositionOverrideRequest) -> dict[str, object]:
        return dashboard_state.set_bodyguard_position_override(req.symbol, req.override)

    @app.post("/api/radar-guard/close-position")
    def close_manual_position(req: ClosePositionRequest) -> dict[str, object]:
        return dashboard_state.close_manual_position(req.symbol, reason=req.reason)

    @app.post("/api/radar-guard/events/clear")
    def clear_radar_events() -> dict[str, object]:
        return dashboard_state.clear_radar_events()

    @app.post("/api/radar-guard/reset-peak")
    def reset_radar_account_peak() -> dict[str, object]:
        return dashboard_state.reset_radar_account_peak()

    @app.post("/api/radar-guard/test-alert")
    def send_test_radar_alert() -> dict[str, object]:
        return dashboard_state.send_test_radar_alert()

    @app.post("/api/strategies/{strategy_id}/toggle", response_model=StrategyItem)
    def toggle_strategy(strategy_id: str) -> StrategyItem:
        try:
            updated = dashboard_state.toggle_strategy(strategy_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found")
        return updated

    @app.post("/api/strategies/{strategy_id}/notify", response_model=StrategyItem)
    def toggle_strategy_notify(strategy_id: str) -> StrategyItem:
        updated = dashboard_state.toggle_strategy_notify(strategy_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found")
        return updated

    @app.post("/api/strategies/{strategy_id}/shadow", response_model=StrategyItem)
    def toggle_strategy_shadow(strategy_id: str) -> StrategyItem:
        try:
            updated = dashboard_state.toggle_strategy_shadow(strategy_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found")
        return updated

    @app.post("/api/strategies/{strategy_id}/enabled", response_model=StrategyItem)
    def set_strategy_enabled(
        strategy_id: str, req: StrategyEnabledRequest | None = None
    ) -> StrategyItem:
        updated = dashboard_state.set_strategy_enabled(
            strategy_id, req.enabled if req is not None else None
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found")
        return updated

    restart_lock = threading.Lock()
    restarting = False

    @app.post("/api/system/restart")
    def restart_system() -> dict[str, object]:
        nonlocal restarting
        with restart_lock:
            if restarting:
                return {"ok": True, "detail": "重启已在进行中…"}
            restarting = True

        def _restart() -> None:
            time.sleep(1.2)
            try:
                dashboard_state.stop_background_loop()
            except Exception:  # noqa: BLE001
                try:
                    dashboard_state.flush_state()
                except Exception:  # noqa: BLE001
                    pass
            try:
                if sys.platform.startswith("win"):
                    subprocess.Popen([sys.executable, *sys.argv], close_fds=True)  # noqa: S603
                    os._exit(0)
                os.execv(sys.executable, [sys.executable, *sys.argv])
            except Exception:  # noqa: BLE001
                os._exit(0)

        threading.Thread(target=_restart, daemon=True).start()
        return {"ok": True, "detail": "正在重启后端服务（约 2 秒后生效）…"}

    @app.post("/api/strategies/{strategy_id}/allocation", response_model=StrategyItem)
    def update_strategy_allocation(strategy_id: str, req: AllocationRequest) -> StrategyItem:
        try:
            updated = dashboard_state.set_strategy_allocation(strategy_id, req)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found")
        return updated

    return app


app = create_app()
