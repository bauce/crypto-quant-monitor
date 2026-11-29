"""FastAPI server for the local Crypto quant monitoring dashboard."""

from __future__ import annotations

import base64
import os
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from quant.web.reconciler import ReconcileReport
from quant.web.state import (
    AllocationRequest,
    ConnectionStatus,
    ConnectRequest,
    DashboardSnapshot,
    DashboardState,
    StrategyItem,
)

STATIC_DIR = Path(__file__).parent / "static"


def create_app(state: DashboardState | None = None) -> FastAPI:
    dashboard_state = state or DashboardState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        dashboard_state.start_background_loop()
        try:
            yield
        finally:
            dashboard_state.stop_background_loop()

    app = FastAPI(title="Quant Local Monitor", version="0.3.0", lifespan=lifespan)

    @app.middleware("http")
    async def optional_basic_auth(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        expected_pw = os.getenv("DASHBOARD_PASSWORD", "").strip()
        if not expected_pw or request.url.path == "/health":
            return await call_next(request)

        expected_user = os.getenv("DASHBOARD_USER", "admin").strip() or "admin"
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
                user, _, pw = decoded.partition(":")
                if secrets.compare_digest(user, expected_user) and secrets.compare_digest(
                    pw, expected_pw
                ):
                    return await call_next(request)
            except Exception:  # noqa: BLE001
                pass

        return Response(
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Quant Monitor"'},
            content="Unauthorized",
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/snapshot", response_model=DashboardSnapshot)
    def get_snapshot() -> DashboardSnapshot:
        return dashboard_state.get_snapshot()

    @app.post("/api/connect", response_model=ConnectionStatus)
    def connect_api(req: ConnectRequest) -> ConnectionStatus:
        return dashboard_state.connect(req)

    @app.post("/api/disconnect", response_model=ConnectionStatus)
    def disconnect_api() -> ConnectionStatus:
        return dashboard_state.disconnect()

    @app.post("/api/strategies/all/start", response_model=list[StrategyItem])
    def start_all_strategies() -> list[StrategyItem]:
        return dashboard_state.set_all_strategies(True)

    @app.post("/api/strategies/all/stop", response_model=list[StrategyItem])
    def stop_all_strategies() -> list[StrategyItem]:
        return dashboard_state.set_all_strategies(False)

    @app.post("/api/strategies/aggressive/start", response_model=list[StrategyItem])
    def start_all_aggressive() -> list[StrategyItem]:
        return dashboard_state.set_all_aggressive(True)

    @app.post("/api/strategies/aggressive/stop", response_model=list[StrategyItem])
    def stop_all_aggressive() -> list[StrategyItem]:
        return dashboard_state.set_all_aggressive(False)

    @app.post("/api/reset")
    def reset_all() -> dict[str, object]:
        return dashboard_state.close_all_and_reset()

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

    @app.post("/api/strategies/{strategy_id}/toggle", response_model=StrategyItem)
    def toggle_strategy(strategy_id: str) -> StrategyItem:
        updated = dashboard_state.toggle_strategy(strategy_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found")
        return updated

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
