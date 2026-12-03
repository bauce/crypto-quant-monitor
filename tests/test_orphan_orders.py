"""Orphan conditional-order scan/cleanup tests (qfl-* tag ownership rules)."""

from __future__ import annotations

from quant.web.state import DashboardState


def _state() -> DashboardState:
    return DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )


class _OrphanExchange:
    def __init__(self, orders: list[dict[str, object]]) -> None:
        self.orders = orders
        self.canceled: list[tuple[str, str]] = []

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, object]]:
        return list(self.orders)

    def cancel_order(self, order_id: str, symbol: str) -> dict[str, object]:
        self.canceled.append((order_id, symbol))
        self.orders = [o for o in self.orders if o["id"] != order_id]
        return {"id": order_id, "status": "canceled"}


def _orders() -> list[dict[str, object]]:
    return [
        # 1) un-tagged algo order -> orphan (manual leftover)
        {
            "id": "man-1", "symbol": "DOT/USDT:USDT", "side": "sell",
            "type": "STOP_MARKET", "amount": 5.0, "price": None,
            "info": {"stopPrice": "0.5"},
        },
        # 2) qfl tag whose strategy holds NO position on that symbol -> orphan
        {
            "id": "old-2", "symbol": "BTC/USDT:USDT", "side": "sell",
            "type": "STOP_MARKET", "amount": 0.01, "price": None,
            "clientOrderId": "qfl-ema-cross-btc-999",
            "info": {"stopPrice": "60000"},
        },
        # 3) qfl tag matching the live position -> protected, must survive
        {
            "id": "keep-3", "symbol": "ETH/USDT:USDT", "side": "sell",
            "type": "STOP_MARKET", "amount": 0.2, "price": None,
            "clientOrderId": "qfl-futures-pro-v4-123",
            "info": {"stopPrice": "3000"},
        },
        # 4) plain LIMIT order (grid leg) -> not an algo order, never touched
        {
            "id": "lim-4", "symbol": "SOL/USDT:USDT", "side": "buy",
            "type": "LIMIT", "amount": 1.0, "price": 100.0,
        },
    ]


def _live_state() -> tuple[DashboardState, _OrphanExchange]:
    st = _state()
    st._mode = "live"
    st._sandbox = True
    st._market_type = "future"
    ex = _OrphanExchange(_orders())
    st._exchange = ex  # type: ignore[assignment]
    # ETH long held by futures-pro leg + BTC flat (ema-cross paused, no position)
    pro = next(s for s in st._engine.strategies if s.id == "futures-pro-v4")
    pro.pro_legs = {"ETH/USDT": (0.2, 3100.0)}
    return st, ex


def test_scan_classifies_orphans_and_protects_live_tags() -> None:
    st, _ex = _live_state()
    rep = st.scan_orphan_stop_orders()
    assert rep["ok"] is True
    ids = {o["order_id"]: o for o in rep["orphans"]}
    assert "man-1" in ids and "非面板挂单" in ids["man-1"]["reason"]
    assert "old-2" in ids and "残留" in ids["old-2"]["reason"]
    assert "keep-3" not in ids, "tagged stop of a live position must not be orphaned"
    assert "lim-4" not in ids, "plain limit orders are out of scope"


def test_cleanup_requires_confirmation_set_and_allows_real_accounts() -> None:
    st, ex = _live_state()
    # Stale/protected refs are refused server-side; only live orphans cancel.
    rep = st.cleanup_orphan_stop_orders(
        [
            {"order_id": "man-1", "symbol": "DOT/USDT"},
            {"order_id": "keep-3", "symbol": "ETH/USDT"},
            {"order_id": "gone-9", "symbol": "XRP/USDT"},
        ]
    )
    assert rep["ok"] is False  # one skipped ref reported
    assert rep["canceled"] == 1
    assert ex.canceled == [("man-1", "DOT/USDT:USDT")]
    assert any("keep-3" in e for e in rep["errors"])
    assert any("gone-9" in e for e in rep["errors"])
    assert [o["id"] for o in ex.orders] == ["old-2", "keep-3", "lim-4"]

    # Mainnet (sandbox=False) also permits operator-confirmed orphan cleanup.
    st2, ex2 = _live_state()
    st2._sandbox = False
    rep2 = st2.cleanup_orphan_stop_orders(
        [{"order_id": "man-1", "symbol": "DOT/USDT"}]
    )
    assert rep2["ok"] is True and rep2["canceled"] == 1
    assert ex2.canceled == [("man-1", "DOT/USDT:USDT")]

    # Not connected -> graceful error, no exception.
    st3 = _state()
    rep3 = st3.scan_orphan_stop_orders()
    assert rep3["ok"] is False and rep3["orphans"] == []
