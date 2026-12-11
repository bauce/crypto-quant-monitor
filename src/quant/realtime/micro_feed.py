"""Order-flow microstructure feed for major coins (Binance USDT-M public WebSocket).

By default runs in lightweight mode consuming two streams per symbol:

- ``forceOrder``    -> liquidation flow (300s window)
- ``kline_1m``      -> fixed clock-axis 1m bars + EMA state + kline taker CVD

When ``enable_heavy_streams=True`` (or ``QUANT_MICRO_HEAVY_STREAMS=1``), also
subscribes to the high-rate order-book/trade streams:

- ``aggTrade``      -> taker CVD (1s/5s/60s), large-trade net flow, trade count
- ``bookTicker``    -> best bid/ask, spread, microprice deviation
- ``depth20@100ms`` -> L1 order-flow imbalance (OFI), top-20 depth imbalance

Design notes:
- All aggregation is O(window) with lazy evaluation: hot message handlers only
  append to deques; feature math runs in ``snapshot()`` (called at ~1 Hz).
- ``on_bar_close`` fires exactly once per closed 1m kline with the enriched bar
  dict (kline fields + CVD/OFI/liquidation aggregates for that minute), which
  the dashboard persists for offline triple-barrier labeling.
- No exchange credentials needed: public market-data streams only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import aiohttp

logger = logging.getLogger(__name__)

MAINNET_WS_BASE = "wss://fstream.binance.com/market/stream?streams="
MAINNET_PUBLIC_WS_BASE = "wss://fstream.binance.com/public/stream?streams="
TESTNET_WS_BASE = "wss://stream.binancefuture.com/market/stream?streams="
TESTNET_PUBLIC_WS_BASE = "wss://stream.binancefuture.com/public/stream?streams="

_BIG_TRADE_LOOKBACK = 400  # rolling trade count used for the large-trade quantile
_CVD_WINDOWS = (1.0, 5.0, 60.0)
_LIQ_WINDOW = 300.0
_OFI_WINDOW = 60.0


@dataclass
class MicroSnapshot:
    symbol: str
    ts_ms: int
    price: float
    spread_bps: float
    microprice_dev_bps: float  # (microprice - mid) / mid, in bps
    cvd_usd_1s: float
    cvd_usd_5s: float
    cvd_usd_60s: float
    big_net_usd_60s: float
    trade_count_60s: int
    ofi_60s: float
    depth_imbalance: float  # (bid - ask) / (bid + ask) over top-20 USD depth
    queue_imbalance: float  # L1 bid_size / (bid_size + ask_size)
    liq_buy_usd_300s: float
    liq_sell_usd_300s: float
    ema_fast_1m: float
    ema_slow_1m: float
    ema_trend_1m: int  # +1 fast>slow, -1 fast<slow, 0 warmup
    bars_closed: int


@dataclass
class _SymState:
    symbol: str
    # aggTrade: (mono_ts, buy_usd, sell_usd) and parallel optional event ts_ms
    trades: deque = field(default_factory=lambda: deque(maxlen=20_000))
    trade_ts_ms: deque = field(default_factory=lambda: deque(maxlen=20_000))
    trade_usd_samples: deque = field(
        default_factory=lambda: deque(maxlen=_BIG_TRADE_LOOKBACK)
    )
    # depth: (mono_ts, ofi_cumulative) and parallel optional event ts_ms
    ofi_points: deque = field(default_factory=lambda: deque(maxlen=4_000))
    ofi_ts_ms: deque = field(default_factory=lambda: deque(maxlen=4_000))
    ofi_cum: float = 0.0
    prev_bid: tuple[float, float] | None = None  # (price, size)
    prev_ask: tuple[float, float] | None = None
    depth_imb: float = 0.0
    queue_imb: float = 0.0
    # bookTicker
    best_bid: float = 0.0
    best_ask: float = 0.0
    best_bid_sz: float = 0.0
    best_ask_sz: float = 0.0
    # forceOrder: (mono_ts, side, usd) and parallel optional event ts_ms
    liqs: deque = field(default_factory=lambda: deque(maxlen=2_000))
    liq_ts_ms: deque = field(default_factory=lambda: deque(maxlen=2_000))
    # kline_1m
    cur_bar: dict | None = None
    closed: deque = field(default_factory=lambda: deque(maxlen=240))
    last_price: float = 0.0
    last_mono: float = 0.0
    last_trade_mono: float = 0.0
    last_book_mono: float = 0.0
    last_depth_mono: float = 0.0
    last_liq_mono: float = 0.0
    last_kline_mono: float = 0.0
    # Dedup for the WS+REST mixed mode (aggTrade ids / closed-bar timestamps).
    seen_trade_ids: set = field(default_factory=set)
    seen_trade_order: deque = field(default_factory=lambda: deque(maxlen=6_000))


def _opt_ts_ms(val: object) -> int | None:
    if val is None:
        return None
    try:
        ts = int(val)
    except (TypeError, ValueError):
        return None
    return ts if ts > 0 else None


def _ema(values: list[float], span: int) -> float:
    if not values:
        return 0.0
    k = 2.0 / (span + 1.0)
    e = values[0]
    for v in values[1:]:
        e = v * k + e * (1.0 - k)
    return e


class MicroStructureFeed:
    """Threaded WebSocket consumer maintaining rolling microstructure state."""

    def __init__(
        self,
        symbols: list[str],
        proxy: str | None = None,
        ws_base: str = MAINNET_WS_BASE,
        on_bar_close: Callable[[str, dict], None] | None = None,
        rest_fallback: bool = True,
        rest_exchange: object | None = None,
        enable_heavy_streams: bool | None = None,
        public_ws_base: str | None = None,
    ) -> None:
        self._symbols = list(symbols)
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._ws_base = ws_base
        if public_ws_base is not None:
            self._public_ws_base = public_ws_base
        elif "/market/" in self._ws_base:
            self._public_ws_base = self._ws_base.replace("/market/", "/public/", 1)
        else:
            self._public_ws_base = self._ws_base
        self._on_bar_close = on_bar_close
        self._rest_fallback = rest_fallback
        self._rest_exchange = rest_exchange
        self._enable_heavy_streams = (
            os.getenv("QUANT_MICRO_HEAVY_STREAMS", "0").strip().lower()
            in ("1", "true", "yes")
        ) if enable_heavy_streams is None else bool(enable_heavy_streams)
        self._rest_started = False
        self._rest_thread: threading.Thread | None = None
        self._rest_stop = threading.Event()
        self._rest_last_trade_id: dict[str, int] = {}
        self._rest_last_bar_ts: dict[str, int] = {}
        self._rest_last_kline_poll = 0.0
        self._stream_to_sym: dict[str, str] = {
            s.replace("/", "").upper(): s for s in self._symbols
        }
        market_parts: list[str] = []
        public_parts: list[str] = []
        for s in self._symbols:
            low = s.replace("/", "").lower()
            if self._enable_heavy_streams:
                market_parts += [
                    f"{low}@aggTrade",
                    f"{low}@forceOrder",
                    f"{low}@kline_1m",
                ]
                public_parts += [
                    f"{low}@bookTicker",
                    f"{low}@depth20@100ms",
                ]
            else:
                market_parts += [
                    f"{low}@forceOrder",
                    f"{low}@kline_1m",
                ]
        self._url = f"{self._ws_base}{'/'.join(market_parts)}"
        self._public_url: str | None = (
            f"{self._public_ws_base}{'/'.join(public_parts)}" if public_parts else None
        )

        self._lock = threading.Lock()
        self._states: dict[str, _SymState] = {s: _SymState(s) for s in self._symbols}
        self._connected = False
        self._last_msg_mono = 0.0
        self._msg_count = 0
        # Per-stream health: kind -> [message_count, last_mono]. Lets the dashboard
        # show which subscribed streams are actually delivering (some networks only
        # relay order-book streams, silently starving aggTrade/kline).
        self._stream_stats: dict[str, list[float]] = {}

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._wd_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ public

    @property
    def url(self) -> str:
        return self._url

    @property
    def public_url(self) -> str | None:
        return self._public_url

    @property
    def urls(self) -> list[str]:
        return [u for u in (self._url, self._public_url) if u]

    @property
    def proxy(self) -> str | None:
        return self._proxy

    def set_proxy(self, proxy: str | None) -> None:
        clean = proxy.strip() if proxy and proxy.strip() else None
        if clean == self._proxy:
            return
        was_running = self.is_running()
        if was_running:
            self.stop()
        self._proxy = clean
        if was_running:
            self.start()

    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop_event.is_set()

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def stream_health(self) -> dict[str, dict[str, float]]:
        """Per-stream message count and seconds since last message (inf if never)."""
        now = time.monotonic()
        with self._lock:
            return {
                kind: {
                    "count": int(v[0]),
                    "age_sec": round(now - v[1], 1) if v[1] > 0 else float("inf"),
                }
                for kind, v in self._stream_stats.items()
            }

    def _note_stream(self, kind: str) -> None:
        with self._lock:
            st = self._stream_stats.get(kind)
            if st is None:
                self._stream_stats[kind] = [1.0, time.monotonic()]
            else:
                st[0] += 1.0
                st[1] = time.monotonic()

    @property
    def heavy_streams_enabled(self) -> bool:
        """True when @bookTicker/@depth20 are subscribed, so a non-zero
        ``spread_bps`` is expected; otherwise ``spread_bps`` is always 0.0."""
        return self._enable_heavy_streams

    def snapshot(self, max_age_sec: float = 10.0) -> dict[str, MicroSnapshot]:
        """Feature snapshot per symbol; stale symbols (no message in
        max_age_sec) are excluded so they cannot pollute decisions."""
        now = time.monotonic()
        out: dict[str, MicroSnapshot] = {}
        with self._lock:
            for sym, st in self._states.items():
                if st.last_mono <= 0.0 or (now - st.last_mono) > max_age_sec:
                    continue
                out[sym] = self._snapshot_locked(st, now, max_age_sec)
        return out

    def last_closed_bar(self, symbol: str) -> dict | None:
        with self._lock:
            st = self._states.get(symbol)
            return dict(st.closed[-1]) if st and st.closed else None

    def get_closed_bars(self, symbol: str, limit: int = 180) -> list[dict]:
        """Return up to `limit` most recent closed 1m bars for `symbol`."""
        with self._lock:
            st = self._states.get(symbol)
            if not st or not st.closed:
                return []
            return [dict(b) for b in list(st.closed)[-limit:]]

    # ----------------------------------------------------------------- ingest

    def ingest_message(self, payload: dict[str, object]) -> bool:
        """Parse one combined-stream message. Pure state update; safe to call
        from tests without a live socket.

        Routing prefers the combined-stream ``stream`` name (authoritative); falls
        back to the payload ``e`` event type when called with a bare data dict."""
        stream = str(payload.get("stream") or "").lower()
        raw_data = payload.get("data")
        data = raw_data if isinstance(raw_data, dict) else payload
        if not isinstance(data, dict):
            return False
        event = str(data.get("e") or "")

        if stream:
            if stream.endswith("@aggtrade"):
                self._note_stream("aggTrade")
                return self._on_agg_trade(data)
            if "@bookticker" in stream:
                self._note_stream("bookTicker")
                return self._on_book_ticker(data)
            if "@depth" in stream:
                self._note_stream("depth")
                sym = self._stream_to_sym.get(stream.split("@")[0].upper())
                return self._on_depth(data, sym)
            if "@forceorder" in stream:
                self._note_stream("forceOrder")
                return self._on_force_order(data)
            if "@kline" in stream:
                self._note_stream("kline")
                k = data.get("k")
                return self._on_kline(data, k) if isinstance(k, dict) else False
            return False

        # No stream name (bare data dict): dispatch by event / shape.
        if event == "aggTrade":
            return self._on_agg_trade(data)
        if event == "bookTicker":
            return self._on_book_ticker(data)
        if event == "forceOrder":
            return self._on_force_order(data)
        k = data.get("k")
        if isinstance(k, dict):
            return self._on_kline(data, k)
        if "b" in data or "a" in data or "bids" in data:
            return self._on_depth(data, self._stream_to_sym.get(str(data.get("s", "")).upper()))
        return False

    def _sym(self, market_sym: str) -> _SymState | None:
        return self._states.get(self._stream_to_sym.get(str(market_sym).upper(), ""))

    def _on_agg_trade(self, data: dict) -> bool:
        st = self._sym(str(data.get("s") or ""))
        if st is None:
            return False
        try:
            price = float(data.get("p") or 0.0)
            qty = float(data.get("q") or 0.0)
        except (TypeError, ValueError):
            return False
        if price <= 0.0 or qty <= 0.0:
            return False
        usd = price * qty
        is_buy = not bool(data.get("m", False))  # m=True -> maker buy -> taker sell
        tid = data.get("a")
        ev_ms = _opt_ts_ms(data.get("T") or data.get("E"))
        buy_v = usd if is_buy else 0.0
        sell_v = 0.0 if is_buy else usd
        with self._lock:
            now = time.monotonic()
            if tid is not None:
                tid = int(tid)
                if tid in st.seen_trade_ids:
                    return True  # duplicate from the other channel (WS/REST)
                st.seen_trade_ids.add(tid)
                st.seen_trade_order.append(tid)
                if len(st.seen_trade_order) >= 6_000:
                    oldest = st.seen_trade_order.popleft()
                    st.seen_trade_ids.discard(oldest)
            trade_mono = now
            if ev_ms is not None:
                wall_ms = int(time.time() * 1000)
                trade_mono = now - max(0.0, (wall_ms - ev_ms) / 1000.0)
            if not st.trades or trade_mono >= st.trades[-1][0]:
                st.trades.append((trade_mono, buy_v, sell_v))
                st.trade_ts_ms.append(ev_ms)
            elif len(st.trades) < (st.trades.maxlen or 20_000) or trade_mono >= st.trades[0][0]:
                tmp_t: list[tuple[float, float, float]] = []
                tmp_m: list[int | None] = []
                while st.trades and st.trades[-1][0] > trade_mono and len(tmp_t) < 2_000:
                    tmp_t.append(st.trades.pop())
                    if len(st.trade_ts_ms) > len(st.trades):
                        tmp_m.append(st.trade_ts_ms.pop())
                    else:
                        tmp_m.append(None)
                st.trades.append((trade_mono, buy_v, sell_v))
                st.trade_ts_ms.append(ev_ms)
                while tmp_t:
                    st.trades.append(tmp_t.pop())
                    st.trade_ts_ms.append(tmp_m.pop())
            st.trade_usd_samples.append(usd)
            st.last_price = price
            st.last_trade_mono = max(st.last_trade_mono, trade_mono)
            st.last_mono = now
            self._touch(now)
        return True

    def _on_book_ticker(self, data: dict) -> bool:
        st = self._sym(str(data.get("s") or ""))
        if st is None:
            return False
        try:
            bid = float(data.get("b") or 0.0)
            ask = float(data.get("a") or 0.0)
            bid_sz = float(data.get("B") or 0.0)
            ask_sz = float(data.get("A") or 0.0)
        except (TypeError, ValueError):
            return False
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            return False
        with self._lock:
            now = time.monotonic()
            st.best_bid, st.best_ask = bid, ask
            st.best_bid_sz, st.best_ask_sz = bid_sz, ask_sz
            st.last_price = (bid + ask) / 2.0
            st.last_book_mono = now
            st.last_mono = now
            self._touch(now)
        return True

    def _on_depth(self, data: dict, sym: str | None) -> bool:
        # Partial book snapshot/diff: keys may be "b"/"a" (futures) or
        # "bids"/"asks" (spot-style). Symbol resolved from the stream name.
        st = self._states.get(str(sym)) if sym else None
        if st is None:
            return False
        bids = data.get("b") or data.get("bids") or []
        asks = data.get("a") or data.get("asks") or []
        if not bids or not asks:
            return False
        try:
            bid_p, bid_sz = float(bids[0][0]), float(bids[0][1])
            ask_p, ask_sz = float(asks[0][0]), float(asks[0][1])
            bid_usd = sum(float(p) * float(q) for p, q in bids[:20])
            ask_usd = sum(float(p) * float(q) for p, q in asks[:20])
        except (TypeError, ValueError, IndexError):
            return False
        ev_ms = _opt_ts_ms(data.get("T") or data.get("E"))
        with self._lock:
            now = time.monotonic()
            # L1 OFI (Cont et al.): size deltas attributed by price movement.
            d = 0.0
            if st.prev_bid is not None:
                pb, pbs = st.prev_bid
                if bid_p > pb:
                    d += bid_sz
                elif bid_p == pb:
                    d += bid_sz - pbs
                else:
                    d += -pbs
            if st.prev_ask is not None:
                pa, pas = st.prev_ask
                if ask_p < pa:
                    d += ask_sz
                elif ask_p == pa:
                    d += ask_sz - pas
                else:
                    d += -pas
            st.prev_bid, st.prev_ask = (bid_p, bid_sz), (ask_p, ask_sz)
            st.ofi_cum += d
            st.ofi_points.append((now, st.ofi_cum))
            st.ofi_ts_ms.append(ev_ms)
            tot = bid_usd + ask_usd
            st.depth_imb = (bid_usd - ask_usd) / tot if tot > 0 else 0.0
            l1 = bid_sz + ask_sz
            st.queue_imb = bid_sz / l1 if l1 > 0 else 0.5
            st.last_depth_mono = now
            st.last_mono = now
            self._touch(now)
        return True

    def _on_force_order(self, data: dict) -> bool:
        order = data.get("o") if isinstance(data.get("o"), dict) else {}
        st = self._sym(str(order.get("s") or data.get("s") or ""))
        if st is None:
            return False
        try:
            price = float(order.get("ap") or order.get("p") or 0.0)
            qty = float(order.get("q") or order.get("l") or order.get("z") or 0.0)
        except (TypeError, ValueError):
            return False
        if price <= 0.0 or qty <= 0.0:
            return False
        side = str(order.get("S") or "").upper()
        ev_ms = _opt_ts_ms(order.get("T") or data.get("E"))
        with self._lock:
            now = time.monotonic()
            st.liqs.append((now, side, price * qty))
            st.liq_ts_ms.append(ev_ms)
            st.last_liq_mono = now
            st.last_mono = now
            self._touch(now)
        return True

    def _on_kline(self, data: dict, k: dict) -> bool:
        st = self._sym(str(k.get("s") or data.get("s") or ""))
        if st is None:
            return False
        try:
            bar = {
                "ts_ms": int(k.get("t") or 0),
                "open": float(k.get("o") or 0.0),
                "high": float(k.get("h") or 0.0),
                "low": float(k.get("l") or 0.0),
                "close": float(k.get("c") or 0.0),
                "volume": float(k.get("v") or 0.0),
                "quote_volume": float(k.get("q") or 0.0),
                "taker_buy_base": float(k.get("V") or 0.0),
                "taker_buy_quote": float(k.get("Q") or 0.0),
            }
        except (TypeError, ValueError):
            return False
        if bar["ts_ms"] <= 0 or bar["close"] <= 0.0:
            return False
        closed_bar: dict | None = None
        with self._lock:
            now = time.monotonic()
            if bool(k.get("x")):
                # Skip duplicate closed bars (the same bar can arrive via both the
                # WS kline stream and the REST fallback poller).
                ts_val = bar["ts_ms"]
                if any(int(b["ts_ms"]) == ts_val for b in st.closed):
                    st.last_price = bar["close"]
                    st.last_kline_mono = now
                    st.last_mono = now
                    self._touch(now)
                    return True
                if not st.closed or ts_val > int(st.closed[-1]["ts_ms"]):
                    self._enrich_bar_locked(st, bar, now)
                    st.closed.append(bar)
                    closed_bar = dict(bar)
                elif (
                    len(st.closed) < (st.closed.maxlen or 240)
                    or ts_val > int(st.closed[0]["ts_ms"])
                ):
                    # Backfilled bar missed during an outage: insert chronologically.
                    self._enrich_bar_locked(st, bar, now)
                    items = list(st.closed)
                    items.append(bar)
                    items.sort(key=lambda b: int(b["ts_ms"]))
                    st.closed.clear()
                    st.closed.extend(items[-(st.closed.maxlen or 240) :])
                    closed_bar = dict(bar)
            else:
                st.cur_bar = bar
            st.last_price = bar["close"]
            st.last_kline_mono = now
            st.last_mono = now
            self._touch(now)
        if closed_bar is not None and self._on_bar_close is not None:
            try:
                self._on_bar_close(st.symbol, closed_bar)
            except Exception:  # noqa: BLE001
                pass
        return True

    def _enrich_bar_locked(self, st: _SymState, bar: dict, now_mono: float) -> None:
        """Attach the minute's CVD/OFI/liquidation aggregates to a closing bar."""
        start_ms = int(bar["ts_ms"])
        end_ms = start_ms + 60_000
        wall_now_ms = int(time.time() * 1000)

        def _eff_ms(t_mono: float, explicit_ms: int | None) -> int:
            if explicit_ms is not None:
                return explicit_ms
            return wall_now_ms - int(round((now_mono - t_mono) * 1000.0))

        buy = sell = big_buy = big_sell = 0.0
        thresh = self._big_trade_threshold_locked(st)
        has_trade_ts = len(st.trade_ts_ms) == len(st.trades)
        for idx in range(len(st.trades) - 1, -1, -1):
            t_mono, b, s = st.trades[idx]
            ev = st.trade_ts_ms[idx] if has_trade_ts else None
            ev_ms = _eff_ms(t_mono, ev)
            if ev_ms >= end_ms:
                continue  # belongs to a later bar
            if ev_ms < start_ms:
                if ev is None or ev_ms < start_ms - 5_000:
                    break
                continue
            buy += b
            sell += s
            usd = b + s
            if usd >= thresh > 0.0:
                big_buy += b
                big_sell += s

        has_ofi_ts = len(st.ofi_ts_ms) == len(st.ofi_points)
        ofi_before: float | None = None
        ofi_first_in: float | None = None
        ofi_last_in: float | None = None
        for idx, (t_mono, cum) in enumerate(st.ofi_points):
            ev = st.ofi_ts_ms[idx] if has_ofi_ts else None
            ev_ms = _eff_ms(t_mono, ev)
            if ev_ms < start_ms:
                ofi_before = cum
            elif ev_ms < end_ms:
                if ofi_first_in is None:
                    ofi_first_in = cum
                ofi_last_in = cum
        ofi_start = ofi_before if ofi_before is not None else ofi_first_in
        ofi_val = (
            ofi_last_in - ofi_start
            if (ofi_start is not None and ofi_last_in is not None)
            else 0.0
        )

        has_liq_ts = len(st.liq_ts_ms) == len(st.liqs)
        liq_buy = liq_sell = 0.0
        for idx, (t_mono, side, usd) in enumerate(st.liqs):
            ev = st.liq_ts_ms[idx] if has_liq_ts else None
            ev_ms = _eff_ms(t_mono, ev)
            if start_ms <= ev_ms < end_ms:
                if side == "BUY":
                    liq_buy += usd
                else:
                    liq_sell += usd

        if not self._enable_heavy_streams and len(st.trades) == 0:
            cvd_val = 2.0 * float(bar.get("taker_buy_quote") or 0.0) - float(
                bar.get("quote_volume") or 0.0
            )
            bar["cvd_usd"] = round(cvd_val, 2)
        else:
            bar["cvd_usd"] = round(buy - sell, 2)
        bar["big_buy_usd"] = round(big_buy, 2)
        bar["big_sell_usd"] = round(big_sell, 2)
        bar["ofi"] = round(ofi_val, 4)
        bar["liq_buy_usd"] = round(liq_buy, 2)
        bar["liq_sell_usd"] = round(liq_sell, 2)
        bar["start_ms"] = start_ms
        bar["end_ms"] = end_ms

    def _big_trade_threshold_locked(self, st: _SymState) -> float:
        samples = sorted(st.trade_usd_samples)
        if len(samples) < 40:
            return 0.0
        idx = int(len(samples) * 0.90)
        return samples[min(idx, len(samples) - 1)]

    def _snapshot_locked(
        self, st: _SymState, now: float, max_age_sec: float = 10.0
    ) -> MicroSnapshot:
        def _cvd(window: float) -> tuple[float, float, float, int]:
            buy = sell = 0.0
            n = 0
            for t_mono, b, s in reversed(st.trades):
                if now - t_mono > window:
                    break
                buy += b
                sell += s
                n += 1
            return buy - sell, buy, sell, n

        cvd1, _, _, _ = _cvd(_CVD_WINDOWS[0])
        cvd5, _, _, _ = _cvd(_CVD_WINDOWS[1])
        cvd60, b60, s60, n60 = _cvd(_CVD_WINDOWS[2])
        thresh = self._big_trade_threshold_locked(st)
        big_net = 0.0
        if thresh > 0.0:
            for t_mono, b, s in reversed(st.trades):
                if now - t_mono > 60.0:
                    break
                if b + s >= thresh:
                    big_net += b - s

        depth_fresh = (
            st.last_depth_mono > 0.0 and (now - st.last_depth_mono) <= max_age_sec
        )
        ofi60 = 0.0
        if depth_fresh:
            for t_mono, cum in st.ofi_points:
                if now - t_mono <= _OFI_WINDOW:
                    ofi60 = st.ofi_cum - cum
                    break

        liq_buy = liq_sell = 0.0
        for t_mono, side, usd in st.liqs:
            if now - t_mono <= _LIQ_WINDOW:
                if side == "BUY":
                    liq_buy += usd
                else:
                    liq_sell += usd

        spread_bps = 0.0
        micro_dev = 0.0
        book_fresh = (
            st.last_book_mono > 0.0 and (now - st.last_book_mono) <= max_age_sec
        )
        if book_fresh and st.best_bid > 0.0 and st.best_ask >= st.best_bid:
            mid = (st.best_bid + st.best_ask) / 2.0
            spread_bps = (st.best_ask - st.best_bid) / mid * 10_000.0
            w = st.best_bid_sz + st.best_ask_sz
            if w > 0.0 and mid > 0.0:
                micro = (
                    st.best_bid * st.best_ask_sz + st.best_ask * st.best_bid_sz
                ) / w
                micro_dev = (micro - mid) / mid * 10_000.0

        closes = [b["close"] for b in st.closed]
        ema_f = _ema(closes[-30:], 7) if closes else 0.0
        ema_s = _ema(closes[-60:], 25) if closes else 0.0
        trend = 0
        if ema_f > 0.0 and ema_s > 0.0:
            trend = 1 if ema_f > ema_s else -1

        return MicroSnapshot(
            symbol=st.symbol,
            ts_ms=int(time.time() * 1000),
            price=st.last_price,
            spread_bps=round(spread_bps, 3),
            microprice_dev_bps=round(micro_dev, 3),
            cvd_usd_1s=round(cvd1, 2),
            cvd_usd_5s=round(cvd5, 2),
            cvd_usd_60s=round(cvd60, 2),
            big_net_usd_60s=round(big_net, 2),
            trade_count_60s=n60,
            ofi_60s=round(ofi60, 4),
            depth_imbalance=round(st.depth_imb, 4) if depth_fresh else 0.0,
            queue_imbalance=round(st.queue_imb, 4) if depth_fresh else 0.0,
            liq_buy_usd_300s=round(liq_buy, 2),
            liq_sell_usd_300s=round(liq_sell, 2),
            ema_fast_1m=round(ema_f, 4),
            ema_slow_1m=round(ema_s, 2),
            ema_trend_1m=trend,
            bars_closed=len(closes),
        )

    def _touch(self, now: float) -> None:
        self._last_msg_mono = now
        self._msg_count += 1

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if not self._symbols or self.is_running():
            return
        stop_ev = threading.Event()
        self._stop_event = stop_ev
        t = threading.Thread(
            target=self._thread_main,
            args=(stop_ev,),
            name="quant-micro-feed",
            daemon=True,
        )
        self._thread = t
        t.start()
        if self._rest_fallback:
            wd = threading.Thread(
                target=self._rest_watchdog,
                args=(stop_ev,),
                name="quant-micro-rest-wd",
                daemon=True,
            )
            self._wd_thread = wd
            wd.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._rest_stop.set()
        t = self._thread
        wd = self._wd_thread
        rt = self._rest_thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        if wd is not None and wd.is_alive():
            wd.join(timeout=3.0)
        if rt is not None and rt.is_alive():
            rt.join(timeout=3.0)
        self._thread = None
        self._wd_thread = None
        self._rest_thread = None
        with self._lock:
            self._rest_started = False
            self._connected = False

    @property
    def rest_active(self) -> bool:
        with self._lock:
            return self._rest_started

    # -------------------------------------------------------- REST fallback
    #
    # Some networks only relay the order-book WebSocket streams and silently
    # starve aggTrade / kline. The watchdog below starts a REST poller after a
    # grace period so CVD and 1m bars keep flowing regardless.

    def _make_rest_exchange(self):  # noqa: ANN202 - ccxt type is optional
        import ccxt  # local import: only needed when the fallback kicks in

        params: dict[str, object] = {
            "enableRateLimit": True,
            "timeout": 15000,
            "options": {"defaultType": "future"},
        }
        if self._proxy:
            params["proxies"] = {"http": self._proxy, "https": self._proxy}
        return ccxt.binance(params)

    def _rest_watchdog(self, stop_ev: threading.Event | None = None) -> None:
        ev = stop_ev or self._stop_event
        # Give the WS streams a grace period before concluding they are starved.
        if ev.wait(60.0):
            return
        while not ev.is_set():
            try:
                with self._lock:
                    already = self._rest_started
                if not already:
                    connected = self.is_connected()
                    stats = self.stream_health()
                    agg = stats.get("aggTrade")
                    kline = stats.get("kline")
                    if self._enable_heavy_streams:
                        starved = (
                            (not connected)
                            or agg is None
                            or agg["age_sec"] > 60.0
                            or kline is None
                            or kline["age_sec"] > 60.0
                        )
                    else:
                        starved = (
                            (not connected)
                            or kline is None
                            or kline["age_sec"] > 75.0
                        )
                    if starved:
                        self._start_rest_polling(ev)
            except Exception:  # noqa: BLE001
                pass
            if ev.wait(30.0):
                break

    def _start_rest_polling(self, stop_ev: threading.Event | None = None) -> None:
        ev = stop_ev or self._stop_event
        with self._lock:
            if self._rest_started or ev.is_set():
                return
            self._rest_started = True
            rest_stop = threading.Event()
            self._rest_stop = rest_stop
            t = threading.Thread(
                target=self._rest_main,
                args=(ev, rest_stop),
                name="quant-micro-rest",
                daemon=True,
            )
            self._rest_thread = t
        t.start()

    def _rest_main(
        self,
        stop_ev: threading.Event | None = None,
        rest_stop: threading.Event | None = None,
    ) -> None:
        ev = stop_ev or self._stop_event
        r_ev = rest_stop or self._rest_stop
        try:
            ex = self._rest_exchange or self._make_rest_exchange()
        except Exception:  # noqa: BLE001
            with self._lock:
                if self._rest_stop is r_ev:
                    self._rest_started = False
            return
        try:
            while not r_ev.is_set() and not ev.is_set():
                try:
                    if self._enable_heavy_streams:
                        for sym in self._symbols:
                            market = sym.replace("/", "").upper()
                            self._poll_rest_trades(ex, sym, market)
                    now = time.monotonic()
                    if now - self._rest_last_kline_poll >= 15.0:
                        self._rest_last_kline_poll = now
                        for sym in self._symbols:
                            market = sym.replace("/", "").upper()
                            self._poll_rest_klines(ex, sym, market)
                except Exception:  # noqa: BLE001
                    pass
                r_ev.wait(2.0)
        finally:
            with self._lock:
                if self._rest_stop is r_ev:
                    self._rest_started = False

    def _poll_rest_trades(self, ex: object, sym: str, market: str) -> None:
        rows = ex.fapiPublicGetAggTrades({"symbol": market, "limit": 100}) or []
        last = self._rest_last_trade_id.get(sym, 0)
        new_max = last
        for r in rows:
            try:
                tid = int(r.get("a") or 0)
            except (TypeError, ValueError):
                continue
            if tid <= last:
                continue
            self._note_stream("restTrades")
            payload: dict[str, object] = {
                "s": market,
                "p": r.get("p"),
                "q": r.get("q"),
                "m": r.get("m"),
                "a": tid,
            }
            if r.get("T") is not None:
                payload["T"] = r.get("T")
            self._on_agg_trade(payload)
            new_max = max(new_max, tid)
        self._rest_last_trade_id[sym] = new_max

    def _poll_rest_klines(self, ex: object, sym: str, market: str) -> None:
        rows = ex.fapiPublicGetKlines(
            {"symbol": market, "interval": "1m", "limit": 60}
        ) or []
        parsed: list[tuple[int, int, list]] = []
        for r in rows:
            try:
                ts = int(r[0])
                close_time = int(r[6]) if len(r) > 6 and r[6] is not None else 0
            except (TypeError, ValueError, IndexError):
                continue
            if ts > 0:
                parsed.append((ts, close_time, r))
        if not parsed:
            return
        parsed.sort(key=lambda item: item[0])
        latest_open_ts = parsed[-1][0]
        now_ms = int(time.time() * 1000)
        cur_min = now_ms // 60_000 * 60_000
        last_ts = self._rest_last_bar_ts.get(sym, 0)
        for ts, close_time, r in parsed:
            # Exchange-clock closure check: if multiple bars were returned, the
            # latest open bar is the currently forming bar on Binance; for single-
            # row responses fall back to Binance's close_time (or local minute).
            if len(parsed) > 1:
                if ts >= latest_open_ts:
                    continue
            elif close_time > 0:
                if now_ms <= close_time:
                    continue
            elif ts >= cur_min:
                continue
            if ts <= last_ts:
                continue  # already ingested via REST
            k = {
                "s": market,
                "t": ts,
                "o": r[1],
                "h": r[2],
                "l": r[3],
                "c": r[4],
                "v": r[5],
                "q": r[7],
                "V": r[9],
                "Q": r[10],
                "x": True,
            }
            self._note_stream("restKlines")
            self._on_kline({"s": market}, k)
            last_ts = max(last_ts, ts)
        self._rest_last_bar_ts[sym] = last_ts

    def _thread_main(self, stop_ev: threading.Event | None = None) -> None:
        ev = stop_ev or self._stop_event
        try:
            asyncio.run(self._run_loop(ev))
        except Exception:  # noqa: BLE001
            with self._lock:
                self._connected = False

    async def _consume_url(
        self,
        session: aiohttp.ClientSession,
        url: str,
        ev: threading.Event,
        *,
        is_primary: bool,
        reset_book: bool,
    ) -> None:
        backoff = 1.0
        while not ev.is_set():
            try:
                async with session.ws_connect(
                    url, proxy=self._proxy, heartbeat=20.0
                ) as ws:
                    with self._lock:
                        if is_primary:
                            self._connected = True
                        if reset_book:
                            for st in self._states.values():
                                st.prev_bid = None
                                st.prev_ask = None
                    backoff = 1.0
                    while not ev.is_set():
                        try:
                            msg = await ws.receive(timeout=1.0)
                        except TimeoutError:
                            continue
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                parsed = json.loads(msg.data)
                            except ValueError:
                                continue
                            if isinstance(parsed, dict):
                                self.ingest_message(parsed)
                        elif msg.type in (
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.ERROR,
                        ):
                            break
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "MicroStructureFeed WS reconnect (%s): %s",
                    url.split("?")[0],
                    exc,
                )
            finally:
                with self._lock:
                    if is_primary:
                        self._connected = False
                    if reset_book:
                        for st in self._states.values():
                            st.prev_bid = None
                            st.prev_ask = None
            if ev.is_set():
                break
            end_t = time.monotonic() + backoff
            while not ev.is_set() and time.monotonic() < end_t:
                await asyncio.sleep(0.2)
            backoff = min(30.0, backoff * 2.0)

    async def _run_loop(self, stop_ev: threading.Event | None = None) -> None:
        ev = stop_ev or self._stop_event
        timeout = aiohttp.ClientTimeout(total=15.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = [
                self._consume_url(
                    session,
                    self._url,
                    ev,
                    is_primary=True,
                    reset_book=self._public_url is None,
                )
            ]
            if self._public_url:
                tasks.append(
                    self._consume_url(
                        session,
                        self._public_url,
                        ev,
                        is_primary=False,
                        reset_book=True,
                    )
                )
            await asyncio.gather(*tasks)


def is_sane_snapshot(snap: MicroSnapshot) -> bool:
    """Cheap sanity gate used before persisting/labeling a snapshot."""
    return (
        snap.price > 0.0
        and math.isfinite(snap.cvd_usd_60s)
        and math.isfinite(snap.ofi_60s)
    )
