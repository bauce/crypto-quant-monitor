"""Real-time Binance USDT-M Futures WebSocket ticker feed with REST fallback safety."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass

import aiohttp


@dataclass(frozen=True)
class WsTickerData:
    symbol: str
    price: float
    change_24h_pct: float
    high_24h: float
    low_24h: float
    quote_volume_24h: float
    updated_mono: float


class BinanceWebSocketFeed:
    """Sub-second Binance USDT-M combined `@ticker` WebSocket consumer."""

    _BASE_URL = "wss://fstream.binance.com/stream?streams="

    def __init__(self, symbols: list[str], proxy: str | None = None) -> None:
        self._symbols = list(symbols)
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._stream_to_sym: dict[str, str] = {
            s.replace("/", "").upper(): s for s in self._symbols
        }
        streams = "/".join(f"{s.replace('/', '').lower()}@ticker" for s in self._symbols)
        self._url = f"{self._BASE_URL}{streams}"

        self._lock = threading.Lock()
        self._ticks: dict[str, WsTickerData] = {}
        self._connected: bool = False
        self._last_msg_mono: float = 0.0
        self._msg_count: int = 0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return self._url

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

    def is_fresh(self, max_age_sec: float = 5.0) -> bool:
        now = time.monotonic()
        with self._lock:
            if not self._connected or self._last_msg_mono <= 0.0:
                return False
            if (now - self._last_msg_mono) > max_age_sec:
                return False
            return len(self._ticks) >= min(4, len(self._symbols))

    def get_latest_tickers(self) -> dict[str, WsTickerData]:
        with self._lock:
            return dict(self._ticks)

    def ingest_message(self, payload: dict[str, object]) -> bool:
        """Parse a Binance combined-stream or raw 24h `@ticker` payload."""
        raw_data = payload.get("data")
        data = raw_data if isinstance(raw_data, dict) else payload
        market_sym = str(data.get("s") or "").upper()
        sym = self._stream_to_sym.get(market_sym)
        if sym is None:
            return False

        try:
            price = float(data.get("c") or 0.0)
            if price <= 0.0:
                return False
            chg = float(data.get("P") or 0.0)
            hi = float(data.get("h") or price)
            lo = float(data.get("l") or price)
            qvol = float(data.get("q") or 0.0)
        except (TypeError, ValueError):
            return False

        now = time.monotonic()
        tick = WsTickerData(
            symbol=sym,
            price=price,
            change_24h_pct=round(chg, 2),
            high_24h=hi if hi > 0 else price,
            low_24h=lo if lo > 0 else price,
            quote_volume_24h=round(qvol, 0),
            updated_mono=now,
        )
        with self._lock:
            self._ticks[sym] = tick
            self._last_msg_mono = now
            self._msg_count += 1
        return True

    def start(self) -> None:
        if not self._symbols or self.is_running():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._thread_main, name="quant-ws-feed", daemon=True)
        self._thread = t
        t.start()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._thread = None
        with self._lock:
            self._connected = False

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run_loop())
        except Exception:  # noqa: BLE001
            with self._lock:
                self._connected = False

    async def _run_loop(self) -> None:
        backoff = 1.0
        timeout = aiohttp.ClientTimeout(total=15.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while not self._stop_event.is_set():
                try:
                    async with session.ws_connect(
                        self._url, proxy=self._proxy, heartbeat=20.0
                    ) as ws:
                        with self._lock:
                            self._connected = True
                        backoff = 1.0
                        while not self._stop_event.is_set():
                            try:
                                msg = await ws.receive(timeout=1.0)
                            except TimeoutError:
                                continue
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    parsed = json.loads(msg.data)
                                    if isinstance(parsed, dict):
                                        self.ingest_message(parsed)
                                except ValueError:
                                    pass
                            elif msg.type in (
                                aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.CLOSE,
                                aiohttp.WSMsgType.ERROR,
                            ):
                                break
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    with self._lock:
                        self._connected = False

                if self._stop_event.is_set():
                    break
                # Responsive sleep during reconnect backoff
                end_t = time.monotonic() + backoff
                while not self._stop_event.is_set() and time.monotonic() < end_t:
                    await asyncio.sleep(0.2)
                backoff = min(30.0, backoff * 2.0)
