"""Real-time Binance USDT-M Futures public & user-data WebSocket streams."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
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
    """Sub-second Binance USDT-M combined `@ticker` + `@markPrice@1s` WebSocket consumer."""

    _BASE_URL = "wss://fstream.binance.com/stream?streams="

    def __init__(self, symbols: list[str], proxy: str | None = None) -> None:
        self._symbols = list(symbols)
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._stream_to_sym: dict[str, str] = {
            s.replace("/", "").upper(): s for s in self._symbols
        }
        ticker_streams = [f"{s.replace('/', '').lower()}@ticker" for s in self._symbols]
        mark_streams = [f"{s.replace('/', '').lower()}@markPrice@1s" for s in self._symbols]
        self._url = f"{self._BASE_URL}{'/'.join(ticker_streams + mark_streams)}"

        self._lock = threading.Lock()
        self._ticks: dict[str, WsTickerData] = {}
        self._symbol_updated_mono: dict[str, float] = {}
        self._funding_rates_pct: dict[str, float] = {}
        self._mark_prices: dict[str, float] = {}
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

    def is_fresh(
        self, max_age_sec: float = 5.0, symbol: str | None = None
    ) -> bool:
        """Per-symbol freshness: a symbol's ticker must itself be recent.

        With symbol set, returns whether THAT symbol's last ticker push is within
        max_age_sec. Without symbol, the feed is fresh only when enough INDIVIDUAL
        symbols are fresh (a few live coins no longer mask stale/dead coins)."""
        now = time.monotonic()
        with self._lock:
            if symbol is not None:
                last = self._symbol_updated_mono.get(symbol, 0.0)
                return last > 0.0 and (now - last) <= max_age_sec
            if not self._connected or self._last_msg_mono <= 0.0:
                return False
            if (now - self._last_msg_mono) > max_age_sec:
                return False
            fresh_syms = sum(
                1
                for updated in self._symbol_updated_mono.values()
                if (now - updated) <= max_age_sec
            )
            return fresh_syms >= min(4, len(self._symbols))

    def get_latest_tickers(
        self, max_age_sec: float | None = 5.0
    ) -> dict[str, WsTickerData]:
        """Return tickers; by default only per-symbol-fresh ones (stale coins are
        excluded so they cannot drive trading/display decisions)."""
        now = time.monotonic()
        with self._lock:
            if max_age_sec is None:
                return dict(self._ticks)
            return {
                s: t
                for s, t in self._ticks.items()
                if (now - self._symbol_updated_mono.get(s, 0.0)) <= max_age_sec
            }

    def get_latest_funding_rates(self) -> dict[str, float]:
        with self._lock:
            return dict(self._funding_rates_pct)

    def ingest_message(self, payload: dict[str, object]) -> bool:
        """Parse a Binance combined-stream `@ticker` or `@markPrice` payload."""
        raw_data = payload.get("data")
        data = raw_data if isinstance(raw_data, dict) else payload
        market_sym = str(data.get("s") or "").upper()
        sym = self._stream_to_sym.get(market_sym)
        if sym is None:
            return False

        event_type = str(data.get("e") or "")
        now = time.monotonic()
        if event_type == "markPriceUpdate":
            try:
                mark_p = float(data.get("p") or 0.0)
                rate = float(data.get("r")) if data.get("r") is not None else None
            except (TypeError, ValueError):
                return False
            with self._lock:
                if mark_p > 0.0:
                    self._mark_prices[sym] = mark_p
                if rate is not None:
                    self._funding_rates_pct[sym] = round(rate * 100.0, 4)
                self._last_msg_mono = now
                self._msg_count += 1
            return True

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
            # Per-symbol freshness: only real @ticker pushes mark the coin fresh.
            self._symbol_updated_mono[sym] = now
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
                end_t = time.monotonic() + backoff
                while not self._stop_event.is_set() and time.monotonic() < end_t:
                    await asyncio.sleep(0.2)
                backoff = min(30.0, backoff * 2.0)


class BinanceUserDataStream:
    """Binance USDT-M Futures User Data Stream (`ACCOUNT_UPDATE` & `ORDER_TRADE_UPDATE`)."""

    _MAINNET_WS = "wss://fstream.binance.com/ws/"
    _TESTNET_WS = "wss://stream.binancefuture.com/ws/"
    _DEMO_WS = "wss://fstream.binancefuture.com/ws/"

    def __init__(
        self,
        exchange: object,
        *,
        sandbox: bool = True,
        proxy: str | None = None,
        on_account_event: Callable[[], None] | None = None,
        on_order_fill: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self._exchange = exchange
        self._sandbox = sandbox
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._on_account_event = on_account_event
        self._on_order_fill = on_order_fill

        self._lock = threading.Lock()
        self._connected: bool = False
        self._listen_key: str = ""
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def resolve_ws_base(cls, exchange: object, sandbox: bool = True) -> str:
        """Derive the user-data WS host from the REST client's own endpoints.

        Guarantees the listenKey environment (mainnet / testnet / demo-trading)
        and the WS connection environment always match, instead of a hardcoded
        testnet URL. Falls back to the legacy sandbox flag when the ccxt client
        exposes no usable urls."""
        api_hosts: list[str] = []
        try:
            urls = getattr(exchange, "urls", None)
            api = urls.get("api") if isinstance(urls, dict) else None
            if isinstance(api, dict):
                for key, val in api.items():
                    key_l = str(key).lower()
                    if "fapi" in key_l or "futures" in key_l:
                        api_hosts.append(str(val).lower())
        except Exception:  # noqa: BLE001
            api_hosts = []
        blob = " ".join(api_hosts)
        if "demo-fapi.binance.com" in blob:
            return cls._DEMO_WS
        if "fapi.binance.com" in blob:
            return cls._MAINNET_WS
        if "binancefuture.com" in blob or "testnet" in blob:
            return cls._TESTNET_WS
        return cls._TESTNET_WS if sandbox else cls._MAINNET_WS

    @staticmethod
    def _normalize_symbol(raw_sym: str) -> str:
        clean = raw_sym.strip().upper()
        if clean.endswith("USDT") and "/" not in clean and len(clean) > 4:
            return f"{clean[:-4]}/USDT"
        return clean

    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop_event.is_set()

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def ingest_event(self, payload: dict[str, object]) -> str | None:
        """Process a parsed Binance Futures user-data JSON payload."""
        ev = str(payload.get("e") or "")
        if ev == "ACCOUNT_UPDATE":
            if self._on_account_event is not None:
                try:
                    self._on_account_event()
                except Exception:  # noqa: BLE001
                    pass
            return "ACCOUNT_UPDATE"

        if ev == "ORDER_TRADE_UPDATE":
            raw_o = payload.get("o")
            if isinstance(raw_o, dict):
                status = str(raw_o.get("X") or "").upper()
                if status in ("FILLED", "PARTIALLY_FILLED"):
                    try:
                        filled_qty = float(raw_o.get("z") or raw_o.get("l") or 0.0)
                        avg_price = float(raw_o.get("ap") or raw_o.get("L") or 0.0)
                        fee_usdt = float(raw_o.get("n") or 0.0)
                        rp_val = (
                            float(raw_o["rp"])
                            if raw_o.get("rp") not in (None, "", "0", "0.00000000")
                            else None
                        )
                    except (TypeError, ValueError):
                        filled_qty = 0.0
                        avg_price = 0.0
                        fee_usdt = 0.0
                        rp_val = None

                    if filled_qty > 0.0 and avg_price > 0.0 and self._on_order_fill is not None:
                        side_raw = str(raw_o.get("S") or "BUY").upper()
                        fill_ev: dict[str, object] = {
                            "symbol": self._normalize_symbol(str(raw_o.get("s") or "")),
                            "side": "SELL" if side_raw == "SELL" else "BUY",
                            "order_id": str(raw_o.get("i") or ""),
                            "avg_price": avg_price,
                            "filled_qty": filled_qty,
                            "fee_usdt": fee_usdt,
                            "is_maker": bool(raw_o.get("m", False)),
                            "realized_pnl": rp_val,
                        }
                        try:
                            self._on_order_fill(fill_ev)
                        except Exception:  # noqa: BLE001
                            pass

            if self._on_account_event is not None:
                try:
                    self._on_account_event()
                except Exception:  # noqa: BLE001
                    pass
            return "ORDER_TRADE_UPDATE"

        if ev == "listenKeyExpired":
            with self._lock:
                self._listen_key = ""
            return "listenKeyExpired"
        return None

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._thread_main, name="quant-user-ws", daemon=True)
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

    def _obtain_listen_key(self) -> str:
        fn = getattr(self._exchange, "fapiPrivatePostListenKey", None)
        if not callable(fn):
            return ""
        res = fn()
        if isinstance(res, dict):
            return str(res.get("listenKey") or "")
        return ""

    def _keepalive_listen_key(self) -> None:
        fn = getattr(self._exchange, "fapiPrivatePutListenKey", None)
        if callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run_loop())
        except Exception:  # noqa: BLE001
            with self._lock:
                self._connected = False

    async def _run_loop(self) -> None:
        backoff = 2.0
        timeout = aiohttp.ClientTimeout(total=15.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while not self._stop_event.is_set():
                # Re-resolve every attempt: the exchange client may have been
                # (re)built for a different environment since the last one.
                base = self.resolve_ws_base(self._exchange, self._sandbox)
                try:
                    listen_key = self._obtain_listen_key()
                    if not listen_key:
                        raise RuntimeError("listenKey unavailable")
                    with self._lock:
                        self._listen_key = listen_key
                    url = f"{base}{listen_key}"
                    last_keepalive = time.monotonic()
                    async with session.ws_connect(
                        url, proxy=self._proxy, heartbeat=20.0
                    ) as ws:
                        with self._lock:
                            self._connected = True
                        backoff = 2.0
                        while not self._stop_event.is_set():
                            if (time.monotonic() - last_keepalive) >= 1500.0:
                                self._keepalive_listen_key()
                                last_keepalive = time.monotonic()
                            try:
                                msg = await ws.receive(timeout=1.0)
                            except TimeoutError:
                                continue
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    parsed = json.loads(msg.data)
                                    if isinstance(parsed, dict):
                                        self.ingest_event(parsed)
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
                end_t = time.monotonic() + backoff
                while not self._stop_event.is_set() and time.monotonic() < end_t:
                    await asyncio.sleep(0.25)
                backoff = min(30.0, backoff * 2.0)
