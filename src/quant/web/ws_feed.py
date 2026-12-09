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
    """Binance USDT-M combined `@ticker` + `@markPrice` (3s) WebSocket consumer."""

    _BASE_URL = "wss://fstream.binance.com/market/stream?streams="

    def __init__(self, symbols: list[str], proxy: str | None = None) -> None:
        self._symbols = list(symbols)
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._stream_to_sym: dict[str, str] = {
            s.replace("/", "").upper(): s for s in self._symbols
        }
        ticker_streams = [f"{s.replace('/', '').lower()}@ticker" for s in self._symbols]
        mark_streams = [f"{s.replace('/', '').lower()}@markPrice" for s in self._symbols]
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
        self._lifecycle_lock = threading.Lock()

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
        with self._lifecycle_lock:
            t = self._thread
            ev = self._stop_event
        return t is not None and t.is_alive() and not ev.is_set()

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
        with self._lifecycle_lock:
            if not self._symbols:
                return
            t = self._thread
            ev = self._stop_event
            if t is not None and t.is_alive() and not ev.is_set():
                return
            stop_ev = threading.Event()
            self._stop_event = stop_ev
            new_t = threading.Thread(
                target=self._thread_main,
                args=(stop_ev,),
                name="quant-ws-feed",
                daemon=True,
            )
            self._thread = new_t
            new_t.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_event.set()
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self._connected = False

    def _thread_main(self, stop_event: threading.Event | None = None) -> None:
        ev = stop_event or self._stop_event
        try:
            asyncio.run(self._run_loop(ev))
        except Exception:  # noqa: BLE001
            with self._lock:
                if self._stop_event is ev:
                    self._connected = False

    async def _run_loop(self, stop_event: threading.Event | None = None) -> None:
        ev = stop_event or self._stop_event
        backoff = 1.0
        timeout = aiohttp.ClientTimeout(total=15.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while not ev.is_set():
                try:
                    async with session.ws_connect(
                        self._url, proxy=self._proxy, heartbeat=20.0
                    ) as ws:
                        with self._lock:
                            if self._stop_event is ev:
                                self._connected = True
                        backoff = 1.0
                        while not ev.is_set():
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
                        if self._stop_event is ev:
                            self._connected = False

                if ev.is_set():
                    break
                end_t = time.monotonic() + backoff
                while not ev.is_set() and time.monotonic() < end_t:
                    await asyncio.sleep(0.2)
                backoff = min(30.0, backoff * 2.0)


class BinanceUserDataStream:
    """Binance USDT-M Futures User Data Stream (`ACCOUNT_UPDATE` & `ORDER_TRADE_UPDATE`)."""

    _MAINNET_WS = "wss://fstream.binance.com/private/ws/"
    _TESTNET_WS = "wss://stream.binancefuture.com/private/ws/"
    _DEMO_WS = "wss://fstream.binancefuture.com/private/ws/"

    _STABLE_FEE_ASSETS = frozenset(
        {"", "USDT", "USDC", "FDUSD", "BUSD", "TUSD", "USDE", "USD", "BFUSD", "BNFCR", "LDUSDT"}
    )

    def __init__(
        self,
        exchange: object,
        *,
        sandbox: bool = True,
        proxy: str | None = None,
        on_account_event: Callable[[], None] | None = None,
        on_order_fill: Callable[[dict[str, object]], None] | None = None,
        on_liquidation_event: Callable[[dict[str, object]], None] | None = None,
        on_reconnect: Callable[[], None] | None = None,
        exchange_lock: threading.Lock | None = None,
        asset_price_lookup: Callable[[str], float] | None = None,
    ) -> None:
        self._exchange = exchange
        self._sandbox = sandbox
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._on_account_event = on_account_event
        self._on_order_fill = on_order_fill
        self._on_liquidation_event = on_liquidation_event
        self._on_reconnect = on_reconnect
        self._exchange_lock = exchange_lock
        self._asset_price_lookup = asset_price_lookup

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._connected: bool = False
        self._listen_key: str = ""
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._order_acc: dict[str, dict[str, float]] = {}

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
        if "/" in clean:
            return clean
        for quote in ("USDT", "USDC", "FDUSD", "BUSD"):
            if clean.endswith(quote) and len(clean) > len(quote):
                return f"{clean[: -len(quote)]}/{quote}"
        return clean

    def _normalize_fee_usdt(
        self, raw_fee: float, fee_asset: str, norm_symbol: str, trade_price: float
    ) -> float:
        if raw_fee <= 0.0:
            return 0.0
        ccy = fee_asset.strip().upper()
        if ccy in self._STABLE_FEE_ASSETS:
            return raw_fee
        base_asset = norm_symbol.split("/")[0] if "/" in norm_symbol else ""
        if ccy == base_asset and trade_price > 0.0:
            return raw_fee * trade_price
        if self._asset_price_lookup is not None:
            try:
                px = float(self._asset_price_lookup(ccy) or 0.0)
                if px > 0.0:
                    return raw_fee * px
            except Exception:  # noqa: BLE001
                pass
        return 0.0

    def is_running(self) -> bool:
        with self._lifecycle_lock:
            t = self._thread
            ev = self._stop_event
        return t is not None and t.is_alive() and not ev.is_set()

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def _emit_liquidation(
        self,
        ev_type: str,
        symbols: list[str],
        detail: str,
        extra: dict[str, object] | None = None,
    ) -> None:
        if self._on_liquidation_event is None:
            return
        payload: dict[str, object] = {
            "event_type": ev_type,
            "symbol": symbols[0] if symbols else "",
            "symbols": symbols,
            "detail": detail,
        }
        if extra:
            payload.update(extra)
        try:
            self._on_liquidation_event(payload)
        except Exception:  # noqa: BLE001
            pass

    def ingest_event(self, payload: dict[str, object]) -> str | None:
        """Process a parsed Binance Futures user-data JSON payload."""
        raw_data = payload.get("data")
        data = raw_data if isinstance(raw_data, dict) else payload
        ev = str(data.get("e") or "")
        if ev == "MARGIN_CALL":
            raw_pos = data.get("p")
            syms: list[str] = []
            if isinstance(raw_pos, list):
                for item in raw_pos:
                    if isinstance(item, dict) and item.get("s"):
                        syms.append(self._normalize_symbol(str(item["s"])))
            self._emit_liquidation(
                "margin_call",
                syms,
                f"Binance MARGIN_CALL 追保预警 ({', '.join(syms) or '全仓'})",
            )
            if self._on_account_event is not None:
                try:
                    self._on_account_event()
                except Exception:  # noqa: BLE001
                    pass
            return "MARGIN_CALL"

        if ev == "ACCOUNT_UPDATE":
            acct_obj = data.get("a")
            if isinstance(acct_obj, dict):
                reason = str(acct_obj.get("m") or "").strip().upper()
                if reason in ("LIQUIDATION", "ADL"):
                    raw_pos = acct_obj.get("P")
                    syms = []
                    if isinstance(raw_pos, list):
                        for item in raw_pos:
                            if isinstance(item, dict) and item.get("s"):
                                syms.append(self._normalize_symbol(str(item["s"])))
                    self._emit_liquidation(
                        reason.lower(),
                        syms,
                        f"交易所触发 {reason} 强平/自动减仓事件 ({', '.join(syms) or '全仓'})",
                    )
            if self._on_account_event is not None:
                try:
                    self._on_account_event()
                except Exception:  # noqa: BLE001
                    pass
            return "ACCOUNT_UPDATE"

        if ev == "ORDER_TRADE_UPDATE":
            raw_o = data.get("o")
            if isinstance(raw_o, dict):
                status = str(raw_o.get("X") or "").upper()
                exec_type = str(raw_o.get("x") or "").upper()
                oid = str(raw_o.get("i") or "")
                sym_norm = self._normalize_symbol(str(raw_o.get("s") or ""))
                o_type = str(raw_o.get("o") or "").upper()
                ot_type = str(raw_o.get("ot") or "").upper()
                cid = str(raw_o.get("c") or "").lower()
                is_adl = ("ADL" in (o_type, ot_type)) or cid.startswith("adl_autoclose")
                is_liq = (not is_adl) and (
                    ("LIQUIDATION" in (o_type, ot_type)) or cid.startswith("autoclose-")
                )
                if is_liq or is_adl:
                    ev_kind = "adl" if is_adl else "liquidation"
                    side_ev = str(raw_o.get("S") or "").upper()
                    qty_ev = raw_o.get("z") or raw_o.get("l") or raw_o.get("q") or 0
                    px_ev = raw_o.get("ap") or raw_o.get("L") or raw_o.get("p") or 0
                    rp_ev = raw_o.get("rp") or 0
                    self._emit_liquidation(
                        ev_kind,
                        [sym_norm] if sym_norm else [],
                        (
                            f"{sym_norm} 触发交易所 {ev_kind.upper()} 强平/减仓 "
                            f"({side_ev} qty={qty_ev} px={px_ev} rp={rp_ev})"
                        ),
                        extra={
                            "side": side_ev,
                            "qty": qty_ev,
                            "price": px_ev,
                            "realized_pnl": rp_ev,
                        },
                    )
                is_trade = (exec_type == "TRADE") or (exec_type == "" and status == "FILLED")

                emit_fill = False
                filled_qty = 0.0
                avg_price = 0.0
                fee_usdt = 0.0
                rp_val: float | None = None
                is_maker_val = bool(raw_o.get("m", False))

                if is_trade and status in ("PARTIALLY_FILLED", "FILLED"):
                    try:
                        filled_qty = float(raw_o.get("z") or raw_o.get("l") or 0.0)
                        avg_price = float(raw_o.get("ap") or raw_o.get("L") or 0.0)
                        trade_px = float(raw_o.get("L") or raw_o.get("ap") or 0.0)
                        raw_fee = float(raw_o.get("n") or 0.0)
                        fee_asset = str(raw_o.get("N") or "USDT")
                        fee_usdt_inc = self._normalize_fee_usdt(
                            raw_fee, fee_asset, sym_norm, trade_px
                        )
                        rp_inc = float(raw_o.get("rp") or 0.0)
                    except (TypeError, ValueError):
                        filled_qty = 0.0
                        avg_price = 0.0
                        fee_usdt_inc = 0.0
                        rp_inc = 0.0

                    with self._lock:
                        if oid:
                            acc = self._order_acc.get(oid)
                            if acc is None:
                                if len(self._order_acc) >= 1000:
                                    oldest = next(iter(self._order_acc))
                                    self._order_acc.pop(oldest, None)
                                acc = {"fee_usdt": 0.0, "rp": 0.0, "is_maker": 0.0}
                                self._order_acc[oid] = acc
                            acc["fee_usdt"] += fee_usdt_inc
                            acc["rp"] += rp_inc
                            if raw_o.get("m") is not None:
                                acc["is_maker"] = 1.0 if raw_o.get("m") else 0.0
                            if status == "FILLED":
                                popped = self._order_acc.pop(oid, acc)
                                fee_usdt = popped["fee_usdt"]
                                rp_sum = popped["rp"]
                                rp_val = rp_sum if abs(rp_sum) > 1e-12 else None
                                is_maker_val = bool(popped.get("is_maker", 0.0)) or is_maker_val
                                emit_fill = True
                        elif status == "FILLED":
                            fee_usdt = fee_usdt_inc
                            rp_val = rp_inc if abs(rp_inc) > 1e-12 else None
                            emit_fill = True
                elif status in ("CANCELED", "EXPIRED") and oid:
                    with self._lock:
                        popped = self._order_acc.pop(oid, None)
                    if popped is not None:
                        try:
                            filled_qty = float(raw_o.get("z") or 0.0)
                            avg_price = float(raw_o.get("ap") or raw_o.get("L") or 0.0)
                        except (TypeError, ValueError):
                            filled_qty = 0.0
                            avg_price = 0.0
                        fee_usdt = popped["fee_usdt"]
                        rp_sum = popped["rp"]
                        rp_val = rp_sum if abs(rp_sum) > 1e-12 else None
                        is_maker_val = bool(popped.get("is_maker", 0.0)) or is_maker_val
                        emit_fill = filled_qty > 0.0 and avg_price > 0.0

                if (
                    emit_fill
                    and filled_qty > 0.0
                    and avg_price > 0.0
                    and self._on_order_fill is not None
                ):
                    side_raw = str(raw_o.get("S") or "BUY").upper()
                    fill_ev: dict[str, object] = {
                        "symbol": sym_norm,
                        "side": "SELL" if side_raw == "SELL" else "BUY",
                        "order_id": oid,
                        "avg_price": avg_price,
                        "filled_qty": filled_qty,
                        "fee_usdt": fee_usdt,
                        "is_maker": is_maker_val,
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
        with self._lifecycle_lock:
            t = self._thread
            ev = self._stop_event
            if t is not None and t.is_alive() and not ev.is_set():
                return
            stop_ev = threading.Event()
            self._stop_event = stop_ev
            new_t = threading.Thread(
                target=self._thread_main,
                args=(stop_ev,),
                name="quant-user-ws",
                daemon=True,
            )
            self._thread = new_t
            new_t.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_event.set()
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self._connected = False

    def _obtain_listen_key(self) -> str:
        fn = getattr(self._exchange, "fapiPrivatePostListenKey", None)
        if not callable(fn):
            return ""
        if self._exchange_lock is not None:
            with self._exchange_lock:
                res = fn()
        else:
            res = fn()
        if isinstance(res, dict):
            return str(res.get("listenKey") or "")
        return ""

    def _keepalive_listen_key(self) -> bool:
        fn = getattr(self._exchange, "fapiPrivatePutListenKey", None)
        if not callable(fn):
            return False
        try:
            if self._exchange_lock is not None:
                with self._exchange_lock:
                    fn()
            else:
                fn()
            return True
        except Exception:  # noqa: BLE001
            return False

    def _thread_main(self, stop_event: threading.Event | None = None) -> None:
        ev = stop_event or self._stop_event
        try:
            asyncio.run(self._run_loop(ev))
        except Exception:  # noqa: BLE001
            with self._lock:
                if self._stop_event is ev:
                    self._connected = False

    async def _run_loop(self, stop_event: threading.Event | None = None) -> None:
        ev = stop_event or self._stop_event
        backoff = 2.0
        timeout = aiohttp.ClientTimeout(total=15.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while not ev.is_set():
                # Re-resolve every attempt: the exchange client may have been
                # (re)built for a different environment since the last one.
                base = self.resolve_ws_base(self._exchange, self._sandbox)
                expired_reconnect = False
                try:
                    listen_key = await asyncio.to_thread(self._obtain_listen_key)
                    if not listen_key:
                        raise RuntimeError("listenKey unavailable")
                    with self._lock:
                        self._listen_key = listen_key
                    url = f"{base}{listen_key}"
                    next_keepalive = time.monotonic() + 1500.0
                    ka_fails = 0
                    async with session.ws_connect(
                        url, proxy=self._proxy, heartbeat=20.0
                    ) as ws:
                        with self._lock:
                            if self._stop_event is ev:
                                self._connected = True
                        # Events fired while the socket was down are gone forever:
                        # force the owner to resync positions/orders from REST.
                        if self._on_reconnect is not None:
                            try:
                                self._on_reconnect()
                            except Exception:  # noqa: BLE001
                                pass
                        backoff = 2.0
                        while not ev.is_set():
                            if time.monotonic() >= next_keepalive:
                                ok = await asyncio.to_thread(self._keepalive_listen_key)
                                if ok:
                                    next_keepalive = time.monotonic() + 1500.0
                                    ka_fails = 0
                                else:
                                    ka_fails += 1
                                    if ka_fails >= 3:
                                        break
                                    next_keepalive = time.monotonic() + 30.0
                            try:
                                msg = await ws.receive(timeout=1.0)
                            except TimeoutError:
                                continue
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    parsed = json.loads(msg.data)
                                    if isinstance(parsed, dict):
                                        ev_name = self.ingest_event(parsed)
                                        if ev_name == "listenKeyExpired":
                                            expired_reconnect = True
                                            break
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
                        if self._stop_event is ev:
                            self._connected = False

                if ev.is_set():
                    break
                if expired_reconnect:
                    backoff = 2.0
                    await asyncio.sleep(0.2)
                    continue
                end_t = time.monotonic() + backoff
                while not ev.is_set() and time.monotonic() < end_t:
                    await asyncio.sleep(0.25)
                backoff = min(30.0, backoff * 2.0)
