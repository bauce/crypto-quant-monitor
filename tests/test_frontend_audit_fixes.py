"""Regression tests for all P0/P1/P2 frontend audit fixes."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quant.web.server import _is_basic_auth_valid, create_app
from quant.web.state import DashboardState

STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "quant" / "web" / "static"
INDEX_HTML = STATIC_DIR / "index.html"
APP_JS = STATIC_DIR / "app.js"
STYLES_CSS = STATIC_DIR / "styles.css"
SW_JS = STATIC_DIR / "service-worker.js"

HAS_NODE = shutil.which("node") is not None


def _run_node(script: str) -> str:
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node script failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


@pytest.mark.skipif(not HAS_NODE, reason="node binary not available")
def test_js_files_pass_node_syntax_check() -> None:
    for path in (APP_JS, SW_JS):
        proc = subprocess.run(
            ["node", "--check", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{path.name} syntax error:\n{proc.stderr}"


def test_asset_cache_busters_and_sw_version_aligned() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    sw = SW_JS.read_text(encoding="utf-8")

    assert "/static/styles.css?v=18" in html
    assert "/static/app.js?v=40" in html
    assert 'CACHE_NAME = "quant-monitor-shell-v13"' in sw
    assert 'cache: "reload"' in sw
    assert 'data-tab="radar"' in html
    assert 'id="settings-tab-radar"' in html
    assert 'id="radar-guard-section"' in html
    assert 'data-tab="debug"' in html
    assert 'id="settings-tab-debug"' in html
    assert 'id="btn-reset-debug-key"' in html
    for removed in (
        'id="leverage"',
        'id="strategies-list"',
        'id="logs-body"',
        'id="attribution-table"',
        'id="exposure-drift-section"',
        'data-tab="strategies"',
        'data-tab="params"',
    ):
        assert removed not in html, f"Removed UI element still present: {removed}"
    api_tab_pos = html.index('id="settings-tab-api"')
    reset_pos = html.index('id="btn-reset-all"')
    radar_pos = html.index('id="radar-guard-section"')
    assert api_tab_pos < reset_pos < radar_pos


def test_no_inline_event_handlers_in_html_or_js_templates() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    inline_attr_re = re.compile(
        r"\bon(?:click|input|change|focus|blur|keydown|pointerdown|pointercancel|"
        r"mouseenter|mousemove|mouseleave)\s*="
    )
    assert not inline_attr_re.search(html), "index.html still has inline event handler attributes"
    assert not inline_attr_re.search(js), "app.js still has inline event handler attributes"


def test_css_responsive_bounds_and_readonly_exemptions() -> None:
    css = STYLES_CSS.read_text(encoding="utf-8")

    # P2 #61: two-col-grid uses minmax(0, ...) and open-orders header wraps.
    assert "grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);" in css
    assert re.search(
        r"@media \(max-width: 980px\)\s*\{\s*\.two-col-grid\s*\{\s*"
        r"grid-template-columns:\s*minmax\(0,\s*1fr\);",
        css,
    )
    assert "#open-orders-panel .card-header" in css
    assert "flex-wrap: wrap;" in css

    # P1 #42: 768px media query must NOT set overflow: visible on .balances-wrap/.logs-wrap.
    m_768 = re.search(
        r"@media \(max-width: 768px\)\s*\{(.*?)@media \(max-width: 640px\)",
        css,
        flags=re.S,
    )
    assert m_768 is not None
    block_768 = m_768.group(1)
    assert "overflow: visible;" not in block_768

    # overflow: visible moved into 640px media query.
    m_640 = re.search(
        r"@media \(max-width: 640px\)\s*\{(.*?)\.range-pills\s*\{",
        css,
        flags=re.S,
    )
    assert m_640 is not None
    assert "overflow: visible;" in m_640.group(1)

    # P1 #38 & #39: readonly disables [data-op] and exempts tooltip close / pinned tooltip.
    assert "body.readonly [data-op]" in css
    assert "body.readonly #log-tooltip.tooltip-pinned" in css
    assert "body.readonly #log-tooltip .tooltip-close" in css


def test_auth_modal_supports_username_and_static_routes_work() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="auth-username"' in html
    assert 'id="auth-password"' in html

    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    app = create_app(state)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/service-worker.js").status_code == 200


@pytest.mark.skipif(not HAS_NODE, reason="node binary not available")
def test_utf8_basic_auth_roundtrip_with_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHBOARD_USER", "trader_α")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "密码🔑!@#")

    header = _run_node(
        f"""
        const fs = require("fs");
        const vm = require("vm");
        const code = fs.readFileSync({json.dumps(str(APP_JS))}, "utf8");
        const reFn = /function _encodeBasicAuth\\(user, pw\\) \\{{[\\s\\S]*?\\n\\}}/;
        const fnMatch = code.match(reFn);
        if (!fnMatch) throw new Error("missing _encodeBasicAuth");
        const ctx = {{ TextEncoder, btoa }};
        vm.runInNewContext(fnMatch[0], ctx);
        console.log(ctx._encodeBasicAuth("trader_α", "密码🔑!@#"));
        """
    )
    assert header.startswith("Basic ")
    assert _is_basic_auth_valid(header) is True


@pytest.mark.skipif(not HAS_NODE, reason="node binary not available")
def test_app_js_dom_xss_auth_ws_alloc_and_fetch_behaviors() -> None:
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const assert = require("assert");

    function makeEl(id, tag = "div") {{
      const listeners = {{}};
      const el = {{
        id,
        tagName: tag.toUpperCase(),
        value: "",
        textContent: "",
        innerHTML: "",
        disabled: false,
        checked: false,
        style: {{}},
        dataset: {{}},
        className: "",
        classList: {{
          _set: new Set(),
          add(...c) {{ c.forEach((x) => this._set.add(x)); }},
          remove(...c) {{ c.forEach((x) => this._set.delete(x)); }},
          toggle(c, force) {{
            if (force === undefined) {{
              if (this._set.has(c)) {{ this._set.delete(c); return false; }}
              this._set.add(c); return true;
            }}
            if (force) this._set.add(c); else this._set.delete(c);
            return !!force;
          }},
          contains(c) {{ return this._set.has(c); }},
        }},
        addEventListener(type, fn, opts) {{
          (listeners[type] = listeners[type] || []).push({{ fn, capture: !!opts }});
        }},
        removeEventListener(type, fn) {{
          listeners[type] = (listeners[type] || []).filter((x) => x.fn !== fn);
        }},
        dispatchEvent(evt) {{
          evt.target = evt.target || el;
          evt.preventDefault = evt.preventDefault || (() => {{
            evt.defaultPrevented = true;
          }});
          evt.stopPropagation = evt.stopPropagation || (() => {{
            evt.stopped = true;
          }});
          evt.stopImmediatePropagation = evt.stopImmediatePropagation || (() => {{
            evt.stoppedImmediate = true;
          }});
          for (const h of (listeners[evt.type] || [])) h.fn(evt);
        }},
        closest(sel) {{
          const s = String(sel || "");
          if (s.includes("#auth-modal") && id.startsWith("auth-")) {{
            return getEl("auth-modal");
          }}
          if (s.includes("button") && (tag === "button" || id.startsWith("btn-"))) return el;
          if (s.includes("input") && (tag === "input" || id.startsWith("auth-"))) return el;
          return null;
        }},
        contains() {{ return false; }},
        focus() {{}},
        blur() {{}},
        setAttribute() {{}},
        removeAttribute() {{}},
        scrollIntoView() {{}},
        querySelector() {{ return makeEl("sub"); }},
        querySelectorAll() {{ return []; }},
      }};
      return el;
    }}

    const elements = new Map();
    function getEl(id) {{
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    }}
    [
      "mode-badge", "updated-at", "masked-key-display", "btn-testnet-order",
      "error-banner", "maker-rate-badge", "kpi-equity", "kpi-total-ret",
      "kpi-strategy-pnl", "kpi-strategy-sub", "kpi-daily-pnl", "kpi-daily-pct",
      "kpi-leader", "kpi-fees", "equity-chart", "equity-meta", "balances-meta",
      "bal-col-free", "bal-col-used", "bal-col-upnl", "balances-body",
      "positions-panel", "positions-meta", "reconcile-badge", "btn-reconcile",
      "positions-body", "open-orders-panel", "open-orders-meta",
      "open-orders-body", "orphan-scan-btn", "orphan-scan-meta",
      "market-breadth", "markets-body", "alloc-total-summary",
      "strategy-filter-bar", "strategies-list", "logs-body", "log-tooltip",
      "attribution-body", "btn-auth", "btn-toggle-settings", "settings-panel",
      "btn-refresh", "btn-start-all", "btn-start-agg", "btn-stop-all",
      "btn-flat-rest", "btn-reset-all", "strategy-manage-list", "strategy-manage-count",
      "api-form", "btn-connect", "btn-disconnect",
      "auth-modal", "auth-username", "auth-password", "auth-submit",
      "auth-cancel", "auth-error", "risk-form", "db-form",
    ].forEach((id) => getEl(id));

    const docListeners = {{}};
    const document = {{
      hidden: false,
      body: makeEl("body", "body"),
      getElementById: getEl,
      querySelector(sel) {{
        if (sel === ".settings-tabs") return getEl("_settings_tabs");
        if (sel === ".range-pills") return getEl("_range_pills");
        return null;
      }},
      querySelectorAll(sel) {{
        if (sel === "[data-op]") return [getEl("orphan-scan-btn")];
        return [];
      }},
      addEventListener(type, fn, capture) {{
        (docListeners[type] = docListeners[type] || []).push({{ fn, capture: !!capture }});
      }},
      removeEventListener(type, fn) {{
        docListeners[type] = (docListeners[type] || []).filter((x) => x.fn !== fn);
      }},
      dispatch(type, evt) {{
        evt.type = type;
        evt.preventDefault = evt.preventDefault || (() => {{
          evt.defaultPrevented = true;
        }});
        evt.stopPropagation = evt.stopPropagation || (() => {{
          evt.stopped = true;
        }});
        evt.stopImmediatePropagation = evt.stopImmediatePropagation || (() => {{
          evt.stoppedImmediate = true;
        }});
        for (const h of [...(docListeners[type] || [])]) h.fn(evt);
      }},
    }};

    const wsInstances = [];
    class MockWebSocket {{
      constructor(url) {{
        this.url = url;
        this.readyState = MockWebSocket.CONNECTING;
        this.closed = false;
        wsInstances.push(this);
      }}
      close() {{
        this.closed = true;
        this.readyState = MockWebSocket.CLOSED;
      }}
    }}
    MockWebSocket.CONNECTING = 0;
    MockWebSocket.OPEN = 1;
    MockWebSocket.CLOSED = 3;

    const fetchCalls = [];
    let nextStatusResp = {{
      ok: true,
      status: 200,
      json: async () => ({{ auth_enabled: false, warning: "PUBLIC_BIND_WARN" }}),
    }};
    let snapshotCount = 0;
    let resolveFirstSnapshot = null;

    async function mockFetch(url, opts) {{
      fetchCalls.push({{ url, opts }});
      if (url === "/api/status") return nextStatusResp;
      if (url === "/api/snapshot") {{
        snapshotCount += 1;
        if (snapshotCount === 1) {{
          return await new Promise((r) => {{ resolveFirstSnapshot = r; }});
        }}
        return {{
          ok: true,
          status: 200,
          json: async () => ({{
            connection: {{ mode: "demo", exchange_id: "binance", sandbox: true }},
            pnl: {{ total_equity: 10000, max_drawdown_pct: null }},
            balances: null,
            markets: [{{
              symbol: "BTC/USDT",
              price: null,
              tech_signal: "<85分不动",
              tech_detail: "a'b\\"c<d>",
            }}],
            strategies: null,
            logs: [],
            equity_curve: [],
          }}),
        }};
      }}
      if (url.startsWith("/api/history/equity")) {{
        return {{
          ok: true,
          status: 200,
          json: async () => [
            {{ timestamp: "t1", equity: 100 }},
            {{ timestamp: "t2", equity: 101 }},
          ],
        }};
      }}
      if (url.startsWith("/api/analytics/strategies")) {{
        return {{ ok: true, status: 200, json: async () => [] }};
      }}
      return {{ ok: true, status: 200, json: async () => ({{ ok: true }}) }};
    }}

    const timers = new Map();
    let timerSeq = 1;
    const windowObj = {{
      fetch: mockFetch,
      innerWidth: 1280,
      innerHeight: 800,
      scrollTo() {{}},
      addEventListener() {{}},
    }};

    const sandbox = {{
      window: windowObj,
      fetch: (...args) => windowObj.fetch(...args),
      document,
      navigator: {{}},
      location: {{ protocol: "http:", host: "127.0.0.1:8000" }},
      WebSocket: MockWebSocket,
      TextEncoder,
      btoa,
      console,
      setTimeout(fn, ms) {{
        const id = timerSeq++;
        timers.set(id, {{ fn, ms, interval: false }});
        return id;
      }},
      clearTimeout(id) {{ timers.delete(id); }},
      setInterval(fn, ms) {{
        const id = timerSeq++;
        timers.set(id, {{ fn, ms, interval: true }});
        return id;
      }},
      clearInterval(id) {{ timers.delete(id); }},
      confirm: () => true,
      alert: () => {{}},
    }};
    windowObj.window = windowObj;

    const code = fs.readFileSync({json.dumps(str(APP_JS))}, "utf8");
    const ctx = vm.createContext(sandbox);
    vm.runInContext(code, ctx);

    (async () => {{
      // 1. P1 #37: escHtml escapes single quotes & HTML metacharacters
      assert.strictEqual(
        sandbox.escHtml("<85分不动'\\"&>"),
        "&lt;85分不动&#39;&quot;&amp;&gt;"
      );

      // 2. P1 #40: Fail-closed before /api/status resolves, then surface warning
      assert.strictEqual(sandbox._isLocked(), true);
      assert.strictEqual(getEl("orphan-scan-btn").disabled, true);
      await new Promise((r) => setImmediate(r));
      assert.strictEqual(sandbox._isLocked(), false);
      assert.strictEqual(getEl("orphan-scan-btn").disabled, false);
      assert.strictEqual(getEl("error-banner").textContent, "PUBLIC_BIND_WARN");
      assert.strictEqual(getEl("error-banner").classList.contains("hidden"), false);

      // 2b. If /api/status fails, must fail closed and block keydown on non-view-only
      nextStatusResp = {{ ok: false, status: 500, json: async () => ({{}}) }};
      await sandbox._loadAuthStatus();
      assert.strictEqual(sandbox._isLocked(), true);
      assert.strictEqual(getEl("orphan-scan-btn").disabled, true);
      const blockedKeyEvt = {{ key: "ArrowRight", target: getEl("btn-start-all") }};
      document.dispatch("keydown", blockedKeyEvt);
      assert.strictEqual(blockedKeyEvt.defaultPrevented, true);
      const allowedKeyEvt = {{ key: "Enter", target: getEl("btn-refresh") }};
      document.dispatch("keydown", allowedKeyEvt);
      assert.notStrictEqual(allowedKeyEvt.defaultPrevented, true);

      // Restore unlocked auth for remaining tests
      nextStatusResp = {{
        ok: true,
        status: 200,
        json: async () => ({{ auth_enabled: false, warning: "PUBLIC_BIND_WARN" }}),
      }};
      await sandbox._loadAuthStatus();

      // 3. P1 #41: pendingFetch queues second fetchSnapshot while first is in flight
      const p2 = sandbox.fetchSnapshot();
      resolveFirstSnapshot({{
        ok: true,
        status: 200,
        json: async () => ({{
          connection: {{ mode: "demo", exchange_id: "binance", sandbox: true }},
          pnl: {{ total_equity: 10000, max_drawdown_pct: null }},
          balances: null,
          markets: [{{
            symbol: "BTC/USDT",
            price: null,
            tech_signal: "<85分不动",
            tech_detail: "a'b",
          }}],
          strategies: [{{
            id: "s<1>",
            name: "Strat'1",
            symbol: "BTC/USDT",
            status: "paused",
            signal_summary: "<85分不动",
            position_summary: "flat",
            trades_count: 1,
          }}],
          logs: [],
          equity_curve: [],
        }}),
      }});
      await p2;
      assert.strictEqual(snapshotCount, 2);
      assert.strictEqual(getEl("error-banner").textContent, "PUBLIC_BIND_WARN");
      assert.ok(getEl("markets-body").innerHTML.includes("&lt;85分不动"));
      assert.ok(!getEl("markets-body").innerHTML.includes("<85分不动"));
      assert.ok(!getEl("markets-body").innerHTML.includes("NaN"));

      // 4. P0 #13: startAllocEdit + pointerup clears edit lock & WS does not freeze
      sandbox.startAllocEdit("slider:s1");
      assert.strictEqual(vm.runInContext("isEditingAlloc", ctx), true);
      document.dispatch("pointerup", {{}});
      for (const [id, t] of [...timers.entries()]) {{
        if (!t.interval) {{ timers.delete(id); t.fn(); }}
      }}
      assert.strictEqual(vm.runInContext("isEditingAlloc", ctx), false);

      sandbox.startAllocEdit("slider:s1");
      const ws1 = wsInstances[0];
      ws1.readyState = MockWebSocket.OPEN;
      ws1.onopen();
      ws1.onmessage({{
        data: JSON.stringify({{
          connection: {{ mode: "demo", exchange_id: "binance", sandbox: true }},
          pnl: {{ total_equity: 12345, max_drawdown_pct: 1.5 }},
          balances: [],
          markets: [],
          strategies: [{{
            id: "s1",
            name: "S1",
            symbol: "BTC/USDT",
            status: "paused",
            signal_summary: "<85分不动",
          }}],
          logs: [],
          equity_curve: [],
        }}),
      }});
      assert.strictEqual(getEl("kpi-equity").textContent, "$12,345.00");
      sandbox.endAllocEdit("slider:s1");

      // 5. P0 #14: hide -> show -> stale ws1.onclose must not start fallback poll
      document.hidden = true;
      document.dispatch("visibilitychange", {{}});
      document.hidden = false;
      document.dispatch("visibilitychange", {{}});
      const ws2 = wsInstances[1];
      assert.ok(ws2 && ws2 !== ws1);
      ws1.onclose();
      const activeIntervals = [...timers.values()].filter((t) => t.interval);
      assert.strictEqual(activeIntervals.length, 0);

      // 6. P2 #61: historical chart range fetch
      await sandbox.setEquityRange("24h");
      const histCount = fetchCalls.filter(
        (c) => c.url.startsWith("/api/history/equity")
      ).length;
      assert.strictEqual(histCount, 1);

      // 7. P2 #61: auth modal handles empty submit & Escape
      const modalPromise = sandbox._openAuthModal(false);
      getEl("auth-password").value = "";
      getEl("auth-submit").dispatchEvent({{ type: "click" }});
      assert.strictEqual(getEl("auth-modal").classList.contains("hidden"), false);
      assert.strictEqual(getEl("auth-error").classList.contains("hidden"), false);
      document.dispatch("keydown", {{ key: "Escape", target: getEl("auth-password") }});
      const resModal = await modalPromise;
      assert.strictEqual(resModal, null);

      console.log("ALL_JS_TESTS_OK");
    }})().catch((err) => {{
      console.error(err);
      process.exit(1);
    }});
    """
    out = _run_node(script)
    assert "ALL_JS_TESTS_OK" in out


@pytest.mark.skipif(not HAS_NODE, reason="node binary not available")
def test_service_worker_rejects_error_caching_and_falls_back_offline() -> None:
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const assert = require("assert");

    const listeners = {{}};
    const cacheStore = new Map();
    const fakeCache = {{
      async put(k, v) {{ cacheStore.set(typeof k === "string" ? k : k.url, v); }},
    }};

    class FakeResponse {{
      constructor(body, init = {{}}) {{
        this.body = body;
        this.status = init.status ?? 200;
        this.ok = this.status >= 200 && this.status < 300;
        this.type = init.type ?? "basic";
        this.headers = init.headers ?? {{}};
      }}
      clone() {{
        return new FakeResponse(this.body, {{
          status: this.status,
          type: this.type,
          headers: this.headers,
        }});
      }}
    }}

    class FakeRequest {{
      constructor(url, opts = {{}}) {{ this.url = url; this.opts = opts; }}
    }}

    let nextFetch = async () => new FakeResponse("ok", {{ status: 200 }});
    const sandbox = {{
      URL,
      Response: FakeResponse,
      Request: FakeRequest,
      fetch: (...args) => nextFetch(...args),
      caches: {{
        async open() {{ return fakeCache; }},
        async keys() {{ return ["quant-monitor-shell-v7", "quant-monitor-shell-v8"]; }},
        async delete(k) {{ return k !== "quant-monitor-shell-v8"; }},
        async match(k) {{ return cacheStore.get(typeof k === "string" ? k : k.url); }},
      }},
      self: {{
        location: {{ origin: "http://127.0.0.1:8000" }},
        skipWaiting: async () => {{}},
        clients: {{ claim: async () => {{}} }},
        addEventListener(type, fn) {{ listeners[type] = fn; }},
      }},
    }};

    const swCode = fs.readFileSync({json.dumps(str(SW_JS))}, "utf8");
    vm.runInNewContext(swCode, sandbox);

    (async () => {{
      // 1. Cross-origin request must not call event.respondWith
      let responded = false;
      listeners.fetch({{
        request: {{ method: "GET", url: "https://evil.example.com/a.js", mode: "cors" }},
        respondWith() {{ responded = true; }},
      }});
      assert.strictEqual(responded, false);

      // 2. API traffic must not call event.respondWith
      listeners.fetch({{
        request: {{
          method: "GET",
          url: "http://127.0.0.1:8000/api/snapshot",
          mode: "cors",
        }},
        respondWith() {{ responded = true; }},
      }});
      assert.strictEqual(responded, false);

      // 3. Successful navigate caches "/"
      let respPromise;
      nextFetch = async () => new FakeResponse("<html>ok</html>", {{ status: 200, type: "basic" }});
      listeners.fetch({{
        request: {{ method: "GET", url: "http://127.0.0.1:8000/", mode: "navigate" }},
        respondWith(p) {{ respPromise = p; }},
      }});
      const rOk = await respPromise;
      assert.strictEqual(rOk.status, 200);
      assert.ok(cacheStore.has("/"));

      // 4. 502 navigate must NOT poison "/" and must return cached "/"
      nextFetch = async () => new FakeResponse("Bad Gateway", {{ status: 502, type: "basic" }});
      listeners.fetch({{
        request: {{ method: "GET", url: "http://127.0.0.1:8000/", mode: "navigate" }},
        respondWith(p) {{ respPromise = p; }},
      }});
      const rFallback = await respPromise;
      assert.strictEqual(rFallback.status, 200);
      assert.strictEqual(rFallback.body, "<html>ok</html>");
      assert.strictEqual(cacheStore.get("/").status, 200);

      // 5. Offline miss returns 503 Response instead of undefined
      cacheStore.clear();
      nextFetch = async () => {{ throw new Error("offline"); }};
      listeners.fetch({{
        request: {{
          method: "GET",
          url: "http://127.0.0.1:8000/static/app.js?v=35",
          mode: "no-cors",
        }},
        respondWith(p) {{ respPromise = p; }},
      }});
      const rMiss = await respPromise;
      assert.ok(rMiss instanceof FakeResponse);
      assert.strictEqual(rMiss.status, 503);

      console.log("SW_TESTS_OK");
    }})().catch((err) => {{
      console.error(err);
      process.exit(1);
    }});
    """
    out = _run_node(script)
    assert "SW_TESTS_OK" in out
