const POLL_INTERVAL_MS = 1000;
let pollTimer = null;
let snapshotWs = null;
let wsReconnectTimer = null;
let isFetching = false;
let pendingFetch = false;
let activeFetchPromise = null;
let isEditingAlloc = false;
const editingAllocKeys = new Set();
let latestAvailableCapital = 10000;
let latestStrategyMaxPct = {};
let latestStrategies = [];
let lastConn = null;
let lastPositionCount = 0;
let latestMarkets = [];
let latestLogs = [];
let tooltipPinned = false;
let activeMobileView = "overview";
let strategyFilter = "all";
let equityRange = "live";
let lastAnalyticsTs = 0;
let lastEquityHistoryTs = 0;

function _syncEditingAlloc() {
  isEditingAlloc = editingAllocKeys.size > 0;
}

function startAllocEdit(key = "default") {
  editingAllocKeys.add(String(key));
  _syncEditingAlloc();
}

function endAllocEdit(key = "default") {
  editingAllocKeys.delete(String(key));
  _syncEditingAlloc();
}

function clearAllocSliderEdits() {
  for (const k of Array.from(editingAllocKeys)) {
    if (k.startsWith("slider:") || k === "default") {
      editingAllocKeys.delete(k);
    }
  }
  _syncEditingAlloc();
}

// --- dashboard password auth (settings/mutations are gated server-side) ------
let _dashAuthUser = "admin";
let _dashAuthHeader = ""; // "Basic <b64>", in-memory for this session
let _authVerified = false; // set true once the password is confirmed good
let _authStatusLoaded = false; // fail-closed until /api/status succeeds
let _authStatusFailed = false;
window._authEnabled = false; // whether DASHBOARD_PASSWORD is configured server-side
window._statusWarning = ""; // optional public-bind warning from /api/status

function _encodeBasicAuth(user, pw) {
  const raw = `${user}:${pw}`;
  if (typeof TextEncoder !== "undefined") {
    const bytes = new TextEncoder().encode(raw);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 1) {
      bin += String.fromCharCode(bytes[i]);
    }
    return "Basic " + btoa(bin);
  }
  return "Basic " + btoa(unescape(encodeURIComponent(raw)));
}

async function _verifyAuthHeader(hdr) {
  try {
    const res = await window._rawFetch("/api/settings/database", {
      headers: { Authorization: hdr },
    });
    return res.status === 200;
  } catch (_e) {
    return false;
  }
}

function _openAuthModal(showError = false) {
  return new Promise((resolve) => {
    const modal = document.getElementById("auth-modal");
    const userInput = document.getElementById("auth-username");
    const input = document.getElementById("auth-password");
    const submit = document.getElementById("auth-submit");
    const cancel = document.getElementById("auth-cancel");
    const errEl = document.getElementById("auth-error");
    if (!modal || !input) {
      resolve(null);
      return;
    }
    modal.classList.remove("hidden");
    if (errEl) {
      errEl.textContent = "用户名或密码错误，请重试";
      errEl.classList.toggle("hidden", !showError);
    }
    if (userInput) userInput.value = _dashAuthUser || "admin";
    input.value = "";
    input.focus();

    const cleanup = () => {
      modal.classList.add("hidden");
      submit.removeEventListener("click", onSubmit);
      cancel.removeEventListener("click", onCancel);
      input.removeEventListener("keydown", onInputKey);
      if (userInput) userInput.removeEventListener("keydown", onUserKey);
      document.removeEventListener("keydown", onDocKey, true);
    };
    const onSubmit = () => {
      if (!input.value) {
        if (errEl) {
          errEl.textContent = "请输入面板密码";
          errEl.classList.remove("hidden");
        }
        input.focus();
        return;
      }
      const username = (userInput ? userInput.value.trim() : "") || "admin";
      const password = input.value;
      cleanup();
      resolve({ username, password });
    };
    const onCancel = () => {
      cleanup();
      resolve(null);
    };
    const onInputKey = (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        onSubmit();
      }
    };
    const onUserKey = (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if (input.value) {
          onSubmit();
        } else {
          input.focus();
        }
      }
    };
    const onDocKey = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onCancel();
      }
    };

    submit.addEventListener("click", onSubmit);
    cancel.addEventListener("click", onCancel);
    input.addEventListener("keydown", onInputKey);
    if (userInput) userInput.addEventListener("keydown", onUserKey);
    document.addEventListener("keydown", onDocKey, true);
  });
}

function _authFetch(url, options) {
  const opts = Object.assign({}, options || {});
  const applyHeader = () => {
    opts.headers = Object.assign({}, (options && options.headers) || {});
    if (_dashAuthHeader) opts.headers.Authorization = _dashAuthHeader;
  };
  applyHeader();
  return window._rawFetch(url, opts).then(async (res) => {
    if (res.status !== 401) return res;
    // If the user is not logged in, don't auto-prompt: the 登录 button is the
    // only entry point. Just surface the 401 (operation buttons are disabled
    // anyway, so this is a safety net).
    if (!_authVerified) return res;
    _dashAuthHeader = "";
    _authVerified = false;
    _applyAuthState();
    let creds = await _openAuthModal();
    while (creds && creds.password) {
      const user = (creds.username || "").trim() || "admin";
      _dashAuthUser = user;
      _dashAuthHeader = _encodeBasicAuth(user, creds.password);
      _authVerified = true;
      applyHeader();
      const retryRes = await window._rawFetch(url, opts);
      if (retryRes.status !== 401) {
        _applyAuthState();
        return retryRes;
      }
      _dashAuthHeader = "";
      _authVerified = false;
      _applyAuthState();
      creds = await _openAuthModal(true);
    }
    return res;
  });
}

if (!window._rawFetch) {
  window._rawFetch = window.fetch.bind(window);
  window.fetch = _authFetch;
}

function escHtml(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtLocalTime(tsMs, fallback, mode = "md") {
  const num = Number(tsMs || 0);
  if (!Number.isFinite(num) || num <= 0) {
    return escHtml(fallback || "--");
  }
  const d = new Date(num);
  if (Number.isNaN(d.getTime())) {
    return escHtml(fallback || "--");
  }
  const p2 = (v) => String(v).padStart(2, "0");
  const hms = `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  if (mode === "hms") return hms;
  const md = `${p2(d.getMonth() + 1)}-${p2(d.getDate())}`;
  if (mode === "full") return `${d.getFullYear()}-${md} ${hms}`;
  return `${md} ${hms}`;
}

function fmtUsd(val) {
  const n = Number(val);
  const safe = Number.isFinite(n) ? n : 0;
  return safe.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function fmtSigned(val, suffix = "") {
  const num = Number(val);
  const safe = Number.isFinite(num) ? num : 0;
  const sign = safe > 0 ? "+" : "";
  return `${sign}${safe.toFixed(2)}${suffix}`;
}

function fmtVolume(val) {
  const raw = Number(val);
  const v = Number.isFinite(raw) ? raw : 0;
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B <span class="unit">USDT</span>`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M <span class="unit">USDT</span>`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K <span class="unit">USDT</span>`;
  return `${v.toFixed(0)} <span class="unit">USDT</span>`;
}

const STABLE_ASSETS = new Set(["USDT", "USDC", "FDUSD", "TUSD", "BUSD", "USD"]);

function fmtCoinQty(val, asset) {
  const num = Number(val);
  const safeAsset = escHtml(asset);
  if (!Number.isFinite(num) || Math.abs(num) < 1e-8) {
    return `0 <span class="unit">${safeAsset}</span>`;
  }
  const maxFrac = STABLE_ASSETS.has(asset) ? 2 : Math.abs(num) >= 100 ? 2 : 4;
  const formatted = num.toLocaleString("en-US", {
    minimumFractionDigits: STABLE_ASSETS.has(asset) ? 2 : 0,
    maximumFractionDigits: maxFrac,
  });
  return `${formatted} <span class="unit">${safeAsset}</span>`;
}

let equityChartPoints = [];

function renderEquityChart(points) {
  const svg = document.getElementById("equity-chart");
  if (!svg) return;
  const safePts = Array.isArray(points) ? points : [];
  if (safePts.length < 2) {
    svg.innerHTML = "";
    equityChartPoints = [];
    return;
  }
  equityChartPoints = safePts;

  const w = 640;
  const h = 220;
  const padX = 12;
  const padY = 18;
  const vals = safePts.map((p) => {
    const n = Number(p && p.equity);
    return Number.isFinite(n) ? n : 0;
  });
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(maxV - minV, 1e-6);

  const coords = vals.map((v, idx) => {
    const x = padX + (idx / (vals.length - 1)) * (w - padX * 2);
    const y = h - padY - ((v - minV) / span) * (h - padY * 2);
    return [x, y];
  });

  const linePath = coords
    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
    .join(" ");
  const areaPath = `${linePath} L${coords[coords.length - 1][0].toFixed(1)},${h - padY} L${coords[0][0].toFixed(1)},${h - padY} Z`;

  const isUp = vals[vals.length - 1] >= vals[0];
  const stroke = isUp ? "#10b981" : "#f43f5e";
  const fill = isUp ? "rgba(16,185,129,0.14)" : "rgba(244,63,94,0.14)";

  svg.innerHTML = `
    <line x1="${padX}" y1="${padY}" x2="${w - padX}" y2="${padY}" stroke="#1e293b" stroke-dasharray="3 3" />
    <line x1="${padX}" y1="${h / 2}" x2="${w - padX}" y2="${h / 2}" stroke="#1e293b" stroke-dasharray="3 3" />
    <line x1="${padX}" y1="${h - padY}" x2="${w - padX}" y2="${h - padY}" stroke="#1e293b" />
    <path d="${areaPath}" fill="${fill}" />
    <path d="${linePath}" fill="none" stroke="${stroke}" stroke-width="2.2" />
    <text x="${padX + 4}" y="${padY + 12}" fill="#94a3b8" font-size="11">$${fmtUsd(maxV)}</text>
    <text x="${padX + 4}" y="${h - padY - 4}" fill="#94a3b8" font-size="11">$${fmtUsd(minV)}</text>
    <line id="eq-crosshair" x1="0" y1="${padY}" x2="0" y2="${h - padY}" stroke="#64748b" stroke-width="1" stroke-dasharray="3 3" opacity="0" />
    <circle id="eq-dot" r="4" fill="#e2e8f0" stroke="#0b0f17" stroke-width="1.5" opacity="0" />
    <rect x="${padX}" y="${padY}" width="${w - padX * 2}" height="${h - padY * 2}" fill="transparent" data-equity-hover="1" />
  `;
}

window.equityChartHover = function (event) {
  const svg = document.getElementById("equity-chart");
  const pts = equityChartPoints;
  if (!svg || !pts || pts.length < 2) return;
  const rect = svg.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const w = 640;
  const h = 220;
  const padX = 12;
  const padY = 18;
  const vx = ((event.clientX - rect.left) / rect.width) * w;
  const n = pts.length;
  let idx = Math.round(((vx - padX) / (w - padX * 2)) * (n - 1));
  idx = Math.max(0, Math.min(n - 1, idx));
  const p = pts[idx];
  const vals = pts.map((pp) => pp.equity);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(maxV - minV, 1e-6);
  const x = padX + (idx / (n - 1)) * (w - padX * 2);
  const y = h - padY - ((p.equity - minV) / span) * (h - padY * 2);
  const ch = document.getElementById("eq-crosshair");
  const dot = document.getElementById("eq-dot");
  if (ch) {
    ch.setAttribute("x1", x);
    ch.setAttribute("x2", x);
    ch.setAttribute("opacity", "1");
  }
  if (dot) {
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", y);
    dot.setAttribute("opacity", "1");
  }
  showChartTooltip(event, p);
};

window.equityChartLeave = function () {
  const ch = document.getElementById("eq-crosshair");
  const dot = document.getElementById("eq-dot");
  if (ch) ch.setAttribute("opacity", "0");
  if (dot) dot.setAttribute("opacity", "0");
  hideChartTooltip();
};

function showChartTooltip(event, p) {
  const tip = document.getElementById("log-tooltip");
  if (!tip) return;
  tip.innerHTML = `
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">时间</span>
      <span class="mono">${escHtml(p.timestamp)}</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">净值</span>
      <span class="mono">$${fmtUsd(p.equity)}</span>
    </div>`;
  tip.classList.remove("hidden");
  tip.classList.remove("tooltip-pinned");
  moveLogTooltip(event);
}

function hideChartTooltip() {
  if (tooltipPinned) return;
  const tip = document.getElementById("log-tooltip");
  if (tip) tip.classList.add("hidden");
}

function renderSparkline(values, isUp) {
  if (!values || values.length < 2) return "";
  const w = 78;
  const h = 24;
  const minV = Math.min(...values);
  const maxV = Math.max(...values);
  const span = Math.max(maxV - minV, 1e-9);
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - 2 - ((v - minV) / span) * (h - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const color = isUp ? "#10b981" : "#f43f5e";
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="${color}" stroke-width="1.6" points="${pts}" /></svg>`;
}

function _syncErrorBanner(conn) {
  const errBanner = document.getElementById("error-banner");
  if (!errBanner) return;
  if (conn && conn.risk_tripped) {
    errBanner.textContent = `⛔ 账户风控熔断已触发: ${conn.risk_reason || "未知原因"}（已阻止所有新开仓，请检查仓位或在「风控/通知」中手动解除）`;
    errBanner.classList.remove("hidden");
  } else if (conn && conn.last_error) {
    errBanner.textContent = conn.last_error;
    errBanner.classList.remove("hidden");
  } else if (window._statusWarning) {
    errBanner.textContent = window._statusWarning;
    errBanner.classList.remove("hidden");
  } else {
    errBanner.classList.add("hidden");
  }
}

function renderSnapshot(data) {
  const conn = data.connection || {};
  lastConn = conn;
  lastPositionCount = (data.positions || []).length;
  const exchangeUpper = String(conn.exchange_id || "").toUpperCase();
  const badge = document.getElementById("mode-badge");
  if (conn.mode === "live" && conn.connected) {
    const typeLbl = conn.market_type === "future" ? "永续合约" : "现货";
    badge.textContent = `${exchangeUpper} ${typeLbl}${conn.sandbox ? "模拟盘" : "实盘"}已连接`;
    badge.className = "badge badge-live";
  } else {
    badge.textContent = "演示模式 (实时盯盘)";
    badge.className = "badge badge-demo";
  }
  let statusPrefix = "更新于";
  if (conn.ws_connected && conn.worker_running) {
    statusPrefix = "WS 实时流 · 7×24 引擎 ·";
  } else if (conn.worker_running) {
    statusPrefix = "7×24 引擎运行中 · 更新于";
  } else if (conn.ws_connected) {
    statusPrefix = "WS 实时流 · 更新于";
  }
  document.getElementById("updated-at").textContent = `${statusPrefix} ${fmtLocalTime(conn.updated_at_ms, conn.updated_at, "hms")}`;
  document.getElementById("masked-key-display").textContent = conn.masked_api_key
    ? `当前 Key: ${conn.masked_api_key}${conn.saved_locally ? "（已本地保存）" : ""}`
    : "";

  const orderBtn = document.getElementById("btn-testnet-order");
  if (orderBtn) {
    orderBtn.disabled = _isLocked() || conn.collection_only;
    const isLiveReal = conn.mode === "live" && !conn.sandbox;
    const prefix = isLiveReal ? "实盘API发单" : "模拟盘API发单";
    orderBtn.textContent = conn.collection_only ? "仅采集 · 自动发单已暂停" : `${prefix}: ${conn.testnet_auto_order ? "开启" : "关闭"}`;
  }

  _syncErrorBanner(conn);

  const makerBadge = document.getElementById("maker-rate-badge");
  if (makerBadge) {
    const rate = Number(conn.maker_fill_rate_pct || 0);
    makerBadge.textContent = `Maker 实盘成率 ${(Number.isFinite(rate) ? rate : 0).toFixed(1)}%`;
  }

  // KPIs
  const pnl = data.pnl || {};
  latestAvailableCapital = Math.max(0, Number(pnl.available_capital || 0));
  const fmtSignedUsd = (v) => `${Number(v || 0) >= 0 ? "+" : "-"}$${fmtUsd(Math.abs(Number(v || 0)))}`;
  document.getElementById("kpi-equity").textContent = `$${fmtUsd(pnl.total_equity)}`;
  const totalRetPct = Number(pnl.total_return_pct || 0);
  const maxDdPct = Number(pnl.max_drawdown_pct || 0);
  const totalRetEl = document.getElementById("kpi-total-ret");
  totalRetEl.textContent = `历史累计 ${fmtSigned(totalRetPct, "%")} · MaxDD -${(Number.isFinite(maxDdPct) ? maxDdPct : 0).toFixed(2)}%`;
  totalRetEl.className = `kpi-sub mono ${totalRetPct >= 0 ? "up" : "down"}`;

  const posUpnl = Number(pnl.positions_unrealized_pnl || 0);
  const guardedCnt = Array.isArray(data.positions) ? data.positions.length : 0;
  const stratPnlEl = document.getElementById("kpi-strategy-pnl");
  if (stratPnlEl) {
    stratPnlEl.textContent = fmtSignedUsd(posUpnl);
    stratPnlEl.className = `kpi-value mono ${posUpnl >= 0 ? "up" : "down"}`;
  }

  const stratSubEl = document.getElementById("kpi-strategy-sub");
  if (stratSubEl) {
    stratSubEl.textContent = `活跃持仓 ${guardedCnt} 个 · 实时未实现盈亏`;
  }

  const accGuard = (data.radar_guard && data.radar_guard.account_guard) || {};
  const ddUsd = Number(accGuard.drawdown_usd || 0);
  const ddPct = Number(accGuard.drawdown_pct || 0);
  const peakEqVal = Number(accGuard.peak_equity || 0);
  const dailyPnl = Number(pnl.daily_pnl || 0);
  const dailyPnlEl = document.getElementById("kpi-daily-pnl");
  if (dailyPnlEl) {
    dailyPnlEl.textContent = ddUsd > 0.005 ? `-$${fmtUsd(ddUsd)} (-${ddPct.toFixed(2)}%)` : "$0.00 (0.00%)";
    dailyPnlEl.className = `kpi-value mono ${ddUsd > 0.005 ? "down" : "up"}`;
  }

  const dailyPnlPct = Number(pnl.daily_pnl_pct || 0);
  const dailyPctEl = document.getElementById("kpi-daily-pct");
  if (dailyPctEl) {
    const peakPart = peakEqVal > 0 ? `峰值 $${fmtUsd(peakEqVal)} · ` : "";
    dailyPctEl.textContent = `${peakPart}今日 ${fmtSignedUsd(dailyPnl)} (${fmtSigned(dailyPnlPct, "%")})`;
    dailyPctEl.className = `kpi-sub mono ${dailyPnl >= 0 ? "up" : "down"}`;
  }

  const leaderEl = document.getElementById("kpi-leader");
  leaderEl.textContent = pnl.market_leader || "--";
  leaderEl.className = `kpi-value mono ${String(pnl.market_leader || "").includes("-") ? "down" : "up"}`;
  document.getElementById("kpi-fees").textContent = `累计手续费 $${fmtUsd(pnl.total_fees)}`;

  // Radar & Manual Position Bodyguard Panel
  renderRadarGuard(data.radar_guard || {}, conn);

  // Portfolio Exposure & Execution Drift Summary Cards
  renderExposureAndDrift(data.portfolio_exposure || {}, data.drift_status || {});

  // Equity chart
  const nowMs = Date.now();
  if (equityRange === "live") {
    renderEquityChart(data.equity_curve);
  } else if (nowMs - lastEquityHistoryTs > 10000) {
    lastEquityHistoryTs = nowMs;
    fetchEquityHistory(equityRange);
  }

  // Balances
  const isLiveFuture = conn.mode === "live" && conn.market_type === "future";
  const balMeta = document.getElementById("balances-meta");
  if (balMeta) {
    balMeta.textContent = isLiveFuture
      ? "交易所真实余额与保证金占用 · 合约持仓见下方实盘持仓表"
      : "估值按最新主网价折算 · 单位已标注";
  }
  const colFree = document.getElementById("bal-col-free");
  const colUsed = document.getElementById("bal-col-used");
  const colUpnl = document.getElementById("bal-col-upnl");
  if (colFree) colFree.textContent = isLiveFuture ? "可用保证金 (数量)" : "账户可用 (数量)";
  if (colUsed) colUsed.textContent = isLiveFuture ? "占用保证金 (数量)" : "策略持仓 / 冻结 (数量)";
  if (colUpnl) colUpnl.textContent = isLiveFuture ? "持仓浮盈 (USDT)" : "策略浮盈 (USDT)";

  const balBody = document.getElementById("balances-body");
  const balances = Array.isArray(data.balances) ? data.balances : [];
  balBody.innerHTML = balances
    .map((b) => {
      const safeAsset = escHtml(b.asset);
      const stratPos = Number(b.strategy_pos || 0);
      const usedQty = Number(b.used || 0);
      let posCell = `<span class="muted-zero">0 <span class="unit">${safeAsset}</span></span>`;
      if (!isLiveFuture && Math.abs(stratPos) > 1e-8) {
        const dir = stratPos > 0 ? "多" : "空";
        const cls = stratPos > 0 ? "up" : "down";
        posCell = `<span class="${cls}">${dir} ${fmtCoinQty(Math.abs(stratPos), b.asset)}</span>`;
        if (usedQty > 1e-8) {
          posCell += ` <span class="muted-zero">(冻 ${fmtCoinQty(usedQty, b.asset)})</span>`;
        }
      } else if (usedQty > 1e-8) {
        posCell = `${isLiveFuture ? "占用" : "冻"} ${fmtCoinQty(usedQty, b.asset)}`;
      }

      const upnl = Number(b.unrealized_pnl || 0);
      const upnlCls = Math.abs(upnl) < 1e-6 ? "muted-zero" : upnl > 0 ? "up" : "down";
      const freeCls = Number(b.free || 0) < 1e-8 ? "muted-zero" : "";
      const freeLbl = isLiveFuture ? "可用保证金" : "账户可用";
      const usedLbl = isLiveFuture ? "占用保证金" : "策略持仓 / 冻结";
      const upnlLbl = isLiveFuture ? "持仓浮盈" : "策略浮盈";

      return `
      <tr>
        <td class="card-primary" data-label="币种"><strong>${safeAsset}</strong></td>
        <td class="num card-accent ${freeCls}" data-label="${freeLbl}">${fmtCoinQty(b.free, b.asset)}</td>
        <td class="num card-span2" data-label="${usedLbl}">${posCell}</td>
        <td class="num" data-label="折合估值">${fmtUsd(b.usd_value)} <span class="unit">USDT</span></td>
        <td class="num ${upnlCls}" data-label="${upnlLbl}">${fmtSigned(upnl)} <span class="unit">USDT</span></td>
      </tr>`;
    })
    .join("");

  // Futures Positions panel (visible in live Futures mode)
  const posPanel = document.getElementById("positions-panel");
  const posBody = document.getElementById("positions-body");
  const positions = Array.isArray(data.positions) ? data.positions : [];
  if (conn.mode === "live" && conn.market_type === "future") {
    posPanel.classList.remove("hidden");
    document.getElementById("positions-meta").textContent =
      `${exchangeUpper} U本位永续 · 持仓 ${positions.length} 个`;
    const recBadge = document.getElementById("reconcile-badge");
    const recBtn = document.getElementById("btn-reconcile");
    if (recBadge) {
      if (conn.collection_only) {
        recBadge.textContent = "仅采集 · 自动保护暂停";
        recBadge.className = "tag tag-warn";
      } else if (conn.guard_only_mode) {
        recBadge.textContent = "🛡️ 辅助盯盘(免修仓)";
        recBadge.className = "tag tag-warn";
      } else {
        const st = conn.reconcile_status || "IDLE";
        const mm = Number(conn.reconcile_mismatches || 0);
        if (st === "OK") {
          recBadge.textContent = "✅ 仓位已对账";
          recBadge.className = "tag up";
        } else if (st === "REPAIRED") {
          recBadge.textContent = "🛠️ 已自动对齐";
          recBadge.className = "tag up";
        } else if (st === "DRIFT") {
          recBadge.textContent = `⚠️ 偏差 ${mm} 处`;
          recBadge.className = "tag down";
        } else {
          recBadge.textContent = "待对账";
          recBadge.className = "tag";
        }
      }
      recBadge.title = conn.reconcile_detail || "尚未执行对账";
    }
    if (recBtn) {
      recBtn.dataset.repair = "1";
      if (recBtn.dataset.busy !== "1") {
        recBtn.textContent = "仓位对账/修复";
        recBtn.disabled = _isLocked() || conn.collection_only;
      }
    }
    if (positions.length === 0) {
      posBody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#94a3b8;padding:18px 0;">当前合约账户暂无持仓（策略触发多/空信号后将自动建仓）</td></tr>`;
    } else {
      posBody.innerHTML = positions
        .map((p) => {
          const isLong = p.side === "LONG";
          const posUpnl = Number(p.unrealized_pnl || 0);
          const pnlCls = posUpnl >= 0 ? "up" : "down";
          const coin = String(p.symbol || "").split("/")[0];
          const liqPx = Number(p.liquidation_price || 0);
          return `
          <tr>
            <td class="card-primary" data-label="合约标的"><strong>${escHtml(p.symbol)}</strong></td>
            <td data-label="方向 / 杠杆"><span class="${isLong ? "side-buy" : "side-sell"}">${isLong ? "做多 LONG" : "做空 SHORT"}</span> <span class="tag">${escHtml(p.leverage)}x</span></td>
            <td class="num" data-label="持仓数量">${fmtCoinQty(p.contracts, coin)}</td>
            <td class="num" data-label="开仓均价">${fmtUsd(p.entry_price)} <span class="unit">USDT</span></td>
            <td class="num" data-label="标记价">${fmtUsd(p.mark_price)} <span class="unit">USDT</span></td>
            <td class="num" data-label="强平价">${liqPx > 0 ? `${fmtUsd(liqPx)} <span class="unit">USDT</span>` : "--"}</td>
            <td class="num" data-label="保证金">${fmtUsd(p.margin_usdt)} <span class="unit">USDT</span></td>
            <td class="num card-accent ${pnlCls}" data-label="未实现盈亏">${fmtSigned(posUpnl)} <span class="unit">USDT</span></td>
          </tr>`;
        })
        .join("");
    }
  } else {
    posPanel.classList.add("hidden");
  }

  const ordPanel = document.getElementById("open-orders-panel");
  const ordBody = document.getElementById("open-orders-body");
  const openOrders = Array.isArray(data.open_orders) ? data.open_orders : [];
  const exchangeLive = conn && conn.mode === "live" && conn.connected;
  const lockedNow = _isLocked();
  if (openOrders.length > 0 || exchangeLive) {
    ordPanel.classList.remove("hidden");
    document.getElementById("open-orders-meta").textContent =
      openOrders.length > 0
        ? `共 ${openOrders.length} 笔交易所未成交挂单（重启自动找回）`
        : "交易所当前无未成交挂单";
    ordBody.innerHTML =
      openOrders.length > 0
        ? openOrders
            .map((o) => {
              const coin = String(o.symbol || "").split("/")[0];
              const isBuy = o.side === "BUY";
              return `
        <tr>
          <td class="mono card-accent" data-label="时间">${fmtLocalTime(o.timestamp_ms, o.timestamp)}</td>
          <td class="card-primary" data-label="标的"><strong>${escHtml(o.symbol)}</strong></td>
          <td data-label="方向 / 类型"><span class="${isBuy ? "side-buy" : "side-sell"}">${escHtml(o.side)}</span> <span class="tag">${escHtml(o.order_type)}</span></td>
          <td class="num" data-label="委托价">${fmtUsd(o.price)} <span class="unit">USDT</span></td>
          <td class="num" data-label="委托 / 剩余">${fmtCoinQty(o.amount, coin)} / ${fmtCoinQty(o.remaining, coin)}</td>
          <td class="num" data-label="状态"><span class="tag">${escHtml(o.status)}</span></td>
          <td class="num card-span2" data-label="操作"><button type="button" class="btn btn-outline btn-sm" data-op data-action="cancel-order" data-order-id="${escHtml(o.order_id)}" data-symbol="${escHtml(o.symbol)}" ${lockedNow ? "disabled" : ""}>撤单</button></td>
        </tr>`;
            })
            .join("")
        : `<tr><td colspan="7" class="meta-text">暂无挂单 · 可点击右上角「🧹 检测孤儿条件单」扫描账户残留的条件单</td></tr>`;
  } else {
    ordPanel.classList.add("hidden");
  }

  // Markets
  latestMarkets = Array.isArray(data.markets) ? data.markets : [];
  const upCount = latestMarkets.filter((m) => Number(m.change_24h_pct || 0) >= 0).length;
  document.getElementById("market-breadth").textContent =
    `${conn.market_source || "--"} · 上涨 ${upCount} / 下跌 ${latestMarkets.length - upCount} · 点击信号可看详情`;

  const mktBody = document.getElementById("markets-body");
  mktBody.innerHTML = latestMarkets
    .map((m, idx) => {
      const chg = Number(m.change_24h_pct || 0);
      const fund = Number(m.funding_rate_pct || 0);
      const priceNum = Number(m.price);
      const priceText = Number.isFinite(priceNum)
        ? `$${priceNum.toLocaleString("en-US", { maximumFractionDigits: 4 })}`
        : "--";
      const cls = chg >= 0 ? "up" : "down";
      const sigToneCls =
        m.tech_tone === "bull" ? "sig-bull" : m.tech_tone === "bear" ? "sig-bear" : "sig-neutral";
      const whaleToneCls =
        m.whale_tone === "bull" ? "sig-bull" : m.whale_tone === "bear" ? "sig-bear" : "sig-neutral";
      return `
      <tr>
        <td class="card-primary" data-label="交易对"><strong>${escHtml(m.symbol)}</strong></td>
        <td class="num card-accent" data-label="最新价">${priceText}</td>
        <td class="num ${cls}" data-label="24h 涨跌幅">${fmtSigned(chg, "%")}</td>
        <td class="num" data-label="24h 最高 / 最低">${escHtml(m.high_24h ?? "--")} / ${escHtml(m.low_24h ?? "--")}</td>
        <td class="num" data-label="24h 成交额">${fmtVolume(m.quote_volume_24h)}</td>
        <td class="num ${fund >= 0 ? "up" : "down"}" data-label="资金费率">${fmtSigned(fund, "%")}</td>
        <td class="num" data-label="技术信号"><span class="sig-pill view-only ${sigToneCls}" title="${escHtml(m.tech_detail)}" data-sig-idx="${idx}" data-sig-kind="tech">${escHtml(m.tech_signal || "预热中")}</span></td>
        <td class="num" data-label="主力流向"><span class="sig-pill view-only ${whaleToneCls}" title="${escHtml(m.whale_detail)}" data-sig-idx="${idx}" data-sig-kind="whale">${escHtml(m.whale_signal || "分析中")}</span></td>
        <td class="num card-span2 card-spark" data-label="实时走势">${renderSparkline(m.sparkline, chg >= 0)}</td>
      </tr>`;
    })
    .join("");

  // Strategies (skip re-rendering while user is dragging a slider or typing an amount)
  const strategies = Array.isArray(data.strategies) ? data.strategies : [];
  const visibleStrategies = strategies.filter((s) => s.enabled !== false);
  const hiddenCount = strategies.length - visibleStrategies.length;
  const totalAllocPct = strategies.reduce((acc, s) => acc + Number(s.allocation_pct || 0), 0);
  const runningPct = strategies
    .filter((s) => s.status === "running")
    .reduce((acc, s) => acc + Number(s.allocation_pct || 0), 0);
  const runningUsd = strategies
    .filter((s) => s.status === "running")
    .reduce((acc, s) => acc + Number(s.allocated_capital || 0), 0);
  const pausedPct = Math.max(0, totalAllocPct - runningPct);
  const pausedUsd = strategies
    .filter((s) => s.status !== "running")
    .reduce((acc, s) => acc + Number(s.allocated_capital || 0), 0);
  const remainPct = Math.max(0, 100 - totalAllocPct);
  const availCap = Number(pnl.available_capital || 0);
  const remainUsd = Number(pnl.remaining_capital || 0);
  const poolLabel = isLiveFuture ? "策略资金池(总权益)" : "账户可用 USDT";
  const pausedPart =
    pausedPct > 0.05
      ? ` · 暂停预留 ${pausedPct.toFixed(0)}% ($${fmtUsd(pausedUsd)})`
      : "";
  const hiddenPart = hiddenCount > 0 ? ` · 已隐藏 ${hiddenCount} 个策略` : "";
  const allocSumEl = document.getElementById("alloc-total-summary");
  if (allocSumEl) {
    allocSumEl.textContent = `${poolLabel}: $${fmtUsd(availCap)} · 运行配额 ${runningPct.toFixed(0)}% ($${fmtUsd(runningUsd)})${pausedPart} · 未分配 ${remainPct.toFixed(0)}% ($${fmtUsd(remainUsd)})${hiddenPart}`;
    allocSumEl.style.color = remainPct <= 0.1 ? "#f59e0b" : "";
  }

  latestStrategies = strategies;
  latestStrategyMaxPct = {};
  for (const s of latestStrategies) {
    const otherRunningPct = latestStrategies
      .filter((x) => x.id !== s.id && x.status === "running")
      .reduce((acc, x) => acc + Number(x.allocation_pct || 0), 0);
    latestStrategyMaxPct[s.id] = Math.max(0, Math.min(100, Math.round(100 - otherRunningPct)));
  }

  updateStrategyFilterCounts();
  renderStrategyManager();
  if (!isEditingAlloc) {
    renderStrategyCards();
  }

  // Execution logs (null-guarded after UI streamlining)
  latestLogs = Array.isArray(data.logs) ? data.logs : [];
  const logsBody = document.getElementById("logs-body");
  if (!logsBody) return;
  if (latestLogs.length === 0) {
    logsBody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:24px 0;">当前暂无成交记录，启动策略并在满足共振条件后将自动出手...</td></tr>`;
  } else {
    logsBody.innerHTML = latestLogs
      .map((l, idx) => {
        const baseCoin = String(l.symbol || "").split("/")[0] || "";
        const hasPnl = l.realized_pnl !== null && l.realized_pnl !== undefined;
        const realizedPnl = Number(l.realized_pnl || 0);
        const pnlHtml = hasPnl
          ? `<span class="${realizedPnl >= 0 ? "up" : "down"}">${fmtSigned(realizedPnl)} <span class="unit">USDT</span></span>`
          : `<span class="muted-zero">开仓</span>`;
        const logPx = Number(l.price || 0);
        return `
      <tr class="log-row view-only" data-log-idx="${idx}">
        <td class="mono" data-label="成交时间">${fmtLocalTime(l.timestamp_ms, l.timestamp)}</td>
        <td class="card-span2" data-label="所属策略">${escHtml(l.strategy_name)}</td>
        <td class="card-primary" data-label="标的 / 方向"><strong>${escHtml(l.symbol)}</strong> <span class="${l.side === "BUY" ? "side-buy" : "side-sell"}">${escHtml(l.side)}</span></td>
        <td class="num" data-label="成交价">${(Number.isFinite(logPx) ? logPx : 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 4 })} <span class="unit">USDT</span></td>
        <td class="num" data-label="成交数量">${fmtCoinQty(l.qty, baseCoin)}</td>
        <td class="num card-accent" data-label="本笔盈亏">${pnlHtml}</td>
        <td class="num" data-label="执行状态">${
          l.status === "FAILED"
            ? `<span class="tag down">下单失败</span>`
            : `<span class="tag">${l.status === "FILLED" ? "TESTNET成交" : "实时跟单"}</span>`
        }</td>
      </tr>`;
      })
      .join("");
  }
}

function updateStrategyFilterCounts() {
  const visible = latestStrategies.filter((s) => s.enabled !== false);
  const allCount = visible.length;
  const runCount = visible.filter((s) => s.status === "running").length;
  const pauseCount = allCount - runCount;
  const bar = document.getElementById("strategy-filter-bar");
  if (!bar) return;
  const labels = {
    all: `全部 (${allCount})`,
    running: `运行中 (${runCount})`,
    paused: `已暂停 (${pauseCount})`,
  };
  for (const btn of bar.querySelectorAll(".filter-pill")) {
    const f = btn.dataset.filter || "all";
    btn.textContent = labels[f] || f;
    btn.classList.toggle("active", f === strategyFilter);
  }
}

function renderStrategyCards() {
  const stratList = document.getElementById("strategies-list");
  if (!stratList) return;
  const availCap = latestAvailableCapital;
  const visible = latestStrategies.filter((s) => s.enabled !== false);
  const filtered = visible.filter((s) => {
    if (strategyFilter === "running") return s.status === "running";
    if (strategyFilter === "paused") return s.status === "paused";
    return true;
  });

  if (filtered.length === 0) {
    const emptyMsg = visible.length === 0
      ? "当前所有策略均已在「⚙️ 设置 → 策略管理」中隐藏，可前往重新开启显示。"
      : `当前暂无${strategyFilter === "running" ? "运行中" : "已暂停"}策略，可点击上方「一键全开」或切换「全部」筛选查看。`;
    stratList.innerHTML = `<div class="meta-text" style="text-align:center;padding:24px 12px;">${emptyMsg}</div>`;
    return;
  }

  const lockedNow = _isLocked();
  const opDisabledAttr = lockedNow ? "disabled" : "";

  stratList.innerHTML = filtered
    .map((s) => {
      const running = s.status === "running";
      const safeId = escHtml(s.id);
      const sPnl = Number(s.pnl || 0);
      const pnlCls = sPnl >= 0 ? "up" : "down";
      const rawPct = Number(s.allocation_pct || 0);
      const pct = Math.min(100, Math.max(0, Number.isFinite(rawPct) ? rawPct : 0));
      const maxPct = latestStrategyMaxPct[s.id] ?? 100;
      const maxUsd = Math.round(availCap * (maxPct / 100));
      const rawCap = Number(s.allocated_capital || 0);
      const cap = Number.isFinite(rawCap) ? rawCap : 0;
      const allocLockAttr = lockedNow ? "disabled" : "";
      const lockTitle = running
        ? `运行中可实时调整配资（最高 ${maxPct}%）；改动将在下次心跳自动按新配资再平衡，调至 0% 将平仓退出`
        : `可自由拖动至最高 ${maxPct}%（超出部分自动扣减其他已暂停策略配资）`;
      const notifyTitle = s.notify_enabled
        ? "该策略成交会推送通知，点击关闭"
        : "该策略成交推送已关闭，点击开启";
      const isShadow = !!s.shadow_only;
      const shadowTitle = isShadow
        ? "当前为影子模拟模式（实时跟盘但不发交易所真单、不参与对账），空仓时点击切回实盘"
        : "当前为实盘下单模式，空仓时点击切为影子模式（用于新策略实盘前验证）";
      const shadowBadge = isShadow
        ? `<span class="tag" style="background:rgba(168,85,247,0.18);color:#c084fc;border:1px solid rgba(168,85,247,0.4);">👻 影子</span>`
        : "";
      const hasParamsConfig =
        s.id === "cs-neutral-50" || s.id === "macro-trend-majors" || s.id === "futures-pro-v4";
      const paramsBtnHtml = hasParamsConfig
        ? `<button type="button" class="btn btn-ghost btn-sm" data-op data-action="open-params" data-strategy-id="${safeId}" title="打开该策略的核心参数配置面板" ${opDisabledAttr}>⚙️ 参数</button>`
        : "";
      const tierBadge =
        s.tier === "aggressive"
          ? `<span class="tag-aggressive">🔥 激进追击</span>`
          : `<span class="tag">稳健</span>`;
      return `
      <div class="strategy-item">
        <div class="strategy-top">
          <div class="strategy-title">
            ${tierBadge}
            <span>${escHtml(s.name)}</span>
            <span class="status-pill ${running ? "status-running" : "status-paused"}">
              ${running ? "运行中" : "已暂停"}
            </span>
            ${shadowBadge}
          </div>
          <div class="btn-group">
            <button type="button" class="btn btn-outline btn-sm" data-op data-action="toggle-strategy" data-strategy-id="${safeId}" ${opDisabledAttr}>
              ${running ? "暂停平仓" : "启动追击"}
            </button>
            ${paramsBtnHtml}
            <button
              type="button"
              class="btn btn-ghost btn-sm"
              data-op
              data-action="toggle-shadow"
              data-strategy-id="${safeId}"
              title="${escHtml(shadowTitle)}"
              ${opDisabledAttr}
            >${isShadow ? "👻 影子" : "⚡ 实盘"}</button>
            <button
              type="button"
              class="btn btn-ghost btn-sm"
              data-op
              data-action="toggle-notify"
              data-strategy-id="${safeId}"
              title="${escHtml(notifyTitle)}"
              ${opDisabledAttr}
            >${s.notify_enabled ? "🔔" : "🔕"}</button>
          </div>
        </div>
        <div class="strategy-metrics">
          <span>标的: <strong>${escHtml(s.symbol)}</strong></span>
          <span>策略净盈亏: <strong class="mono ${pnlCls}">${fmtSigned(sPnl)} (${fmtSigned(s.pnl_pct, "%")})</strong></span>
          <span>成交: <strong class="mono">${Number(s.trades_count || 0)} 笔</strong></span>
        </div>
        <div class="alloc-row" title="${escHtml(lockTitle)}">
          <span class="alloc-label">分配资金</span>
          <input
            type="range"
            id="alloc-slider-${safeId}"
            class="alloc-slider"
            data-op
            data-alloc-slider
            data-strategy-id="${safeId}"
            min="0"
            max="100"
            step="1"
            value="${pct.toFixed(0)}"
            ${allocLockAttr}
          />
          <span id="alloc-pct-${safeId}" class="alloc-pct mono">${pct.toFixed(0)}%</span>
          <input
            type="number"
            id="alloc-amt-${safeId}"
            class="alloc-input mono"
            data-op
            data-alloc-amt
            data-strategy-id="${safeId}"
            min="0"
            max="${maxUsd}"
            step="100"
            value="${cap.toFixed(0)}"
            ${allocLockAttr}
          />
          <span class="unit">USDT</span>
        </div>
        <div class="strategy-pos">持仓: ${escHtml(s.position_summary ?? "--")}</div>
        <div class="strategy-signal">${escHtml(s.signal_summary ?? "--")}</div>
      </div>`;
    })
    .join("");
}

function setMobileView(view) {
  activeMobileView = view || "overview";
  document.body.dataset.activeView = activeMobileView;
  const nav = document.getElementById("mobile-nav");
  if (nav) {
    for (const btn of nav.querySelectorAll(".mobile-nav-btn")) {
      const selected = btn.dataset.view === activeMobileView;
      if (selected) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    }
  }
  closeTooltip();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function setStrategyFilter(filter) {
  strategyFilter = filter || "all";
  updateStrategyFilterCounts();
  renderStrategyCards();
}

async function _readErrorDetail(res) {
  try {
    const txt = await res.text();
    if (!txt) return `HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(txt);
      if (parsed && (parsed.detail || parsed.error || parsed.message)) {
        return String(parsed.detail || parsed.error || parsed.message);
      }
    } catch (_e) {}
    return txt.slice(0, 200);
  } catch (_e) {
    return `HTTP ${res.status}`;
  }
}

function _showBannerError(msg) {
  const errBanner = document.getElementById("error-banner");
  if (errBanner) {
    errBanner.textContent = msg;
    errBanner.classList.remove("hidden");
  }
}

async function fetchSnapshot() {
  if (isFetching) {
    pendingFetch = true;
    return activeFetchPromise;
  }
  isFetching = true;
  activeFetchPromise = (async () => {
    try {
      do {
        pendingFetch = false;
        const res = await fetch("/api/snapshot");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        renderSnapshot(data);
      } while (pendingFetch);
    } catch (err) {
      _showBannerError(`无法连接本地后端服务: ${err.message}`);
    } finally {
      isFetching = false;
      pendingFetch = false;
      activeFetchPromise = null;
    }
  })();
  return activeFetchPromise;
}

async function toggleStrategy(strategyId) {
  const res = await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/toggle`, {
    method: "POST",
  });
  if (!res.ok) {
    _showBannerError(`策略切换失败: ${await _readErrorDetail(res)}`);
  }
  await fetchSnapshot();
}

async function toggleStrategyNotify(strategyId) {
  const res = await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/notify`, {
    method: "POST",
  });
  if (!res.ok) {
    _showBannerError(`通知开关失败: ${await _readErrorDetail(res)}`);
  }
  await fetchSnapshot();
}

async function toggleStrategyShadow(strategyId) {
  const res = await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/shadow`, {
    method: "POST",
  });
  if (!res.ok) {
    _showBannerError(`影子模式切换失败: ${await _readErrorDetail(res)}`);
  }
  await fetchSnapshot();
}

async function setStrategyEnabled(strategyId, enabled) {
  const res = await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/enabled`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: !!enabled }),
  });
  if (!res.ok) {
    _showBannerError(`策略管理更新失败: ${await _readErrorDetail(res)}`);
  }
  await fetchSnapshot();
}

function renderStrategyManager() {
  const listEl = document.getElementById("strategy-manage-list");
  const countEl = document.getElementById("strategy-manage-count");
  if (!listEl) return;
  const enabledCount = latestStrategies.filter((s) => s.enabled !== false).length;
  if (countEl) {
    countEl.textContent = `${enabledCount} / ${latestStrategies.length} 显示中`;
  }
  if (latestStrategies.length === 0) {
    listEl.innerHTML = `<div class="meta-text">正在加载策略列表…</div>`;
    return;
  }
  const opDisabledAttr = _isLocked() ? "disabled" : "";
  listEl.innerHTML = latestStrategies
    .map((s) => {
      const enabled = s.enabled !== false;
      const safeId = escHtml(s.id);
      const pct = Number(s.allocation_pct || 0);
      const stateTxt = s.status === "running" ? "运行中" : "已暂停";
      return `
      <div class="strategy-manage-row">
        <div class="strategy-manage-meta">
          <span class="strategy-manage-name">${escHtml(s.name)}</span>
          <span class="strategy-manage-sub">${escHtml(s.symbol)} · ${stateTxt} · 配额 ${pct.toFixed(0)}%</span>
        </div>
        <label class="switch-label">
          <input
            type="checkbox"
            switch
            role="switch"
            class="strategy-switch"
            data-op
            data-action="toggle-enabled"
            data-strategy-id="${safeId}"
            ${enabled ? "checked" : ""}
            ${opDisabledAttr}
          />
          <span>${enabled ? "主页面显示" : "已隐藏"}</span>
        </label>
      </div>`;
    })
    .join("");
}

window.toggleStrategyNotify = toggleStrategyNotify;
window.toggleStrategyShadow = toggleStrategyShadow;
window.setStrategyEnabled = setStrategyEnabled;

async function cancelOrder(orderId, symbol) {
  const res = await fetch(
    `/api/orders/${encodeURIComponent(orderId)}/cancel?symbol=${encodeURIComponent(symbol)}`,
    { method: "POST" }
  );
  if (!res.ok) {
    _showBannerError(`撤单失败: ${await _readErrorDetail(res)}`);
  }
  await fetchSnapshot();
}

window.cancelOrder = cancelOrder;

async function scanOrphanOrders() {
  const meta = document.getElementById("orphan-scan-meta");
  const btn = document.getElementById("orphan-scan-btn");
  if (!meta || !btn) return;
  btn.disabled = true;
  meta.textContent = "正在扫描交易所挂单…";
  try {
    const res = await fetch("/api/orders/orphans/scan");
    if (!res.ok) {
      meta.textContent = `⚠ 扫描失败: ${await _readErrorDetail(res)}`;
      return;
    }
    const data = await res.json();
    if (!data.ok) {
      meta.textContent = `⚠ ${data.error || "扫描失败"}`;
      return;
    }
    const orphans = data.orphans || [];
    if (orphans.length === 0) {
      meta.textContent = `已扫描 ${data.checked} 笔挂单，未发现孤儿条件单`;
      return;
    }
    const listing = orphans
      .map(
        (o) =>
          `• ${o.symbol} ${o.side} ${o.order_type} @${o.stop_price} 数量${o.amount} #${o.order_id}（${o.reason}）`
      )
      .join("\n");
    if (!confirm(`检测到 ${orphans.length} 张孤儿条件单：\n\n${listing}\n\n确认一键撤销这些条件单？`)) {
      meta.textContent = `发现 ${orphans.length} 张孤儿条件单，已取消撤销操作`;
      return;
    }
    const cleaned = await fetch("/api/orders/orphans/cleanup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        orders: orphans.map((o) => ({ order_id: o.order_id, symbol: o.symbol })),
      }),
    });
    if (!cleaned.ok) {
      meta.textContent = `⚠ 清理失败: ${await _readErrorDetail(cleaned)}`;
      return;
    }
    const cj = await cleaned.json();
    if (cj.error) {
      meta.textContent = `⚠ ${cj.error}`;
    } else {
      const errPart = cj.errors && cj.errors.length ? `，${cj.errors.length} 笔异常` : "";
      meta.textContent = `已撤销 ${cj.canceled} 张孤儿条件单${errPart}`;
      if (cj.errors && cj.errors.length) console.warn("孤儿单清理异常:", cj.errors);
    }
    await fetchSnapshot();
  } catch (e) {
    meta.textContent = `⚠ 扫描请求失败: ${e}`;
  } finally {
    btn.disabled = _isLocked();
  }
}

window.scanOrphanOrders = scanOrphanOrders;

function onAllocSliderInput(strategyId, sliderEl) {
  startAllocEdit(`slider:${strategyId}`);
  const maxPct = latestStrategyMaxPct[strategyId] ?? 100;
  let pct = Math.max(0, Number(sliderEl.value) || 0);
  if (pct > maxPct) {
    pct = maxPct;
    sliderEl.value = String(maxPct);
  }
  const usd = Math.round(latestAvailableCapital * (pct / 100));
  const pctEl = document.getElementById(`alloc-pct-${strategyId}`);
  const amtEl = document.getElementById(`alloc-amt-${strategyId}`);
  if (pctEl) pctEl.textContent = `${pct.toFixed(0)}%`;
  if (amtEl) amtEl.value = String(usd);

  // Live preview of proportional reclaim from other paused strategies when total > 100%
  const otherRunningPct = latestStrategies
    .filter((x) => x.id !== strategyId && x.status === "running")
    .reduce((acc, x) => acc + Number(x.allocation_pct || 0), 0);
  const otherPaused = latestStrategies.filter((x) => x.id !== strategyId && x.status === "paused");
  const otherPausedTotal = otherPaused.reduce((acc, x) => acc + Number(x.allocation_pct || 0), 0);
  if (otherPausedTotal > 0 && pct + otherRunningPct + otherPausedTotal > 100) {
    const budget = Math.max(0, 100 - otherRunningPct - pct);
    const scale = budget / otherPausedTotal;
    for (const o of otherPaused) {
      const previewPct = Math.max(0, Math.round(Number(o.allocation_pct || 0) * scale));
      const previewUsd = Math.round(latestAvailableCapital * (previewPct / 100));
      const oSlider = document.getElementById(`alloc-slider-${o.id}`);
      const oPctEl = document.getElementById(`alloc-pct-${o.id}`);
      const oAmtEl = document.getElementById(`alloc-amt-${o.id}`);
      if (oSlider) oSlider.value = String(previewPct);
      if (oPctEl) oPctEl.textContent = `${previewPct.toFixed(0)}%`;
      if (oAmtEl) oAmtEl.value = String(previewUsd);
    }
  }
}

function _confirmRunningAlloc(strategyId, newPct, newUsd) {
  const cur = latestStrategies.find((x) => x.id === strategyId);
  if (!cur || cur.status !== "running") return true;
  const oldPct = Number(cur.allocation_pct || 0);
  const oldUsd = Number(cur.allocated_capital || 0);
  const name = cur.name || strategyId;
  const exitWarn =
    newPct <= 0.05 || newUsd <= 0.5
      ? "\n\n⚠️ 注意：将配资调至 0% 会立刻触发该策略全平退出当前持仓！"
      : "\n\n确认后将在下次行情心跳立刻按新配资比例自动再平衡。";
  return confirm(
    `策略「${name}」正在运行中，确认调整资金配比？\n\n` +
      `原配资：${oldPct.toFixed(0)}% ($${fmtUsd(oldUsd)})\n` +
      `新配资：${newPct.toFixed(0)}% ($${fmtUsd(newUsd)})${exitWarn}`
  );
}

async function commitAllocPct(strategyId, sliderEl) {
  const maxPct = latestStrategyMaxPct[strategyId] ?? 100;
  const pct = Math.min(maxPct, Math.max(0, Number(sliderEl.value) || 0));
  const cur = latestStrategies.find((x) => x.id === strategyId);
  const curPct = Number(cur?.allocation_pct || 0);
  if (cur && Math.abs(pct - curPct) < 0.5) {
    sliderEl.value = String(curPct.toFixed(0));
    endAllocEdit(`slider:${strategyId}`);
    return;
  }
  const availCap = Number(latestAvailableCapital || 0);
  const newUsd = Math.round(availCap * (pct / 100));
  const isRunning = Boolean(cur && cur.status === "running");
  if (isRunning && !_confirmRunningAlloc(strategyId, pct, newUsd)) {
    endAllocEdit(`slider:${strategyId}`);
    renderStrategyCards();
    return;
  }
  sliderEl.value = String(pct);
  startAllocEdit(`commit:${strategyId}`);
  try {
    const res = await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/allocation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ allocation_pct: pct, confirm_running: isRunning }),
    });
    if (!res.ok) {
      _showBannerError(`资金分配失败: ${await _readErrorDetail(res)}`);
    }
  } finally {
    endAllocEdit(`commit:${strategyId}`);
    endAllocEdit(`slider:${strategyId}`);
    await fetchSnapshot();
  }
}

async function commitAllocAmt(strategyId, amtVal) {
  const cur = latestStrategies.find((x) => x.id === strategyId);
  const availCap = Number(latestAvailableCapital || 0);
  const maxPct = latestStrategyMaxPct[strategyId] ?? 100;
  const maxUsd = availCap > 0 ? availCap * (maxPct / 100) : Math.max(0, Number(amtVal) || 0);
  const newUsd = Math.min(maxUsd, Math.max(0, Number(amtVal) || 0));
  const curUsd = Number(cur?.allocated_capital || 0);
  if (cur && Math.abs(newUsd - curUsd) < 1.0) {
    endAllocEdit(`amt:${strategyId}`);
    renderStrategyCards();
    return;
  }
  const newPct = availCap > 0 ? Math.min(maxPct, (newUsd / availCap) * 100) : 0;
  const isRunning = Boolean(cur && cur.status === "running");
  if (isRunning && !_confirmRunningAlloc(strategyId, newPct, newUsd)) {
    endAllocEdit(`amt:${strategyId}`);
    renderStrategyCards();
    return;
  }
  startAllocEdit(`amt:${strategyId}`);
  try {
    const res = await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/allocation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ allocated_capital: newUsd, confirm_running: isRunning }),
    });
    if (!res.ok) {
      _showBannerError(`资金分配失败: ${await _readErrorDetail(res)}`);
    }
  } finally {
    endAllocEdit(`amt:${strategyId}`);
    await fetchSnapshot();
  }
}

function showLogTooltip(event, idx, pin = false) {
  if (tooltipPinned && !pin) return;
  const l = latestLogs[idx];
  const tip = document.getElementById("log-tooltip");
  if (!l || !tip) return;

  const notional = Number(l.notional_usdt || l.price * l.qty || 0);
  const fee = Number(l.fee || 0);
  const slipUsd = Number(l.slippage_usdt || 0);
  const totalFriction = fee + slipUsd;
  const sigPrice = Number(l.signal_price || l.price || 0);
  const realizedPnl = Number(l.realized_pnl || 0);
  const pnlRow =
    l.realized_pnl !== null && l.realized_pnl !== undefined
      ? `<div class="log-tooltip-row">
           <span class="log-tooltip-key">本笔平仓净盈亏</span>
           <span class="mono ${realizedPnl >= 0 ? "up" : "down"}">${fmtSigned(realizedPnl)} USDT</span>
         </div>`
      : `<div class="log-tooltip-row">
           <span class="log-tooltip-key">本笔盈亏</span>
           <span class="mono muted-zero">开仓（未平仓）</span>
         </div>`;

  tip.innerHTML = `
    <div class="log-tooltip-title">
      <span>${escHtml(l.strategy_name)}</span>
      <span style="display:inline-flex;align-items:center;gap:8px;">
        <span class="${l.side === "BUY" ? "side-buy" : "side-sell"}">${escHtml(l.symbol)} ${escHtml(l.side)}</span>
        <button type="button" class="tooltip-close view-only" data-action="close-tooltip" aria-label="关闭详情">✕</button>
      </span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">成交时间</span>
      <span class="mono">${fmtLocalTime(l.timestamp_ms, l.timestamp, "full")}</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">订单类型</span>
      <span class="mono">${escHtml(l.order_type || "MARKET")}</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">成交名义金额</span>
      <span class="mono">$${fmtUsd(notional)} USDT</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">信号价 / 成交价</span>
      <span class="mono">$${sigPrice.toFixed(4)} / $${Number(l.price || 0).toFixed(4)}</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">手续费 (${Number(l.fee_rate_pct || 0).toFixed(3)}%)</span>
      <span class="mono down">-$${fee.toFixed(4)} USDT</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">滑点损耗 (${Number(l.slippage_bps || 0).toFixed(1)} bp)</span>
      <span class="mono down">-$${slipUsd.toFixed(4)} USDT</span>
    </div>
    <div class="log-tooltip-row">
      <span class="log-tooltip-key">合计摩擦成本</span>
      <span class="mono down">-$${totalFriction.toFixed(4)} USDT</span>
    </div>
    ${pnlRow}
  `;
  tooltipPinned = pin;
  tip.classList.toggle("tooltip-pinned", pin);
  tip.classList.remove("hidden");
  moveLogTooltip(event);
}

function toggleLogTooltip(event, idx) {
  event.stopPropagation();
  showLogTooltip(event, idx, true);
}

function showSignalTooltip(event, idx, kind) {
  event.stopPropagation();
  const m = latestMarkets[idx];
  const tip = document.getElementById("log-tooltip");
  if (!m || !tip) return;
  const isWhale = kind === "whale";
  const title = isWhale ? `${m.symbol} 主力资金雷达` : `${m.symbol} 技术指标追踪`;
  const badge = isWhale ? m.whale_signal || "分析中" : m.tech_signal || "预热中";
  const detail = isWhale
    ? m.whale_detail || "正在采集 5m CVD / OI / 大户多空数据..."
    : m.tech_detail || "正在采集实时价格序列...";

  tip.innerHTML = `
    <div class="log-tooltip-title">
      <span>${escHtml(title)}</span>
      <span style="display:inline-flex;align-items:center;gap:8px;">
        <span class="tag">${escHtml(badge)}</span>
        <button type="button" class="tooltip-close view-only" data-action="close-tooltip" aria-label="关闭详情">✕</button>
      </span>
    </div>
    <div style="color:#cbd5e1;line-height:1.55;white-space:normal;overflow-wrap:break-word;">${escHtml(detail)}</div>
  `;
  tooltipPinned = true;
  tip.classList.add("tooltip-pinned");
  tip.classList.remove("hidden");
  moveLogTooltip(event);
}

function moveLogTooltip(event) {
  const tip = document.getElementById("log-tooltip");
  if (!tip || tip.classList.contains("hidden")) return;
  if (window.innerWidth <= 640) return;
  const pad = 14;
  let left = (event?.clientX ?? 24) + pad;
  let top = (event?.clientY ?? 24) + pad;
  if (left + 310 > window.innerWidth) left = Math.max(8, (event?.clientX ?? 310) - 305);
  if (top + 220 > window.innerHeight) top = Math.max(8, (event?.clientY ?? 220) - 210);
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function hideLogTooltip() {
  if (tooltipPinned) return;
  const tip = document.getElementById("log-tooltip");
  if (tip) tip.classList.add("hidden");
}

function closeTooltip() {
  tooltipPinned = false;
  const tip = document.getElementById("log-tooltip");
  if (tip) {
    tip.classList.remove("tooltip-pinned");
    tip.classList.add("hidden");
  }
}

document.addEventListener("click", (e) => {
  if (!tooltipPinned) return;
  const tip = document.getElementById("log-tooltip");
  if (tip && !tip.contains(e.target)) {
    closeTooltip();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && tooltipPinned) {
    closeTooltip();
  }
});

window.toggleStrategy = toggleStrategy;
window.startAllocEdit = startAllocEdit;
window.onAllocSliderInput = onAllocSliderInput;
window.commitAllocPct = commitAllocPct;
window.commitAllocAmt = commitAllocAmt;
window.showLogTooltip = showLogTooltip;
window.toggleLogTooltip = toggleLogTooltip;
window.showSignalTooltip = showSignalTooltip;
window.moveLogTooltip = moveLogTooltip;
window.hideLogTooltip = hideLogTooltip;
window.closeTooltip = closeTooltip;
window.setMobileView = setMobileView;
window.setStrategyFilter = setStrategyFilter;

function renderExposureAndDrift(exp, drift) {
  const grossEl = document.getElementById("exp-gross");
  if (!grossEl) return;

  const fmtSignedUsd = (v) => {
    const n = Number(v || 0);
    return `${n >= 0 ? "+" : "-"}$${fmtUsd(Math.abs(n))}`;
  };

  // --- Portfolio Exposure ---
  const grossUsd = Number(exp.gross_notional_usd || 0);
  const netExGross = Number(exp.net_exchange_gross_usd || 0);
  const grossLev = Number(exp.gross_leverage || 0);
  const netExLev = Number(exp.net_exchange_leverage || 0);
  const longUsd = Number(exp.long_notional_usd || 0);
  const shortUsd = Number(exp.short_notional_usd || 0);
  const netDollar = Number(exp.net_dollar_usd || 0);
  const netDollarPct = Number(exp.net_dollar_pct || 0);
  const netBeta = Number(exp.net_beta || 0);
  const netBetaUsd = Number(exp.net_beta_usd || 0);
  const activeSyms = Number(exp.active_symbols_count || 0);
  const nettedSyms = Array.isArray(exp.netted_symbols) ? exp.netted_symbols : [];
  const shadowStrats = Array.isArray(exp.shadow_strategies) ? exp.shadow_strategies : [];
  const shadowGross = Number(exp.shadow_gross_usd || 0);
  const vetoCount = Number(exp.veto_count || 0);
  const vetoLimits = exp.veto_limits || {};
  const maxGrossLim = Number(vetoLimits.max_gross_leverage || 2.5);

  const levBadge = document.getElementById("exp-lev-badge");
  if (levBadge) {
    levBadge.textContent = `毛杠杆 ${grossLev.toFixed(2)}x / ${maxGrossLim.toFixed(1)}x`;
    levBadge.className = `tag ${
      grossLev >= maxGrossLim * 0.85 ? "tag-alert" : grossLev >= maxGrossLim * 0.65 ? "tag-warn" : ""
    }`.trim();
  }
  const shadowBadge = document.getElementById("exp-shadow-badge");
  if (shadowBadge) {
    if (shadowStrats.length > 0) {
      shadowBadge.textContent = `👻 影子 ${shadowStrats.length} · $${fmtUsd(shadowGross)}`;
      shadowBadge.classList.remove("hidden");
    } else {
      shadowBadge.classList.add("hidden");
    }
  }

  grossEl.textContent = `$${fmtUsd(grossUsd)}`;
  const netGrossEl = document.getElementById("exp-net-gross");
  if (netGrossEl) netGrossEl.textContent = `轧差 $${fmtUsd(netExGross)} (${netExLev.toFixed(2)}x)`;

  const lsEl = document.getElementById("exp-long-short");
  if (lsEl) lsEl.textContent = `多 $${fmtUsd(longUsd)} / 空 $${fmtUsd(shortUsd)}`;
  const activeSymsEl = document.getElementById("exp-active-syms");
  if (activeSymsEl) activeSymsEl.textContent = `实盘活跃标的 ${activeSyms} 个`;

  const netDollarEl = document.getElementById("exp-net-dollar");
  if (netDollarEl) {
    netDollarEl.textContent = fmtSignedUsd(netDollar);
    netDollarEl.className = `mini-stat-val mono ${netDollar > 0.01 ? "up" : netDollar < -0.01 ? "down" : ""}`;
  }
  const netDollarPctEl = document.getElementById("exp-net-dollar-pct");
  if (netDollarPctEl) netDollarPctEl.textContent = `占权益 ${fmtSigned(netDollarPct, "%")}`;

  const netBetaEl = document.getElementById("exp-net-beta");
  if (netBetaEl) netBetaEl.textContent = `${netBeta >= 0 ? "+" : ""}${netBeta.toFixed(3)}β`;
  const netBetaUsdEl = document.getElementById("exp-net-beta-usd");
  if (netBetaUsdEl) netBetaUsdEl.textContent = `等效 ${fmtSignedUsd(netBetaUsd)}`;

  const nettedMeta = document.getElementById("exp-netted-meta");
  if (nettedMeta) {
    nettedMeta.textContent =
      nettedSyms.length > 0
        ? `跨策略对冲轧差：${nettedSyms.slice(0, 5).join(", ")}${nettedSyms.length > 5 ? ` +${nettedSyms.length - 5}` : ""}`
        : "跨策略对冲轧差：无同币反向腿";
  }
  const vetoMeta = document.getElementById("exp-veto-meta");
  if (vetoMeta) {
    if (vetoCount > 0) {
      const reason = exp.last_veto_reason ? ` · ${exp.last_veto_reason}` : "";
      vetoMeta.textContent = `⚠️ 硬风控拦截 ${vetoCount} 次${reason}`;
      vetoMeta.style.color = "#fda4af";
    } else {
      vetoMeta.textContent = "🛡️ 硬风控闸门：0 次拦截";
      vetoMeta.style.color = "";
    }
  }

  // --- Drift Monitor ---
  const status = String(drift.status || "OK").toUpperCase();
  const statusBadge = document.getElementById("drift-status-badge");
  if (statusBadge) {
    if (status === "ALERT") {
      statusBadge.textContent = "🚨 告警 (ALERT)";
      statusBadge.className = "tag tag-alert";
    } else if (status === "WARN") {
      statusBadge.textContent = "⚠️ 预警 (WARN)";
      statusBadge.className = "tag tag-warn";
    } else {
      statusBadge.textContent = "✅ 正常 (OK)";
      statusBadge.className = "tag up";
    }
  }
  const checkedMeta = document.getElementById("drift-checked-meta");
  if (checkedMeta) {
    const days = Number(drift.days || 14);
    const ts = drift.checked_at ? ` · 检测于 ${drift.checked_at}` : "";
    checkedMeta.textContent = `${days}日窗口 · 滑点 / Maker占比 / 回测回撤包络${ts}`;
  }

  const trades = Number(drift.trades || 0);
  const avgSlip = Number(drift.avg_slip_bps || 0);
  const makerPct = Number(drift.maker_trade_ratio_pct || 0);
  const hfCount = Number(drift.high_friction_count || 0);
  const hfSyms = Array.isArray(drift.high_friction_symbols) ? drift.high_friction_symbols : [];

  const slipEl = document.getElementById("drift-slip");
  if (slipEl) {
    slipEl.textContent = `${avgSlip.toFixed(1)} bps`;
    slipEl.className = `mini-stat-val mono ${trades >= 10 && avgSlip > 20 ? "down" : trades >= 10 && avgSlip > 12 ? "warn" : ""}`;
  }
  const tradesEl = document.getElementById("drift-trades");
  if (tradesEl) tradesEl.textContent = `样本 ${trades} 笔 · 线 12/20`;

  const makerEl = document.getElementById("drift-maker");
  if (makerEl) {
    makerEl.textContent = `${makerPct.toFixed(1)}%`;
    makerEl.className = `mini-stat-val mono ${trades >= 10 && makerPct < 40 ? "down" : trades >= 10 && makerPct < 60 ? "warn" : ""}`;
  }

  const fricEl = document.getElementById("drift-friction");
  if (fricEl) fricEl.textContent = `${hfCount} 个`;
  const fricSymsEl = document.getElementById("drift-friction-syms");
  if (fricSymsEl) {
    fricSymsEl.textContent =
      hfSyms.length > 0
        ? hfSyms.slice(0, 4).join(", ") + (hfSyms.length > 4 ? ` +${hfSyms.length - 4}` : "")
        : "无高摩擦异常币";
  }

  const ddListEl = document.getElementById("drift-dd-list");
  if (ddListEl) {
    const dds = Array.isArray(drift.strategy_drawdowns) ? drift.strategy_drawdowns : [];
    if (dds.length === 0) {
      ddListEl.innerHTML = `<span class="meta-text">暂无运行中实盘策略回撤样本</span>`;
    } else {
      ddListEl.innerHTML = dds
        .map((d) => {
          const st = String(d.status || "OK").toLowerCase();
          const cls = st === "alert" ? "alert" : st === "warn" ? "warn" : "";
          const icon = st === "alert" ? "🚨" : st === "warn" ? "⚠️" : "✓";
          return `<span class="drift-dd-pill mono ${cls}">${icon} ${escHtml(d.strategy_id)}: -${Number(d.drawdown_pct || 0).toFixed(1)}% / ${Number(d.alert_pct || 0).toFixed(0)}%</span>`;
        })
        .join("");
    }
  }

  const alertsEl = document.getElementById("drift-alerts-list");
  if (alertsEl) {
    const alerts = Array.isArray(drift.alerts) ? drift.alerts : [];
    if (alerts.length === 0) {
      alertsEl.innerHTML = "";
    } else {
      alertsEl.innerHTML = alerts
        .map((a) => {
          const isAlert = String(a.severity || "").toUpperCase() === "ALERT";
          const prefix = isAlert ? "🚨 告警" : "⚠️ 预警";
          return `<div class="drift-alert-item ${isAlert ? "alert" : ""}"><strong>${prefix}：</strong>${escHtml(a.detail || a.code || "")}</div>`;
        })
        .join("");
    }
  }
}

async function refreshDriftMonitor() {
  try {
    const res = await fetch("/api/analytics/drift?days=14");
    if (!res.ok) return;
    const drift = await res.json();
    const expRes = await fetch("/api/analytics/portfolio-exposure");
    const exp = expRes.ok ? await expRes.json() : {};
    renderExposureAndDrift(exp, drift);
  } catch {
    // Ignore transient poll errors
  }
}

let latestParamGroups = [];
let activeParamGroupId = "cs-neutral-50";
const _supportsUserInvalid = typeof CSS !== "undefined" && CSS.supports && CSS.supports("selector(:user-invalid)");

function _linkParamError(el, shown) {
  const errId = el.dataset?.error;
  if (!errId) return;
  const ids = (el.getAttribute("aria-describedby") || "")
    .split(/\s+/)
    .filter((id) => id && id !== errId);
  if (shown) ids.push(errId);
  if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
  else el.removeAttribute("aria-describedby");
}

function _syncParamFieldValidity(el, forceCheck = false) {
  if (!el || !el.matches || !el.matches(".param-input")) return true;
  const valid = el.validity.valid;
  const isInvalid = forceCheck ? !valid : _supportsUserInvalid ? el.matches(":user-invalid") : !valid;
  if (!_supportsUserInvalid || forceCheck) {
    el.classList.toggle("user-invalid-fallback", isInvalid);
  } else if (valid) {
    el.classList.remove("user-invalid-fallback");
  }
  el.setAttribute("aria-invalid", isInvalid ? "true" : "false");
  _linkParamError(el, isInvalid);
  return valid;
}

function renderStrategyParamsForm(groupId) {
  const group = latestParamGroups.find((g) => g.id === groupId) || latestParamGroups[0];
  if (!group) return;
  activeParamGroupId = group.id;

  const pillsEl = document.getElementById("params-group-pills");
  if (pillsEl) {
    pillsEl.innerHTML = latestParamGroups
      .map((g) => {
        const active = g.id === activeParamGroupId;
        const dot = g.customized ? " •" : "";
        return `<button type="button" role="tab" aria-selected="${active ? "true" : "false"}" class="params-group-pill ${active ? "active" : ""}" data-param-group="${escHtml(g.id)}">${escHtml(g.title)}${dot}</button>`;
      })
      .join("");
  }

  const legendEl = document.getElementById("params-fieldset-legend");
  if (legendEl) legendEl.textContent = group.title;
  const descEl = document.getElementById("params-group-desc");
  if (descEl) descEl.textContent = group.description || "";
  const badgeEl = document.getElementById("params-custom-badge");
  if (badgeEl) {
    badgeEl.textContent = group.customized ? "已自定义覆写" : "默认基线";
    badgeEl.className = `tag ${group.customized ? "tag-warn" : ""}`.trim();
  }

  const gridEl = document.getElementById("params-fields-grid");
  if (!gridEl) return;
  const opDisabledAttr = _isLocked() ? "disabled" : "";
  const fields = Array.isArray(group.fields) ? group.fields : [];
  gridEl.innerHTML = fields
    .map((f) => {
      const fid = `param-${escHtml(group.id)}-${escHtml(f.key)}`;
      const hintId = `${fid}-hint`;
      const errId = `${fid}-error`;
      const safeName = escHtml(f.key);
      if (f.kind === "enum") {
        const opts = Array.isArray(f.options) ? f.options : [];
        const radios = opts
          .map((o, idx) => {
            const rid = `${fid}-opt-${idx}`;
            const checked = String(f.value) === String(o.value) ? "checked" : "";
            return `<label class="param-radio-option" for="${rid}"><input type="radio" id="${rid}" name="${safeName}" value="${escHtml(o.value)}" ${checked} ${opDisabledAttr} /><span>${escHtml(o.label)}</span></label>`;
          })
          .join("");
        return `
        <div class="param-field">
          <fieldset class="param-radio-fieldset" aria-describedby="${hintId}">
            <legend>${escHtml(f.label)}</legend>
            <span id="${hintId}" class="param-hint">${escHtml(f.hint || "")}（默认: ${escHtml(f.default)}）</span>
            <div class="param-radio-group">${radios}</div>
          </fieldset>
        </div>`;
      }
      const minAttr = f.min !== undefined ? `min="${escHtml(f.min)}"` : "";
      const maxAttr = f.max !== undefined ? `max="${escHtml(f.max)}"` : "";
      const stepAttr = f.step !== undefined ? `step="${escHtml(f.step)}"` : "";
      const inputMode = f.kind === "int" ? "numeric" : "decimal";
      const rangeMsg = `请输入 ${f.min} 到 ${f.max} 之间的有效${f.kind === "int" ? "整数" : "数值"}。`;
      return `
      <div class="param-field">
        <label for="${fid}">${escHtml(f.label)}</label>
        <span id="${hintId}" class="param-hint">${escHtml(f.hint || "")}（默认: ${escHtml(f.default)}）</span>
        <input
          type="number"
          id="${fid}"
          name="${safeName}"
          class="param-input mono"
          value="${escHtml(f.value)}"
          inputmode="${inputMode}"
          ${minAttr}
          ${maxAttr}
          ${stepAttr}
          required
          aria-invalid="false"
          aria-describedby="${hintId}"
          data-error="${errId}"
          data-kind="${escHtml(f.kind)}"
          ${opDisabledAttr}
        />
        <div id="${errId}" class="param-error-msg">
          <span role="img" aria-label="Error">❌</span> ${escHtml(rangeMsg)}
        </div>
      </div>`;
    })
    .join("");
}

async function loadStrategyParams(preferredGroupId) {
  const feedbackEl = document.getElementById("params-feedback");
  if (feedbackEl) feedbackEl.textContent = "";
  try {
    const res = await fetch("/api/strategies/params");
    if (!res.ok) return;
    const data = await res.json();
    latestParamGroups = Array.isArray(data.groups) ? data.groups : [];
    const targetId =
      preferredGroupId && latestParamGroups.some((g) => g.id === preferredGroupId)
        ? preferredGroupId
        : activeParamGroupId;
    renderStrategyParamsForm(targetId);
  } catch {
    if (feedbackEl) feedbackEl.textContent = "加载参数配置失败";
  }
}

function openStrategyParams(strategyId) {
  _showSettingsPanel();
  switchSettingsTab("params");
  loadStrategyParams(strategyId);
}

window.openStrategyParams = openStrategyParams;
window.refreshDriftMonitor = refreshDriftMonitor;

function switchSettingsTab(tab) {
  document.querySelectorAll(".settings-tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.tab === tab);
  });
  document.querySelectorAll(".settings-tab-pane").forEach((p) => {
    p.classList.toggle("hidden", p.id !== `settings-tab-${tab}`);
  });
  if (tab === "risk") loadRiskStatus();
  if (tab === "db") loadDatabaseSettings();
  if (tab === "strategies") renderStrategyManager();
  if (tab === "params") loadStrategyParams();
  if (tab === "radar") loadRadarGuardConfig();
  if (tab === "debug") loadDebugSettings();
}

const _OP_BUTTON_IDS = [
  "btn-start-all", "btn-start-agg", "btn-stop-all", "btn-flat-rest", "btn-reset-all",
  "btn-connect", "btn-disconnect", "btn-reconcile", "btn-testnet-order",
  "btn-save-risk", "btn-reset-risk", "btn-sync-risk-baseline", "btn-test-webhook", "btn-restart-server",
  "btn-save-db", "btn-save-params", "btn-reset-params", "btn-reset-debug-key",
  "btn-save-radar-guard", "btn-add-price-alert", "btn-clear-radar-events", "quick-guard-only-toggle", "collection-only-toggle",
  "btn-reset-rg-peak", "btn-quick-reset-peak", "btn-test-radar-alert",
];

function _showSettingsPanel() {
  const panel = document.getElementById("settings-panel");
  panel.classList.remove("hidden");
  document.getElementById("btn-toggle-settings").textContent = "收起设置";
  loadRiskStatus();
  loadDatabaseSettings();
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function _hideSettingsPanel() {
  document.getElementById("settings-panel").classList.add("hidden");
  document.getElementById("btn-toggle-settings").textContent = "⚙️ 设置";
}

function _isLocked() {
  return !_authStatusLoaded || (window._authEnabled && !_authVerified);
}

function _applyAuthState() {
  const locked = _isLocked();
  document.body.classList.toggle("readonly", locked);
  const authBtn = document.getElementById("btn-auth");
  if (authBtn) {
    if (!_authStatusLoaded) {
      authBtn.textContent = _authStatusFailed ? "🔄 重试鉴权" : "⏳ 检查权限...";
      authBtn.disabled = !_authStatusFailed;
    } else if (!window._authEnabled) {
      authBtn.textContent = "🔓 未启用密码";
      authBtn.disabled = true;
    } else if (locked) {
      authBtn.textContent = "🔒 登录";
      authBtn.disabled = false;
    } else {
      authBtn.textContent = "登出";
      authBtn.disabled = false;
    }
  }
  const settingsBtn = document.getElementById("btn-toggle-settings");
  if (settingsBtn) settingsBtn.classList.toggle("hidden", locked);
  for (const id of _OP_BUTTON_IDS) {
    const b = document.getElementById(id);
    if (b) b.disabled = locked;
  }
  document.querySelectorAll("[data-op]").forEach((el) => {
    el.disabled = locked;
  });
  if (locked) {
    _debugApiKey = "";
    _debugKeyVisible = false;
    const dbgInput = document.getElementById("debug-api-key");
    if (dbgInput) {
      dbgInput.value = "";
      dbgInput.type = "password";
    }
    const dbgToggle = document.getElementById("btn-toggle-debug-key");
    if (dbgToggle) dbgToggle.textContent = "显示密钥";
    _renderDebugCurlExample();
    _hideSettingsPanel();
  }
}

async function _login() {
  if (!_authStatusLoaded) {
    await _loadAuthStatus();
    if (!_authStatusLoaded || !window._authEnabled) return;
  }
  let creds = await _openAuthModal();
  while (creds && creds.password) {
    const user = (creds.username || "").trim() || "admin";
    const hdr = _encodeBasicAuth(user, creds.password);
    if (await _verifyAuthHeader(hdr)) {
      _dashAuthUser = user;
      _dashAuthHeader = hdr;
      _authVerified = true;
      _applyAuthState();
      return;
    }
    creds = await _openAuthModal(true); // wrong password/user -> re-prompt with error
  }
}

function _logout() {
  _dashAuthHeader = "";
  _authVerified = false;
  _applyAuthState();
}

async function _openSettingsGated() {
  if (!_isLocked()) {
    _showSettingsPanel();
    return;
  }
  await _login();
  if (_authVerified) _showSettingsPanel();
}

async function _loadAuthStatus() {
  try {
    const res = await window._rawFetch("/api/status");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const body = await res.json();
    _authStatusLoaded = true;
    _authStatusFailed = false;
    window._authEnabled = !!body.auth_enabled;
    window._statusWarning = String(body.warning || "");
    if (!lastConn) {
      _syncErrorBanner(null);
    } else {
      _syncErrorBanner(lastConn);
    }
  } catch (_e) {
    _authStatusLoaded = false;
    _authStatusFailed = true;
  }
  _applyAuthState();
}

document.getElementById("btn-auth").addEventListener("click", () => {
  if (!_authStatusLoaded) {
    _loadAuthStatus();
  } else if (_authVerified) {
    _logout();
  } else {
    _login();
  }
});

document.getElementById("btn-toggle-settings").addEventListener("click", () => {
  const panel = document.getElementById("settings-panel");
  if (panel.classList.contains("hidden")) {
    _openSettingsGated();
  } else {
    _hideSettingsPanel();
  }
});

document.getElementById("btn-refresh").addEventListener("click", () => {
  if (!_authStatusLoaded) _loadAuthStatus();
  fetchSnapshot();
});

const btnStartAllEl = document.getElementById("btn-start-all");
if (btnStartAllEl) {
  btnStartAllEl.addEventListener("click", async () => {
    const res = await fetch("/api/strategies/all/start", { method: "POST" });
    if (!res.ok) _showBannerError(`一键全开失败: ${await _readErrorDetail(res)}`);
    await fetchSnapshot();
  });
}

const btnStartAggEl = document.getElementById("btn-start-agg");
if (btnStartAggEl) {
  btnStartAggEl.addEventListener("click", async () => {
    const res = await fetch("/api/strategies/aggressive/start", { method: "POST" });
    if (!res.ok) _showBannerError(`全开激进失败: ${await _readErrorDetail(res)}`);
    await fetchSnapshot();
  });
}

const btnStopAllEl = document.getElementById("btn-stop-all");
if (btnStopAllEl) {
  btnStopAllEl.addEventListener("click", async () => {
    btnStopAllEl.disabled = true;
    btnStopAllEl.textContent = "平仓中...";
    try {
      const res = await fetch("/api/positions/flatten", { method: "POST" });
      if (!res.ok) _showBannerError(`一键全平失败: ${await _readErrorDetail(res)}`);
      await fetchSnapshot();
    } finally {
      btnStopAllEl.disabled = _isLocked();
      btnStopAllEl.textContent = "一键全平";
    }
  });
}

const flatRestBtnEl = document.getElementById("btn-flat-rest");
if (flatRestBtnEl) {
  flatRestBtnEl.addEventListener("click", async () => {
    flatRestBtnEl.disabled = true;
    flatRestBtnEl.textContent = "躺平中...";
    try {
      const res = await fetch("/api/flat-and-rest", { method: "POST" });
      if (!res.ok) _showBannerError(`一键躺平失败: ${await _readErrorDetail(res)}`);
      await fetchSnapshot();
    } finally {
      flatRestBtnEl.disabled = _isLocked();
      flatRestBtnEl.textContent = "🛋️ 一键躺平";
    }
  });
}

const resetAllBtnEl = document.getElementById("btn-reset-all");
if (resetAllBtnEl) {
  resetAllBtnEl.addEventListener("click", async () => {
    const confirmed =
      typeof confirm !== "function" ||
      confirm(
        "确认执行「全平清零」？\n\n" +
          "将会：平掉全部策略与交易所持仓、撤销全部挂单、清空历史净值曲线和成交账本。\n" +
          "保留：数据库配置、API 配置、推送设置、后台行情采集与信号账本数据。",
      );
    if (!confirmed) return;
    resetAllBtnEl.disabled = true;
    resetAllBtnEl.textContent = "清零中...";
    try {
      const res = await fetch("/api/reset", { method: "POST" });
      if (!res.ok) _showBannerError(`全平清零失败: ${await _readErrorDetail(res)}`);
      await fetchSnapshot();
    } finally {
      resetAllBtnEl.disabled = _isLocked();
      resetAllBtnEl.textContent = "全平清零";
    }
  });
}

const strategyManageListEl = document.getElementById("strategy-manage-list");
if (strategyManageListEl) {
  strategyManageListEl.addEventListener("change", (e) => {
    const tgt = e.target;
    if (!tgt || !tgt.dataset || tgt.dataset.action !== "toggle-enabled") return;
    const sid = tgt.dataset.strategyId;
    if (sid) setStrategyEnabled(sid, !!tgt.checked);
  });
}

const btnTestnetOrderEl = document.getElementById("btn-testnet-order");
if (btnTestnetOrderEl) {
  btnTestnetOrderEl.addEventListener("click", async () => {
    const res = await fetch("/api/execution/testnet-order/toggle", { method: "POST" });
    if (!res.ok) _showBannerError(`切换失败: ${await _readErrorDetail(res)}`);
    await fetchSnapshot();
  });
}

const recBtnEl = document.getElementById("btn-reconcile");
if (recBtnEl) {
  recBtnEl.addEventListener("click", async () => {
    const repair = recBtnEl.dataset.repair === "1";
    recBtnEl.dataset.busy = "1";
    recBtnEl.disabled = true;
    recBtnEl.textContent = "对账中...";
    try {
      const res = await fetch(`/api/reconcile?repair=${repair ? "true" : "false"}`, { method: "POST" });
      if (!res.ok) _showBannerError(`对账失败: ${await _readErrorDetail(res)}`);
      await fetchSnapshot();
    } finally {
      delete recBtnEl.dataset.busy;
      recBtnEl.textContent = "仓位对账/修复";
      recBtnEl.disabled = _isLocked();
    }
  });
}

document.getElementById("api-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btn-connect");
  btn.disabled = true;
  btn.textContent = "连接中...";
  try {
    const levEl = document.getElementById("leverage");
    const payload = {
      exchange_id: document.getElementById("exchange-id").value,
      market_type: document.getElementById("market-type").value || "future",
      leverage: levEl ? (Number(levEl.value) || 3) : (Number(lastConn && lastConn.leverage) || 3),
      api_key: document.getElementById("api-key").value,
      api_secret: document.getElementById("api-secret").value,
      passphrase: document.getElementById("passphrase").value,
      proxy: document.getElementById("proxy").value || null,
      sandbox: document.getElementById("sandbox").checked,
      remember: document.getElementById("remember").checked,
      flatten_on_leverage_change: false,
    };
    const res = await fetch("/api/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      _showBannerError(`连接交易所失败: ${await _readErrorDetail(res)}`);
    } else {
      const connResult = await res.json().catch(() => null);
      if (connResult && connResult.notice) {
        alert(connResult.notice);
      }
    }
    await fetchSnapshot();
  } finally {
    btn.disabled = _isLocked();
    btn.textContent = "连接交易所";
  }
});

document.getElementById("btn-disconnect").addEventListener("click", async () => {
  const res = await fetch("/api/disconnect", { method: "POST" });
  if (!res.ok) {
    _showBannerError(`断开连接失败: ${await _readErrorDetail(res)}`);
    return;
  }
  document.getElementById("api-key").value = "";
  document.getElementById("api-secret").value = "";
  document.getElementById("passphrase").value = "";
  await fetchSnapshot();
});

async function fetchEquityHistory(rangeKey = equityRange) {
  if (!rangeKey || rangeKey === "live") return;
  try {
    const resp = await fetch(`/api/history/equity?range=${encodeURIComponent(rangeKey)}`);
    if (!resp.ok) return;
    const pts = await resp.json();
    if (equityRange === rangeKey) {
      renderEquityChart(pts);
    }
  } catch (err) {
    console.warn("equity history fetch failed", err);
  }
}

async function setEquityRange(rangeKey) {
  equityRange = rangeKey || "live";
  document.querySelectorAll(".range-pills .filter-pill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.range === equityRange);
  });
  const metaEl = document.getElementById("equity-meta");
  if (equityRange === "live") {
    if (metaEl) metaEl.textContent = "WebSocket 实时推送";
    await fetchSnapshot();
    return;
  }
  if (metaEl) metaEl.textContent = `SQLite 持久化曲线 (${equityRange.toUpperCase()})`;
  lastEquityHistoryTs = Date.now();
  await fetchEquityHistory(equityRange);
}

async function fetchStrategyAttribution() {
  try {
    const resp = await fetch("/api/analytics/strategies?days=30");
    if (!resp.ok) return;
    const rows = await resp.json();
    const tbody = document.getElementById("attribution-body");
    if (!tbody) return;
    if (!rows || rows.length === 0) {
      tbody.innerHTML =
        '<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:14px 0;">暂无已落盘成交记录（开启策略产生交易后自动归因）</td></tr>';
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const realizedPnl = Number(r.total_realized_pnl || 0);
        const winRate = Number(r.win_rate_pct || 0);
        const profitFactor = Number(r.profit_factor || 0);
        const makerRatio = Number(r.maker_ratio_pct || 0);
        const totalFees = Number(r.total_fees || 0);
        const pnlCls = realizedPnl >= 0 ? "up" : "down";
        return `
        <tr>
          <td class="card-primary" data-label="策略"><strong>${escHtml(r.strategy_name)}</strong></td>
          <td class="num" data-label="成交 / 平仓">${Number(r.trades_count || 0)} / ${Number(r.closed_trades || 0)}</td>
          <td class="num" data-label="胜率">${(Number.isFinite(winRate) ? winRate : 0).toFixed(1)}%</td>
          <td class="num" data-label="盈亏比">${(Number.isFinite(profitFactor) ? profitFactor : 0).toFixed(2)}</td>
          <td class="num" data-label="Maker 占比">${(Number.isFinite(makerRatio) ? makerRatio : 0).toFixed(1)}%</td>
          <td class="num card-accent ${pnlCls}" data-label="净盈亏">${fmtSigned(realizedPnl)} <span class="unit">USDT</span></td>
          <td class="num" data-label="手续费">${(Number.isFinite(totalFees) ? totalFees : 0).toFixed(3)} <span class="unit">USDT</span></td>
        </tr>`;
      })
      .join("");
  } catch (err) {
    console.warn("attribution fetch failed", err);
  }
}

async function loadRiskStatus() {
  try {
    const resp = await fetch("/api/risk");
    if (!resp.ok) return;
    const st = await resp.json();
    const badge = document.getElementById("risk-status-badge");
    const meta = document.getElementById("risk-metrics-meta");
    const collecting = Boolean(lastConn?.collection_only);
    if (badge && collecting) {
      badge.textContent = "仅采集 · 自动保护暂停";
      badge.className = "tag tag-warn";
      badge.title = "风控指标未更新，自动平仓和推送已暂停";
    } else if (badge) {
      badge.textContent = st.tripped ? "⛔ 已触发熔断" : "风控正常";
      badge.className = st.tripped ? "tag down" : "tag up";
      badge.title = st.tripped ? (st.trip_reason || "已触发账户级风控熔断") : "风控状态正常";
    }
    if (meta && collecting) {
      meta.textContent = "权益继续记录，风控指标暂停更新";
    } else if (meta) {
      const baseNote =
        Number(st.peak_equity || 0) > 0
          ? `（日初 $${Number(st.daily_start_equity || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })} · 峰值 $${Number(st.peak_equity || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}）`
          : "";
      meta.textContent = `今日亏损 -${Number(st.daily_loss_pct || 0).toFixed(2)}% · 总回撤 -${Number(st.total_dd_pct || 0).toFixed(2)}%${baseNote}`;
    }
    const cfg = st.config || {};
    document.getElementById("risk-max-daily").value = cfg.max_daily_loss_pct ?? 6.0;
    document.getElementById("risk-max-dd").value = cfg.max_total_dd_pct ?? 22.0;
    const actionSel = document.getElementById("risk-trip-action");
    if (actionSel) {
      actionSel.value =
        cfg.trip_action || (cfg.auto_pause_on_trip === false ? "halt_new_only" : "flatten_and_pause");
    }
    document.getElementById("risk-webhook-url").value = cfg.webhook_url || "";
    document.getElementById("risk-webhook-type").value = cfg.webhook_type || "auto";
    document.getElementById("risk-tg-chat-id").value = cfg.telegram_chat_id || "";
    document.getElementById("risk-enabled").checked = cfg.enabled !== false;
    document.getElementById("risk-notify-trades").checked = cfg.notify_trades !== false;
  } catch (err) {
    console.warn("load risk failed", err);
  }
}

window.setEquityRange = setEquityRange;

function startFallbackPoll() {
  if (document.hidden) return;
  if (!pollTimer) {
    pollTimer = setInterval(() => {
      if (!document.hidden) fetchSnapshot();
    }, POLL_INTERVAL_MS);
  }
}

function stopFallbackPoll() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function connectSnapshotWs() {
  if (snapshotWs && (snapshotWs.readyState === WebSocket.OPEN || snapshotWs.readyState === WebSocket.CONNECTING)) {
    return;
  }
  if (document.hidden) return;
  clearTimeout(wsReconnectTimer);
  wsReconnectTimer = null;
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${location.host}/ws/snapshot`;
  try {
    const ws = new WebSocket(wsUrl);
    snapshotWs = ws;
    ws.onopen = () => {
      if (snapshotWs !== ws) {
        try {
          ws.close();
        } catch (_e) {}
        return;
      }
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
      stopFallbackPoll();
    };
    ws.onmessage = (ev) => {
      if (snapshotWs !== ws || document.hidden) return;
      try {
        renderSnapshot(JSON.parse(ev.data));
      } catch (err) {
        console.warn("ws snapshot parse failed", err);
      }
    };
    ws.onerror = () => {
      if (snapshotWs !== ws) return;
      try {
        ws.close();
      } catch (_e) {}
    };
    ws.onclose = () => {
      if (snapshotWs !== ws) return;
      snapshotWs = null;
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
      if (!document.hidden) {
        startFallbackPoll();
        wsReconnectTimer = setTimeout(connectSnapshotWs, 4000);
      }
    };
  } catch (_err) {
    snapshotWs = null;
    if (!document.hidden) {
      startFallbackPoll();
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = setTimeout(connectSnapshotWs, 4000);
    }
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
    const oldWs = snapshotWs;
    snapshotWs = null;
    if (oldWs) {
      try {
        oldWs.close();
      } catch (_e) {}
    }
    stopFallbackPoll();
  } else {
    fetchSnapshot();
    connectSnapshotWs();
  }
});

function collectRiskPayload() {
  const actionEl = document.getElementById("risk-trip-action");
  const tripAction = (actionEl && actionEl.value) || "tiered";
  return {
    enabled: document.getElementById("risk-enabled").checked,
    max_daily_loss_pct: Number(document.getElementById("risk-max-daily").value) || 6.0,
    max_total_dd_pct: Number(document.getElementById("risk-max-dd").value) || 22.0,
    trip_action: tripAction,
    auto_pause_on_trip: tripAction !== "halt_new_only",
    webhook_url: document.getElementById("risk-webhook-url").value.trim(),
    webhook_type: document.getElementById("risk-webhook-type").value || "auto",
    telegram_chat_id: document.getElementById("risk-tg-chat-id").value.trim(),
    notify_trades: document.getElementById("risk-notify-trades").checked,
    notify_alerts: true,
  };
}

const riskForm = document.getElementById("risk-form");
if (riskForm) {
  riskForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("risk-feedback");
    const payload = collectRiskPayload();
    const resp = await fetch("/api/risk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (fb) {
      fb.textContent = resp.ok
        ? "✅ 风控参数与 Webhook 已保存并持久化"
        : `❌ 保存失败: ${await _readErrorDetail(resp)}`;
    }
    await loadRiskStatus();
    await fetchSnapshot();
  });
}

const testWebhookBtn = document.getElementById("btn-test-webhook");
if (testWebhookBtn) {
  testWebhookBtn.addEventListener("click", async () => {
    const fb = document.getElementById("risk-feedback");
    if (fb) fb.textContent = "正在自动保存并发送测试通知...";
    const saveResp = await fetch("/api/risk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectRiskPayload()),
    });
    if (!saveResp.ok) {
      if (fb) fb.textContent = `❌ 保存风控失败: ${await _readErrorDetail(saveResp)}`;
      return;
    }
    const resp = await fetch("/api/notifications/test", { method: "POST" });
    if (!resp.ok) {
      if (fb) fb.textContent = `❌ 推送失败: ${await _readErrorDetail(resp)}`;
      return;
    }
    const data = await resp.json();
    if (fb) fb.textContent = data.ok ? `✅ 推送成功 (${data.detail})` : `❌ 推送失败: ${data.detail}`;
  });
}

const resetRiskBtn = document.getElementById("btn-reset-risk");
if (resetRiskBtn) {
  resetRiskBtn.addEventListener("click", async () => {
    const fb = document.getElementById("risk-feedback");
    const resp = await fetch("/api/risk/reset", { method: "POST" });
    if (fb) {
      fb.textContent = resp.ok
        ? "✅ 已解除熔断并重置净值基线"
        : `❌ 解除熔断失败: ${await _readErrorDetail(resp)}`;
    }
    await loadRiskStatus();
    await fetchSnapshot();
  });
}

const syncBaselineBtn = document.getElementById("btn-sync-risk-baseline");
if (syncBaselineBtn) {
  syncBaselineBtn.addEventListener("click", async () => {
    const fb = document.getElementById("risk-feedback");
    const resp = await fetch("/api/risk/sync-baseline", { method: "POST" });
    if (fb) {
      fb.textContent = resp.ok
        ? "✅ 已同步当前净值为日初与峰值基准"
        : `❌ 同步基准失败: ${await _readErrorDetail(resp)}`;
    }
    await loadRiskStatus();
    await fetchSnapshot();
  });
}

async function loadDatabaseSettings() {
  try {
    const resp = await fetch("/api/settings/database");
    if (!resp.ok) return;
    const d = await resp.json();
    document.getElementById("db-current-url").textContent = d.url || "--";
    document.getElementById("db-dialect").value = d.dialect || "sqlite";
    document.getElementById("db-host").value = d.host || "";
    document.getElementById("db-port").value = d.port || "";
    document.getElementById("db-name").value = d.database || "";
    document.getElementById("db-user").value = d.user || "";
    document.getElementById("db-password").value = "";
    const badge = document.getElementById("db-env-badge");
    if (badge) {
      badge.textContent = d.from_env ? "环境变量 DATABASE_URL" : "db_config.json / 默认";
      badge.className = d.from_env ? "tag" : "tag up";
    }
  } catch (err) {
    console.warn("load database settings failed", err);
  }
}

function collectDatabasePayload() {
  return {
    dialect: document.getElementById("db-dialect").value,
    host: document.getElementById("db-host").value.trim(),
    port: Number(document.getElementById("db-port").value) || 0,
    database: document.getElementById("db-name").value.trim(),
    user: document.getElementById("db-user").value.trim(),
    password: document.getElementById("db-password").value,
    migrate: document.getElementById("db-migrate").checked,
  };
}

async function saveDatabaseConfig() {
  const resp = await fetch("/api/settings/database", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(collectDatabasePayload()),
  });
  if (!resp.ok) {
    return { ok: false, detail: await _readErrorDetail(resp) };
  }
  return await resp.json();
}

const dbForm = document.getElementById("db-form");
if (dbForm) {
  dbForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("db-feedback");
    const btn = dbForm.querySelector("button[type=submit]");
    btn.disabled = true;
    btn.textContent = "测试中...";
    try {
      const data = await saveDatabaseConfig();
      if (data.ok) {
        const rows = data.migrated_rows > 0 ? `，已迁移 ${data.migrated_rows} 行数据` : "";
        fb.textContent = `✅ 连接成功，已保存并立即生效 ${data.url}${rows}`;
        fb.style.color = "#10b981";
        document.getElementById("db-current-url").textContent = data.url;
      } else {
        fb.textContent = `❌ 连接失败: ${data.detail}`;
        fb.style.color = "#f43f5e";
      }
    } finally {
      btn.disabled = _isLocked();
      btn.textContent = "测试并保存";
    }
  });
}

window.switchSettingsTab = switchSettingsTab;

let _debugApiKey = "";
let _debugKeyVisible = false;

function _renderDebugCurlExample() {
  const pre = document.getElementById("debug-curl-example");
  if (!pre) return;
  const origin =
    typeof window !== "undefined" && window.location && window.location.origin
      ? window.location.origin
      : "http://127.0.0.1:8000";
  const shownKey =
    _debugKeyVisible && _debugApiKey ? _debugApiKey : "<YOUR_DEBUG_KEY>";
  pre.textContent = `curl -sS -H "X-Debug-Key: ${shownKey}" "${origin}/api/debug/postmortem?days=7"`;
}

async function _copyTextToClipboard(text) {
  if (!text) return false;
  if (
    typeof navigator !== "undefined" &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === "function"
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_err) {
      // Fall through to execCommand fallback
    }
  }
  if (typeof document.createElement !== "function" || !document.body) return false;
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = typeof document.execCommand === "function" && document.execCommand("copy");
  } catch (_err) {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

function _applyDebugKeyPayload(data) {
  _debugApiKey = String((data && data.key) || "");
  const input = document.getElementById("debug-api-key");
  if (input) {
    input.value = _debugApiKey;
    input.type = _debugKeyVisible ? "text" : "password";
  }
  const createdEl = document.getElementById("debug-key-created-at");
  if (createdEl) {
    createdEl.textContent = (data && data.created_at_iso) || "--";
  }
  _renderDebugCurlExample();
}

async function loadDebugSettings() {
  const fb = document.getElementById("debug-feedback");
  try {
    const resp = await fetch("/api/settings/debug");
    if (!resp.ok) {
      if (fb) {
        fb.textContent = `❌ 获取调试密钥失败: ${await _readErrorDetail(resp)}`;
        fb.style.color = "#f43f5e";
      }
      return;
    }
    const data = await resp.json();
    _applyDebugKeyPayload(data);
  } catch (err) {
    console.warn("load debug settings failed", err);
  }
}

const toggleDebugKeyBtn = document.getElementById("btn-toggle-debug-key");
if (toggleDebugKeyBtn) {
  toggleDebugKeyBtn.addEventListener("click", () => {
    _debugKeyVisible = !_debugKeyVisible;
    const input = document.getElementById("debug-api-key");
    if (input) input.type = _debugKeyVisible ? "text" : "password";
    toggleDebugKeyBtn.textContent = _debugKeyVisible ? "隐藏密钥" : "显示密钥";
    _renderDebugCurlExample();
  });
}

const copyDebugKeyBtn = document.getElementById("btn-copy-debug-key");
if (copyDebugKeyBtn) {
  copyDebugKeyBtn.addEventListener("click", async () => {
    const fb = document.getElementById("debug-feedback");
    if (!_debugApiKey) {
      await loadDebugSettings();
    }
    const ok = await _copyTextToClipboard(_debugApiKey);
    if (fb) {
      fb.textContent = ok ? "✅ 已复制调试密钥到剪贴板" : "❌ 复制失败，请点击「显示密钥」后手动复制";
      fb.style.color = ok ? "#10b981" : "#f43f5e";
    }
  });
}

const copyDebugCurlBtn = document.getElementById("btn-copy-debug-curl");
if (copyDebugCurlBtn) {
  copyDebugCurlBtn.addEventListener("click", async () => {
    const fb = document.getElementById("debug-feedback");
    if (!_debugApiKey) {
      await loadDebugSettings();
    }
    const origin =
      typeof window !== "undefined" && window.location && window.location.origin
        ? window.location.origin
        : "http://127.0.0.1:8000";
    const cmd = `curl -sS -H "X-Debug-Key: ${_debugApiKey}" "${origin}/api/debug/postmortem?days=7"`;
    const ok = await _copyTextToClipboard(cmd);
    if (fb) {
      fb.textContent = ok ? "✅ 已复制带密钥的复盘 curl 命令" : "❌ 复制命令失败，请手动复制";
      fb.style.color = ok ? "#10b981" : "#f43f5e";
    }
  });
}

const testDebugApiBtn = document.getElementById("btn-test-debug-api");
if (testDebugApiBtn) {
  testDebugApiBtn.addEventListener("click", async () => {
    const fb = document.getElementById("debug-feedback");
    if (!_debugApiKey) {
      await loadDebugSettings();
    }
    if (!_debugApiKey) {
      if (fb) {
        fb.textContent = "❌ 尚未获取到调试密钥";
        fb.style.color = "#f43f5e";
      }
      return;
    }
    testDebugApiBtn.disabled = true;
    testDebugApiBtn.textContent = "检测中...";
    try {
      const doFetch = window._rawFetch || window.fetch.bind(window);
      const resp = await doFetch("/api/debug/system", {
        headers: { "X-Debug-Key": _debugApiKey },
      });
      if (!resp.ok) {
        if (fb) {
          fb.textContent = `❌ 调试接口连通失败: HTTP ${resp.status}`;
          fb.style.color = "#f43f5e";
        }
        return;
      }
      const sys = await resp.json();
      const eng = sys.engine_health || {};
      const db = sys.database || {};
      const tableCount = Array.isArray(db.tables) ? db.tables.length : 0;
      if (fb) {
        fb.textContent =
          `✅ 调试接口连接正常 · 模式 ${eng.mode || "--"} · ` +
          `Worker Ticks ${eng.worker_ticks ?? "--"} · 数据库表 ${tableCount} 张`;
        fb.style.color = "#10b981";
      }
    } catch (err) {
      if (fb) {
        fb.textContent = `❌ 调试接口请求异常: ${err}`;
        fb.style.color = "#f43f5e";
      }
    } finally {
      testDebugApiBtn.disabled = false;
      testDebugApiBtn.textContent = "检测连接";
    }
  });
}

const resetDebugKeyBtn = document.getElementById("btn-reset-debug-key");
if (resetDebugKeyBtn) {
  resetDebugKeyBtn.addEventListener("click", async () => {
    if (
      !confirm(
        "确认重置调试密钥？重置后旧密钥会立即失效，已配置的外部复盘脚本需要更新为新密钥。"
      )
    ) {
      return;
    }
    const fb = document.getElementById("debug-feedback");
    resetDebugKeyBtn.disabled = true;
    resetDebugKeyBtn.textContent = "重置中...";
    try {
      const resp = await fetch("/api/settings/debug/reset", { method: "POST" });
      if (!resp.ok) {
        if (fb) {
          fb.textContent = `❌ 重置密钥失败: ${await _readErrorDetail(resp)}`;
          fb.style.color = "#f43f5e";
        }
        return;
      }
      const data = await resp.json();
      _applyDebugKeyPayload(data);
      if (fb) {
        fb.textContent = "✅ 已生成新的调试密钥，旧密钥已立即失效";
        fb.style.color = "#10b981";
      }
    } finally {
      resetDebugKeyBtn.disabled = _isLocked();
      resetDebugKeyBtn.textContent = "重置密钥";
    }
  });
}

const restartBtn = document.getElementById("btn-restart-server");
if (restartBtn) {
  restartBtn.addEventListener("click", async () => {
    if (
      !confirm(
        "重启后端进程？数据库配置已即时生效，重启主要用于清理进程/应用其他改动。" +
          "重启期间约 2 秒断线，策略状态与持仓会自动恢复。"
      )
    ) {
      return;
    }
    const fb = document.getElementById("db-feedback");
    restartBtn.disabled = true;
    restartBtn.textContent = "重启中...";
    try {
      const resp = await fetch("/api/system/restart", { method: "POST" });
      if (!resp.ok) {
        if (fb) {
          fb.textContent = `❌ 重启失败: ${await _readErrorDetail(resp)}`;
          fb.style.color = "#f43f5e";
        }
        restartBtn.disabled = _isLocked();
        restartBtn.textContent = "重启后端服务";
        return;
      }
      if (fb) {
        fb.textContent = "✅ 正在重启后端服务… 请稍候刷新页面。";
        fb.style.color = "#10b981";
      }
    } catch (err) {
      if (fb) {
        fb.textContent = "❌ 重启请求失败（服务可能已在重启）";
        fb.style.color = "#f43f5e";
      }
      restartBtn.disabled = _isLocked();
      restartBtn.textContent = "重启后端服务";
    }
  });
}

// Delegated listeners (avoid inline HTML event string interpolation)
const eqChartSvg = document.getElementById("equity-chart");
if (eqChartSvg) {
  eqChartSvg.addEventListener("mousemove", (e) => {
    if (e.target && e.target.closest("[data-equity-hover]")) {
      window.equityChartHover(e);
    }
  });
  eqChartSvg.addEventListener("mouseleave", () => {
    window.equityChartLeave();
  });
}

const openOrdersBody = document.getElementById("open-orders-body");
if (openOrdersBody) {
  openOrdersBody.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-action='cancel-order']");
    if (!btn || btn.disabled) return;
    cancelOrder(btn.dataset.orderId || "", btn.dataset.symbol || "");
  });
}

const marketsBody = document.getElementById("markets-body");
if (marketsBody) {
  marketsBody.addEventListener("click", (e) => {
    const pill = e.target.closest(".sig-pill[data-sig-idx]");
    if (!pill) return;
    showSignalTooltip(e, Number(pill.dataset.sigIdx), pill.dataset.sigKind || "tech");
  });
}

const logsBodyEl = document.getElementById("logs-body");
if (logsBodyEl) {
  let hoveredLogIdx = null;
  logsBodyEl.addEventListener("mouseover", (e) => {
    const row = e.target.closest("tr.log-row[data-log-idx]");
    if (!row) return;
    const idx = Number(row.dataset.logIdx);
    if (hoveredLogIdx !== idx) {
      hoveredLogIdx = idx;
      showLogTooltip(e, idx);
    }
  });
  logsBodyEl.addEventListener("mousemove", (e) => {
    if (e.target.closest("tr.log-row[data-log-idx]")) {
      moveLogTooltip(e);
    }
  });
  logsBodyEl.addEventListener("mouseout", (e) => {
    const row = e.target.closest("tr.log-row[data-log-idx]");
    if (!row || row.contains(e.relatedTarget)) return;
    hoveredLogIdx = null;
    hideLogTooltip();
  });
  logsBodyEl.addEventListener("click", (e) => {
    const row = e.target.closest("tr.log-row[data-log-idx]");
    if (!row) return;
    toggleLogTooltip(e, Number(row.dataset.logIdx));
  });
}

const logTooltipEl = document.getElementById("log-tooltip");
if (logTooltipEl) {
  logTooltipEl.addEventListener("click", (e) => {
    if (e.target.closest("[data-action='close-tooltip']")) {
      e.stopPropagation();
      closeTooltip();
    }
  });
}

const stratListEl = document.getElementById("strategies-list");
if (stratListEl) {
  stratListEl.addEventListener("click", (e) => {
    const toggleBtn = e.target.closest("[data-action='toggle-strategy']");
    if (toggleBtn && !toggleBtn.disabled) {
      toggleStrategy(toggleBtn.dataset.strategyId || "");
      return;
    }
    const paramsBtn = e.target.closest("[data-action='open-params']");
    if (paramsBtn && !paramsBtn.disabled) {
      openStrategyParams(paramsBtn.dataset.strategyId || "");
      return;
    }
    const shadowBtn = e.target.closest("[data-action='toggle-shadow']");
    if (shadowBtn && !shadowBtn.disabled) {
      toggleStrategyShadow(shadowBtn.dataset.strategyId || "");
      return;
    }
    const notifyBtn = e.target.closest("[data-action='toggle-notify']");
    if (notifyBtn && !notifyBtn.disabled) {
      toggleStrategyNotify(notifyBtn.dataset.strategyId || "");
    }
  });
  stratListEl.addEventListener("pointerdown", (e) => {
    const slider = e.target.closest("[data-alloc-slider]");
    if (!slider || slider.disabled) return;
    startAllocEdit(`slider:${slider.dataset.strategyId || ""}`);
  });
  stratListEl.addEventListener("pointercancel", (e) => {
    const slider = e.target.closest("[data-alloc-slider]");
    if (slider) endAllocEdit(`slider:${slider.dataset.strategyId || ""}`);
  });
  stratListEl.addEventListener("input", (e) => {
    const slider = e.target.closest("[data-alloc-slider]");
    if (!slider || slider.disabled) return;
    onAllocSliderInput(slider.dataset.strategyId || "", slider);
  });
  stratListEl.addEventListener("change", (e) => {
    const slider = e.target.closest("[data-alloc-slider]");
    if (!slider || slider.disabled) return;
    commitAllocPct(slider.dataset.strategyId || "", slider);
  });
  stratListEl.addEventListener("focusin", (e) => {
    const amt = e.target.closest("[data-alloc-amt]");
    if (!amt || amt.disabled) return;
    startAllocEdit(`amt:${amt.dataset.strategyId || ""}`);
  });
  stratListEl.addEventListener("focusout", (e) => {
    const slider = e.target.closest("[data-alloc-slider]");
    if (slider) {
      endAllocEdit(`slider:${slider.dataset.strategyId || ""}`);
      return;
    }
    const amt = e.target.closest("[data-alloc-amt]");
    if (!amt) return;
    if (amt.disabled) {
      endAllocEdit(`amt:${amt.dataset.strategyId || ""}`);
      return;
    }
    commitAllocAmt(amt.dataset.strategyId || "", amt.value);
  });
  stratListEl.addEventListener("keydown", (e) => {
    const amt = e.target.closest("[data-alloc-amt]");
    if (amt && e.key === "Enter") {
      amt.blur();
    }
  });
}

document.addEventListener("pointerup", () => {
  if (editingAllocKeys.size > 0) {
    setTimeout(clearAllocSliderEdits, 0);
  }
});
document.addEventListener("pointercancel", clearAllocSliderEdits);
window.addEventListener("blur", clearAllocSliderEdits);

const settingsTabsEl = document.querySelector(".settings-tabs");
if (settingsTabsEl) {
  settingsTabsEl.addEventListener("click", (e) => {
    const tabBtn = e.target.closest(".settings-tab[data-tab]");
    if (tabBtn) switchSettingsTab(tabBtn.dataset.tab);
  });
}

const refreshDriftBtn = document.getElementById("btn-refresh-drift");
if (refreshDriftBtn) {
  refreshDriftBtn.addEventListener("click", () => {
    refreshDriftMonitor();
  });
}

const paramsGroupPillsEl = document.getElementById("params-group-pills");
if (paramsGroupPillsEl) {
  paramsGroupPillsEl.addEventListener("click", (e) => {
    const pill = e.target.closest("[data-param-group]");
    if (pill) {
      const fb = document.getElementById("params-feedback");
      if (fb) fb.textContent = "";
      renderStrategyParamsForm(pill.dataset.paramGroup || "");
    }
  });
}

const paramsFormEl = document.getElementById("strategy-params-form");
if (paramsFormEl) {
  paramsFormEl.addEventListener(
    "blur",
    (e) => {
      if (e.target && e.target.matches && e.target.matches(".param-input")) {
        _syncParamFieldValidity(e.target, true);
      }
    },
    true
  );
  paramsFormEl.addEventListener("input", (e) => {
    if (e.target && e.target.matches && e.target.matches(".param-input")) {
      if (e.target.validity.valid) {
        _syncParamFieldValidity(e.target, false);
      }
    }
  });
  paramsFormEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    const feedbackEl = document.getElementById("params-feedback");
    const saveBtn = document.getElementById("btn-save-params");
    const inputs = [...paramsFormEl.querySelectorAll(".param-input")];
    let firstInvalid = null;
    for (const inp of inputs) {
      const ok = _syncParamFieldValidity(inp, true);
      if (!ok && !firstInvalid) firstInvalid = inp;
    }
    if (firstInvalid) {
      firstInvalid.focus();
      if (feedbackEl) feedbackEl.textContent = "请修正标红的越界参数后再保存。";
      return;
    }

    const group = latestParamGroups.find((g) => g.id === activeParamGroupId);
    if (!group) return;
    const payload = {};
    const fd = new FormData(paramsFormEl);
    for (const f of group.fields || []) {
      const raw = fd.get(f.key);
      if (raw === null) continue;
      if (f.kind === "int") payload[f.key] = parseInt(String(raw), 10);
      else if (f.kind === "float") payload[f.key] = parseFloat(String(raw));
      else payload[f.key] = String(raw);
    }

    if (saveBtn) saveBtn.disabled = true;
    if (feedbackEl) feedbackEl.textContent = "正在校验并保存…";
    try {
      const res = await fetch(`/api/strategies/${encodeURIComponent(activeParamGroupId)}/params`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ params: payload }),
      });
      if (!res.ok) {
        const msg = await _readErrorDetail(res);
        if (feedbackEl) feedbackEl.textContent = `保存失败：${msg}`;
        return;
      }
      const updated = await res.json();
      latestParamGroups = latestParamGroups.map((g) => (g.id === updated.id ? updated : g));
      renderStrategyParamsForm(updated.id);
      if (feedbackEl) feedbackEl.textContent = "✅ 参数已保存并生效。";
      await fetchSnapshot();
    } catch {
      if (feedbackEl) feedbackEl.textContent = "保存请求异常，请重试。";
    } finally {
      if (saveBtn) saveBtn.disabled = _isLocked();
    }
  });
}

const resetParamsBtn = document.getElementById("btn-reset-params");
if (resetParamsBtn) {
  resetParamsBtn.addEventListener("click", async () => {
    const feedbackEl = document.getElementById("params-feedback");
    resetParamsBtn.disabled = true;
    if (feedbackEl) feedbackEl.textContent = "正在恢复默认基线…";
    try {
      const res = await fetch(
        `/api/strategies/${encodeURIComponent(activeParamGroupId)}/params/reset`,
        { method: "POST" }
      );
      if (!res.ok) {
        if (feedbackEl) feedbackEl.textContent = `恢复失败：${await _readErrorDetail(res)}`;
        return;
      }
      const updated = await res.json();
      latestParamGroups = latestParamGroups.map((g) => (g.id === updated.id ? updated : g));
      renderStrategyParamsForm(updated.id);
      if (feedbackEl) feedbackEl.textContent = "↩️ 已恢复默认基线参数。";
      await fetchSnapshot();
    } catch {
      if (feedbackEl) feedbackEl.textContent = "恢复请求异常，请重试。";
    } finally {
      resetParamsBtn.disabled = _isLocked();
    }
  });
}

const rangePillsEl = document.querySelector(".range-pills");
if (rangePillsEl) {
  rangePillsEl.addEventListener("click", (e) => {
    const pill = e.target.closest("[data-range]");
    if (pill) setEquityRange(pill.dataset.range);
  });
}

const orphanScanBtn = document.getElementById("orphan-scan-btn");
if (orphanScanBtn) {
  orphanScanBtn.addEventListener("click", () => {
    if (!orphanScanBtn.disabled) scanOrphanOrders();
  });
}

const stratFilterBarEl = document.getElementById("strategy-filter-bar");
if (stratFilterBarEl) {
  stratFilterBarEl.addEventListener("click", (e) => {
    const pill = e.target.closest("[data-filter]");
    if (pill) setStrategyFilter(pill.dataset.filter);
  });
}

const mobileNavEl = document.getElementById("mobile-nav");
if (mobileNavEl) {
  mobileNavEl.addEventListener("click", (e) => {
    const navBtn = e.target.closest("[data-view]");
    if (navBtn) setMobileView(navBtn.dataset.view);
  });
}

// Global interaction gate: when locked (not logged in or auth status unresolved),
// block click, input, change, submit, and non-navigation keys except login/refresh/view-only.
function _isViewOnlyAllowedTarget(target) {
  if (!target || typeof target.closest !== "function") return true;
  if (target.closest("#auth-modal")) return true;
  if (target.closest("#log-tooltip")) return true;
  const el = target.closest("button, a, [onclick], [data-op], input, select, textarea, .view-only");
  if (!el) return true;
  if (el.id === "btn-auth" || el.id === "btn-refresh") return true;
  if (el.classList.contains("view-only") || el.closest(".view-only")) return true;
  return false;
}

for (const evtName of ["click", "input", "change"]) {
  document.addEventListener(
    evtName,
    (e) => {
      if (!_isLocked()) return;
      if (_isViewOnlyAllowedTarget(e.target)) return;
      e.preventDefault();
      e.stopImmediatePropagation();
    },
    true
  );
}

document.addEventListener(
  "submit",
  (e) => {
    if (!_isLocked()) return;
    if (e.target && typeof e.target.closest === "function" && e.target.closest("#auth-modal")) {
      return;
    }
    e.preventDefault();
    e.stopImmediatePropagation();
  },
  true
);

const _BLOCKED_LOCKED_KEYS = new Set([
  "Enter",
  " ",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Home",
  "End",
  "PageUp",
  "PageDown",
]);
document.addEventListener(
  "keydown",
  (e) => {
    if (!_isLocked()) return;
    if (!_BLOCKED_LOCKED_KEYS.has(e.key)) return;
    if (_isViewOnlyAllowedTarget(e.target)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
  },
  true
);

document.body.dataset.activeView = activeMobileView;
if (
  typeof HTMLInputElement !== "undefined" &&
  !("switch" in HTMLInputElement.prototype) &&
  document.documentElement &&
  document.documentElement.classList
) {
  document.documentElement.classList.add("no-native-switch");
}

function _initActionHintPopovers() {
  const hasNativeInterest =
    typeof HTMLButtonElement !== "undefined" &&
    "interestForElement" in HTMLButtonElement.prototype;
  const hasAnchorPos =
    typeof CSS !== "undefined" &&
    typeof CSS.supports === "function" &&
    CSS.supports("position-area: block-start");
  if (hasNativeInterest && hasAnchorPos) return;
  const triggers = document.querySelectorAll("[interestfor]");
  if (!triggers || typeof triggers.forEach !== "function") return;

  let activeTip = null;
  let hideTimer = null;

  function _placeFallback(trigger, tip) {
    if (hasAnchorPos || typeof trigger.getBoundingClientRect !== "function") return;
    const r = trigger.getBoundingClientRect();
    tip.style.position = "fixed";
    tip.style.inset = "auto";
    tip.style.margin = "0";
    const left = Math.max(8, Math.min(window.innerWidth - 292, r.left));
    const top = r.top > 96 ? Math.max(8, r.top - 82) : r.bottom + 8;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  }

  function _openTip(trigger, tip) {
    if (hideTimer) {
      clearTimeout(hideTimer);
      hideTimer = null;
    }
    if (activeTip && activeTip !== tip) _closeTip(activeTip);
    activeTip = tip;
    if (typeof tip.showPopover === "function") {
      try {
        tip.showPopover();
      } catch (_e) {
        tip.classList.add("is-open");
      }
    } else {
      tip.classList.add("is-open");
    }
    _placeFallback(trigger, tip);
  }

  function _closeTip(tip) {
    if (!tip) return;
    if (typeof tip.hidePopover === "function") {
      try {
        tip.hidePopover();
      } catch (_e) {}
    }
    tip.classList.remove("is-open");
    if (activeTip === tip) activeTip = null;
  }

  function _scheduleClose(tip) {
    if (hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(() => _closeTip(tip), 140);
  }

  triggers.forEach((trigger) => {
    const tipId = trigger.getAttribute ? trigger.getAttribute("interestfor") : "";
    const tip = tipId ? document.getElementById(tipId) : null;
    if (!tip) return;
    trigger.addEventListener("mouseenter", () => _openTip(trigger, tip));
    trigger.addEventListener("focusin", () => _openTip(trigger, tip));
    trigger.addEventListener("mouseleave", () => _scheduleClose(tip));
    trigger.addEventListener("focusout", () => _scheduleClose(tip));
    tip.addEventListener("mouseenter", () => {
      if (hideTimer) {
        clearTimeout(hideTimer);
        hideTimer = null;
      }
    });
    tip.addEventListener("mouseleave", () => _scheduleClose(tip));
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && activeTip) _closeTip(activeTip);
  });
}

// --- Radar & Manual Position Bodyguard -----------------------------------
let latestRadarGuard = { config: {}, guarded_positions: [], events: [], webhook_configured: false };
let _rgCloseTarget = null;
let _rgOverrideSymbol = "";
let _rgOverrideMap = {};

function _fmtPxSmart(val) {
  const n = Number(val);
  if (!Number.isFinite(n) || n <= 0) return "--";
  return n < 10 ? n.toFixed(4) : fmtUsd(n);
}

function renderRadarGuard(rg, conn) {
  if (rg && typeof rg === "object") latestRadarGuard = rg;
  const cfg = (latestRadarGuard && latestRadarGuard.config) || {};
  const guarded = Array.isArray(latestRadarGuard.guarded_positions) ? latestRadarGuard.guarded_positions : [];
  const events = Array.isArray(latestRadarGuard.events) ? latestRadarGuard.events : [];
  const webhookOk = Boolean(latestRadarGuard.webhook_configured);
  const guardOnly = Boolean(cfg.guard_only_mode ?? (conn && conn.guard_only_mode));
  const collecting = Boolean(latestRadarGuard.collection_only ?? conn?.collection_only);
  const collectionToggle = document.getElementById("collection-only-toggle");
  if (collectionToggle && !collectionToggle.dataset.busy) {
    collectionToggle.checked = collecting;
    collectionToggle.disabled = _isLocked();
  }
  const bgEnabled = !collecting && cfg.bodyguard_enabled !== false;
  const bgAuto = Boolean(cfg.bodyguard_auto_close);
  const lockedNow = _isLocked();

  _rgOverrideMap = {};
  for (const p of guarded) {
    if (p && p.symbol) _rgOverrideMap[p.symbol] = p.override || null;
  }

  const modeBadge = document.getElementById("rg-mode-badge");
  if (modeBadge) {
    modeBadge.textContent = collecting ? "仅采集 · 已静默 · 自动保护暂停" : guardOnly ? "🛡️ 辅助盯盘模式（策略禁开仓）" : "常规策略模式";
    modeBadge.className = collecting || guardOnly ? "tag tag-warn" : "tag";
  }
  const bgBadge = document.getElementById("rg-bg-badge");
  if (bgBadge) {
    if (!bgEnabled) {
      bgBadge.textContent = "保镖：已关闭";
      bgBadge.className = "tag";
    } else if (bgAuto) {
      bgBadge.textContent = "保镖：自动平仓(reduceOnly)";
      bgBadge.className = "tag tag-danger";
    } else {
      bgBadge.textContent = "保镖：仅提醒不平仓";
      bgBadge.className = "tag up";
    }
  }
  const tgBadge = document.getElementById("rg-tg-badge");
  if (tgBadge) {
    tgBadge.textContent = webhookOk ? "Telegram 已配置" : "Telegram 待配置";
    tgBadge.className = webhookOk ? "tag up" : "tag";
  }
  const muteBadge = document.getElementById("rg-mute-badge");
  if (muteBadge) {
    const ms = latestRadarGuard.mute_status || {};
    if (ms.muted) {
      const rsn = String(ms.reason || "免打扰");
      muteBadge.textContent = rsn.includes("夜间") ? `🌙 ${rsn}` : `🔕 ${rsn}`;
      muteBadge.className = "tag tag-warn";
    } else {
      muteBadge.className = "tag hidden";
    }
  }
  const quickToggle = document.getElementById("quick-guard-only-toggle");
  if (quickToggle) {
    quickToggle.checked = guardOnly;
    quickToggle.disabled = lockedNow || collecting;
  }

  const watchMeta = document.getElementById("rg-watch-meta");
  if (watchMeta) {
    const syms = Array.isArray(cfg.watch_symbols) ? cfg.watch_symbols : [];
    const cd = Number(cfg.cooldown_sec || 900);
    const shortSyms = syms.map((s) => String(s).replace("/USDT", "")).join(" / ");
    watchMeta.textContent = cfg.radar_enabled === false
      ? "异动雷达已暂停（到价提醒仍生效）"
      : `监控 ${shortSyms || "--"} · 冷却 ${Math.round(cd / 60)}m`;
  }

  const posCountEl = document.getElementById("rg-pos-count");
  if (posCountEl) posCountEl.textContent = `${guarded.length} 持仓`;

  const posSummaryEl = document.getElementById("rg-pos-summary");
  if (posSummaryEl) {
    const parts = [];
    if (cfg.enable_loss_usd_alert !== false) parts.push(`浮亏≤-$${Number(cfg.hard_stop_loss_usd || 0)}`);
    if (cfg.enable_loss_pct_alert !== false) parts.push(`浮亏≤-${Number(cfg.hard_stop_loss_pct || 0)}%`);
    if (cfg.enable_trailing_usd_alert !== false) parts.push(`回吐≥$${Number(cfg.trailing_drawdown_usd || 0)}`);
    if (cfg.enable_trailing_pct_alert !== false) parts.push(`回撤≥${Number(cfg.trailing_callback_pct || 0)}%`);
    if (cfg.enable_account_dd_pct_alert !== false) parts.push(`账户回撤≥${Number(cfg.account_max_dd_pct || 0)}%`);
    if (cfg.enable_total_upnl_loss_alert !== false) parts.push(`总浮亏≤-$${Number(cfg.total_upnl_loss_usd || 0)}`);
    posSummaryEl.textContent = parts.length > 0 ? `生效规则：${parts.join(" · ")}` : "未启用任何通知规则";
  }

  const accGuard = (latestRadarGuard && latestRadarGuard.account_guard) || {};
  const peakEq = Number(accGuard.peak_equity || 0);
  const ddUsd = Number(accGuard.drawdown_usd || 0);
  const ddPct = Number(accGuard.drawdown_pct || 0);
  const totalUpnl = Number(accGuard.total_upnl_usd || 0);
  const dailyPnlAcc = Number(accGuard.daily_pnl_usd || 0);
  const accPeakEl = document.getElementById("rg-acc-peak");
  if (accPeakEl) accPeakEl.textContent = peakEq > 0 ? `$${fmtUsd(peakEq)}` : "--";
  const accDdEl = document.getElementById("rg-acc-dd");
  if (accDdEl) {
    accDdEl.textContent = ddUsd > 0.005 ? `-$${fmtUsd(ddUsd)} (-${ddPct.toFixed(2)}%)` : "$0.00 (0.00%)";
    accDdEl.className = `mono ${ddUsd > 0.005 ? "down" : "up"}`;
  }
  const accUpnlEl = document.getElementById("rg-acc-upnl");
  if (accUpnlEl) {
    accUpnlEl.textContent = `${totalUpnl >= 0 ? "+" : "-"}$${fmtUsd(Math.abs(totalUpnl))}`;
    accUpnlEl.className = `mono ${totalUpnl >= 0 ? "up" : "down"}`;
  }
  const accDailyEl = document.getElementById("rg-acc-daily");
  if (accDailyEl) {
    accDailyEl.textContent = `${dailyPnlAcc >= 0 ? "+" : "-"}$${fmtUsd(Math.abs(dailyPnlAcc))}`;
    accDailyEl.className = `mono ${dailyPnlAcc >= 0 ? "up" : "down"}`;
  }
  const settingsAccMeta = document.getElementById("rg-settings-acc-meta");
  if (settingsAccMeta) {
    settingsAccMeta.textContent = peakEq > 0
      ? `当前峰值：$${fmtUsd(peakEq)} · 当前回撤：-$${fmtUsd(ddUsd)} (-${ddPct.toFixed(2)}%)`
      : "当前峰值：待同步 · 当前回撤：--";
  }

  const posBody = document.getElementById("rg-positions-body");
  if (posBody) {
    if (guarded.length === 0) {
      posBody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:16px 0;">暂无交易所活跃持仓（你在币安手动开仓后将自动接管监控）</td></tr>`;
    } else {
      posBody.innerHTML = guarded
        .map((p) => {
          const sym = escHtml(p.symbol);
          const isLong = p.side === "LONG";
          const upnl = Number(p.unrealized_pnl || 0);
          const pnlPct = Number(p.pnl_pct || 0);
          const peakPct = Number(p.peak_pnl_pct || 0);
          const peakUsd = Number(p.peak_unrealized_pnl || 0);
          const ddPosUsd = Number(p.drawdown_from_peak_usd || 0);
          const ddPosPct = Number(p.drawdown_from_peak_pct || 0);
          const pnlCls = upnl >= 0 ? "up" : "down";
          const slTxt = p.trailing_stop_price
            ? `移 ${_fmtPxSmart(p.trailing_stop_price)}`
            : (p.stop_loss_price ? `损 ${_fmtPxSmart(p.stop_loss_price)}` : "损 --");
          const tpTxt = p.take_profit_price ? `盈 ${_fmtPxSmart(p.take_profit_price)}` : "盈 --";
          const distStop = p.dist_to_stop_pct !== null && p.dist_to_stop_pct !== undefined
            ? `距损 ${Number(p.dist_to_stop_pct).toFixed(2)}%`
            : "";
          const distTp = p.dist_to_tp_pct !== null && p.dist_to_tp_pct !== undefined
            ? `距盈 ${Number(p.dist_to_tp_pct).toFixed(2)}%`
            : "";
          const modeTag = p.auto_close_effective
            ? `<span class="tag tag-danger">自动平</span>`
            : `<span class="tag up">仅提醒</span>`;
          const armedTag = (p.trailing_armed || p.trailing_usd_armed) ? ` <span class="tag tag-warn">追踪中</span>` : "";
          const dis = lockedNow ? " disabled" : "";
          return `
          <tr>
            <td class="card-primary" data-label="合约"><strong>${sym}</strong></td>
            <td data-label="方向/杠杆"><span class="${isLong ? "side-buy" : "side-sell"}">${isLong ? "多" : "空"}</span> <span class="tag">${escHtml(p.leverage)}x</span></td>
            <td class="num" data-label="开仓/标记价">${_fmtPxSmart(p.entry_price)}<br><span class="meta-text">${_fmtPxSmart(p.mark_price)}</span></td>
            <td class="num ${pnlCls}" data-label="浮盈/峰值/回撤">${upnl >= 0 ? "+" : "-"}$${fmtUsd(Math.abs(upnl))} (${pnlPct >= 0 ? "+" : ""}${pnlPct.toFixed(2)}%)<br><span class="meta-text">峰 +$${fmtUsd(peakUsd)} (${peakPct >= 0 ? "+" : ""}${peakPct.toFixed(2)}%) · 回撤 $${fmtUsd(ddPosUsd)} (${ddPosPct.toFixed(2)}%)</span></td>
            <td class="num" data-label="止损/止盈线">${slTxt} · ${tpTxt}<br><span class="meta-text">${distStop} ${distTp}</span></td>
            <td data-label="模式">${modeTag}${armedTag}</td>
            <td data-label="操作"><div class="rg-pos-actions">
              <button type="button" class="btn btn-outline btn-sm" data-op data-rg-action="override" data-symbol="${sym}"${dis}>调线</button>
              <button type="button" class="btn btn-danger btn-sm" data-op data-rg-action="close" data-symbol="${sym}" data-side="${escHtml(p.side)}" data-qty="${escHtml(p.contracts)}"${dis}>平仓</button>
            </div></td>
          </tr>`;
        })
        .join("");
    }
  }

  const alertsEl = document.getElementById("rg-price-alerts-list");
  if (alertsEl) {
    const alerts = Array.isArray(cfg.price_alerts) ? cfg.price_alerts : [];
    if (alerts.length === 0) {
      alertsEl.innerHTML = `<span class="meta-text">暂无自定义到价提醒</span>`;
    } else {
      alertsEl.innerHTML = alerts
        .map((a) => {
          const dirTxt = a.direction === "above" ? "≥" : "≤";
          const cls = a.enabled ? "rg-chip" : "rg-chip is-done";
          const doneTxt = a.enabled ? "" : ` (已触发 ${escHtml(a.triggered_at || "")})`;
          const noteTxt = a.note ? ` · ${escHtml(a.note)}` : "";
          const dis = lockedNow ? " disabled" : "";
          return `<span class="${cls}"><strong>${escHtml(a.symbol)}</strong> ${dirTxt} ${_fmtPxSmart(a.target_price)}${noteTxt}${doneTxt}<button type="button" class="rg-chip-del" data-op data-rg-action="del-alert" data-alert-id="${escHtml(a.id)}" aria-label="删除提醒"${dis}>×</button></span>`;
        })
        .join("");
    }
  }

  const eventsEl = document.getElementById("rg-events-list");
  if (eventsEl) {
    if (events.length === 0) {
      eventsEl.innerHTML = `<span class="meta-text">暂无异动或保镖事件记录</span>`;
    } else {
      eventsEl.innerHTML = events
        .slice(0, 20)
        .map((ev) => {
          const sevCls = ev.severity === "alert" ? "sev-alert" : ev.severity === "warn" ? "sev-warn" : "";
          return `<div class="rg-event-item ${sevCls}">
            <div class="rg-event-head"><span>${escHtml(ev.title)}</span><span class="meta-text mono">${escHtml(ev.time)}</span></div>
            <div class="rg-event-detail">${escHtml(ev.detail)}</div>
          </div>`;
        })
        .join("");
    }
  }
}

function _fillRadarSettingsForm(cfg) {
  const c = cfg || {};
  const setChk = (id, val) => { const el = document.getElementById(id); if (el) el.checked = Boolean(val); };
  const setVal = (id, val) => { const el = document.getElementById(id); if (el && val !== undefined && val !== null) el.value = String(val); };
  setChk("rg-guard-only", c.guard_only_mode);
  setChk("rg-bodyguard-enabled", c.bodyguard_enabled !== false);
  setChk("rg-bodyguard-auto-close", c.bodyguard_auto_close);
  setChk("rg-takeover-notify", Boolean(c.bodyguard_takeover_notify));
  setChk("rg-mute-when-flat", Boolean(c.mute_when_flat));
  setChk("rg-quiet-enabled", Boolean(c.quiet_hours_enabled));
  setVal("rg-quiet-start", c.quiet_start_hm || "23:30");
  setVal("rg-quiet-end", c.quiet_end_hm || "08:00");
  setChk("rg-quiet-allow-pos", c.quiet_hours_allow_position_alerts !== false);
  setVal("rg-bg-cooldown", c.bodyguard_alert_cooldown_sec ?? 300);

  setChk("rg-en-acc-dd-pct", c.enable_account_dd_pct_alert !== false);
  setVal("rg-acc-dd-pct", c.account_max_dd_pct ?? 5.0);
  setChk("rg-en-acc-dd-usd", Boolean(c.enable_account_dd_usd_alert));
  setVal("rg-acc-dd-usd", c.account_max_dd_usd ?? 100);
  setChk("rg-en-total-upnl-loss", c.enable_total_upnl_loss_alert !== false);
  setVal("rg-total-upnl-loss", c.total_upnl_loss_usd ?? 50);
  setChk("rg-en-daily-loss", c.enable_daily_loss_alert !== false);
  setVal("rg-daily-loss", c.daily_loss_limit_usd ?? 30);

  setChk("rg-en-loss-usd", c.enable_loss_usd_alert !== false);
  setVal("rg-sl-usd", c.hard_stop_loss_usd ?? 50);
  setChk("rg-en-loss-pct", c.enable_loss_pct_alert !== false);
  setVal("rg-sl-pct", c.hard_stop_loss_pct ?? 2.0);
  setChk("rg-en-tr-usd", c.enable_trailing_usd_alert !== false);
  setVal("rg-tr-act-usd", c.trailing_activate_usd ?? 50);
  setVal("rg-tr-dd-usd", c.trailing_drawdown_usd ?? 20);
  setChk("rg-en-tr-pct", c.enable_trailing_pct_alert !== false);
  setVal("rg-tr-act", c.trailing_activate_pct ?? 1.2);
  setVal("rg-tr-cb", c.trailing_callback_pct ?? 0.4);
  setChk("rg-en-profit-usd", Boolean(c.enable_profit_usd_alert));
  setVal("rg-tp-usd", c.take_profit_usd ?? 100);
  setChk("rg-en-profit-pct", Boolean(c.enable_profit_pct_alert));
  setVal("rg-tp-pct", c.take_profit_pct ?? 2.5);

  setChk("rg-radar-enabled", c.radar_enabled !== false);
  setChk("rg-enable-spike-5m", c.enable_spike_5m_alert !== false);
  setChk("rg-enable-spike-15m", c.enable_spike_15m_alert !== false);
  setChk("rg-enable-liq", c.enable_liq_alert !== false);
  setChk("rg-enable-cvd", c.enable_cvd_alert !== false);
  setChk("rg-enable-funding", c.enable_funding_alert !== false);
  setVal("rg-watch-symbols", Array.isArray(c.watch_symbols) ? c.watch_symbols.join(", ") : "BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, XRP/USDT");
  setVal("rg-cooldown-sec", c.cooldown_sec ?? 900);
  setVal("rg-spike-5m", c.spike_5m_pct ?? 1.5);
  setVal("rg-spike-15m", c.spike_15m_pct ?? 2.5);
  setVal("rg-liq-5m", c.liq_5m_usd ?? 500000);
  setVal("rg-cvd-flow", c.cvd_big_flow_usd ?? 300000);
  setVal("rg-funding-pct", c.funding_abs_pct ?? 0.03);
  setVal("rg-funding-mins", c.funding_mins_window ?? 60);

  const badge = document.getElementById("rg-settings-badge");
  if (badge) {
    badge.textContent = c.guard_only_mode ? "🛡️ 辅助盯盘已开启" : "常规模式";
    badge.className = c.guard_only_mode ? "tag tag-warn" : "tag";
  }
}

async function loadRadarGuardConfig() {
  try {
    const res = await _authFetch("/api/radar-guard");
    if (!res.ok) return;
    const data = await res.json();
    latestRadarGuard = data;
    _fillRadarSettingsForm(data.config || {});
    renderRadarGuard(data, lastConn);
  } catch (err) {
    console.warn("loadRadarGuardConfig failed", err);
  }
}

async function saveRadarGuardConfig(e) {
  if (e && e.preventDefault) e.preventDefault();
  const feedback = document.getElementById("rg-feedback");
  const getChk = (id) => Boolean(document.getElementById(id)?.checked);
  const getNum = (id, fallback) => {
    const v = parseFloat(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : fallback;
  };
  const prevCfg = (latestRadarGuard && latestRadarGuard.config) || {};
  const payload = {
    guard_only_mode: getChk("rg-guard-only"),
    radar_enabled: getChk("rg-radar-enabled"),
    watch_symbols: String(document.getElementById("rg-watch-symbols")?.value || "")
      .split(/[,，]/)
      .map((s) => s.trim())
      .filter(Boolean),
    cooldown_sec: Math.round(getNum("rg-cooldown-sec", 900)),
    enable_spike_alert: getChk("rg-enable-spike-5m") || getChk("rg-enable-spike-15m"),
    enable_spike_5m_alert: getChk("rg-enable-spike-5m"),
    enable_spike_15m_alert: getChk("rg-enable-spike-15m"),
    spike_5m_pct: getNum("rg-spike-5m", 1.5),
    spike_15m_pct: getNum("rg-spike-15m", 2.5),
    enable_liq_alert: getChk("rg-enable-liq"),
    liq_5m_usd: getNum("rg-liq-5m", 500000),
    enable_cvd_alert: getChk("rg-enable-cvd"),
    cvd_big_flow_usd: getNum("rg-cvd-flow", 300000),
    enable_funding_alert: getChk("rg-enable-funding"),
    funding_abs_pct: getNum("rg-funding-pct", 0.03),
    funding_mins_window: getNum("rg-funding-mins", 60),
    price_alerts: Array.isArray(prevCfg.price_alerts) ? prevCfg.price_alerts : [],
    bodyguard_enabled: getChk("rg-bodyguard-enabled"),
    bodyguard_auto_close: getChk("rg-bodyguard-auto-close"),
    bodyguard_takeover_notify: getChk("rg-takeover-notify"),
    mute_when_flat: getChk("rg-mute-when-flat"),
    quiet_hours_enabled: getChk("rg-quiet-enabled"),
    quiet_start_hm: String(document.getElementById("rg-quiet-start")?.value || "23:30"),
    quiet_end_hm: String(document.getElementById("rg-quiet-end")?.value || "08:00"),
    quiet_hours_allow_position_alerts: getChk("rg-quiet-allow-pos"),
    bodyguard_alert_cooldown_sec: Math.round(getNum("rg-bg-cooldown", 300)),
    enable_loss_usd_alert: getChk("rg-en-loss-usd"),
    hard_stop_loss_usd: getNum("rg-sl-usd", 50),
    enable_loss_pct_alert: getChk("rg-en-loss-pct"),
    hard_stop_loss_pct: getNum("rg-sl-pct", 2.0),
    enable_trailing_usd_alert: getChk("rg-en-tr-usd"),
    trailing_activate_usd: getNum("rg-tr-act-usd", 50),
    trailing_drawdown_usd: getNum("rg-tr-dd-usd", 20),
    enable_trailing_pct_alert: getChk("rg-en-tr-pct"),
    trailing_activate_pct: getNum("rg-tr-act", 1.2),
    trailing_callback_pct: getNum("rg-tr-cb", 0.4),
    enable_profit_usd_alert: getChk("rg-en-profit-usd"),
    take_profit_usd: getNum("rg-tp-usd", 100),
    enable_profit_pct_alert: getChk("rg-en-profit-pct"),
    take_profit_pct: getNum("rg-tp-pct", 2.5),
    enable_account_dd_pct_alert: getChk("rg-en-acc-dd-pct"),
    account_max_dd_pct: getNum("rg-acc-dd-pct", 5.0),
    enable_account_dd_usd_alert: getChk("rg-en-acc-dd-usd"),
    account_max_dd_usd: getNum("rg-acc-dd-usd", 100),
    enable_total_upnl_loss_alert: getChk("rg-en-total-upnl-loss"),
    total_upnl_loss_usd: getNum("rg-total-upnl-loss", 50),
    enable_daily_loss_alert: getChk("rg-en-daily-loss"),
    daily_loss_limit_usd: getNum("rg-daily-loss", 30),
    position_overrides: prevCfg.position_overrides || {},
  };
  if (feedback) feedback.textContent = "正在保存…";
  try {
    const res = await _authFetch("/api/radar-guard/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const msg = await _readErrorDetail(res);
      if (feedback) feedback.textContent = `保存失败：${msg}`;
      return;
    }
    const data = await res.json();
    _fillRadarSettingsForm(data.config || {});
    renderRadarGuard(data, lastConn);
    if (feedback) feedback.textContent = "✅ 已保存并生效";
    fetchSnapshot();
  } catch (err) {
    if (feedback) feedback.textContent = `保存异常：${err.message}`;
  }
}

async function toggleCollectionOnly(event) {
  const toggle = event.currentTarget;
  const enabled = toggle.checked;
  const message = enabled
    ? "开启仅采集模式？所有推送、策略、自动修仓和自动平仓保护将暂停。已有仓位与挂单会保留，挂单仍可能成交。"
    : "退出仅采集模式？通知和自动保护将按原配置恢复，已暂停的策略不会自动启动。";
  if (!window.confirm(message)) {
    toggle.checked = !enabled;
    return;
  }
  toggle.dataset.busy = "1";
  toggle.disabled = true;
  try {
    const res = await _authFetch("/api/radar-guard/collection-only", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    });
    if (!res.ok) throw new Error(await _readErrorDetail(res));
    renderRadarGuard(await res.json(), lastConn);
  } catch (err) {
    toggle.checked = !enabled;
    _showBannerError(`切换仅采集模式失败: ${err.message}`);
  } finally {
    delete toggle.dataset.busy;
    toggle.disabled = _isLocked();
    fetchSnapshot();
  }
}

async function toggleGuardOnlyMode(enabled) {
  try {
    const res = await _authFetch("/api/radar-guard/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ guard_only_mode: Boolean(enabled) }),
    });
    if (!res.ok) {
      _showBannerError(await _readErrorDetail(res));
      return;
    }
    const data = await res.json();
    _fillRadarSettingsForm(data.config || {});
    renderRadarGuard(data, lastConn);
    fetchSnapshot();
  } catch (err) {
    _showBannerError(`切换辅助盯盘模式失败: ${err.message}`);
  }
}

async function submitPriceAlert(e) {
  if (e && e.preventDefault) e.preventDefault();
  const sym = String(document.getElementById("rg-pa-symbol")?.value || "").trim();
  const dir = String(document.getElementById("rg-pa-dir")?.value || "above");
  const price = parseFloat(document.getElementById("rg-pa-price")?.value || "");
  const note = String(document.getElementById("rg-pa-note")?.value || "").trim();
  if (!sym || !Number.isFinite(price) || price <= 0) {
    _showBannerError("请输入有效币种与目标价格");
    return;
  }
  try {
    const res = await _authFetch("/api/radar-guard/price-alerts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: sym, direction: dir, target_price: price, note, one_shot: true, enabled: true }),
    });
    if (!res.ok) {
      _showBannerError(await _readErrorDetail(res));
      return;
    }
    const data = await res.json();
    const pxEl = document.getElementById("rg-pa-price");
    const noteEl = document.getElementById("rg-pa-note");
    if (pxEl) pxEl.value = "";
    if (noteEl) noteEl.value = "";
    renderRadarGuard(data, lastConn);
  } catch (err) {
    _showBannerError(`添加提醒失败: ${err.message}`);
  }
}

async function deletePriceAlert(ruleId) {
  try {
    const res = await _authFetch(`/api/radar-guard/price-alerts/${encodeURIComponent(ruleId)}`, { method: "DELETE" });
    if (!res.ok) return;
    const data = await res.json();
    renderRadarGuard(data, lastConn);
  } catch (err) {
    console.warn("deletePriceAlert failed", err);
  }
}

async function clearRadarEvents() {
  try {
    const res = await _authFetch("/api/radar-guard/events/clear", { method: "POST" });
    if (!res.ok) return;
    const data = await res.json();
    renderRadarGuard(data, lastConn);
  } catch (err) {
    console.warn("clearRadarEvents failed", err);
  }
}

function openCloseConfirmDialog(symbol, side, qty) {
  _rgCloseTarget = { symbol, side, qty };
  const desc = document.getElementById("rg-close-desc");
  if (desc) desc.textContent = `标的：${symbol} · 方向：${side === "LONG" ? "做多" : "做空"} · 数量：${qty}`;
  const dlg = document.getElementById("rg-close-dialog");
  if (dlg && typeof dlg.showModal === "function") dlg.showModal();
}

async function resetRadarAccountPeak() {
  try {
    const res = await _authFetch("/api/radar-guard/reset-peak", { method: "POST" });
    if (!res.ok) {
      _showBannerError(await _readErrorDetail(res));
      return;
    }
    const data = await res.json();
    renderRadarGuard(data, lastConn);
    const fb = document.getElementById("rg-feedback");
    if (fb) fb.textContent = "✅ 已将当前净值设为新峰值基准";
    fetchSnapshot();
  } catch (err) {
    _showBannerError(`重置峰值失败: ${err.message}`);
  }
}

async function sendTestRadarAlert() {
  const fb = document.getElementById("rg-feedback");
  if (fb) fb.textContent = "正在发送测试通知…";
  try {
    const res = await _authFetch("/api/radar-guard/test-alert", { method: "POST" });
    const data = await res.json();
    if (fb) fb.textContent = data.ok ? `✅ ${data.detail}` : `⚠️ ${data.detail}`;
    if (data.radar_guard) renderRadarGuard(data.radar_guard, lastConn);
  } catch (err) {
    if (fb) fb.textContent = `发送失败: ${err.message}`;
  }
}

function openOverrideDialog(symbol) {
  _rgOverrideSymbol = symbol;
  const ov = _rgOverrideMap[symbol] || {};
  const setOpt = (id, v) => { const el = document.getElementById(id); if (el) el.value = v === null || v === undefined ? "" : String(v); };
  const titleEl = document.getElementById("rg-override-title");
  if (titleEl) titleEl.textContent = `逐仓保镖参数 · ${symbol}`;
  setOpt("rg-ov-sl-usd", ov.hard_stop_loss_usd);
  setOpt("rg-ov-sl-pct", ov.hard_stop_loss_pct);
  setOpt("rg-ov-tp-usd", ov.take_profit_usd);
  setOpt("rg-ov-tp-pct", ov.take_profit_pct);
  setOpt("rg-ov-tr-act-usd", ov.trailing_activate_usd);
  setOpt("rg-ov-tr-dd-usd", ov.trailing_drawdown_usd);
  setOpt("rg-ov-tr-act", ov.trailing_activate_pct);
  setOpt("rg-ov-tr-cb", ov.trailing_callback_pct);
  const autoEl = document.getElementById("rg-ov-auto-close");
  if (autoEl) autoEl.value = ov.auto_close === true ? "true" : ov.auto_close === false ? "false" : "inherit";
  const dlg = document.getElementById("rg-override-dialog");
  if (dlg && typeof dlg.showModal === "function") dlg.showModal();
}

function _initRadarGuardBindings() {
  const openBtn = document.getElementById("btn-open-radar-settings");
  if (openBtn) {
    openBtn.addEventListener("click", () => {
      _showSettingsPanel();
      switchSettingsTab("radar");
    });
  }
  const quickToggle = document.getElementById("quick-guard-only-toggle");
  if (quickToggle) {
    quickToggle.addEventListener("change", () => toggleGuardOnlyMode(quickToggle.checked));
  }
  document.getElementById("collection-only-toggle")?.addEventListener("change", toggleCollectionOnly);
  const rgForm = document.getElementById("radar-guard-form");
  if (rgForm) rgForm.addEventListener("submit", saveRadarGuardConfig);
  const paForm = document.getElementById("rg-price-alert-form");
  if (paForm) paForm.addEventListener("submit", submitPriceAlert);
  const clearBtn = document.getElementById("btn-clear-radar-events");
  if (clearBtn) clearBtn.addEventListener("click", clearRadarEvents);
  const resetPeakBtn = document.getElementById("btn-reset-rg-peak");
  if (resetPeakBtn) resetPeakBtn.addEventListener("click", resetRadarAccountPeak);
  const quickResetPeakBtn = document.getElementById("btn-quick-reset-peak");
  if (quickResetPeakBtn) quickResetPeakBtn.addEventListener("click", resetRadarAccountPeak);
  const testAlertBtn = document.getElementById("btn-test-radar-alert");
  if (testAlertBtn) testAlertBtn.addEventListener("click", sendTestRadarAlert);

  const section = document.getElementById("radar-guard-section");
  if (section) {
    section.addEventListener("click", (e) => {
      const btn = e.target && e.target.closest ? e.target.closest("[data-rg-action]") : null;
      if (!btn) return;
      const act = btn.dataset.rgAction;
      if (act === "del-alert" && btn.dataset.alertId) deletePriceAlert(btn.dataset.alertId);
      if (act === "override" && btn.dataset.symbol) openOverrideDialog(btn.dataset.symbol);
      if (act === "close" && btn.dataset.symbol) {
        openCloseConfirmDialog(btn.dataset.symbol, btn.dataset.side || "LONG", btn.dataset.qty || "0");
      }
    });
  }

  const closeDlg = document.getElementById("rg-close-dialog");
  if (closeDlg) {
    closeDlg.addEventListener("close", async () => {
      const choice = closeDlg.returnValue;
      closeDlg.returnValue = "";
      const target = _rgCloseTarget;
      _rgCloseTarget = null;
      if (choice !== "confirm" || !target) return;
      try {
        const res = await _authFetch("/api/radar-guard/close-position", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ symbol: target.symbol, reason: "看板一键 reduceOnly 平仓" }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          _showBannerError(data.detail || "平仓失败");
        }
        fetchSnapshot();
      } catch (err) {
        _showBannerError(`平仓异常: ${err.message}`);
      }
    });
  }

  const ovDlg = document.getElementById("rg-override-dialog");
  if (ovDlg) {
    ovDlg.addEventListener("close", async () => {
      const choice = ovDlg.returnValue;
      ovDlg.returnValue = "";
      const sym = _rgOverrideSymbol;
      _rgOverrideSymbol = "";
      if (!sym || (choice !== "save" && choice !== "clear")) return;
      let overridePayload = null;
      if (choice === "save") {
        const optNum = (id) => {
          const raw = String(document.getElementById(id)?.value || "").trim();
          if (raw === "") return null;
          const v = parseFloat(raw);
          return Number.isFinite(v) ? v : null;
        };
        const autoRaw = String(document.getElementById("rg-ov-auto-close")?.value || "inherit");
        overridePayload = {
          hard_stop_loss_usd: optNum("rg-ov-sl-usd"),
          hard_stop_loss_pct: optNum("rg-ov-sl-pct"),
          take_profit_usd: optNum("rg-ov-tp-usd"),
          take_profit_pct: optNum("rg-ov-tp-pct"),
          trailing_activate_usd: optNum("rg-ov-tr-act-usd"),
          trailing_drawdown_usd: optNum("rg-ov-tr-dd-usd"),
          trailing_activate_pct: optNum("rg-ov-tr-act"),
          trailing_callback_pct: optNum("rg-ov-tr-cb"),
          auto_close: autoRaw === "true" ? true : autoRaw === "false" ? false : null,
        };
      }
      try {
        const res = await _authFetch("/api/radar-guard/position-override", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ symbol: sym, override: overridePayload }),
        });
        if (!res.ok) {
          _showBannerError(await _readErrorDetail(res));
          return;
        }
        const data = await res.json();
        renderRadarGuard(data, lastConn);
      } catch (err) {
        _showBannerError(`保存逐仓覆盖失败: ${err.message}`);
      }
    });
  }

  // Fallback light-dismiss for browsers without <dialog closedby="any"> (e.g. Safari)
  if (typeof HTMLDialogElement !== "undefined" && !("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    document.querySelectorAll('dialog[closedby="any"]').forEach((dialog) => {
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, dialog); });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, dialog)) dialog.close();
      });
    });
  }
}

_initRadarGuardBindings();
_initActionHintPopovers();
_applyAuthState();
_loadAuthStatus();
fetchSnapshot();
connectSnapshotWs();

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/service-worker.js").catch((err) => {
      console.warn("service worker registration failed", err);
    });
  });
}
