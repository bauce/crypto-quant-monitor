# Quant 本地量化研究与监控台使用手册

本手册涵盖 `/Users/harv3y/Documents/quant` 项目的环境启动、轻量化运行时配置、监控网页使用、策略回测实证与常见排错。完整演进路线请配合 [ROADMAP.md](./ROADMAP.md) 使用。

---

## 1. 项目结构总览

```text
quant/
├── pyproject.toml                  # 项目与依赖配置（uv + Python 3.12）
├── Dockerfile                      # 云端容器化部署配置（内设 QUANT_STATE_DIR=/data）
├── README.md                       # 项目概览与云部署环境变量说明
├── ROADMAP.md                      # 量化研究与实盘演进路线图
├── MANUAL.md                       # 本使用手册
├── scripts/
│   ├── run_web.py                  # 启动监控网页（FastAPI + WebSocket 前后端一体化）
│   ├── fetch_futures_data.py       # 增量拉取 18 币种 Binance 永续 K 线、资金费率与交易规则
│   ├── fetch_binance_vision.py     # 批量拉取 Binance Vision 衍生品历史 K 线/OI/多空比/资金费率/基差
│   ├── run_futures_pro.py          # FuturesPro V5 高拟真回测与 5 折 Walk-Forward 审计
│   ├── tune_futures_pro.py         # 粗筛 + 细调参数搜索脚本
│   ├── audit_strategies.py         # 多策略扣费实证对比审计
│   ├── audit_derivatives_alpha.py  # 衍生品多因子零前视回测审计
│   ├── audit_v5_crowding_throttle.py # FuturesPro V5 拥挤度只减仓衰减器 A/B 实证
│   ├── audit_v5_corr_funding.py    # 动态相关性/波动率目标与极端费率过滤 A/B 实证
│   ├── audit_v5_short_filters.py   # 做空超卖冷却与 OI 真假突破过滤实证
│   ├── audit_v5_oversold_plateau.py # 4h RSI 超卖禁新空高原与 Bootstrap 压力测试
│   ├── audit_whale_radar.py        # 5 维度主力雷达评分分层回测审计
│   ├── audit_live_scalpers.py      # 短周期实盘/模拟盘策略损耗诊断
│   └── run_demo.py                 # 命令行运行网格 & 配对交易回测演示
├── src/quant/
│   ├── config.py                   # 交易所、费率、滑点与数据路径配置
│   ├── data/fetcher.py             # ccxt 历史 K 线抓取 + Parquet 缓存 + 离线合成数据
│   ├── backtest/
│   │   ├── futures_engine.py       # 零前视高拟真永续合约组合回测引擎（资金费/滑点/延迟/爆仓校验）
│   │   ├── coarse_screen.py        # FuturesProCoarseScreener 向量化快速粗筛引擎（1e-12 对齐）
│   │   ├── maker_queue.py          # Post-Only Maker 挂单排队成交建模
│   │   ├── monte_carlo.py          # Bootstrap / 路径随机化鲁棒性检验
│   │   └── metrics.py              # 绩效评估（CAGR、Sharpe、Sortino、MaxDD、Calmar）
│   ├── realtime/
│   │   ├── micro_feed.py           # 5 大主流币实时微观结构采集（默认 BTC/ETH/SOL/BNB/XRP，轻量化 kline_1m + forceOrder）
│   │   ├── whale_scoring.py        # 5 维度机构主力资金评分与动向标签
│   │   └── labeling.py             # 5m/15m/1h 信号校准账本自动回填与统计
│   ├── strategies/
│   │   ├── futures_pro.py          # FuturesPro V5 三引擎趋势组合（含 1h 只减不加通道与 5 主流币拥挤度只减仓衰减器）
│   │   ├── fusion.py               # Fusion V1 多因子自适应融合（趋势 + 均值回归 + Kalman）
│   │   ├── funding_arb.py          # 跨币高费率资金费套利
│   │   ├── grid.py                 # 等差 / 等比现货网格策略回测器
│   │   └── pairs.py                # 协整检验 + 因果滚动 Z-Score 配对交易回测器
│   └── web/
│       ├── server.py               # FastAPI 路由、Basic/Session 鉴权守卫与 /ws/snapshot 推送
│       ├── state.py                # 实时行情拉取、数据库持久化、微观采集调度与风控状态
│       ├── live_engine.py          # 多策略实时执行引擎、Maker 追单、保护止损与账本记账
│       ├── database.py             # SQLite / PostgreSQL / MySQL 统一 ORM 持久化层
│       ├── reconciler.py           # 交易所持仓对账与 Binance Algo 孤儿条件单清理
│       ├── risk_notify.py          # 账户级熔断控制与 TG/飞书/钉钉/企微 Webhook 推送
│       ├── ws_feed.py              # 3s `@markPrice` 公开行情 WebSocket 订阅
│       └── static/                 # 前端页面与 PWA 静态资源（index.html / styles.css / app.js / service-worker.js）
├── tests/                          # pytest 完整单元测试集（277+ 用例）
└── data/raw/                       # 自动生成的本地行情 Parquet 缓存（已加入 .gitignore）
```

---

## 2. 环境准备、启动与轻量化环境变量

### 2.1 首次/更新安装依赖
```bash
cd /Users/harv3y/Documents/quant
uv sync --dev
```

### 2.2 启动监控网页（前后端一体化）
前端静态文件由 FastAPI 直接托管，**只需一条命令**：
```bash
cd /Users/harv3y/Documents/quant
.venv/bin/python scripts/run_web.py
```
浏览器打开：**http://127.0.0.1:8000**（终端按 `Ctrl + C` 停止）。

- **指定端口**（如 `8000` 被占用）：
  ```bash
  .venv/bin/python scripts/run_web.py --port 8001
  ```
- **开发热重载模式**（改完 Python 后端代码自动重启）：
  ```bash
  .venv/bin/uvicorn quant.web.server:app --host 127.0.0.1 --port 8000 --reload
  ```
  > 若修改前端 `src/quant/web/static/` 下的资源并启用了 PWA Service Worker，需同步递增 `index.html` 的资源版本号或 `service-worker.js` 缓存版本并强刷浏览器。

### 2.3 运行与性能调优环境变量

系统默认已启用**「轻量化套餐」**：公开行情改为 3s `@markPrice`、`FuturesPro`/`Fusion` 权重整点缓存、`micro_feed` 保留 `kline_1m` + `forceOrder` 并将 `depth20@100ms`/`aggTrade`/`bookTicker` 默认关闭（由 1m K 线主动买入额推导 CVD），在不丢失 `micro_bars` 后台数据采集的前提下大幅降低下行带宽与闲置 CPU 占用。可通过以下环境变量按需微调：

| 环境变量 | 默认值 | 用途 |
| :--- | :--- | :--- |
| `QUANT_WORKER_INTERVAL_SEC` | `5.0` | 后端主循环步进间隔（秒，最小 `0.5`） |
| `QUANT_WS_PUSH_SEC` | `2.5` | `/ws/snapshot` 前端推送间隔（秒，最小 `0.5`） |
| `QUANT_ENABLE_MICRO_FEED` | `1` | 是否启动微观采集流（设 `0` 可完全关闭 `micro_feed`） |
| `QUANT_MICRO_SYMBOLS` | `BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT` | 微观采集币种列表（逗号分隔） |
| `QUANT_MICRO_HEAVY_STREAMS` | `0` | 设 `1` 可恢复订阅 `depth20@100ms` / `aggTrade` / `bookTicker` |
| `DASHBOARD_PASSWORD` | 未设置 | 公网/云端部署访问密码（设置后未登录为公开只读模式） |
| `DASHBOARD_USER` | `admin` | 登录用户名 |
| `QUANT_STATE_DIR` | `.` | 状态与 SQLite 数据目录（Docker 内默认 `/data`） |
| `DATABASE_URL` | `sqlite:///<QUANT_STATE_DIR>/quant.db` | 数据库连接串（支持 SQLite / PostgreSQL / MySQL） |
| `QUANT_TIMEZONE` / `TZ` | `Asia/Shanghai` | 日志与日报展示时区 |
| `QUANT_WEBHOOK_URL` / `QUANT_TELEGRAM_CHAT_ID` | 未设置 | Webhook / Telegram 推送兜底环境变量（优先使用页面风控配置） |

#### FuturesPro V5 拥挤度「只减仓」风控环境变量

| 环境变量 | 默认值 | 用途 |
| :--- | :--- | :--- |
| `QUANT_CROWDING_SCOPE` | `mkt_all_5m` | 拥挤度「只减仓」风控作用域：`mkt_all_5m` / `hybrid_mkt` / `5m_only` / `off` |
| `QUANT_CROWDING_ENTER_THR` | 自动（`0.90` / `1.35`） | 拥挤度锁存触发阈值（`> 0`）；未设置或留空时按模式自动解析 |
| `QUANT_CROWDING_EXIT_THR` | 自动（`0.25` / `0.35`） | 拥挤度锁存解除阈值（`>= 0`）；未设置或留空时按模式自动解析 |
| `QUANT_CROWDING_CUT_MULT` | `0.50` | 同向拥挤锁存期间的目标仓位乘数（`0.0`–`1.0`，只减仓不反向） |
| `QUANT_CROWDING_MAX_HOLD` | `48` | 拥挤锁存最长保持根数/小时数，到期自动释放（`>= 0`，`0` 表示无上限） |
| `QUANT_OVERSOLD_SHORT_RSI_THR` | `35.0` | 4h Wilder RSI(14) 极端超卖禁新/加空阈值（设 `0` / `off` 关闭；不影响已有空单与多头） |

- **四种 `QUANT_CROWDING_SCOPE` 模式说明**：
  - `mkt_all_5m`（**推荐默认**）：以 `BTC/ETH/SOL/BNB/XRP` 5 大主流币拥挤度均值作为全市场拥挤指数覆盖全 18 币，平均后有效压低单币噪音。
  - `hybrid_mkt`：5 大主流币各自采用原生拥挤评分，其余 13 个山寨币统一使用 5 主流币市场拥挤指数。
  - `5m_only`：仅对 `BTC/ETH/SOL/BNB/XRP` 5 大主流币启用原生拥挤减仓，山寨币保持 `1.0x`。
  - `off`：关闭拥挤度风控衰减器，完全退回纯 OHLCV 策略权重。
- **阈值自动解析与容错**：当 `QUANT_CROWDING_ENTER_THR` / `QUANT_CROWDING_EXIT_THR` 未配置或为空时，`mkt_all_5m` 自动解析为 `(0.90, 0.25)`，`hybrid_mkt` 与 `5m_only` 自动解析为 `(1.35, 0.35)`；若环境变量填写了非法值或超出校验范围，系统将记录警告日志并安全回退至对应默认值。
- **实盘采集规范与降级保护**：线上仅拉取 `BTC/ETH/SOL/BNB/XRP` 5 大主流币的 Binance Futures 衍生品数据（币本位 `openInterestHist` 的 `sumOpenInterest`、`globalLongShortAccountRatio`、`premiumIndexKlines` 与 `fundingRate`），按整点闭合严格因果对齐；当有效且新鲜（`<= 2h`）的主流币不足 3 个时自动降级为 `1.0x` 不减仓；仅在触发同向「只减仓」拥挤衰减的币种上将调仓迟滞阈值由 `6%` 放宽至 `3%`（非拥挤币种与任何加仓/开仓动作仍保持 `6%`）。

---

## 3. 监控网页使用指南

### 3.1 运行模式与只读权限锁

| 模式 | 触发方式 | 行情与持仓来源 | 发单行为 |
| :--- | :--- | :--- | :--- |
| **演示模式（Demo）** | 默认打开，或未连接交易所 API 时 | Binance 公开实时行情（自动回退 OKX/Bybit） | 仅本地模拟计算与账本记录 |
| **模拟盘 API 模式（Testnet）** | 勾选 `Testnet / 模拟盘` 并连接交易所 API | 交易所 Testnet / Demo 账户实时余额与持仓 | 受「模拟盘/实盘API发单」开关控制，支持真实发送测试网订单 |
| **实盘 API 模式（Mainnet）** | 取消勾选 `Testnet / 模拟盘` 并连接实盘 API | 交易所真实账户余额、持仓与挂单 | 受「模拟盘/实盘API发单」开关控制，可真实发单、撤单与平仓 |

- **仅采集数据（禁止通知）** 在首页「雷达与风控保镖」开启。默认关闭，切换立即生效，开关保存在当前数据库，重启后保留。行情、资金费率、信号标注和已连接账户的数据继续采集。策略、自动修仓、自动平仓保护和所有外部通知（含测试推送）暂停。**已有仓位和挂单保留，挂单仍可能成交。** 手动撤单、平仓仍可用。退出后按原配置恢复通知与自动保护，策略需手动启动。
- **只读访问锁**：当环境变量配置了 `DASHBOARD_PASSWORD` 且尚未登录时，顶部显示 `🔒 登录`，页面自动隐藏「⚙️ 设置」并锁定所有策略操作、资金分配、交易开关等写操作按钮（未登录点击不会弹出意外提示），仅允许只读查看净值、行情、持仓与日志。点击 `🔒 登录` 输入密码即可解锁控制权限。
- **API 凭证安全**：勾选「记住配置」后密钥加密/掩码保存在当前配置的数据库 `app_settings` 表中；所有 `/api/*` 与 WebSocket 响应中 API Key / Secret 一律掩码回显。

### 3.2 顶部「⚙️ 设置」四标签详解

点击顶部 `⚙️ 设置` 可切换四个配置页签：

1. **API 配置**：
   - 配置交易所（Binance / OKX / Bybit）、账户类型（U 本位永续合约 `Futures`）、合约杠杆（`1x–20x`）、API Key / Secret / Passphrase（OKX 必填）与可选代理（如 `http://127.0.0.1:7890`）。
   - 支持「连接交易所」「断开并清除保存」，以及位于本页签内的 **「全平清零」** 危险操作按钮。
2. **风控通知**：
   - 设置**单日最大亏损熔断（%）**（默认 `6.0%`）、**账户最大总回撤熔断（%）**（默认 `22.0%`）及**熔断执行动作**：支持「**软硬分级**（推荐：单日先停开新仓、总回撤才全平暂停）」「**硬熔断**（触发即全平并暂停）」「**软熔断**（仅停开新仓保留持仓与止损）」；手动出入金后可点击「同步净值基准」刷新日初/峰值净值防止误熔断。
   - 主动告警覆盖：**仓位对账连续 2 次异常/恢复**、**拥挤度风控持续降级超 2 小时/恢复**、账户级熔断及下单失败；FuturesPro V5 实盘已补齐盘中 **Chandelier 动态吊灯止损**（与 18% 硬止损联动，立即市价减仓退出）。
   - 支持 Telegram Bot（可直接填 Bot Token 或完整 URL + Chat ID）、飞书 Feishu、钉钉 DingTalk、企业微信 WeCom 与通用 JSON Webhook，提供「测试推送」「同步净值基准」与「解除熔断」。
3. **数据库**：
   - 支持 PostgreSQL、MySQL、SQLite 连接串配置；支持勾选「迁移现有数据到新数据库」，点击 **「测试并保存」即时热生效（无需重启服务）**；另提供「重启后端服务」按钮用于需要清理进程的场景。
4. **策略管理**：
   - 独立开关各个策略在主页面的**显示与启用状态**。
   - 关闭某个策略时，系统会自动暂停该策略并平掉其名下持仓（保留历史记录与后台大盘采集），随后主页面不再显示该策略卡片，且后端 `on_market_tick` 会自动跳过已关闭且空仓 `0%` 的策略以节省 CPU。

### 3.3 策略控制栏与三类「平仓 / 休息 / 清零」动作对比

页面上方策略控制栏内置鼠标悬停提示（Popover），**切勿混淆以下三个按钮**：

| 按钮位置与名称 | 后端接口 | 平仓 & 撤单 | 运行中策略状态 | 历史盈亏 & 成交账本 | API / 数据库 / 推送配置 | 后台行情 & 微观采集 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 策略栏 **「一键全平」** | `POST /api/positions/flatten` | 全部平仓 + 撤挂单 | **保持不变（不暂停）** | 完整保留 | 完整保留 | 继续采集 |
| 策略栏 **「🛋️ 一键躺平」** | `POST /api/flat-and-rest` | 全部平仓 + 撤挂单 | **全部暂停** | 完整保留 | 完整保留 | 继续采集 |
| ⚙️ 设置 → API 配置 **「全平清零」** | `POST /api/reset` | 全部平仓 + 撤挂单 | **全部暂停** | **清空重置** | **完整保留** | **继续采集** |

- **策略默认资金与防损耗保护**：
  - 核心实证策略：**`FuturesPro V5 多周期趋势组合`**（`futures-pro-v4`，默认 50% 分配）与 **`跨币高费率资金费套利`**（`funding-btc`，默认 2% 分配）。
  - 仅观察信号源：**`主力资金跟庄策略`**（`whale-flow-pro`）与 **`Fusion V1`**（`fusion-pro`）默认 `0%` 资金，用于实时信号观察与校准验证。
  - 负期望 / 未通过扣费实证的短周期策略（`leader-rotation`、`ema-cross-btc`、`breakout-sol`、`breakout-btc`、`grid-eth`、`mr-sol`、`pairs-eth-btc`）默认锁定 `0%` 资金（`[仅观察·0%资金]`），防止高频手续费磨损。
- **仓位对账与孤儿单清理**：持仓面板提供 **「仓位对账」**（`POST /api/reconcile`）比对引擎账本与交易所真实持仓；挂单面板提供 **「🧹 检测孤儿条件单」**，可扫描并一键清理残留的 Binance Algo 条件止损单。

### 3.4 核心面板与实时诊断接口

- **KPI 双口径分离**：严格区分「账户总权益 (USDT)」与「运行中策略盈亏 (Active PnL)」，并展示今日净值变动、24h 领涨风向标与累计手续费。
- **实时净值曲线 & 30 天实战归因**：支持 `实时 / 24H / 7D / 30D` 净值切换；归因表统计各策略近 30 天成交数、胜率、盈亏比、Maker 成率及累计净盈亏。
- **移动端适配与 PWA**：支持底部四栏切换（总览 / 行情 / 策略 / 日志）与「添加到主屏幕」。
- **微观采集与校准诊断接口（只读 JSON）**：
  - `GET /api/realtime/micro`：查看 `micro_feed` 各币种流状态与 1m 微观特征，以及 FuturesPro V5 `crowding_throttle` 实时状态（包含 `scope`、`active`、`reason`、`enter_thr`、`exit_thr`、`cut_mult`、`mkt_cs_5m`、`mkt_latched_dir`、`throttled_coins`、`majors_used`、`asof`）；同时监控台 FuturesPro V5 策略卡片的 `signal_summary` 会实时展示 `🛡️拥挤减半(...)`、`拥挤风控(...)` 或 `待同步/降级1.0x` 状态徽章；
  - `GET /api/realtime/ledger`：查看 `signal_ledger` 最近采集的信号样本；
  - `GET /api/realtime/calibration`：查看 5m / 15m / 1h 分评分档位胜率与收益校准统计。

---

## 4. 策略回测、历史数据与实证审计指南

### 4.1 拉取真实 18 币种永续合约历史数据
```bash
# 拉取 Binance 18 大主流永续 1h/15m K 线、8h 资金费率及交易所精度规则（增量缓存至 data/raw/futures/）
.venv/bin/python scripts/fetch_futures_data.py
```

### 4.2 FuturesPro V5 高拟真回测与实证审计
```bash
# 18 币种 Taker/Maker 分档损耗 + 5 折 Walk-Forward + 零前视审计
.venv/bin/python scripts/run_futures_pro.py

# 拉取 Binance Vision 18 币种衍生品历史数据并运行 FuturesPro V5 拥挤度衰减器 A/B 实证
.venv/bin/python scripts/fetch_binance_vision.py
.venv/bin/python scripts/audit_v5_crowding_throttle.py

# 向量化粗筛与参数网格搜索
.venv/bin/python scripts/tune_futures_pro.py

# 对比全市场短周期策略扣费实证表现
.venv/bin/python scripts/audit_strategies.py

# 主力雷达分层校准审计
.venv/bin/python scripts/audit_whale_radar.py
```

### 4.3 离线网格 & 配对演示回测
```bash
.venv/bin/python scripts/run_demo.py --offline
```

### 4.4 核心策略参数说明
- **FuturesPro V5**（`src/quant/strategies/futures_pro.py` → `FuturesProConfig`）：
  - `rebalance_every = 24`：常规每 24 根 1h K 线执行开仓、加仓与常规调仓，显著降低换手与双边手续费磨损。
  - `fast_reduce_every = 1`：**1h「只减不加」快速退出通道**（默认开启）：在两次 24h 常规调仓之间按小时检查各子引擎信号——只允许减仓、止损平仓或随波动率收缩降杠杆，禁止在非调仓整点新开仓或加仓。
  - 三子引擎联合配置：对齐动量（`TSMOM 7d/14d/21d`）、14 日吊灯突破（`Chandelier`）、6h/8h 因果超级趋势（`Supertrend`），叠加 BTC 宏观趋势与逆波动率定仓，保证总杠杆不超过 `max_total_lev`。
  - 拥挤度「只减仓」衰减器配置：`crowding_scope = "mkt_all_5m"`（可选 `"mkt_all_5m"` / `"hybrid_mkt"` / `"5m_only"` / `"off"`）、`crowding_enter_thr = None` / `crowding_exit_thr = None`（`None` 时按作用域自动解析为 `0.90 / 0.25` 或 `1.35 / 0.35`）、`crowding_cut_mult = 0.50`、`crowding_max_hold = 48`、`crowding_warmup_bars = 200`、`crowding_major_coins = ("BTC", "ETH", "SOL", "BNB", "XRP")`；当 `crowding_scores=None` 时保持纯 OHLCV 权重向后完全兼容。
  - 极端超卖防地板空冷却配置：`oversold_short_rsi_thr = 35.0`（`0.0` 关闭）、`oversold_short_rsi_hours = 4`、`oversold_short_rsi_period = 14`；当已完成 4h K 线的 Wilder RSI(14) 低于阈值时，禁止新开空或向超卖空单加仓，保留既有盈利空单持仓/平仓且完全不干涉做多方向（与 `FuturesProCoarseScreener` 保持 `1e-12` 对齐）。
- **网格策略**（`src/quant/strategies/grid.py` → `GridConfig`）：支持 `"arithmetic"` 等差 / `"geometric"` 等比网格及 `stop_loss_pct` 组合止损。
- **配对交易策略**（`src/quant/strategies/pairs.py` → `PairsConfig`）：严格因果滚动 OLS 对冲比例 + `entry_z` / `exit_z` / `stop_z` 止损。

---

## 5. 代码检查、测试与常见排错

### 5.1 运行代码检查与单元测试
```bash
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -q
```

### 5.2 常见排错
1. **`Address already in use`（端口被占用）**：
   - 改用其它端口：`.venv/bin/python scripts/run_web.py --port 8001`
   - 或检查占用进程：`lsof -i :8000`
2. **公网部署后按钮点不动 / 设置按钮消失**：
   - 这是因为配置了 `DASHBOARD_PASSWORD` 后页面默认处于**未登录只读保护态**。点击右上角 `🔒 登录` 输入用户名与密码即可解锁全部设置与交易按钮。
3. **云端服务器下行流量或 CPU 占用偏高**：
   - 检查环境变量，确认未误开启 `QUANT_MICRO_HEAVY_STREAMS=1`（默认 `0` 仅保留 `kline_1m` + `forceOrder`）；若只需长周期趋势且不统计 1m 微观指标，可将 `QUANT_ENABLE_MICRO_FEED=0` 并适当调大 `QUANT_WORKER_INTERVAL_SEC`（如 `10.0`~`15.0`）。
   - 在「⚙️ 设置 → 策略管理」中关闭不需要展示和监控的策略卡片，后台 `on_market_tick` 会自动跳过已关闭的空仓策略。
4. **API 连接报错 `Invalid API-key, IP, or permissions`**：
   - 确认 `Testnet / 模拟盘` 开关与所填密钥类型一致（模拟盘 Key 与实盘 Key 不通用），并检查交易所后台 IP 白名单与代理地址。
5. **大盘显示连接异常或无行情**：
   - 在「⚙️ 设置 → API 配置 → 代理地址」填写本地/云端代理，或通过 `HTTPS_PROXY` 环境变量转发网络，同时确保部署服务器不在 Binance 限制地区。

---

## 6. 实盘执行层风控闸门与回测口径

本节记录实盘下单路径（`src/quant/web/live_engine.py` → `_eval_futures_pro`）的闸门优先级与口径约定。
2026-12-08 的审查与修复记录见 `reports/live_execution_fixes_2026-12-08.md`，回归测试见
`tests/test_live_execution_gate_fixes.py`。

### 6.1 闸门优先级：止损 > 平仓 > 减仓 > 开仓/加仓

| 闸门 | 开仓 / 加仓 / 反手 | 减仓（部分） | 平仓（目标归零） | 保护性止损 |
|---|---|---|---|---|
| 币种隔离（quarantine，6h TTL） | 拦截 | **放行** | **放行** | **放行** |
| 交易所可交易性（`status != TRADING`） | 拦截 | **放行** | **放行** | **放行** |
| 风控熔断 `risk_halted` | 拦截 | **放行** | **放行** | **放行** |
| 300s 再平衡节流 | 拦截 | **放行** | **放行** | **放行** |
| 精度 / 最小名义额 | 生效 | 生效 | 生效 | 生效 |

要点：
- **减风险动作永不被风控闸门拦住**。隔离与可交易性只拦「增加敞口」的方向；精度与最小名义额始终生效，
  以免提交被交易所拒绝的碎单（-4164）。
- 熔断的语义是「停止增加敞口」，不是「冻结账户」——熔断期间仍会执行减仓与平仓。
- 300s 节流只用于抑制换手；减仓、平仓、止损不等待。
- 减仓/平仓在账户级 `reduceOnly` 判定为 False（另一策略在同一币持有更大的反向腿）时，
  仍按普通单提交，但不再因此被隔离闸门误拦。

### 6.2 CS50 实盘口径与回测一致

- 实盘矩阵给出的是 **3 槽错峰的部分账本**（平均 gross ≈ 0.82），资金适配层
  （`adapt_weights_for_capital`）现在以**当前行的实际 gross** 为中性化目标，
  不再重解到 `CSNeutralConfig.gross_target = 1.0`（那会把实盘杠杆悄悄放大 1.22 倍）。
- 跳过不可交易/被隔离的币时，同样按当前行 gross 重新中性化，`max_single` 取配置值。
- 小资金仍会裁剪小腿以满足最小名义额，因此**实盘腿数少于回测**：
  $5,000 → 约 40 腿，$500 → 约 20 腿（回测 50 腿）。
- 小资金下单腿上限会被放宽以满足最小名义额：$100~250 区间最高约 0.35 / 0.14，
  资金 ≥ $400 后回到 `max_single = 0.08` 以内。
- 极小资金（≤ ~$80）会走 top-2 vs bottom-2 兜底，该分支现在同样做 beta 中性求解。

### 6.3 行情缺失时的行为

- **持仓腿没有 ticker**：暂停吊灯/硬止损评估（绝不用陈旧价误触发止损），
  但目标归零时仍可平仓（数量取持仓量，价格用入场价估算，并强制走**市价单**，
  避免 Post-Only 挂单锚在陈旧价上永不成交）。
- **新开仓 / 调仓没有 ticker**：直接跳过，不按陈旧价下单。
- 面板信号栏会追加 `⚠️N腿无行情(止损暂停/仅可平仓)` 提示。

### 6.4 MacroTrend 窗口要求

`compute_live_macro_trend_targets` 的 warmup 是 1080 根，但 2 槽错峰的滞回状态要到
**≥ 2000 根 1h K 线**才与全历史回测完全一致（1450 根时实测单腿偏差 0.016）。
`state.py` 现在会自动向前翻页回补到 2000 根（ccxt 单次 `fetch_ohlcv` 上限 1000 根）。

### 6.5 已知口径差异（保留，未改）

- **实盘有止损、回测没有**：CS50 实盘硬止损 35%，MacroTrend 18% 且挂交易所 STOP_MARKET，
  而 `run_futures_portfolio_backtest` 的 CS50 / MacroTrend 回测不传 `stop_levels`。
  方向上是降低风险，但剧烈反转时实盘可能被提前砍仓而回测不会。
  修复需要给回测引擎增加「按入场价百分比」的止损支持，会改变全部已审计数字，因此未在本次改动。

