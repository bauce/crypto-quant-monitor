# Quant Local & Cloud Monitor

Crypto 量化研究、零前视偏差回测框架与实时 Web 监控执行引擎（支持 Binance / OKX / Bybit U 本位永续合约与现货研究）。

## 核心特性

- **FuturesPro V5 多周期三引擎组合**：结合 7d/14d/21d 对齐动量（TSMOM）、14 日吊灯突破（Chandelier）、6h/8h 因果超级趋势（Supertrend）与 BTC 宏观趋势过滤；内置 **1h「只减不加」快速风控减仓通道（`fast_reduce_every=1`）**（保留 24h 常规开仓/加仓低换手节奏的同时，按小时快速响应止损回撤与波动率收缩）、**4h RSI < 35 极端超卖防地板空冷却（`oversold_short_rsi_thr=35.0`）**（仅禁止超卖地板区新开/加空，绝不干涉已有空单或做多方向）以及 **5 主流币衍生品拥挤度「只减仓」风控衰减器（默认 `mkt_all_5m`）**（聚合 `BTC/ETH/SOL/BNB/XRP` 持仓量 + 大户多空比 + 资金费率 + 永续基差，同向极度拥挤时减半至 `0.50x`、绝不反向开单，有效主流币不足 3 个或数据陈旧时自动降级为 `1.0x`），严格通过 `verify_zero_lookahead` 与 `verify_extension_invariance` 零前视审计，并与 `FuturesProCoarseScreener` 向量化粗筛引擎保持 `1e-12` 精度一致。
- **5 维度机构主力雷达与轻量化微观采集（`micro_feed` + 校准账本）**：融合 5m 收盘净主动买卖（15m CVD）、相对 3h 异常放量比、合约真实持仓量扩张（Open Interest）、15m 突破与 3h VWAP、大户多空持仓变动（Top Long/Short Position Ratio），低于 85 分或未满足放量/增仓硬过滤一律观望；内置 BTC/ETH/SOL/BNB/XRP 5 大主流币实时微观流采集（默认轻量化模式仅订阅 `kline_1m` + `forceOrder`，砍掉高带宽 `depth20@100ms` / `aggTrade` / `bookTicker`，并由 1m K 线主动买入额推导 CVD）与 5m/15m/1h 自动回填信号校准账本（`/api/realtime/calibration`）。
- **独立监控台、模拟盘 / 实盘双模执行与精细化控制**：
  - 支持 Binance / OKX / Bybit **模拟盘（Testnet / Demo Trading）与实盘（Mainnet）** API 连接及「模拟盘/实盘API发单」开关；API 密钥落库掩码保护；设置 `DASHBOARD_PASSWORD` 后未登录态触发前后端双重只读锁定。
  - **四标签「⚙️ 设置」面板**：
    - `API 配置`：交易所密钥、杠杆、代理管理，以及保留配置与后台采集数据的选择性 **「全平清零」**；
    - `风控通知`：单日亏损/总回撤熔断与 Telegram / 飞书 / 钉钉 / 企业微信推送；
    - `数据库`：SQLite / PostgreSQL / MySQL 在线连接测试、数据迁移与免重启热切换；
    - `策略管理`：独立开启或关闭策略在主页面的显示，关闭自动平仓暂停且后台 `on_market_tick` 自动跳过已关闭的空仓策略。
  - **防混淆平仓分层（带悬停提示 Popover）**：清晰区分主页 **「一键全平」**（平仓 + 撤挂单，**不暂停**运行中策略，保留历史盈亏与后台采集）、**「🛋️ 一键躺平」**（平仓 + 撤挂单 + **暂停所有策略**，保留历史盈亏与后台采集）与 API 配置内的 **「全平清零」**；未通过扣费实证的短周期策略默认锁定 `0%` 仅观察模式；内置仓位对账（`Reconciler`）与 Binance Algo 孤儿条件止损单检测清理。
  - **低带宽低 CPU 轻量化运行时**：公开行情采用 3s `@markPrice` 推送，整点闭合缓存 `FuturesPro` / `Fusion` 权重矩阵，按需唤醒大户持仓轮询与事件驱动成交/挂单同步，支持策略资金分配滑块、断点恢复及实时滑点/手续费归因统计。

## 本地运行、回测与测试

```bash
# 安装依赖
uv sync --dev

# 启动 Web 监控台（http://127.0.0.1:8000）
.venv/bin/python scripts/run_web.py

# 拉取 18 币种永续合约历史行情 + 资金费率（Parquet 缓存）
.venv/bin/python scripts/fetch_futures_data.py

# 运行 FuturesPro V5 高拟真回测与 5 折 Walk-Forward 验证
.venv/bin/python scripts/run_futures_pro.py

# 代码规范与完整单元测试
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -q
```

## 云平台部署（Docker / Railway / Render / Zeabur / Fly.io）

项目根目录已内置 [`Dockerfile`](Dockerfile) 与 `$PORT` 自适应启动脚本，可直接关联本仓库一键部署。

### 环境变量

| 变量名 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `DASHBOARD_PASSWORD` | **公网部署强烈建议设置**：为「设置 / 交易修改」操作启用登录密码保护（面板查看保持公开只读） | 未设置（所有操作均无鉴权） |
| `DASHBOARD_USER` | 登录用户名 | `admin` |
| `QUANT_STATE_DIR` | 数据库与运行态持久化目录（建议挂载持久化卷） | `.`（镜像内设为 `/data`） |
| `DATABASE_URL` | 统一关系数据库连接串（SQLite / PostgreSQL / MySQL），也可在「⚙️ 设置 → 数据库」里热切换 | `sqlite:///<QUANT_STATE_DIR>/quant.db` |
| `PORT` / `HOST` | 监听端口与绑定地址（设置 `PORT` 时 `HOST` 默认自动切为 `0.0.0.0`） | `8000` / `127.0.0.1` |
| `QUANT_WORKER_INTERVAL_SEC` | 后端主循环步进间隔（秒，最小 `0.5`） | `5.0` |
| `QUANT_WS_PUSH_SEC` | `/ws/snapshot` 前端推送间隔（秒，最小 `0.5`） | `2.5` |
| `QUANT_ENABLE_MICRO_FEED` | 是否启动微观采集流（设 `0` 可完全关闭 `micro_feed`） | `1` |
| `QUANT_MICRO_SYMBOLS` | 微观采集币种列表（逗号分隔） | `BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT` |
| `QUANT_MICRO_HEAVY_STREAMS` | 设 `1` 可恢复订阅 `depth20@100ms` / `aggTrade` / `bookTicker` | `0` |
| `QUANT_TIMEZONE` / `TZ` | 界面、日志与日报时间戳时区 | `Asia/Shanghai` |
| `QUANT_WEBHOOK_URL` / `QUANT_TELEGRAM_CHAT_ID` | Webhook / Telegram 推送兜底环境变量（优先使用页面风控配置） | 未设置 |
| `QUANT_CROWDING_SCOPE` | FuturesPro V5 拥挤度「只减仓」风控模式：`mkt_all_5m`（5 主流币市场拥挤指数覆盖全 18 币，默认）、`hybrid_mkt`（5 主流各自 + 13 山寨用 5 币指数）、`5m_only`（仅 5 主流）、`off`（关闭） | `mkt_all_5m` |
| `QUANT_CROWDING_ENTER_THR` | 拥挤度锁存触发阈值（`> 0`）；留空时按模式自动解析：`mkt_all_5m` 为 `0.90`，`hybrid_mkt` / `5m_only` 为 `1.35` | 自动（`0.90` / `1.35`） |
| `QUANT_CROWDING_EXIT_THR` | 拥挤度锁存解除阈值（`>= 0`）；留空时按模式自动解析：`mkt_all_5m` 为 `0.25`，`hybrid_mkt` / `5m_only` 为 `0.35` | 自动（`0.25` / `0.35`） |
| `QUANT_CROWDING_CUT_MULT` | 同向拥挤锁存期间的目标仓位乘数（`0.0`–`1.0`，只减仓不反向） | `0.50` |
| `QUANT_CROWDING_MAX_HOLD` | 拥挤锁存最长保持根数/小时数，到期自动释放（`>= 0`，`0` 表示无上限） | `48` |
| `QUANT_OVERSOLD_SHORT_RSI_THR` | 4h Wilder RSI(14) 极端超卖禁新/加空阈值（`0.0` 或 `off` 关闭；保留已有盈利空单） | `35.0` |

> 数据统一存进关系数据库（默认 SQLite，可配 PostgreSQL / MySQL）：`app_settings`（API 凭证、风控与策略启停配置）、`equity_history`（净值曲线）、`trade_ledger`（真实成交归因账本）、`micro_bars`（1m 微观采集）与 `signal_ledger`（信号校准账本）。网页顶部「⚙️ 设置」面板集中管理 **API 配置 / 风控通知 / 数据库 / 策略管理** 四项配置，并支持 PWA 安装到主屏。

### 重要提示

1. **选择非美国节点**：Binance 合约行情与交易接口对美国 IP 有限制，部署云平台时请选择 **新加坡（Singapore）、东京（Tokyo）、香港或法兰克福（Frankfurt）** 节点（或在页面「API 配置」中填写代理）。
2. **挂载 `/data` 持久化卷**：将云平台持久化存储（Volume / Persistent Disk）挂载到 `/data` 并配合 `QUANT_STATE_DIR=/data`，容器重启后你的交易配置、策略状态与微观采集数据会自动保留。
3. **开启密码保护**：公网部署时请务必配置 `DASHBOARD_PASSWORD`。面板**查看**（净值/持仓/日志）保持公开只读，但**修改设置**（API 密钥、数据库、风控、资金分配、交易开关等写操作）需要登录解锁；健康检查探针可直接使用免鉴权的 `GET /health`。
