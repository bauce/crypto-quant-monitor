# Quant Local & Cloud Monitor

Crypto 量化研究、零前视偏差回测框架与实时 Web 监控执行引擎（支持 Binance / OKX / Bybit 现货与 U 本位永续合约）。

## 核心特性

- **FuturesPro V5 多周期三引擎组合**：结合 7d/14d/21d 对齐动量（TSMOM）、14 日吊灯突破（Chandelier）、6h/8h 因果超级趋势（Supertrend）与 BTC 宏观趋势过滤，严格零前视偏差（`verify_zero_lookahead` 审计通过）。
- **5 维度机构主力雷达**：融合 5m 收盘净主动买卖（15m CVD）、相对 3h 异常放量比、合约真实持仓量扩张（Open Interest）、15m 突破与 3h VWAP、大户多空持仓变动（Top Long/Short Position Ratio），低于 85 分或未满足放量/增仓硬过滤一律观望。
- **独立监控台与资金安全**：
  - 支持 API 密钥本地保存（文件权限 `0600`，所有 API 响应与状态导出中凭证一律掩码回显）、模拟盘（Testnet / Demo Trading）自动发单、实盘强制只读锁定（撤单与账户级写设置同样被只读守卫拦截）。
  - 策略运行状态与挂单断点恢复、单策略分配滑块（运行中自动冻结，暂停后拖动自动重平衡其它已暂停策略）、实时滑点/手续费明细及一键 **「全平清零」**。

## 本地运行与测试

```bash
# 安装依赖
uv sync --dev

# 启动 Web 监控台（http://127.0.0.1:8000）
.venv/bin/python scripts/run_web.py

# 代码规范与完整单元测试
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -v
```

## 云平台部署（Docker / Railway / Render / Zeabur / Fly.io）

项目根目录已内置 [`Dockerfile`](Dockerfile) 与 `$PORT` 自适应启动脚本，可直接关联本仓库一键部署。

### 环境变量

| 变量名 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `DASHBOARD_PASSWORD` | **公网部署强烈建议设置**：为「设置 / 交易修改」操作启用 Basic Auth 密码（面板查看保持公开） | 未设置（所有操作均无鉴权） |
| `DASHBOARD_USER` | Basic Auth 登录用户名（默认 `admin`） | `admin` |
| `QUANT_STATE_DIR` | 数据库与策略运行态持久化目录（建议挂载持久化卷） | `.`（镜像内设为 `/data`） |
| `DATABASE_URL` | 统一关系数据库连接串（SQLite / PostgreSQL / MySQL），也可在网页「设置 → 数据库」里配置 | `sqlite:///<QUANT_STATE_DIR>/quant.db` |
| `PORT` | 云平台自动注入的监听端口 | `8000` |

> 数据统一存进关系数据库（默认 SQLite，可配 PostgreSQL / MySQL）：API 凭证、风控配置、策略运行态、净值曲线与成交记录。网页顶部「⚙️ 设置」面板管理 API / 风控通知 / 数据库三项配置。网页已支持 PWA（可安装到主屏，离线时显示缓存的静态壳）。

### 重要提示

1. **选择非美国节点**：Binance 合约行情与交易接口对美国 IP 有限制，部署云平台时请选择 **新加坡（Singapore）、东京（Tokyo）、香港或法兰克福（Frankfurt）** 节点（或在页面「API 配置」中填写代理）。
2. **挂载 `/data` 持久化卷**：将云平台持久化存储（Volume / Persistent Disk）挂载到 `/data` 并配合 `QUANT_STATE_DIR=/data`，容器重启后你的模拟盘配置和运行状态会自动保留。
3. **开启密码保护**：公网部署时请务必配置 `DASHBOARD_PASSWORD`。面板**查看**（净值/持仓/日志）保持公开，但**修改设置**（API 密钥、数据库、风控、资金分配、交易开关等写操作）需要输入该密码；健康检查探针可直接使用免鉴权的 `GET /health`。
