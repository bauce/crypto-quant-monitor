# Quant 本地量化研究与监控台使用手册

本手册涵盖 `/Users/harv3y/Documents/quant` 项目的环境启动、本地监控网页使用、策略回测运行、代码开发与常见排错。完整学习路线请配合 [ROADMAP.md](./ROADMAP.md) 使用。

---

## 1. 项目结构总览

```text
quant/
├── pyproject.toml                  # 项目与依赖配置（uv + Python 3.12）
├── ROADMAP.md                      # 四阶段量化学习与实战打卡路线图
├── MANUAL.md                       # 本使用手册
├── scripts/
│   ├── run_web.py                  # 启动本地监控网页（前端 + 后端一体化）
│   └── run_demo.py                 # 命令行运行网格 & 配对交易回测演示
├── src/quant/
│   ├── config.py                   # 交易所、费率、滑点与数据路径配置
│   ├── data/fetcher.py             # ccxt 历史 K 线抓取 + Parquet 缓存 + 离线合成数据
│   ├── backtest/metrics.py         # 绩效评估（CAGR、Sharpe、Sortino、MaxDD、Calmar）
│   ├── strategies/
│   │   ├── grid.py                 # 等差 / 等比现货网格策略回测器
│   │   └── pairs.py                # 协整检验 + 无未来函数滚动 Z-Score 配对交易回测器
│   └── web/
│       ├── server.py               # FastAPI 后端路由（托管前端与 /api/* 接口）
│       ├── state.py                # 实时行情拉取、API 凭证管理与策略监控状态
│       └── static/                 # 前端页面（index.html / styles.css / app.js）
├── tests/
│   ├── test_backtest.py            # 回测指标、网格与零未来函数单元测试
│   └── test_web.py                 # 监控台后端接口单元测试
└── data/raw/                       # 自动生成的本地行情 Parquet 缓存（已加入 .gitignore）
```

---

## 2. 环境准备与日常启动

### 2.1 首次/更新安装依赖
```bash
cd /Users/harv3y/Documents/quant
uv sync --python 3.12
```

### 2.2 启动本地监控网页（前端 + 后端一体化）
前端静态文件由 FastAPI 直接托管，**只需一条命令**：
```bash
cd /Users/harv3y/Documents/quant
uv run python scripts/run_web.py
```
浏览器打开：**http://127.0.0.1:8000**（终端按 `Ctrl + C` 停止）。

- **指定端口**（如 `8000` 被占用）：
  ```bash
  uv run python scripts/run_web.py --port 8001
  ```
- **开发热重载模式**（改完 Python 后端代码自动重启）：
  ```bash
  uv run uvicorn quant.web.server:app --host 127.0.0.1 --port 8000 --reload
  ```
  > 修改前端 `src/quant/web/static/` 下的文件后，直接刷新浏览器即可生效。

### 2.3 启动 JupyterLab（画图与数据分析）
```bash
cd /Users/harv3y/Documents/quant
uv run jupyter lab
```

---

## 3. 本地监控网页使用指南

### 3.1 两种运行模式
| 模式 | 触发方式 | 大盘行情来源 | 盈利 / 持仓 / 策略日志 |
| :--- | :--- | :--- | :--- |
| **演示模式（Demo）** | 默认打开，或点击「切回演示模式」 | **真实交易所公开行情**（Binance，自动回退 OKX/Bybit，无需 API Key） | 本地模拟数据 |
| **实时 API 模式（Live）** | 填入交易所 API Key & Secret 并点击「连接交易所」 | 所选交易所实时行情 | **交易所真实账户余额与估值** |

> 页面默认 **每 1 秒自动刷新一次**；大盘卡片右上角会实时标注当前数据源（例如 `BINANCE 实时公开行情`）。

### 3.2 填写交易所 API 的安全规范
1. **权限最小化**：在交易所创建 API Key 时，**强烈建议仅勾选「读取 / Read-Only」权限**，**绝对不要勾选「提币 / Withdraw」权限**。
2. **先用模拟盘测试**：建议先勾选页面里的 `Testnet / 模拟盘` 开关，用交易所测试网 Key 验证流程。
3. **凭证存储位置**：API Key / Secret 仅保存在你本机后端进程的内存中，**不会写入磁盘，也不会明文回显到网页**；关闭终端进程或点击「切回演示模式」后立即清空。
4. **OKX 用户注意**：OKX 除了 Key 和 Secret 外，还需填写创建 API 时设置的 `Passphrase`。
5. **网络代理**：如所在网络无法直连 Binance/OKX，可在页面「代理地址」栏填入本地代理（如 `http://127.0.0.1:7890`）。

### 3.3 界面核心模块说明
- **顶部 KPI 卡片**：实时显示总权益（USDT）、今日盈亏与涨跌幅、夏普比率、最大回撤、累计手续费损耗。
- **实时净值曲线 & 账户资产**：展示动态净值走势以及各币种可用/冻结余额、USDT 估值与未实现盈亏。
- **大盘实时行情**：监控 `BTC/USDT`、`ETH/USDT`、`SOL/USDT`、`BNB/USDT`、`ARB/USDT`、`OP/USDT` 的最新价、24h 涨跌幅、高低点、成交额、资金费率与迷你走势图。
- **策略执行监控 & 日志**：展示网格、配对交易、资金费率套利策略的运行状态与实时信号，支持一键「启动 / 暂停」及最近 50 条成交记录流。

---

## 4. 策略回测与研究指南

### 4.1 离线演示回测（无需网络）
```bash
uv run python scripts/run_demo.py --offline
```
会使用合成的震荡序列和协整双资产序列，一键对比**等差网格**、**等比网格**和**滚动 Z-Score 配对交易**的绩效指标。

### 4.2 真实历史数据回测（ccxt + Parquet 缓存）
```bash
# 直连拉取 Binance 历史 1h K 线（自动缓存到 data/raw/，下次秒开）
uv run python scripts/run_demo.py --live-data --exchange binance

# 如需切换 OKX 或使用代理
uv run python scripts/run_demo.py --live-data --exchange okx --proxy http://127.0.0.1:7890
```

### 4.3 核心策略参数说明
- **网格策略**（`src/quant/strategies/grid.py` → `GridConfig`）：
  - `lower_price` / `upper_price`：网格价格上下边界。
  - `num_grids`：网格数量（格数越多成交越密，但单格利润越薄，需注意 Maker 手续费磨损）。
  - `mode`：`"arithmetic"`（等差）或 `"geometric"`（等比，推荐用于波动大的币种）。
  - `stop_loss_pct`：可选组合止损线（如 `0.15` 表示权益回撤 15% 时清仓止损）。
- **配对交易策略**（`src/quant/strategies/pairs.py` → `PairsConfig`）：
  - `lookback`：滚动 OLS 计算对冲比例 $\beta$ 与价差均值/标准差的窗口长度（单位：K 线根数）。
  - `entry_z` / `exit_z` / `stop_z`：开仓（如 `2.0`）、平仓（如 `0.5`）、协整破裂止损（如 `4.0`）的 Z-Score 阈值。
  - 引擎采用严格因果滚动窗口，已通过单元测试确保**零未来函数（Zero Look-Ahead Bias）**。

---

## 5. 代码检查、测试与常见问题

### 5.1 运行代码检查与单元测试
每次修改代码后，建议运行：
```bash
uv run ruff check src tests scripts
uv run pytest -v
```

### 5.2 常见排错
1. **提示 `Address already in use`（端口被占用）**
   - 换个端口启动：`uv run python scripts/run_web.py --port 8001`
   - 或查找并关闭占用 8000 端口的进程：`lsof -i :8000`
2. **大盘显示「离线模拟数据（未连接外网行情）」**
   - 说明当前网络无法直连 Binance / OKX / Bybit 公开 API。在页面「代理地址」填入本地代理（如 `http://127.0.0.1:7890`）或在终端先设置环境变量 `export HTTPS_PROXY=http://127.0.0.1:7890` 后重启服务。
3. **API 连接报错 `Invalid API-key, IP, or permissions`**
   - 检查是否选错了 `Testnet / 模拟盘` 开关（实盘 Key 与模拟盘 Key 不通用）。
   - 检查交易所后台是否绑定了 IP 白名单，或 Key/Secret 复制时带了多余空格。
4. **如何扩展自定义监控币种？**
   - 修改 `src/quant/web/state.py` 顶部的 `DEFAULT_SYMBOLS` 列表，重启服务即可。
