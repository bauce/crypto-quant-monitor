# Crypto 量化交易研究与实战路线图

本仓库采用 **「研究先行 → 零前视高拟真回测 → 微观校准与模拟盘验证 → 实盘与风控迭代」** 的演进路线。以下标记涵盖已落地工程基建与持续迭代中的实盘验证清单。

---

## Stage 0：量化基础与零前视回测基建

- [x] 建立标准化绩效评估体系：CAGR、Sharpe、Sortino、Max Drawdown、Calmar（`src/quant/backtest/metrics.py`）
- [x] 构建零前视高拟真永续合约回测引擎：纳入 Taker/Maker 分档手续费、滑点、执行延迟、真实 8h 资金费率、最小名义价值与杠杆爆仓校验（`src/quant/backtest/futures_engine.py`）
- [x] 落地自动化前视偏差审计：`verify_zero_lookahead` 与 `verify_extension_invariance` 前缀不变性校验
- [x] 跑通离线回测演示：`scripts/run_demo.py --offline`

## Stage 1：多币种历史数据管线、网格与统计套利

- [x] 搭建 18 大主流永续合约（`BTC/ETH/SOL/...`）增量 Parquet 数据管线，同步拉取 `1h/15m` OHLCV、真实 8h Funding Rate 与交易所 `LOT_SIZE` / `MIN_NOTIONAL` 规则（`scripts/fetch_futures_data.py`）
- [x] 实现等差/等比动态网格回测器（`src/quant/strategies/grid.py`）与因果滚动 OLS 配对协整回测器（`src/quant/strategies/pairs.py`）
- [x] 实现跨币高费率资金费套利引擎与组合回测（`src/quant/strategies/funding_arb.py`）
- [x] 完成短周期剥头皮策略全量扣费审计，确认高频策略负期望特征并在实盘引擎默认锁定 `0%` 防磨损（`scripts/audit_strategies.py`）

## Stage 2：多周期趋势组合与向量化实证筛选

- [x] 构建 **FuturesPro V5** 三引擎组合：7d/14d/21d 对齐动量（TSMOM）+ 14 日吊灯突破（Chandelier）+ 6h/8h 因果超级趋势（Supertrend）+ BTC 宏观过滤（`src/quant/strategies/futures_pro.py`）
- [x] 落地向量化粗筛引擎 `FuturesProCoarseScreener`（`src/quant/backtest/coarse_screen.py`）与 5 折 Walk-Forward 样本外验证（`scripts/run_futures_pro.py`），与事件回测保持 `1e-12` 精度一致
- [x] 实现 18 币种 12 变体消融实验与 **2a：`1h` 只减不加快速风控减仓通道**（`fast_reduce_every=1`），在保持 24h 低换手开/加仓的同时降低最大回撤与换手率
- [x] 补充 Post-Only Maker 排队成交模型（`src/quant/backtest/maker_queue.py`）与 Monte Carlo 鲁棒性评估（`src/quant/backtest/monte_carlo.py`）
- [x] 完成 Binance Vision 1 年期 18 币种衍生品实证研究（`scripts/fetch_binance_vision.py`、`scripts/audit_derivatives_alpha.py`、`scripts/audit_v5_crowding_throttle.py`），并将 5 主流币拥挤度「只减仓」风控衰减器接入 FuturesPro V5 与实时引擎（默认 `mkt_all_5m`，支持环境变量切换 `hybrid_mkt`/`5m_only`/`off`，`/api/realtime/micro` 暴露 `crowding_throttle` 状态，配 `tests/test_crowding_throttle.py`）
- [x] 完成 **4h RSI < 35 极端超卖防地板空冷却**（`oversold_short_rsi_thr=35.0`，仅禁新/加空）与盘中 Chandelier 动态吊灯止损、对账/降级主动推送及账户软硬分级熔断上线；并完成动态相关性/波动率目标、极端资金费门控、OI 真假突破过滤等负结果审计（`scripts/audit_v5_corr_funding.py`、`scripts/audit_v5_short_filters.py`、`scripts/audit_v5_oversold_plateau.py`），维持 NO-GO 防复杂化

## Stage 3：微观结构采集、主力雷达校准与事件驱动监控台

- [x] 上线 5 维度机构主力雷达（`src/quant/realtime/whale_scoring.py`）与 BTC/ETH 微观采集流 `micro_feed`（`src/quant/realtime/micro_feed.py`）
- [x] 构建 `micro_bars` + `signal_ledger` 数据库持久化与 `5m/15m/1h` 自动回填校准接口（`src/quant/realtime/labeling.py`、`/api/realtime/calibration`）
- [x] 落地 **轻量化采集套餐**：`micro_feed` 默认保留 `kline_1m` + `forceOrder` 并从 K 线主动买入额推导 CVD，剔除高带宽 `depth20@100ms`/`aggTrade`/`bookTicker`，公开行情切换 3s `@markPrice`，并支持环境变量精细调控
- [x] 完成 Web 监控台与双模执行引擎：支持 Testnet 与真实账户接入、Post-Only Maker 追单、账户级风控熔断（TG/飞书/钉钉/企微推送）、仓位对账与 Binance Algo 孤儿单清理
- [x] 完善防混淆交互与配置体系：「一键全平」vs「🛋️ 一键躺平」vs「全平清零」分层语义（悬停 Popover 提示）、`⚙️ 设置` 四页签（API / 风控通知 / 数据库热迁移 / 策略显隐管理）与 `DASHBOARD_PASSWORD` 只读保护

## Stage 4：实盘跟踪、执行审计与策略持续演进

- [ ] 持续积累轻量化 `micro_bars`（1m 级别 K 线与爆仓流）与 `signal_ledger` 样本，定期使用 `/api/realtime/calibration` 与 `scripts/audit_whale_radar.py` 评估主力雷达各评分段真实期望
- [ ] 在模拟盘或极小资金实盘环境下按周统计 **理论信号价 vs 实际成交均价** 滑点偏差与 Maker 成率（结合 30 天归因表）
- [ ] 跟踪 **FuturesPro V5 + 1h 快速减仓通道 (`fast_reduce_every=1`) + 超卖防地板空 (`4h RSI<35`) + 拥挤度只减仓 (`mkt_all_5m`)** 与 **跨币高费率资金费套利** 实盘净值回撤与换手表现，再审慎评估卫星策略（如高位反向均值回归 / `Fusion V1`）的资金放开条件
- [ ] 新增「策略参数可视化配置面板」：支持在 Web 端查看与热更新各策略核心参数（如 FuturesPro V5 的 4h RSI / 拥挤阈值、CS-Neutral 50 的调仓周期 / 槽位数 / 因子权重与单币上限），配合参数校验、二次确认与变更审计日志
- [ ] 跟踪 **CS-Neutral 50 币 Beta 中性多因子 (`cs-neutral-50`, 3槽72h等权)** 模拟盘/小资金实盘 Maker 挂单成交率与 72h 换手损耗，并实证评估 V5 + CS50 动态状态合成方案
