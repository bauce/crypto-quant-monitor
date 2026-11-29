# Crypto 量化交易学习与实战路线图（中性 / 套利 / 网格方向）

本仓库采用 **「研究先行 → 严格回测 → 模拟盘验证 → 小资金实盘」** 的四阶段演进路线。每完成一个里程碑，建议在对应清单打勾并记录复盘笔记。

---

## Stage 0：量化基础与 Crypto 市场微观结构（第 1–2 周）

- [ ] 理解限价单（Maker）与市价单（Taker）的撮合机制及费率差异
- [ ] 理解永续合约（Perpetual Futures）的资金费率（Funding Rate）与标记价格（Mark Price）
- [ ] 掌握核心绩效指标的计算与含义：CAGR、Sharpe、Sortino、Max Drawdown、Calmar
- [ ] 牢记并识别回测三大陷阱：未来函数（Look-ahead Bias）、过拟合（Overfitting）、幸存者偏差（Survivorship Bias）
- [ ] 使用 `uv run python scripts/run_demo.py --offline` 跑通离线回测闭环

## Stage 1：本地数据管线、回测基建与网格策略（第 3–4 周）

- [ ] 配置网络/代理并拉取 `BTC/USDT`、`ETH/USDT` 至少 1 年 1h 历史 K 线缓存至 `data/raw/`
- [ ] 对比**等差网格**与**等比网格**在不同波动率行情下的表现与手续费占比
- [ ] 实现参数敏感性分析（格数、区间宽度、手续费率对夏普与回撤的影响）
- [ ] 探索动态网格改进：基于 ATR 设定格距、破位止损与动态移网

## Stage 2：统计套利、配对交易与资金费率套利（第 5–8 周）

- [ ] 对主流同赛道币对（如 `ETH/BTC`、`OP/ARB`、`SOL/AVAX`）批量运行 Engle-Granger 协整检验
- [ ] 对比静态 OLS、滚动 OLS（Rolling OLS）与卡尔曼滤波（Kalman Filter）估计的对冲比例稳定性
- [ ] 实现样本外滚动验证（Walk-Forward Validation），防止 Z-Score 阈值过拟合
- [ ] 研究**期现/资金费率套利**：拉取永续合约历史 Funding Rate，测算现货多 + 永续空的年化收益与保证金占用

## Stage 3：事件驱动模拟盘（Paper Trading）与风控体系（第 9–12 周）

- [ ] 接入交易所 Testnet（Binance Futures Testnet / OKX Demo Trading）WebSocket 实时行情
- [ ] 将策略改造为事件驱动架构，保证回测与模拟盘共用同一套信号生成逻辑
- [ ] 补齐风控模块：单策略仓位上限、日内最大回撤熔断（Kill Switch）、断线重连与持仓对账
- [ ] 接入结构化日志与 Telegram / 飞书告警通知

## Stage 4：小资金实盘与多策略组合（第 13 周+）

- [ ] 使用可完全承受亏损的极小资金上线运行 2–4 周
- [ ] 每周做实盘成交滑点与回测理论成交的偏差审计（Execution Audit）
- [ ] 组合低相关性策略（资金费率套利 + 配对交易 + 轻仓网格），持续监控组合夏普与回撤
