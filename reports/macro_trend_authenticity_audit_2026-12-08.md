# MacroTrend (四大主流非对称趋势) 回测真实性审计记录

- 日期: 2026-12-08（数据窗 2023-12-01..2026-11-30，36m 连续面板）
- 代码版本: HEAD 83ce951 (strategy: de0eaf0)；配置: 生产默认 MacroTrendConfig(short_scale=0.40)
- 审计入口: `scripts/audit_external_macro_3yr.py`（本次实际重跑，输出留档）+ `tests/test_macro_trend.py`

## Step 1 前视偏差 — PASS
- `verify_zero_lookahead` / `verify_extension_invariance`（cut 0.78/0.82/0.88, <1e-12）：信号与 O8 叠加均通过（单测 + 脚本断言）。
- 特征审计：TSMOM(14/30/45d)+EMA(7/30d) 仅用历史 close；引擎契约=t 收盘决策并以 t→t+1 收益结算。
- 合并审计：外部宏观序列按真实可得时间对齐（日线 T+1、WALCL/WTREGEN T+2），非名义日期。

## Step 2 成交可行性 — PASS（附限制）
- 仅 BTC/ETH/SOL/BNB 四个最深永续，gross ≤1.25x，日频调仓，36m 换手 ~220（V5 的 1/4）；成交量可行性无实质风险。
- 无 intrabar 止损路径（不传 stop_levels），close-to-close 结算，路径歧义小。
- 成本敏感性：Maker Sh 0.79 → Taker Sh 0.66（收益 +86.2% → +64.1%），结论不依赖 maker 假设。

## Step 3 bar 内精度 — 已知限制
- 仅 1h OHLC，无订单簿/tick；对慢速日频趋势 sleeve 影响有限，留档为已知不确定性。

## Step 4 实盘对账 — N/A（未通过门）
- 面板中 macro-trend-majors 默认 paused、分配资金 0，无真实成交可对账。上线加仓前需先小资金 forward test。

## 过拟合/稳健性发现
- 调参窗=验证窗（docstring 自述 36m 经验调参）→ 样本内成分存在；但分年稳定：Y0 +29.4%/Sh0.95、Y1 +11.1%/Sh0.48、Y2 +26.6%/Sh0.95，三年皆正（含对趋势策略不友好的 Y1，同年 V5 -50%）。
- 9 个外部宏观叠加变体全部不显著（vs Base 块自助 p 最低 0.198~0.265，无一 <0.05）；Section 2 严格 T+1/T+2 预测 IC 所有特征 |t|<1.6 → 外部宏观数据无因果预测力，不应添加任何叠加，Base 即为最终版。
- MT 与 QQQ/SPY 日收益相关性仅 +0.04，与 CS50 互补：25%MT+75%CS50 使 36m 累计 +59.6%→+72.1%，Sharpe 1.64→1.68，MaxDD 7.7%→9.3%（vs 纯 MT 35.7%）。

## 结论
Base（不加叠加、short_scale=0.40）因果性与成交假设可信、跨三年稳定为正；主要残余风险是样本内调参与零实盘对账。允许进入小资金 forward test，禁止直接按回测数字上量。
