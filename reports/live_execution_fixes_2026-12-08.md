# 实盘执行层审查与修复记录（2026-12-08）

范围：`src/quant/web/live_engine.py`、`src/quant/web/state.py`、`src/quant/strategies/cs_neutral.py`
中实盘下单路径与资金适配层。信号生成与回测引擎不在本次修改范围。

## 结论

信号层与回测层未发现问题（零前视 / 因果性 / 符号方向 / 数值边界 / 吊灯止损均已验证）。
**全部 10 条问题都在实盘执行层**，其中 9 条已修复，1 条（实盘止损未进回测）保留并文档化。

## 审查方法

- 逐行审查 `_eval_cs_neutral` / `_eval_macro_trend` / `_eval_futures_pro` / `_passes_live_entry_limits`
  / `adapt_weights_for_capital` / `neutralize_weights`。
- 数值验证：36 个月 44 币面板 + 24 个月 50 币面板上的实盘短窗口 vs 全历史权重对比、
  小资金裁剪后的中性检验、以及「实盘口径」回测（把 `adapt_weights_for_capital` 逐 bar 套在原始权重上）。
- 因果性由既有 `verify_zero_lookahead` / `verify_extension_invariance` 与资金费率对齐检查保证。

## 发现与修复

| # | 严重度 | 位置 | 问题 | 修复 |
|---|---|---|---|---|
| 1 | 中-高 | `live_engine.py` `_eval_cs_neutral` | 实盘把 3 槽错峰账本（平均 gross 0.82）重解到 `cfg.gross_target=1.0`，杠杆放大 1.22 倍 | 以**当前行实际 gross** 为中性化目标（`eff_gross = min(cfg_gross, row_gross)`） |
| 2 | 中-高 | `live_engine.py:2291` + `_passes_live_entry_limits` | 账户级 `reduceOnly` 判定为 False 时，止损/平仓会走入场闸门，被隔离（quarantine）静默拦掉 | 闸门新增 `is_risk_reducing`：减风险单跳过隔离与可交易性检查，保留精度/最小名义额检查 |
| 3 | 中 | `live_engine.py` `risk_halted` 闸门 | 熔断时只放行「目标归零」，部分减仓（拥挤减半/波动刹车）被拦，与「停开新仓」语义不符 | 熔断只拦开仓/加仓/反手，`is_exit or is_partial_reduce` 照常执行 |
| 4 | 中 | `live_engine.py` 跳过币重中性化 | 硬编码 `gross_target=1.0, max_single=0.08`，与 cfg 解耦；单腿相对权重被扭曲 0.31x~8.90x | 改用 `eff_gross` 与 `cfg_max_single` |
| 5 | 中 | `live_engine.py` 止损循环与下单循环 | 持仓腿没有 ticker 时既不止损也不平仓，完全失控 | 无行情时暂停止损评估（避免陈旧价误触发），目标归零仍可平仓（按入场价估算）；新开仓/调仓跳过；面板追加 `⚠️N腿无行情` |
| 6 | 低-中 | `live_engine.py` 300s 节流 | 只有软件止损能绕过，目标归零或减仓最多等 5 分钟 | 新增 `_pending_derisk_syms`，减风险动作绕过节流，加仓仍受节流 |
| 7 | 低 | `live_engine.py` `_eval_futures_pro` 早退 | `targets` 为空时在清仓分支之前返回，资金清零时无法平掉 V5 持仓 | 仅在 `allocated_capital > 0` 时早退 |
| 8 | 低 | `cs_neutral.py` 兜底分支 | top-2 vs bottom-2 兜底忽略 `betas`（实测 ≤$80 时 net_beta=+0.151） | 兜底改为 beta 感知求解，无法成立时才退回等权 |
| 9 | 低 | `state.py` MacroTrend 回补 | 冷启动仅 ~1450 根，与全历史权重差 0.016/腿（2000 根才一致） | 回补阈值提到 2000 根并自动向前翻页（ccxt 单次上限 1000 根） |
| 10 | 低 | 实盘 vs 回测 | 实盘有硬止损（CS50 35% / MT 18% + 交易所 STOP_MARKET），回测无 `stop_levels` | **保留**，文档化（见下） |

## 修复前后量化对比（24 个月 / 50 币 / Maker 成本）

「实盘口径」= 把 `adapt_weights_for_capital` 逐 bar 套在原始错峰权重上再回测。

| 口径 | 平均 gross | 平均腿数 | Cum | CAGR | Sharpe | DD | 换手 | 成本 |
|---|---|---|---|---|---|---|---|---|
| 回测（审计口径） | 0.82 | 50 | +41.7% | +19.0% | 2.23 | 4.1% | 304 | 11.3pt |
| 实盘口径 $5000（修复前） | 1.00 | 40 | +52.9% | +23.5% | 2.13 | 5.1% | 409 | 15.2pt |
| 实盘口径 $5000（修复后） | **0.82** | 39 | +42.8% | +19.4% | 2.17 | **4.1%** | 331 | 12.3pt |
| 实盘口径 $500（修复前） | 1.00 | 25 | +68.0% | +29.3% | 2.23 | 7.5% | 470 | 17.5pt |
| 实盘口径 $500（修复后） | **0.82** | 22 | +60.8% | +27.0% | 2.36 | 5.4% | 395 | 14.7pt |

修复后 $5000 档的 gross、DD 与审计口径一致，剩余差异（换手 +9%、成本 +1pt）来自最小名义额
导致的腿数裁剪。$500 档因只剩 22 腿，集中度更高，收益与回撤都放大——这是交易所最小名义额约束，
不是缺陷。

## 未修复项与理由

**#10 实盘止损未进回测**：给回测引擎增加「按入场价百分比」的止损支持会改变全部已审计数字
（36 个月 CS50、MacroTrend 审计结论均需重跑），属于策略语义变更而非缺陷修复，因此本次仅在
`MANUAL.md §6.5` 记录该口径差异。

## 验证

- `uv run ruff check src tests scripts`：通过。
- `uv run pytest -q`：**326 passed**（原 319 + 新增 7 条闸门回归测试）。
- 新增 `tests/test_live_execution_gate_fixes.py` 覆盖：CS50 gross 不被放大、小资金兜底 beta 中性、
  隔离不拦平仓、隔离仍拦开仓、熔断放行减仓/拦截加仓、无行情可平仓不可开仓、空目标 + 零资金仍清仓。
- 更新 `tests/test_engine_audit_fixes.py::test_p2_44_...`：300s 节流内现在放行减风险动作
  （BTC 止损 + ETH 目标归零立即执行），加仓（SOL）仍被节流拦截。

## 遗留风险

1. 小资金（≤ $250）下单腿上限会被放宽（最高约 0.35），集中度显著高于 `max_single = 0.08`。
2. 极小资金（≤ ~$80）走 4 腿兜底，已做 beta 中性但分散度极低。
3. #10 的口径差异仍然存在：剧烈反转时实盘可能被提前砍仓而回测不会。
