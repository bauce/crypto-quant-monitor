"""Exchange-vs-strategy position reconciler for live/sandbox futures verification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel

from quant.web.live_engine import DUST_NOTIONAL_USD
from quant.web.timeutil import format_hms


class _StrategyLike(Protocol):
    id: str
    pos_symbol: str | None
    pos_side: int
    pos_qty: float
    pro_legs: dict[str, tuple[float, float]]


class _PositionLike(Protocol):
    symbol: str
    side: str
    contracts: float


def _now_hms() -> str:
    return format_hms()


class PositionDrift(BaseModel):
    symbol: str
    drift_type: str  # ORPHAN_EXCHANGE | MISSING_ON_EXCHANGE | QTY_OR_SIDE_DRIFT
    expected_qty: float
    actual_qty: float
    notional_diff_usd: float
    detail: str


class ReconcileReport(BaseModel):
    status: str  # OK | DRIFT | REPAIRED | IDLE
    mismatches: int = 0
    gross_mismatches: int = 0
    drifts: list[PositionDrift] = []
    # Sub-threshold residual positions explicitly annotated DUST and skipped
    dust_symbols: list[str] = []
    repaired_actions: list[str] = []
    confirmed_missing_symbols: list[str] = []
    summary: str = "等待对账"
    checked_at: str = ""


class PositionReconciler:
    """Reconciles strategy net targets against exchange futures positions."""

    def __init__(self) -> None:
        self._missing_streaks: dict[str, int] = {}

    @staticmethod
    def compute_expected_net(
        strategies: Sequence[_StrategyLike],
        order_scale: float = 1.0,
    ) -> dict[str, float]:
        """Aggregate expected net futures contracts per symbol scaled to live orders."""
        scale = max(0.0, float(order_scale))
        expected: dict[str, float] = {}
        for s in strategies:
            if s.pro_legs:
                for sym, (signed_qty, _) in s.pro_legs.items():
                    if abs(signed_qty) > 1e-8:
                        expected[sym] = expected.get(sym, 0.0) + signed_qty * scale
            elif s.pos_side != 0 and s.pos_symbol and s.pos_qty > 1e-8:
                # For delta-neutral funding-btc, only short perp leg (pos_side < 0) sits on futures
                if s.id == "funding-btc" and s.pos_side > 0:
                    continue
                signed = s.pos_side * s.pos_qty * scale
                expected[s.pos_symbol] = expected.get(s.pos_symbol, 0.0) + signed
        return {sym: qty for sym, qty in expected.items() if abs(qty) > 1e-8}

    @staticmethod
    def compute_expected_gross(
        strategies: Sequence[_StrategyLike],
        order_scale: float = 1.0,
    ) -> dict[str, float]:
        """Aggregate expected gross (sum of |qty|) futures contracts per symbol."""
        scale = max(0.0, float(order_scale))
        gross: dict[str, float] = {}
        for s in strategies:
            if s.pro_legs:
                for sym, (signed_qty, _) in s.pro_legs.items():
                    if abs(signed_qty) > 1e-8:
                        gross[sym] = gross.get(sym, 0.0) + abs(signed_qty) * scale
            elif s.pos_side != 0 and s.pos_symbol and s.pos_qty > 1e-8:
                if s.id == "funding-btc" and s.pos_side > 0:
                    continue
                gross[s.pos_symbol] = gross.get(s.pos_symbol, 0.0) + abs(s.pos_qty) * scale
        return {sym: qty for sym, qty in gross.items() if qty > 1e-8}

    def reconcile(
        self,
        strategies: Sequence[_StrategyLike],
        actual_positions: Sequence[_PositionLike],
        prices: dict[str, float],
        open_order_symbols: set[str] | None = None,
        order_scale: float = 1.0,
    ) -> ReconcileReport:
        """Compare internal expected positions against actual exchange positions."""
        expected_map = self.compute_expected_net(strategies, order_scale=order_scale)
        gross_map = self.compute_expected_gross(strategies, order_scale=order_scale)
        actual_map: dict[str, float] = {}
        for p in actual_positions:
            contracts = float(p.contracts or 0.0)
            if abs(contracts) <= 1e-8:
                continue
            signed = -abs(contracts) if str(p.side).upper() == "SHORT" else abs(contracts)
            actual_map[p.symbol] = actual_map.get(p.symbol, 0.0) + signed

        in_flight = open_order_symbols or set()
        all_syms = sorted(set(expected_map.keys()) | set(actual_map.keys()) | set(gross_map.keys()))

        drifts: list[PositionDrift] = []
        dust_notes: list[str] = []
        missing_now: set[str] = set()
        gross_mismatches = 0

        for sym in all_syms:
            if sym in in_flight:
                continue
            exp_q = expected_map.get(sym, 0.0)
            gross_q = gross_map.get(sym, 0.0)
            act_q = actual_map.get(sym, 0.0)
            raw_p = float(prices.get(sym, 0.0) or 0.0)
            has_price = raw_p > 0.0
            diff_usd = abs(act_q - exp_q) * raw_p if has_price else 0.0
            usd_note = f"~${diff_usd:,.0f}" if has_price else "价格未知"

            if abs(exp_q) <= 1e-6 and abs(act_q) > 1e-6:
                if gross_q > 1e-6:
                    gross_mismatches += 1
                    drifts.append(
                        PositionDrift(
                            symbol=sym,
                            drift_type="QTY_OR_SIDE_DRIFT",
                            expected_qty=0.0,
                            actual_qty=round(act_q, 5),
                            notional_diff_usd=round(diff_usd, 2),
                            detail=(
                                f"{sym} 多空策略对冲净额 0 (总敞口 {gross_q:.4f}) "
                                f"vs 实际 {act_q:+.4f} ({usd_note})"
                            ),
                        )
                    )
                elif has_price and abs(act_q) * raw_p < DUST_NOTIONAL_USD:
                    # Sub-dust residue: explicitly annotate & skip (never炸单,
                    # never silently invisible). Threshold shared with live engine.
                    dust_notes.append(
                        f"DUST {sym}: 交易所残仓 {act_q:+.6f} 币 (~${abs(act_q) * raw_p:.2f}"
                        f" < ${DUST_NOTIONAL_USD:.0f} 粉尘阈值, 跳过)"
                    )
                else:
                    drifts.append(
                        PositionDrift(
                            symbol=sym,
                            drift_type="ORPHAN_EXCHANGE",
                            expected_qty=0.0,
                            actual_qty=round(act_q, 5),
                            notional_diff_usd=round(diff_usd, 2),
                            detail=(
                                f"{sym} 交易所存在未知孤儿仓 {act_q:+.4f} 币 "
                                f"({usd_note})"
                            ),
                        )
                    )
            elif abs(exp_q) > 1e-6 and abs(act_q) <= 1e-6:
                if has_price and abs(exp_q) * raw_p < DUST_NOTIONAL_USD:
                    dust_notes.append(
                        f"DUST {sym}: 策略预期残仓 {exp_q:+.6f} 币 "
                        f"(~${abs(exp_q) * raw_p:.2f} < ${DUST_NOTIONAL_USD:.0f} 粉尘阈值, 跳过)"
                    )
                else:
                    missing_now.add(sym)
                    drifts.append(
                        PositionDrift(
                            symbol=sym,
                            drift_type="MISSING_ON_EXCHANGE",
                            expected_qty=round(exp_q, 5),
                            actual_qty=0.0,
                            notional_diff_usd=round(diff_usd, 2),
                            detail=(
                                f"{sym} 策略预期 {exp_q:+.4f} 币但交易所空仓 "
                                f"(可能已被止损/强平, {usd_note})"
                            ),
                        )
                    )
            elif abs(exp_q) <= 1e-6 and abs(act_q) <= 1e-6 and gross_q > 1e-6:
                gross_mismatches += 1
                gross_usd = gross_q * raw_p if has_price else 0.0
                gross_note = f"~${gross_usd:,.0f}" if has_price else "价格未知"
                drifts.append(
                    PositionDrift(
                        symbol=sym,
                        drift_type="QTY_OR_SIDE_DRIFT",
                        expected_qty=0.0,
                        actual_qty=0.0,
                        notional_diff_usd=round(gross_usd, 2),
                        detail=(
                            f"{sym} 多空策略对冲净额 0 但存在总名义敞口 {gross_q:.4f} 币 "
                            f"({gross_note})"
                        ),
                    )
                )
            else:
                same_sign = (exp_q * act_q) > 0
                rel_diff = abs(act_q - exp_q) / max(abs(exp_q), 1e-8)
                if gross_q > abs(exp_q) + 1e-6:
                    gross_mismatches += 1
                if not same_sign or (rel_diff > 0.25 and (not has_price or diff_usd >= 15.0)):
                    drifts.append(
                        PositionDrift(
                            symbol=sym,
                            drift_type="QTY_OR_SIDE_DRIFT",
                            expected_qty=round(exp_q, 5),
                            actual_qty=round(act_q, 5),
                            notional_diff_usd=round(diff_usd, 2),
                            detail=(
                                f"{sym} 仓位数量偏差: 预期 {exp_q:+.4f} vs "
                                f"实际 {act_q:+.4f} ({usd_note})"
                            ),
                        )
                    )

        # Update consecutive missing streaks (reset resolved symbols)
        for sym in list(self._missing_streaks.keys()):
            if sym not in missing_now:
                self._missing_streaks.pop(sym, None)
        for sym in missing_now:
            self._missing_streaks[sym] = self._missing_streaks.get(sym, 0) + 1

        confirmed_missing = sorted(
            sym for sym, streak in self._missing_streaks.items() if streak >= 2
        )

        status = "DRIFT" if drifts else "OK"
        summary = (
            "交易所与策略仓位完全一致"
            if not drifts
            else "; ".join(d.detail for d in drifts[:3])
        )
        if dust_notes:
            summary = f"{summary} | " + "; ".join(dust_notes[:3])
        return ReconcileReport(
            status=status,
            mismatches=len(drifts),
            gross_mismatches=gross_mismatches,
            drifts=drifts,
            dust_symbols=dust_notes,
            repaired_actions=[],
            confirmed_missing_symbols=confirmed_missing,
            summary=summary,
            checked_at=_now_hms(),
        )
