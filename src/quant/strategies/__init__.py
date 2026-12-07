"""Quantitative trading strategy prototypes and production alpha modules."""

from quant.strategies.cs_neutral import (
    CS_NEUTRAL_50_COINS,
    CSNeutralConfig,
    adapt_weights_for_capital,
    compute_causal_beta_and_residuals,
    compute_kalman_beta_and_residuals,
    compute_live_cs_neutral_targets,
    generate_cs_neutral_weights,
    neutralize_weights,
)
from quant.strategies.macro_trend import (
    MACRO_TREND_MAJORS,
    MacroTrendConfig,
    compute_live_macro_trend_targets,
    generate_macro_trend_weights,
)

__all__ = [
    "CS_NEUTRAL_50_COINS",
    "CSNeutralConfig",
    "MACRO_TREND_MAJORS",
    "MacroTrendConfig",
    "adapt_weights_for_capital",
    "compute_causal_beta_and_residuals",
    "compute_kalman_beta_and_residuals",
    "compute_live_cs_neutral_targets",
    "compute_live_macro_trend_targets",
    "generate_cs_neutral_weights",
    "generate_macro_trend_weights",
    "neutralize_weights",
]
