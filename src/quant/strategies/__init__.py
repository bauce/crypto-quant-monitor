"""Quantitative trading strategy prototypes and production alpha modules."""

from quant.strategies.cs_neutral import (
    CS_NEUTRAL_50_COINS,
    CSNeutralConfig,
    adapt_weights_for_capital,
    compute_causal_beta_and_residuals,
    compute_live_cs_neutral_targets,
    generate_cs_neutral_weights,
    neutralize_weights,
)

__all__ = [
    "CS_NEUTRAL_50_COINS",
    "CSNeutralConfig",
    "adapt_weights_for_capital",
    "compute_causal_beta_and_residuals",
    "compute_live_cs_neutral_targets",
    "generate_cs_neutral_weights",
    "neutralize_weights",
]
