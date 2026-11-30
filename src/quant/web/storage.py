"""Compatibility re-exports for the unified database persistence layer.

All persistence now lives in :mod:`quant.web.database` (SQLite / PostgreSQL /
MySQL). This module keeps the historical import paths working.
"""

from quant.web.database import (
    Database,
    HistoryEquityPoint,
    HistoryRange,
    HistoryStore,
    StrategyAttribution,
)

__all__ = [
    "Database",
    "HistoryEquityPoint",
    "HistoryRange",
    "HistoryStore",
    "StrategyAttribution",
]
