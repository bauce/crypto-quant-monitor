"""Timezone-aware display and epoch-millisecond timestamp helpers."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_CST_FALLBACK = timezone(timedelta(hours=8))


def display_tz() -> tzinfo:
    """Return configured display timezone (default Asia/Shanghai, safe fallback UTC+8)."""
    tz_name = (
        os.getenv("QUANT_TIMEZONE", "").strip()
        or os.getenv("TZ", "").strip()
        or "Asia/Shanghai"
    )
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        # 非法时区字符串（空段、无斜杠名称等）会抛 ValueError，统一回落安全时区
        return _CST_FALLBACK


def now_epoch_ms() -> int:
    return int(time.time() * 1000)


def format_hms(ts_ms: int | None = None) -> str:
    dt = (
        datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=UTC).astimezone(display_tz())
        if ts_ms is not None and ts_ms > 0
        else datetime.now(display_tz())
    )
    return dt.strftime("%H:%M:%S")


def format_md_hms(ts_ms: int | None = None) -> str:
    dt = (
        datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=UTC).astimezone(display_tz())
        if ts_ms is not None and ts_ms > 0
        else datetime.now(display_tz())
    )
    return dt.strftime("%m-%d %H:%M:%S")


def today_ymd() -> str:
    return datetime.now(display_tz()).strftime("%Y-%m-%d")
