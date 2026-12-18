"""Resolve user-specified calendar units at the research and market request boundary."""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime
from typing import Annotated

import pandas as pd
from pydantic import BeforeValidator

from tradingdev.domain.data.observation_dates import (
    MarketQueryTime,
    parse_market_time,
    utc_instant,
)

# Exact ISO timestamps with seconds are also the serialization of resolved bounds.
# A whole second is named explicitly as an ISO start/duration interval.
_CALENDAR_UNIT = re.compile(
    r"(?P<year>[0-9]{4})(?:-(?P<month>[0-9]{2})(?:-(?P<day>[0-9]{2})"
    r"(?:[T ](?P<hour>[0-9]{2})(?:(?P<sep>:?)(?P<minute>[0-9]{2})"
    r"(?:(?P=sep)(?P<second>[0-9]{2}))?)?"
    r"(?P<offset>Z|[+-][0-9]{2}(?::?[0-9]{2})?)?)?)?)?"
)


def calendar_bound(value: object, *, end: bool) -> datetime:
    """Resolve the first/last representable instant in the named calendar unit."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        value = value.isoformat()
    if not isinstance(value, str):
        return parse_market_time(value)
    label = value.strip()
    text = label.removesuffix("/PT1S")
    if re.fullmatch(r"[0-9]{8}(?:[T ].*)?", text):
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    match = _CALENDAR_UNIT.fullmatch(text)
    if match is None or bool(match["second"]) != label.endswith("/PT1S"):
        try:
            return parse_market_time(label)
        except ValueError as exc:
            raise ValueError(
                "Use an ISO calendar unit or an exact timestamp with seconds"
            ) from exc

    year = int(match["year"])
    month = int(match["month"] or (12 if end else 1))
    last_day = calendar.monthrange(year, month)[1]
    day = int(match["day"] or (last_day if end else 1))
    hour = int(match["hour"] or (23 if end else 0))
    minute = int(match["minute"] or (59 if end else 0))
    second = int(match["second"] or (59 if end else 0))
    # Resolve local calendar fields before the timezone conversion.
    stamp = datetime(year, month, day, hour, minute, second, 999999 if end else 0)
    resolved = utc_instant(
        parse_market_time(stamp.isoformat() + (match["offset"] or ""))
    )
    if end:
        try:
            return resolved.as_unit("ns") + pd.Timedelta(999, unit="ns")
        except pd.errors.OutOfBoundsDatetime:
            pass
    return resolved


def optimization_bounds(values: dict[str, object]) -> dict[str, object]:
    """Resolve optimization bounds before ordinary date parsing."""
    resolved = values.copy()
    for key in ("start_date", "end_date"):
        if key in resolved:
            resolved[key] = calendar_bound(
                resolved[key], end=key == "end_date"
            ).isoformat()
    return resolved


def _start(value: object) -> datetime:
    return calendar_bound(value, end=False)


def _end(value: object) -> datetime:
    return calendar_bound(value, end=True)


CalendarStart = Annotated[
    MarketQueryTime, BeforeValidator(_start, json_schema_input_type=str)
]
CalendarEnd = Annotated[
    MarketQueryTime, BeforeValidator(_end, json_schema_input_type=str)
]
