"""Explicit market observation times, normalized to UTC before use or storage."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time
from typing import Annotated

import pandas as pd
from pydantic import BeforeValidator, PlainSerializer

# Accept complete calendar dates. Subnanosecond fractions would be truncated.
_ISO_DATE_TIME = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8})"
    r"(?:[T ](?:[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.][0-9]{1,9})?)?"
    r"|[0-9]{4}(?:[0-9]{2}(?:[.][0-9]{1,9})?)?)"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)?)?"
)


def _require_calendar_year(year: int) -> None:
    if not 1 <= year <= 9999:
        raise ValueError("UTC time must have a calendar year from 0001 to 9999")


def _parse_fixed_iso_time(value: str) -> pd.Timestamp:
    """Require a calendar day and retain the source's offset and precision."""
    if not _ISO_DATE_TIME.fullmatch(value):
        raise ValueError("Timestamps must specify a fixed ISO date with a day")
    # Extra zeroes add no precision, but can make pandas choose its narrow ns range.
    minimal = re.sub(r"\.[0-9]+", lambda match: match[0].rstrip("0").rstrip("."), value)
    try:
        return pd.Timestamp(str(minimal))
    except ValueError, OverflowError:
        # An offset may put local wall time outside pandas' nanosecond range even
        # when the corresponding UTC instant fits. Preserve the fractional tail.
        fraction = re.search(r"\.([0-9]{7,9})[+-]", minimal)
        if fraction:
            try:
                utc = datetime.fromisoformat(minimal).astimezone(UTC)
                prefix = utc.replace(tzinfo=None).isoformat(timespec="microseconds")
                return pd.Timestamp(prefix + fraction[1][6:] + "Z")
            except ValueError, OverflowError:
                pass
    raise ValueError(
        "Use a valid fixed ISO date with a day and representable precision"
    )


def parse_market_time(value: object) -> datetime:
    if isinstance(value, str):
        return _parse_fixed_iso_time(value)
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    raise ValueError("Market query bounds require a calendar date or timestamp")


# Pydantic's builtin JSON datetime conversion truncates submicrosecond bounds.
MarketQueryTime = Annotated[
    datetime,
    BeforeValidator(parse_market_time, json_schema_input_type=str),
    PlainSerializer(
        lambda value: value.isoformat().replace("+00:00", "Z"),
        return_type=str,
        when_used="json",
    ),
]


def utc_instant(value: datetime) -> pd.Timestamp:
    """Use UTC for naive inputs and keep the normalized calendar year representable."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Missing observation timestamp")
    utc = stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")
    _require_calendar_year(utc.year)
    return utc.as_unit("us") if utc.unit == "ns" and utc.nanosecond == 0 else utc


def last_bar_instant(day: date) -> pd.Timestamp:
    """Latest representable bar timestamp on a UTC calendar day."""
    last = pd.Timestamp(datetime.combine(day, time.max, tzinfo=UTC))
    try:
        return last.as_unit("ns") + pd.Timedelta(999, unit="ns")
    except pd.errors.OutOfBoundsDatetime:
        return last
