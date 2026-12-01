"""Explicit market observation times, normalized to UTC before use or storage."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import TYPE_CHECKING, Annotated

import numpy as np
import pandas as pd
from pydantic import AfterValidator, BeforeValidator, PlainSerializer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import ValidationInfo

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
    return pd.Timestamp(str(minimal))


def _parse_date_input(value: object) -> object:
    if isinstance(value, str):
        return _parse_fixed_iso_time(value)
    if isinstance(value, date):
        return value
    raise ValueError("Market query bounds require a calendar date or timestamp")


# Pydantic's builtin JSON datetime conversion truncates submicrosecond bounds.
MarketQueryTime = Annotated[
    datetime,
    BeforeValidator(_parse_date_input),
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


def _source_time(value: object) -> pd.Timestamp:
    if isinstance(value, str):
        stamp = _parse_fixed_iso_time(value)
    elif (
        isinstance(value, np.datetime64)
        and np.datetime_data(value.dtype)[0] in {"D", "h", "m", "s", "ms", "us", "ns"}
        or isinstance(value, date)
    ):
        stamp = pd.Timestamp(value)
    else:
        raise ValueError(
            "Observation timestamps must specify a fixed ISO date with a day"
        )
    return utc_instant(stamp)


def observation_time_index(timestamps: Iterable[object]) -> pd.DatetimeIndex:
    """Validate source precision before converting a column to UTC."""
    if isinstance(
        timestamps, (pd.Series, pd.Index)
    ) and pd.api.types.is_datetime64_any_dtype(timestamps.dtype):
        index = pd.DatetimeIndex(timestamps)
        if index.hasnans:
            raise ValueError("Missing observation timestamp")
        utc = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
        if len(utc):
            _require_calendar_year(utc.min().year)
            _require_calendar_year(utc.max().year)
        return utc
    values = [_source_time(value) for value in timestamps]
    try:
        return pd.DatetimeIndex(values, tz="UTC")
    except (pd.errors.OutOfBoundsDatetime, OverflowError) as error:
        raise ValueError(
            "Bar times need a common lossless datetime resolution"
        ) from error


def _stored_label(source: str, stamp: pd.Timestamp, info: ValidationInfo) -> str:
    canonical = stamp.isoformat()
    if info.mode == "json" and source != canonical:
        raise ValueError(
            "Stored bar timestamp must use the canonical UTC representation"
        )
    return canonical


def _saved_bar_time(value: str, info: ValidationInfo) -> str:
    return _stored_label(value, _source_time(value), info)


def _saved_bar_times(values: list[str], info: ValidationInfo) -> list[str]:
    index = observation_time_index(values)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Observation timestamps must be valid and strictly ordered")
    return [
        _stored_label(value, stamp, info)
        for value, stamp in zip(values, index, strict=True)
    ]


BarTimestamp = Annotated[str, AfterValidator(_saved_bar_time)]
BarTimestamps = Annotated[list[str], AfterValidator(_saved_bar_times)]
