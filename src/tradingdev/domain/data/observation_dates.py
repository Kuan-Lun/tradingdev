"""Explicit market observation times, normalized to UTC before use or storage."""

from __future__ import annotations

import re
from datetime import date
from typing import TYPE_CHECKING, Annotated

import numpy as np
import pandas as pd
from pydantic import AfterValidator

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import ValidationInfo

# Accept complete calendar dates. Subnanosecond fractions would be truncated.
_ISO_BAR = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8})"
    r"(?:[T ](?:[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.][0-9]{1,9})?)?"
    r"|[0-9]{4}(?:[0-9]{2}(?:[.][0-9]{1,9})?)?)"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)?)?"
)


def _require_calendar_year(year: int) -> None:
    if not 1 <= year <= 9999:
        raise ValueError("UTC bar time must have a calendar year from 0001 to 9999")


def _source_time(value: object) -> pd.Timestamp:
    if isinstance(value, str) and _ISO_BAR.fullmatch(value):
        # A suffix of zeroes adds no precision, but can force pandas into ns range.
        minimal = re.sub(
            r"\.[0-9]+", lambda match: match[0].rstrip("0").rstrip("."), value
        )
        stamp = pd.Timestamp(str(minimal))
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
    if pd.isna(stamp):
        raise ValueError("Missing observation timestamp")
    utc = stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")
    _require_calendar_year(utc.year)
    return utc.as_unit("us") if utc.unit == "ns" and utc.nanosecond == 0 else utc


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
