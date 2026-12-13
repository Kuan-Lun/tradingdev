"""Read a registered workspace price file for an explicit zero-cost benchmark."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pandas.tseries.api import guess_datetime_format

from tradingdev.domain.statistics.benchmark import buy_and_hold_returns

if TYPE_CHECKING:
    import pandas as pd

    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore

RAW_PRICE_ARTIFACT_TYPE = "raw_price_series"
_PRICE_CLOCK = re.compile(
    r"(?:[T\s]|^)(?:[0-9]{1,2}:\S+|[0-9]{1,2}\s*[ap]m\b)"
    r"(?:\s+(?:[ap]m|UTC|GMT|[+-][0-9]{2}:?[0-9]{2}))*",
    re.IGNORECASE,
)
_FIXED_PRICE_PERIOD = re.compile(
    r"(?:[0-9]{4}[- /,.]*(?:[a-z]+|q[1-4])|(?:[a-z]+|[1-4]q)[- /,.]*[0-9]{4}"
    r"|[0-9]{4}[- /,.]+[0-9]{1,2}|[0-9]{1,2}[- /,.]+[0-9]{4})",
    re.ASCII | re.IGNORECASE,
)


def read_benchmark_prices(
    workspace: WorkspacePaths, store: SQLiteStore, artifact_id: str
) -> tuple[pd.Series[float], str]:
    """Return UTC daily returns and the digest of the exact bytes used."""
    record = store.get_artifact(artifact_id)
    if record is None or record["artifact_type"] != RAW_PRICE_ARTIFACT_TYPE:
        raise ValueError("no registered verified raw price artifact")
    path = Path(record["path"]).resolve()
    if not path.is_relative_to(workspace.root) or not path.is_file():
        raise ValueError("price artifact file is unavailable")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record["sha256"]:
        raise ValueError("price artifact hash differs")

    text = raw.decode("utf-8")
    try:
        data = json.loads(text)
    except RecursionError as error:
        raise ValueError("price JSON is nested too deeply to decode") from error
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("source"), str)
        or not data["source"]
    ):
        raise ValueError("a nonempty price source is required")
    timestamps = data.get("timestamps")
    if not isinstance(timestamps, list) or not all(
        isinstance(stamp, str) for stamp in timestamps
    ):
        raise ValueError("timestamps must be a JSON array of date strings")
    if not all(_has_fixed_price_date(stamp) for stamp in timestamps):
        raise ValueError("each price timestamp must specify a fixed calendar date")
    try:
        returns = buy_and_hold_returns(
            data["closes"], timestamps=timestamps, frequency="daily"
        )
    except OverflowError as error:
        raise ValueError(
            "a price or timestamp is outside the supported numeric range"
        ) from error
    return returns, digest


def _has_fixed_price_date(stamp: str) -> bool:
    # Keep the original text for nanosecond precision and per-row UTC offsets.
    # pandas' ISO8601 parser itself evaluates "now" and "today" using the clock.
    try:
        datetime.fromisoformat(stamp)
    except ValueError:
        # A date before an optional clock keeps its usual meaning even when
        # pandas cannot infer the format of e.g. "January 30, 2024 5:30 pm".
        parts = _PRICE_CLOCK.split(stamp.strip(), maxsplit=1)
        if not parts[0]:
            # Clock-first labels inherit today's missing month/day in pandas.
            full_date = guess_datetime_format(parts[-1].strip()) or ""
            return (
                "%Y" in full_date
                and "%d" in full_date
                and any(token in full_date for token in ("%m", "%b", "%B"))
            )
        date_part = parts[0].strip()
        date_format = guess_datetime_format(date_part)
        if date_format is not None:
            return "%Y" in date_format
        # pandas also accepts year/month and quarter labels such as Jan 2024
        # and 2024Q1. Let the benchmark map those to their original start date.
        return _FIXED_PRICE_PERIOD.fullmatch(date_part) is not None
    return True
