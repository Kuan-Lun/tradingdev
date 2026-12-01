"""UTC instants for fixed observation labels in saved performance data."""

from __future__ import annotations

import re

import pandas as pd

_ISO_YEAR = re.compile(r"\s*[+-]?[0-9]{4}")


def observation_time_index(timestamps: list[str]) -> pd.DatetimeIndex:
    """Parse persisted bar labels without consulting the reader's clock."""
    # Pandas' ISO8601 parser accepts 'today' and 'now' as well as fixed dates.
    if any(not _ISO_YEAR.match(stamp) for stamp in timestamps):
        raise ValueError("Observation timestamps must specify a fixed ISO date")
    return pd.to_datetime(timestamps, utc=True, errors="raise", format="ISO8601")
