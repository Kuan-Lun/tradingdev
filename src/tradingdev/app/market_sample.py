"""Find historical samples across market closures using bounded fetch windows."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from tradingdev.adapters.storage.data_cache import DataCache
from tradingdev.adapters.storage.market_samples import read_market_sample
from tradingdev.domain.data.cache import DataIdentity, year_query_end
from tradingdev.domain.data.observation_dates import provider_bars_utc
from tradingdev.domain.data.processor import DataProcessor

if TYPE_CHECKING:
    from tradingdev.domain.data.crawlers.base import BaseCrawler
    from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest


def _window_end(start: pd.Timestamp, end: pd.Timestamp, seconds: int) -> pd.Timestamp:
    # Calendar endpoints can be centuries apart. A nanosecond Timedelta cannot
    # represent that span, even when each timestamp is individually valid.
    begin = start.to_pydatetime(warn=False)
    remaining = end.to_pydatetime(warn=False) - begin
    if seconds > remaining.days * 86400 + remaining.seconds:
        return end
    stop = pd.Timestamp(begin + timedelta(seconds=seconds))
    if start.nanosecond:
        stop += pd.Timedelta(start.nanosecond, unit="ns")
    return min(stop, end)


def load_market_sample(
    request: MarketDataRequest,
    config: DataConfig,
    crawler: BaseCrawler,
    *,
    max_rows: int,
) -> pd.DataFrame:
    """Search only the requested interval; the supervising worker owns the deadline.

    Reuse trusts the receipt instead of verifying published bars: a bounded
    sample must not load a whole annual generation, so content fingerprints are
    checked by ``DataService.load_cached`` and formal acquisition instead.
    Receipts without a fingerprint are not reused here.
    """
    if request.end_date > datetime.now(UTC):
        raise ValueError("Market request includes future timestamps")
    match = re.fullmatch(r"(\d+)(s|m|h|d|w|wk|mo|M)", request.timeframe)
    if match is None:
        raise ValueError(f"Unsupported sample timeframe: {request.timeframe}")
    units = {
        "s": 1,
        "m": 60,
        "h": 3600,
        "d": 86400,
        "w": 604800,
        "wk": 604800,
        "mo": 2678400,
        "M": 2678400,
    }
    seconds = int(match[1]) * units[match[2]]
    if seconds <= 0:
        raise ValueError("Sample timeframe must be positive")
    start = pd.Timestamp(request.start_date)
    end = pd.Timestamp(request.end_date)
    cache = DataCache(
        Path(config.raw_dir),
        Path(config.processed_dir),
        DataIdentity.market(config, request),
    )
    selected = pd.DataFrame()
    cursor = start
    width = seconds * max_rows * 3
    while cursor <= end:
        stop = _window_end(cursor, end, width)
        for year in range(cursor.year, stop.year + 1):
            year_start = max(cursor, datetime(year, 1, 1, tzinfo=UTC))
            year_end = year_query_end(year, stop)
            receipt = cache.receipt(str(year))
            complete = receipt is not None and receipt.reusable(year_start, year_end)
            if complete and receipt is not None:
                frame = read_market_sample(
                    cache.processed_path(receipt),
                    start=year_start,
                    end=year_end,
                    max_rows=max_rows,
                )
                selected = _accumulate(selected, frame, max_rows)
            if len(selected) >= max_rows:
                break
            if not complete:
                # Providers sample only this missing year, so a result cap cannot
                # be consumed by an earlier year whose complete cache takes priority.
                raw = crawler.fetch_sample(
                    request.symbol,
                    request.timeframe,
                    year_start,
                    year_end,
                    max_rows=max_rows,
                )
                if len(raw) > max_rows:
                    raise ValueError("Market provider exceeded the sample row budget")
                if not raw.empty:
                    raw = provider_bars_utc(raw)
                    frame = DataProcessor().process(raw)
                    frame = frame.loc[frame["timestamp"].between(year_start, year_end)]
                    selected = _accumulate(selected, frame, max_rows)
            if len(selected) >= max_rows:
                break
        if len(selected) >= max_rows or stop == end:
            break
        # Overlap inclusive boundaries to preserve candles; deduplicate above.
        cursor = stop
    if selected.empty:
        raise ValueError(
            "No historical bars are available in the requested sample interval"
        )
    return selected.reset_index(drop=True)


def _accumulate(
    selected: pd.DataFrame, frame: pd.DataFrame, max_rows: int
) -> pd.DataFrame:
    if frame.empty:
        return selected
    return (
        pd.concat([selected, frame], ignore_index=True)
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .head(max_rows)
    )
