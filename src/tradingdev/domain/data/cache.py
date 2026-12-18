"""Lossless data identities and explicit cache query evidence."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Literal, Self

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator,
)

from tradingdev.domain.data.crawlers.registry import describe_sources
from tradingdev.domain.data.observation_dates import (
    MarketQueryTime,
    last_bar_instant,
    utc_instant,
)

if TYPE_CHECKING:
    from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest

# A reuse boundary, not a guarantee about exchange corrections or missing bars.
SETTLEMENT_DELAY = timedelta(days=7)


def year_query_end(year: int, limit: datetime) -> datetime:
    """Return the last representable bar instant within this UTC year and limit."""
    utc_limit = utc_instant(limit)
    if year >= utc_limit.year:
        return utc_limit
    return last_bar_instant(date(year, 12, 31))


class DataIdentity(BaseModel):
    """The effective provider and exact symbols; never strip punctuation/case."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["ohlcv", "dvol"] = "ohlcv"
    source: str
    market_type: str | None
    symbol: str
    timeframe: str

    @property
    def key(self) -> str:
        encoded = json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @classmethod
    def market(cls, config: DataConfig, request: MarketDataRequest) -> Self:
        details = next(
            (row for row in describe_sources() if row["source"] == config.source), None
        )
        if details is None:
            raise ValueError(f"Unknown data source: {config.source}")
        markets = details["market_types"]
        if markets and config.market_type not in markets:
            raise ValueError(
                f"Unsupported market_type for {config.source}: {config.market_type}"
            )
        return cls(
            source=config.source,
            market_type=config.market_type if markets else None,
            symbol=request.symbol,
            timeframe=request.timeframe,
        )


class CacheReceipt(BaseModel):
    """One successful provider query, independent of returned candle timestamps."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal[2] = 2
    identity: DataIdentity
    generation: str
    query_start: MarketQueryTime
    query_end: MarketQueryTime
    fetched_at: MarketQueryTime

    @field_validator("query_start", "query_end", "fetched_at", mode="before")
    @classmethod
    def recorded_instant(cls, value: object) -> object:
        if isinstance(value, str) and not re.search(
            r"[T ](?:[0-9]{2}:[0-9]{2}:|[0-9]{4})[0-9]{2}", value
        ):
            raise ValueError("Receipt timestamps must include seconds and a timezone")
        return value

    @field_validator("generation")
    @classmethod
    def safe_generation(cls, value: str) -> str:
        if len(value) != 32 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("Invalid cache generation")
        return value

    @field_validator("query_start", "query_end", "fetched_at")
    @classmethod
    def aware_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("Cache query times must have a timezone")
        return utc_instant(value)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.query_start <= self.query_end <= self.fetched_at:
            raise ValueError("Cache query bounds must precede acquisition time")
        return self

    def covers(self, start: datetime, end: datetime) -> bool:
        return self.query_start <= start <= end <= self.query_end

    def reusable(self, start: datetime, end: datetime) -> bool:
        if not self.covers(start, end):
            return False
        acquired, upper = pd.Timestamp(self.fetched_at), pd.Timestamp(end)
        # Subtract in microseconds so the cutoff can precede pandas' nanosecond range.
        cutoff = acquired.as_unit("us") - SETTLEMENT_DELAY
        return (upper.as_unit("us"), upper.nanosecond) <= (cutoff, acquired.nanosecond)
