"""Explicit data requirement schemas."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class MarketDataSpec(BaseModel):
    """Primary market data requirement."""

    source: str = "binance_vision"
    symbol: str
    timeframe: str


class FeatureSpec(BaseModel):
    """Additional feature data requirement."""

    type: Literal["dvol", "funding_rate", "custom"]
    source: str
    column: str
    path: str | None = Field(
        default=None,
        description=(
            "Funding/custom need a server-readable Parquet path. Managed DVOL uses "
            "deribit with path/raw_path omitted; an explicit raw_path requires path. "
            "Local timestamps require complete ISO days or dated values; naive means "
            "UTC. Offsets normalize to UTC; UTC years must be 0001–9999. Convert "
            "numeric epochs using their source unit. Text allows up to 9 fractional "
            "digits. Full reads require nonmissing times at a common lossless "
            "resolution. Sampling from a source Parquet file validates each returned "
            "batch before filtering. A native Parquet timestamp predicate can skip "
            "rows; "
            "text timestamps are filtered after validation. Fresh DVOL fetches "
            "for a missing explicit file or an uncached bounded sample use the "
            "provider frame directly."
        ),
    )
    raw_path: str | None = None

    @model_validator(mode="after")
    def raw_path_requires_output(self) -> Self:
        if self.type == "dvol" and self.raw_path and not self.path:
            raise ValueError(
                "DVOL raw_path requires path; omit both for managed caching"
            )
        return self


class DataSourceSpec(BaseModel):
    """External data source descriptor."""

    name: str
    kind: str
    metadata: dict[str, str] = Field(default_factory=dict)


class DataRequirement(BaseModel):
    """Full data requirement section for a strategy run."""

    market: MarketDataSpec
    features: list[FeatureSpec] = []
