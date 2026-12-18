"""Python contracts for comparing saved runs and benchmarks."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from tradingdev.app.contracts.common import ContractModel

type ComparisonMode = Literal["descriptive", "inferential"]
type ClaimScope = Literal["verified_out_of_sample", "in_sample_or_unknown"]

MAX_EXCLUDED_IN_RESPONSE = 20
MAX_MISSING_IN_RESPONSE = 20
MAX_REPS = 10_000
MIN_REPS = 100


class SeriesSelection(ContractModel, revalidate_instances="always"):
    """For runs and product benchmarks, omit scope or use None for the run's default.

    A zero_cost benchmark verifies the specified run but ignores scope and uses
    the registered price series identified by price_artifact_id.
    """

    kind: Literal["run", "benchmark"]
    run_id: str = Field(min_length=1)
    scope: str | None = None
    benchmark_mode: Literal["product", "zero_cost"] | None = None
    price_artifact_id: str | None = None

    @model_validator(mode="after")
    def benchmark_is_selected(self) -> Self:
        if self.kind == "run" and self.benchmark_mode is not None:
            raise ValueError("benchmark_mode is not valid for run sources")
        if self.kind == "benchmark" and self.benchmark_mode is None:
            raise ValueError("benchmark_mode is required for benchmark sources")
        if self.benchmark_mode == "zero_cost":
            if not self.price_artifact_id:
                raise ValueError(
                    "price_artifact_id is required for a zero-cost benchmark"
                )
        elif self.price_artifact_id is not None:
            raise ValueError("price_artifact_id is only valid in zero_cost mode")
        return self


class SourceIdentity(ContractModel):
    """The selected snapshot hash excludes separately verified research evidence."""

    kind: Literal["run", "benchmark"]
    label: str
    source_hash: str
    run_id: str | None = None
    artifact_id: str | None = None
    benchmark_definition: str | None = None
    benchmark_costs: str | None = None
    scope: str | None = None
    manifest_hash: str | None = None
    dataset_id: str | None = None
    mode: str | None = None
    frequency: str | None = None
    capital_basis: str | None = None
    cost_basis: str | None = None
    producer_source: str | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)


class ComparisonUnavailable(ContractModel):
    reason: str
    next_step: str
    source: str
    detail: str


class AlignmentRecord(ContractModel):
    """The exact UTC intersection is audited before nonfinite pairs are dropped."""

    calendar_policy: Literal["exact_utc_intersection_no_fill"]
    cadence: str
    cadence_complete: bool
    original_lengths: dict[str, int]
    overlap: int
    valid_observations: int
    common_period: dict[str, str | None]
    excluded_counts: dict[str, int]
    excluded_sample: list[dict[str, str]]
    missing_timestamps_count: int
    missing_timestamps_sample: list[str]
    valid_mask_count: int


class ComparisonResult(ContractModel):
    """Unannualized mean(A) minus mean(B), with paired bootstrap estimates."""

    estimate: float
    estimate_a: float
    estimate_b: float
    lower: float
    upper: float
    p_value: float
    p_value_interpretation: Literal["conditional_percentile", "descriptive_only"]
    confidence: float
    reps: int
    valid_reps: int
    seed: int
    block_size: int
    correlation: float | None


class PairedComparisonResponse(ContractModel):
    """Expected data failures return status=unavailable and a recovery action."""

    success: Literal[True]
    schema_version: Literal[1]
    algorithm_version: str
    mode: ComparisonMode
    statistic: Literal["mean"]
    difference_direction: Literal["a_minus_b"]
    claim_scope: ClaimScope
    qualification: dict[str, JsonValue]
    status: Literal["available", "unavailable"]
    result: ComparisonResult | None = None
    unavailable: ComparisonUnavailable | None = None
    alignment: AlignmentRecord
    sources: list[SourceIdentity] = Field(min_length=2, max_length=2)
    limitations: list[str]

    @model_validator(mode="after")
    def outcome_matches_status(self) -> Self:
        if self.status == "available" and (
            self.result is None or self.unavailable is not None
        ):
            raise ValueError("An available comparison requires a result and no failure")
        if self.status == "unavailable" and (
            self.unavailable is None or self.result is not None
        ):
            raise ValueError(
                "An unavailable comparison requires a reason and no result"
            )
        return self
