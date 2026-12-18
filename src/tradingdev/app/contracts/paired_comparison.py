"""Python contracts for comparing saved run, benchmark and signal observations.

SeriesSelection.run_id changed from str to str | None. JSON Schema allows
omission or null; use SeriesSelection.model_validate to enforce the rules for
each kind. Runs and benchmarks still require a nonempty run_id: if the other
fields are valid, omission, None or "" raises a model-level ValidationError.
Checking kind alone does not narrow the type; check selection.run_id is not None
before using it as a str.

After PairedComparisonResponse.model_validate, each item in sources is a
SourceIdentity or SignalSourceReference. Only signals use references. Check
isinstance(source, SourceIdentity) before reading settings, run_id or scope;
otherwise use store.load(source.artifact_id) to retrieve the full signal.

schema_version remains 1. Older strict models reject the raw dict from compare()
even for runs and benchmarks: it includes artifact and html_artifact, both None
when nothing is published. The current model's default model_dump() also adds
absent keys such as column with a value of None, which older strict models reject.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from tradingdev.app.contracts.common import ContractModel
from tradingdev.domain.ml.evaluation.series import (
    HoldoutRelationship,
    SeriesKind,
    TrainingStatus,
)

MAX_INLINE_SIGNAL_SOURCE_BYTES = 4096
MAX_INLINE_PRODUCER_TAG_BYTES = 128

type ComparisonColumn = Annotated[
    Literal["realized_return", "pearson_ic", "spearman_ic"],
    Field(
        description=(
            "Match column and evaluation settings except "
            "candidate; integer horizon>=1, window>=2. Standard signal evaluation "
            "on a standard dataset records realized_return as a pre-cost forward "
            "market return. Pairing uses the saved value without auditing its basis. "
            "For custom datasets or artifacts, check the producer's cost basis. "
            "Standard fold forward_return is not selectable. "
            "Signals need regular UTC spacing and string producer tags. "
            "Empty/'unknown' blocks inference; caller_array can qualify."
        )
    ),
]
type ComparisonMode = Literal["descriptive", "inferential"]
type ClaimScope = Literal["verified_out_of_sample", "in_sample_or_unknown"]

MAX_EXCLUDED_IN_RESPONSE = 20
MAX_MISSING_IN_RESPONSE = 20
MAX_REPS = 10_000
MIN_REPS = 100


class SeriesSelection(ContractModel, revalidate_instances="always"):
    """Select a saved signal by artifact_id and column, without a run or scope.

    For runs and product benchmarks, omit scope or use None for the run's default.
    A zero_cost benchmark verifies the specified run but ignores scope and uses
    the registered price series identified by price_artifact_id.
    """

    kind: Literal["run", "benchmark", "signal"]
    run_id: str | None = None
    artifact_id: str | None = None
    column: ComparisonColumn | None = None
    scope: str | None = None
    benchmark_mode: Literal["product", "zero_cost"] | None = None
    price_artifact_id: str | None = None

    @model_validator(mode="after")
    def source_is_selected(self) -> Self:
        if self.kind == "signal":
            if not self.artifact_id or self.column is None:
                raise ValueError("signal sources require artifact_id and column")
            if self.run_id is not None or self.scope is not None:
                raise ValueError("run_id and scope are not valid for signal sources")
        elif not self.run_id:
            raise ValueError("run and benchmark sources require run_id")
        elif self.artifact_id is not None or self.column is not None:
            raise ValueError("artifact_id and column are only valid for signal sources")
        if self.kind != "benchmark" and self.benchmark_mode is not None:
            raise ValueError("benchmark_mode is only valid for benchmark sources")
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
    """Bound identity or a placeholder when a selected source could not load."""

    kind: Literal["run", "benchmark", "signal"]
    label: str
    source_hash: str = Field(
        description=(
            "If either source fails to load and an unavailable object is returned, "
            "both hashes are 'unavailable' placeholders. The requested IDs do not "
            "prove verification. When both sources load, each hash identifies its "
            "source even if the comparison is later unavailable. "
            "Signal: SHA-256 of verified Parquet bytes; artifact_id binds the manifest "
            "and column identifies the selected values. For a run or product benchmark "
            "this digest excludes separately verified research evidence. "
            "A zero-cost benchmark uses the registered raw price file digest."
        )
    )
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
    column: ComparisonColumn | None = None
    dataset_hash: str | None = None
    entry_id: str | None = None
    signal_fingerprint: str | None = None
    training_dataset_id: str | None = None
    training_status: str | None = None
    holdout_relationship: str | None = None
    fold_range: dict[str, JsonValue] | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)


class SignalSourceReference(ContractModel):
    """A verified saved signal whose complete source identity exceeds the inline limit.

    The artifact ID binds the entire manifest, including settings and the Parquet
    hash. Load the saved manifest by artifact ID to recover its full settings.
    """

    kind: Literal["signal"] = "signal"
    metadata_status: Literal["referenced"] = "referenced"
    metadata_utf8_bytes: int = Field(
        gt=MAX_INLINE_SIGNAL_SOURCE_BYTES,
        description="Size of the full service source identity in compact UTF-8 JSON.",
    )
    label: str
    artifact_id: str
    column: ComparisonColumn
    source_hash: str = Field(description="SHA-256 of the verified Parquet bytes.")
    cost_basis: str
    series_kind: SeriesKind
    training_status: TrainingStatus
    holdout_relationship: HoldoutRelationship
    producer_source: str | None = Field(
        description=(
            f"Exact tag, or null above {MAX_INLINE_PRODUCER_TAG_BYTES} UTF-8 bytes. "
            "Read the manifest for the complete tag."
        )
    )
    producer_tag_allows_inference: bool = Field(
        description="Only the tag check. Other inference requirements still apply."
    )
    manifest_row_count: int = Field(ge=1)
    next_step: str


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


class ComparisonArtifact[MediaType: Literal["text/markdown", "text/html"]](
    ContractModel
):
    """Published workspace file. Verify the original UTF-8 bytes against sha256."""

    artifact_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: MediaType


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
    sources: list[SourceIdentity | SignalSourceReference] = Field(
        min_length=2, max_length=2
    )
    limitations: list[str]
    artifact: ComparisonArtifact[Literal["text/markdown"]] | None = None
    html_artifact: ComparisonArtifact[Literal["text/html"]] | None = None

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
        if (self.artifact is None) != (self.html_artifact is None):
            raise ValueError("Published comparisons require both files")
        if self.status == "unavailable" and self.artifact is not None:
            raise ValueError("Unavailable comparisons cannot have published files")
        return self
