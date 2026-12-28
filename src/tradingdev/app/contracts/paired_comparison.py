"""Public contracts for comparing saved run, benchmark and signal observations.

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
            "IDs/saved timestamps via get_evaluation_series_page if readable. "
            "Row-wise parsing: day/month ambiguities may shift pairs/cadence. Ask "
            "operator to check verified times: pd.to_datetime(...,utc=True,"
            "format='mixed'). Match column/settings except candidate. Int "
            "horizon>=1, window>=2, regular UTC grid, producer string. "
            "Empty/'unknown' bars inference. caller_array may qualify. "
            "No fold forward_return. Standard signal evaluation on a "
            "standard dataset: pre-cost forward market return (realized_return) "
            "without auditing costs. For custom datasets or artifacts check the "
            "producer's cost basis."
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
    """Nonempty IDs. Omit unused fields.
    run: run_id (signal mode), optional scope
    signal: artifact_id + column, only with a same-column signal
    benchmark: run_id + benchmark_mode (+ price_artifact_id for zero_cost)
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
    """Either source failing to load replaces both identities with placeholders."""

    kind: Literal["run", "benchmark", "signal"]
    label: str
    source_hash: str = Field(
        description=(
            "If either load fails, both hashes are 'unavailable' placeholders. "
            "Requested IDs do not prove verification. After both loads, hashes "
            "identify the sources even if comparison fails. Signal SHA-256 covers "
            "verified Parquet bytes. Retain artifact_id for the manifest and column "
            "for the values. A run/product hash covers the selected snapshot, "
            "excluding separate research evidence for test scopes. It differs in "
            "scope from the performance_json digest. Zero-cost uses the registered "
            "raw price file digest. Pass it as expected_sha256 with artifact_id "
            "on every get_artifact page. Check dates through the last page and "
            "verify instrument, origin and run linkage separately."
        )
    )
    run_id: str | None = Field(
        default=None,
        description="Loaded zero_cost identities omit the run ID; retain the selector.",
    )
    artifact_id: str | None = None
    benchmark_definition: str | None = None
    benchmark_costs: str | None = None
    scope: str | None = Field(
        default=None,
        description=(
            "Resolved run/product scope. Omit scope or pass null to select the "
            "saved default; test_summary has no observation series."
        ),
    )
    manifest_hash: str | None = None
    dataset_id: str | None = None
    mode: str | None = None
    frequency: str | None = Field(
        default=None,
        description=(
            "Runs and product benchmarks use their frozen frequency. Signals must "
            "show regular spacing across each source's original UTC timestamps. "
            "Zero-cost inputs can be intraday; daily returns carry UTC-midnight labels."
        ),
    )
    capital_basis: str | None = None
    cost_basis: str | None = Field(
        default=None,
        description=(
            "Run returns include execution costs. For a missing whole series, "
            "derivation requires positive starting capital, nonnegative equity "
            "and a positive denominator for each period; "
            "null entries stay gaps. Run/product fees, instruments and periods "
            "may differ. List the run's execution_manifest with list_artifacts, read "
            "config.backtest.fees and slippage with get_artifact and the registered "
            "hash, or ask the operator to verify the manifest against manifest_hash. "
            "Product costs are in benchmark_costs."
        ),
    )
    producer_source: str | None = Field(
        default=None,
        description="A saved signal producer tag declares, but does not prove, origin.",
    )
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
    """Shared UTC index and exclusions. Lengths and counts are null before alignment."""

    calendar_policy: Literal["exact_utc_intersection_no_fill"]
    cadence: str = Field(
        description=(
            "UTC calendar audit (1d or 1h). 'unsupported' can accompany a successful "
            "descriptive comparison of sources with the same verified frequency, such "
            "as 15 minutes. It is also the placeholder before alignment."
        )
    )
    cadence_complete: bool
    original_lengths: dict[str, int] | None
    overlap: int | None
    valid_observations: int | None
    common_period: dict[str, str | None]
    excluded_counts: dict[str, int] | None
    excluded_sample: list[dict[str, str]]
    missing_timestamps_count: int | None
    missing_timestamps_sample: list[str]
    valid_mask_count: int | None


class ComparisonResult(ContractModel):
    """Means and interval endpoints use the selected observation's units."""

    estimate: float = Field(
        description=(
            "Mean(A) minus mean(B) over jointly finite observations. Return "
            "differences are unannualized ratios (0.01 is one percentage point). "
            "IC differences are in coefficient units."
        )
    )
    estimate_a: float
    estimate_b: float
    lower: float
    upper: float
    p_value: float = Field(
        description=(
            "Two-sided value from inverting the paired percentile interval at zero. "
            "In exact arithmetic the interval excludes zero iff "
            "p_value < 1 - confidence. If all finite bootstrap differences are "
            "zero, the interval is [0, 0] and p is 1. Draws strictly on one side "
            "give p = 0 for this finite bootstrap distribution. With at least two "
            "valid draws, "
            "0 < p < min(1, 2 / (valid_reps - 1)) uses only the two outermost "
            "draws in one tail for interpolation."
        )
    )
    p_value_interpretation: Literal["conditional_percentile", "descriptive_only"] = (
        Field(
            description=(
                "conditional_percentile applies only to the chosen pair under the "
                "inferential assumptions. descriptive_only does not test significance."
            )
        )
    )
    confidence: float
    reps: int
    valid_reps: int = Field(
        description="Bootstrap draws with a finite paired difference."
    )
    seed: int
    block_size: int = Field(
        description=(
            "Mean bootstrap block length. An explicit positive integer must convert "
            "to a finite float and may exceed the number of observations."
        )
    )
    correlation: float | None = Field(
        description=(
            "Pearson correlation over paired values; null if either side is constant."
        )
    )


class ComparisonArtifact[MediaType: Literal["text/markdown", "text/html"]](
    ContractModel
):
    """Published workspace file. Verify the original UTF-8 bytes against sha256."""

    artifact_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: MediaType


class PairedComparisonResponse(ContractModel):
    """Available results may reference both published files.

    Unavailable results carry neither file and leave both_snapshots_verified false,
    even after loading. For file lookup use get_artifact or the workspace operator.
    Verify each original against its published SHA-256. For a copy start at offset
    zero, set include_content=true and expected_sha256 on every page, follow
    content_page.next_offset to null, join unchanged UTF-8, and verify the copy.
    Link each verified file the reader can open. Identify the file and failed
    lookup, verification, saving or sharing step if delivery is incomplete.
    """

    success: Literal[True]
    schema_version: Literal[1]
    algorithm_version: str
    mode: ComparisonMode
    statistic: Literal["mean"]
    difference_direction: Literal["a_minus_b"]
    claim_scope: ClaimScope = Field(
        description=(
            "Only two research-verified run test scopes can be verified_out_of_sample. "
            "All signal pairs remain in_sample_or_unknown, even with different "
            "instruments, datasets or actual label periods."
        )
    )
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
