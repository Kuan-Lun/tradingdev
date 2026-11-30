"""Public contracts for paired comparison of two saved observation series."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, JsonValue, model_validator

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
            "Known IDs or get_evaluation_series_page. Match column/settings except "
            "candidate; integer horizon>=1, window>=2. realized_return: pre-cost "
            "forward market return. Standard fold forward_return: page/export only. "
            "Signals need regular UTC spacing and string producer tags. "
            "Empty/'unknown' blocks inference; caller_array can qualify."
        )
    ),
]
type ComparisonMode = Literal["descriptive", "inferential"]


class SeriesSelection(ContractModel):
    """Required nonempty IDs (unreadable source: unavailable):
    run: run_id (signal mode)
    signal: artifact_id + column; pair only with a same-column signal
    benchmark: run_id + benchmark_mode (+ price_artifact_id for zero_cost).
    Unused fields must validate.
    """

    kind: Literal["run", "signal", "benchmark"]
    run_id: str | None = None
    scope: str | None = None
    artifact_id: str | None = None
    column: ComparisonColumn | None = None
    benchmark_mode: Literal["product", "zero_cost"] | None = None
    price_artifact_id: str | None = None

    @model_validator(mode="after")
    def selection_is_complete(self) -> Self:
        if self.kind in {"run", "benchmark"} and not self.run_id:
            raise ValueError("run_id is required for run and benchmark sources")
        if self.kind == "benchmark" and self.benchmark_mode is None:
            raise ValueError("benchmark_mode is required for benchmark sources")
        if (
            self.kind == "benchmark"
            and self.benchmark_mode == "zero_cost"
            and not self.price_artifact_id
        ):
            raise ValueError("price_artifact_id is required for a zero-cost benchmark")
        if self.kind == "signal" and (not self.artifact_id or not self.column):
            raise ValueError("signal sources require artifact_id and column")
        return self


class ComparisonUnavailable(ContractModel):
    """A data/eligibility absence, distinct from an invalid user request."""

    reason: str
    next_step: str
    source: str
    detail: str | None = None


class SourceIdentity(ContractModel):
    """Loaded source, or a placeholder that can echo unused selector fields.

    Either source failing to load replaces both identities with placeholders.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: str
    label: str
    source_hash: str = Field(
        description=(
            "For zero-cost prices, use the raw artifact_id with get_artifact, pin "
            "this hash as expected_sha256 on every content page, and read to the end "
            "to check source and period. If unavailable, ask the workspace operator "
            "for the matching file. For a signal this hash "
            "identifies the Parquet bytes; retain artifact_id for the manifest "
            "(including producer/training declarations) and column for the chosen "
            "values. A run/product hash covers the selected snapshot, excluding "
            "the separate research evidence used to qualify test scopes. It is "
            "not the performance_json digest. 'unavailable' is a placeholder."
        )
    )
    run_id: str | None = Field(
        default=None,
        description="Loaded zero_cost identities omit the run ID; retain the selector.",
    )
    scope: str | None = Field(
        default=None,
        description=(
            "Resolved run/product scope. When using history or analyze_run_statistics, "
            "omit scope or pass null for the default. find_runs lists folds; "
            "test_summary has no observation series."
        ),
    )
    manifest_hash: str | None = None
    dataset_id: str | None = None
    dataset_hash: str | None = None
    entry_id: str | None = None
    artifact_id: str | None = None
    column: ComparisonColumn | None = None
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
            "Run returns include saved execution costs. get_run_equity reads saved "
            "returns. Pairing derives an absent whole return series from that "
            "side's equity and positive starting capital; null entries remain gaps. "
            "Run and product fees, instruments and spans may differ; volume products "
            "can qualify. For strategy fee and slippage rates, list_artifacts by "
            "run_id and artifact_type=execution_manifest. Read config.backtest.fees "
            "and config.backtest.slippage via get_artifact with the registered hash. "
            "Product costs are in benchmark_costs; performance_json holds the scope "
            "results. If the tools are unavailable, ask the workspace operator."
        ),
    )
    producer_source: str | None = Field(
        default=None,
        description="A saved signal producer tag declares, but does not prove, origin.",
    )
    signal_fingerprint: str | None = None
    training_dataset_id: str | None = None
    training_status: str | None = None
    holdout_relationship: str | None = None
    fold_range: dict[str, JsonValue] | None = None
    benchmark_definition: str | None = None
    benchmark_costs: str | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)


class SignalSourceReference(ContractModel):
    """A verified saved signal whose complete source identity exceeds the inline limit.

    The artifact ID binds the entire manifest, including settings and the Parquet
    hash. Only the normal comparison reply uses this reference. Requested analysis
    files contain the complete source identity from the comparison snapshot.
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


class AlignmentRecord(ContractModel):
    """Shared UTC index and exclusions. Counts are placeholders before alignment."""

    calendar_policy: Literal["exact_utc_intersection_no_fill"]
    cadence: str = Field(
        description=(
            "UTC calendar audit (1d or 1h). 'unsupported' can accompany a successful "
            "descriptive comparison of sources with the same verified frequency, such "
            "as 15 minutes. It is also the placeholder before alignment."
        )
    )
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


class ComparisonArtifact(ContractModel):
    """One workspace file, identified by its own artifact_id and published sha256.

    No signed URL. For each file, resolve the path with get_artifact or contact the
    workspace operator. Hash all original bytes locally or call get_artifact with
    include_content=true and expected_sha256 from publication; limit=1 checks the
    whole original. To make a copy, start at offset 0 with the same expected_sha256
    on every page, follow content_page.next_offset to null and join unchanged.
    Hash the saved UTF-8 bytes before sharing. Link each verified, reader-accessible
    original or copy. Identify which file and lookup, verification, save or share
    step failed, including when neither can be delivered. For lost IDs, list each
    artifact_type (paired_comparison, paired_comparison_html) without run_id. Check
    each registered hash and requested source order/settings, and compare both full
    results and audits; matching contents do not identify a publication call.
    """

    artifact_id: str
    sha256: str
    media_type: Literal["text/markdown", "text/html"]


class PairedComparisonResponse(ContractModel):
    """Unavailable results leave both_snapshots_verified false, even after loading."""

    success: Literal[True]
    schema_version: Literal[1]
    algorithm_version: str
    mode: ComparisonMode
    statistic: Literal["mean"]
    difference_direction: Literal["a_minus_b"]
    claim_scope: Literal["verified_out_of_sample", "in_sample_or_unknown"] = Field(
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
    sources: list[SourceIdentity | SignalSourceReference]
    limitations: list[str]
    artifact: ComparisonArtifact | None = None
    html_artifact: ComparisonArtifact | None = None

    @model_validator(mode="after")
    def outcome_matches_status(self) -> Self:
        if self.status == "available" and self.result is None:
            raise ValueError("an available comparison requires a result")
        if self.status == "unavailable" and self.unavailable is None:
            raise ValueError("an unavailable comparison requires a reason")
        if len(self.sources) != 2:
            raise ValueError("exactly two source identities are required")
        return self


MAX_EXCLUDED_IN_RESPONSE = 20
MAX_MISSING_IN_RESPONSE = 20
MAX_REPS = 10_000
MIN_REPS = 100
PageBound = Annotated[int, Field(ge=1, le=MAX_EXCLUDED_IN_RESPONSE)]
