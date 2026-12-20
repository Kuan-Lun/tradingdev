"""Compare saved run, benchmark and signal series at their shared UTC observations."""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from tradingdev.adapters.reporting.paired_publication import publish_paired_analysis
from tradingdev.app.contracts.paired_comparison import (
    MAX_EXCLUDED_IN_RESPONSE,
    MAX_MISSING_IN_RESPONSE,
    MAX_REPS,
    MIN_REPS,
    ComparisonMode,
    SeriesSelection,
)
from tradingdev.app.paired_benchmarks import load_benchmark_source
from tradingdev.app.paired_signal_sources import (
    incompatible_signal_settings,
    load_signal_source,
    producer_tag_allows_inference,
)
from tradingdev.app.paired_sources import LoadedSource, load_run_source
from tradingdev.app.trade_history_service import HistoryReadError, TradeHistoryService
from tradingdev.domain.statistics.alignment import (
    MaskedPairAlignment,
    align_masked_pair,
)
from tradingdev.domain.statistics.comparison import difference_interval_outcome
from tradingdev.domain.statistics.sharpe import (
    MIN_BOOTSTRAP_OBSERVATIONS,
    IntervalUnavailable,
)

if TYPE_CHECKING:
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore
    from tradingdev.app.trade_history_service import LoadedHistoryRun


_LIMITATIONS = (
    "This estimate uses one selected pair without a multiple-comparison correction.",
    "A full UTC grid does not establish equal holding periods or stationarity.",
    "Descriptive resampling treats rows across gaps as adjacent; p is descriptive.",
)
_NEXT = {
    "zero_cost_prices_unavailable": (
        "Use list_artifacts or Python ArtifactService.list_artifacts_page to find "
        "raw_price_series. Ask the operator to register missing prices. Check "
        "source, dates and positive closes, then verify provenance and run linkage."
    ),
    "benchmark_unavailable": (
        "Choose a saved product benchmark with returns or a capital basis."
    ),
    "no_common_timestamps": "Choose sources with overlapping UTC timestamps.",
    "no_valid_observations": "Choose sources with finite returns at shared timestamps.",
    "insufficient_observations": (
        f"Select at least {MIN_BOOTSTRAP_OBSERVATIONS} jointly valid observations."
    ),
    "nonpositive_capital": (
        'Use compare_runs (RunService.compare_runs) with metric_ids=["total_pnl"] '
        "for two distinct scopes. Check metric_compatibility, periods, currencies, "
        "capital and costs. "
        "For product benchmarks inspect their own values.total_pnl. Unit-normalized "
        "values do not represent a monetary loss."
    ),
    "not_applicable": "Select a signal-mode run with returns or usable equity.",
    "frequency_unknown": "Select scopes with verifiable frozen sampling frequencies.",
    "frequency_mismatch": "Choose scopes with the same frozen sampling frequency.",
    "incompatible_definitions": (
        "Check the setting named in detail. Choose saved scopes with a valid, "
        "matching value for that setting."
    ),
    "cadence_gap_unsupported": (
        "Check alignment.excluded_counts for each side after warm-up. "
        "Choose saved scopes with a complete UTC daily/hourly grid and no gaps "
        'after warm-up, or use mode="descriptive".'
    ),
    "timestamps_unavailable": "Choose a scope with fixed ISO observation dates.",
    "unknown_history_scope": "Check saved scopes with get_run or omit scope.",
    "scope_has_no_observations": (
        "Use get_run to choose an individual fold, e.g. fold/0/test, "
        "from run.available_scopes."
    ),
    "undefined_statistic": "Inspect the sample for nonfinite estimates.",
    "no_valid_resample": "Inspect the observations or choose an explicit block size.",
}


def _signal_alignment_next(reason: str, aligned: MaskedPairAlignment) -> str | None:
    if reason == "cadence_gap_unsupported":
        if not aligned.cadence_complete:
            return (
                "alignment.cadence_complete is false: the grid is unsupported or "
                "incomplete; changing columns cannot fix the grid. Choose other "
                "signal artifacts with a complete UTC hourly or daily grid or use "
                'mode="descriptive".'
            )
        return (
            "Check alignment.excluded_counts for gaps after warm-up: switch both "
            "sides to the same eligible column with no missing values after warm-up, "
            'choose other signal artifacts, or use mode="descriptive".'
        )
    if reason == "no_valid_observations":
        return (
            "Choose two other saved signal evaluations or select the same eligible "
            "column on both sides. You need at least "
            f"{MIN_BOOTSTRAP_OBSERVATIONS} paired finite observations at shared "
            "timestamps."
        )
    return None


class PairedComparisonError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _validate_options(
    mode: ComparisonMode,
    reps: int,
    seed: int,
    block_size: int | None,
    confidence: float,
) -> None:
    if not isinstance(mode, str) or mode not in ("descriptive", "inferential"):
        raise PairedComparisonError(
            "invalid_comparison_request", f"unknown comparison mode: {mode}"
        )
    if type(reps) is not int or not MIN_REPS <= reps <= MAX_REPS:
        raise PairedComparisonError(
            "invalid_comparison_request",
            f"reps must be an integer in [{MIN_REPS}, {MAX_REPS}]",
        )
    if type(seed) is not int or seed < 0:
        raise PairedComparisonError(
            "invalid_comparison_request", "seed must be a non-negative integer"
        )
    if block_size is not None:
        try:
            valid = (
                type(block_size) is int
                and block_size >= 1
                and math.isfinite(block_size)
            )
        except OverflowError:
            valid = False
        if not valid:
            raise PairedComparisonError(
                "invalid_comparison_request",
                "block_size must be a positive integer representable as a finite float",
            )
    if not isinstance(confidence, float) or not 0.0 < confidence < 1.0:
        raise PairedComparisonError(
            "invalid_comparison_request", "confidence must be between 0 and 1"
        )


def _incompatible(
    a: LoadedSource, b: LoadedSource
) -> tuple[str, str] | tuple[str, str, str] | None:
    definitions = {a.definition, b.definition}
    signal_pair = "signal" in (a.identity["kind"], b.identity["kind"])
    if signal_pair and len(definitions) != 1:
        return (
            "incompatible_definitions",
            f"{a.definition} cannot be compared with {b.definition}",
            "Pair two saved signals using the same column, not a run or benchmark.",
        )
    if definitions == {"zero_cost_price_return", "cost_bearing_benchmark_return"}:
        return (
            "incompatible_definitions",
            "A zero-cost price cannot be paired with a product benchmark",
            "Replace one benchmark with a compatible saved run, or select two "
            "benchmarks with the same benchmark_mode.",
        )
    if "unsupported" in (a.cadence, b.cadence):
        if signal_pair:
            return (
                "frequency_unknown",
                "A saved signal has no verifiable sampling frequency",
                "Choose signals with regularly spaced UTC observations.",
            )
        return "frequency_unknown", "A saved scope has no verifiable sampling frequency"
    if a.cadence != b.cadence:
        if signal_pair:
            return (
                "frequency_mismatch",
                f"{a.cadence} versus {b.cadence}",
                "Choose signals with the same observed UTC spacing.",
            )
        return "frequency_mismatch", f"{a.cadence} versus {b.cadence}"
    if signal_pair:
        problem = incompatible_signal_settings(a, b)
        if problem:
            return (
                *problem,
                "Match the complete evaluation settings except candidate, including "
                "a valid horizon and window.",
            )
        return None
    if "zero_cost_price_return" in definitions:
        return None
    for key in ("init_cash", "periods_per_year", "risk_free_rate"):
        if a.settings.get(key) != b.settings.get(key):
            return (
                "incompatible_definitions",
                f"Frozen {key} differs between saved sources",
            )
    return None


def _ineligible(
    aligned: MaskedPairAlignment, mode: ComparisonMode
) -> tuple[str, str] | None:
    if not aligned.overlap:
        return "no_common_timestamps", "The sources share no UTC timestamp"
    if not aligned.valid_count:
        return "no_valid_observations", "No shared timestamp has two finite values"
    if aligned.valid_count < MIN_BOOTSTRAP_OBSERVATIONS:
        return (
            "insufficient_observations",
            f"{aligned.valid_count} jointly valid observations",
        )
    if mode == "inferential" and (
        not aligned.cadence_complete or any(aligned.gap_excluded.values())
    ):
        return (
            "cadence_gap_unsupported",
            "Incomplete shared calendar or missing observations after warm-up",
        )
    return None


def _alignment(aligned: MaskedPairAlignment | None) -> dict[str, Any]:
    excluded = aligned.excluded if aligned else ()
    missing = aligned.missing_timestamps if aligned else ()
    period = aligned.common.index if aligned is not None and aligned.overlap else None
    return {
        "calendar_policy": "exact_utc_intersection_no_fill",
        "cadence": aligned.cadence if aligned else "unsupported",
        "cadence_complete": aligned.cadence_complete if aligned else False,
        "original_lengths": aligned.original_lengths if aligned else None,
        "overlap": aligned.overlap if aligned else None,
        "valid_observations": aligned.valid_count if aligned else None,
        "common_period": {
            "start": period[0].isoformat() if period is not None else None,
            "end": period[-1].isoformat() if period is not None else None,
        },
        "excluded_counts": dict(
            Counter(f"{row.reason}:{row.absent_from}" for row in excluded)
        )
        if aligned
        else None,
        "excluded_sample": [
            {
                "timestamp": row.timestamp,
                "absent_from": row.absent_from,
                "reason": row.reason,
            }
            for row in excluded[:MAX_EXCLUDED_IN_RESPONSE]
        ],
        "missing_timestamps_count": len(missing) if aligned else None,
        "missing_timestamps_sample": list(missing[:MAX_MISSING_IN_RESPONSE]),
        "valid_mask_count": aligned.valid_count if aligned else None,
    }


def _placeholder(side: SeriesSelection) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "kind": side.kind,
        "label": f"{side.kind}:unavailable",
        "source_hash": "unavailable",
    }
    if side.kind == "signal":
        return {**identity, "artifact_id": side.artifact_id, "column": side.column}
    return {
        **identity,
        "run_id": side.run_id,
        "scope": side.scope,
        "artifact_id": side.price_artifact_id,
    }


class PairedComparisonService:
    def __init__(
        self,
        workspace: WorkspacePaths | None = None,
        *,
        store: SQLiteStore | None = None,
        history: TradeHistoryService | None = None,
    ) -> None:
        self._history = history or TradeHistoryService(workspace=workspace, store=store)

    def compare(
        self,
        a: SeriesSelection | dict[str, Any],
        b: SeriesSelection | dict[str, Any],
        *,
        mode: ComparisonMode = "descriptive",
        reps: int = 1000,
        seed: int = 20261127,
        block_size: int | None = None,
        confidence: float = 0.95,
        save_artifact: bool = False,
    ) -> dict[str, Any]:
        """Return the paired mean difference and a bounded alignment audit."""
        choices = [SeriesSelection.model_validate(side) for side in (a, b)]
        _validate_options(mode, reps, seed, block_size, confidence)
        if type(save_artifact) is not bool:
            raise PairedComparisonError(
                "invalid_comparison_request", "save_artifact must be a boolean"
            )
        has_signal = any(side.kind == "signal" for side in choices)
        reply: dict[str, Any] = {
            "artifact": None,
            "html_artifact": None,
            "success": True,
            "schema_version": 1,
            "algorithm_version": "paired-comparison-v1",
            "mode": mode,
            "statistic": "mean",
            "difference_direction": "a_minus_b",
            "limitations": list(_LIMITATIONS),
            "sources": [_placeholder(side) for side in choices],
        }
        if has_signal:
            reply["limitations"].append(
                "IC is a coefficient. Standard signal evaluation on a standard dataset "
                "records realized_return as a pre-cost forward market return. "
                "Pairing uses saved values without "
                "applying positions or deducting costs. cost_basis states the expected "
                "basis, not an audit of the source returns. Verify the instrument "
                "and actual start and end times. For custom datasets or artifacts, "
                "check with the producer whether costs are already included. "
                "A recorded producer or different dataset IDs do not prove a holdout."
            )
        else:
            reply["limitations"].append(
                "Returns reflect each source's recorded costs, valuation and treatment "
                "of positions at period end. Check instruments, periods and costs."
            )
        if not has_signal or any(
            side.benchmark_mode == "zero_cost" for side in choices
        ):
            reply["limitations"].append("A zero-cost price omits fees and slippage.")
        aligned = None

        def unavailable(
            reason: str, detail: str, next_step: str | None = None
        ) -> dict[str, Any]:
            if aligned is None:
                detail += " (before alignment; counts are unavailable)"
            if next_step is None:
                next_step = _NEXT.get(
                    reason,
                    "Inspect the saved source, its evidence and selection."
                    if has_signal
                    else "Inspect the saved run, evidence and scope.",
                )
            return {
                **reply,
                "status": "unavailable",
                "result": None,
                "claim_scope": "in_sample_or_unknown",
                "qualification": {"both_snapshots_verified": False},
                "alignment": _alignment(aligned),
                "unavailable": {
                    "reason": reason,
                    "source": "saved_sources",
                    "detail": detail,
                    "next_step": next_step,
                },
            }

        snapshots: dict[str, LoadedHistoryRun] = {}
        prices: dict[str, LoadedSource] = {}

        def load(side: SeriesSelection) -> LoadedSource:
            if side.kind == "signal":
                return load_signal_source(self._history.workspace, side)
            if side.kind == "benchmark":
                return load_benchmark_source(side, self._history, snapshots, prices)
            return load_run_source(side, self._history, snapshots)

        loaded: list[LoadedSource] = []
        for side in choices:
            try:
                loaded.append(load(side))
            except HistoryReadError as exc:
                if side.kind == "signal" and exc.code == "series_unavailable":
                    return unavailable(
                        exc.code,
                        str(exc),
                        "Check the same artifact_id with get_evaluation_series_page. "
                        "For file checks ask the operator to use Python. In the "
                        "workspace used for this comparison, set "
                        "store = EvaluationSeriesStore(workspace.ml_evaluation_series)."
                        " For a valid ID, check read access to manifest.json and "
                        "series.parquet at store.path_for(artifact_id), then verify "
                        "with store.load(artifact_id). Only for a missing or damaged "
                        "copy, restore both files from a trusted, complete original "
                        "with the same ID. If no such original is available or the "
                        "original signal_evaluation lacks any required column, "
                        "select another verified evaluation. For an absent or "
                        "unsupported selection, choose an eligible signal column "
                        "saved on both sides as integer or floating point, or change "
                        "artifacts. Standard folds save forward_return, not "
                        "realized_return: inspect raw prediction rows with "
                        "store.rows_page(artifact_id, offset=...) or "
                        "store.export(artifact_id), not a signal comparison. "
                        "The recording version is unconfirmed without its original "
                        "series_artifact_id or independent evidence linking that "
                        "recording to the artifact ID. For version lookup see "
                        "docs/paired_comparison.md#比較已保存的-ml-訊號; for recovery "
                        "see docs/paired_comparison.md#核驗與復原訊號來源.",
                    )
                return unavailable(exc.code, str(exc))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return unavailable("comparison_error", str(exc))
        left, right = loaded
        reply["sources"] = [
            source.signal_reference or source.identity for source in (left, right)
        ]
        problem = _incompatible(left, right)
        if problem:
            return unavailable(*problem)
        try:
            aligned = align_masked_pair(left.series, right.series, cadence=left.cadence)
            problem = _ineligible(aligned, mode)
            if problem:
                reason, detail = problem
                next_step = (
                    _signal_alignment_next(reason, aligned) if has_signal else None
                )
                return unavailable(reason, detail, next_step)
            if mode == "inferential" and any(
                not producer_tag_allows_inference(
                    source.identity.get("producer_source")
                )
                for source in (left, right)
                if source.identity["kind"] == "signal"
            ):
                return unavailable(
                    "source_qualification_unknown",
                    "A saved signal has an empty or unknown producer tag",
                    "Select signals with a declared producer tag.",
                )
            outcome = difference_interval_outcome(
                aligned.paired["a"],
                aligned.paired["b"],
                np.mean,
                reps=reps,
                confidence=confidence,
                seed=seed,
                block_size=block_size,
            )
        except ValueError as exc:
            return unavailable("comparison_error", str(exc))
        if isinstance(outcome, IntervalUnavailable):
            return unavailable(
                str(outcome.reason), f"{outcome.observations} observations"
            )
        interpretation = (
            "conditional_percentile" if mode == "inferential" else "descriptive_only"
        )
        result: dict[str, Any] = {
            **reply,
            "status": "available",
            "unavailable": None,
            "alignment": _alignment(aligned),
            "claim_scope": "verified_out_of_sample"
            if left.claim_scope == right.claim_scope == "verified_out_of_sample"
            else "in_sample_or_unknown",
            "qualification": {
                "both_snapshots_verified": True,
                "shared_index": True,
                "calendar_complete": aligned.cadence_complete,
                "definitions_compatible": True,
                "p_value_interpretation": interpretation,
                "multiple_comparison_correction": False,
            },
            "result": {
                "estimate": outcome.difference,
                "estimate_a": outcome.estimate_a,
                "estimate_b": outcome.estimate_b,
                "lower": outcome.lower,
                "upper": outcome.upper,
                "p_value": outcome.p_value,
                "p_value_interpretation": interpretation,
                "confidence": outcome.confidence,
                "reps": outcome.reps,
                "valid_reps": outcome.valid_reps,
                "seed": seed,
                "block_size": outcome.block_size,
                "correlation": outcome.correlation,
            },
        }
        if save_artifact:
            try:
                result["artifact"], result["html_artifact"] = publish_paired_analysis(
                    self._history.workspace,
                    self._history.store,
                    result,
                    sources=[left.identity, right.identity],
                    aligned=aligned,
                )
            except Exception as exc:  # noqa: BLE001 - file and registry operation boundary
                logging.getLogger(__name__).exception(
                    "Paired comparison publication failed"
                )
                raise PairedComparisonError(
                    "artifact_publication_failed",
                    "Could not publish both files. For statistics alone retry with "
                    "save_artifact=false in MCP or save_artifact=False in Python. "
                    "Use list_artifacts without run_id to find paired_comparison "
                    "and paired_comparison_html. Verify each SHA-256 with "
                    "get_artifact. Compare sources, settings, results and full audit. "
                    "Matching contents cannot identify a given call. Ask the "
                    "workspace operator to locate unregistered files and resolve the "
                    "error before retrying publication. New files require hard-link "
                    "support.",
                ) from exc
        return result
