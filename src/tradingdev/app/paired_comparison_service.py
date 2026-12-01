"""Paired comparison of two already saved observation series.

One call freezes both source snapshots, verifies their identities, aligns them
on their exact shared UTC timestamps, and hands the paired values to the pure
stationary-bootstrap function in ``domain.statistics.comparison``. The service
never runs a strategy, trains a model, downloads data, reads a local pickle,
or rebuilds an old series from a later model. Markdown and self-contained HTML
have separate content hashes. See docs/paired_comparison.md for delivery and
recovery if publication stops before both files are registered.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pandas.tseries.api import guess_datetime_format

from tradingdev.adapters.reporting.paired import render_paired_comparison_html
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore, get_sqlite_store
from tradingdev.app.contracts.paired_comparison import (
    MAX_EXCLUDED_IN_RESPONSE,
    MAX_INLINE_PRODUCER_TAG_BYTES,
    MAX_INLINE_SIGNAL_SOURCE_BYTES,
    MAX_MISSING_IN_RESPONSE,
    MAX_REPS,
    MIN_REPS,
    ComparisonMode,
    SeriesSelection,
    SignalSourceReference,
)
from tradingdev.app.trade_history_service import HistoryReadError, TradeHistoryService
from tradingdev.domain.performance.sampling import (
    bar_duration_ns,
    calendar_month_frequency,
)
from tradingdev.domain.statistics.alignment import (
    MaskedPairAlignment,
    align_masked_pair,
    is_finite_number,
)
from tradingdev.domain.statistics.benchmark import buy_and_hold_returns
from tradingdev.domain.statistics.comparison import difference_interval_outcome
from tradingdev.domain.statistics.sharpe import (
    MIN_BOOTSTRAP_OBSERVATIONS,
    IntervalUnavailable,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import JsonValue

    from tradingdev.app.trade_history_service import (
        LoadedHistoryRun,
        LoadedHistoryScope,
    )
    from tradingdev.domain.ml.evaluation.series import EvaluationSeriesManifest
    from tradingdev.domain.performance.artifacts import BenchmarkScope

_LOG = logging.getLogger(__name__)

ALGORITHM_VERSION = "paired-comparison-v1"
SCHEMA_VERSION = 1
DEFAULT_REPS = 1000
DEFAULT_SEED = 20261127
DEFAULT_CONFIDENCE = 0.95
ARTIFACT_TYPE = "paired_comparison"
HTML_ARTIFACT_TYPE = "paired_comparison_html"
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

_LIMITATIONS = (
    "Only one pair is analyzed; this is not a multiple-comparison correction "
    "and does not repair a previously searched family.",
    "The stationary bootstrap uses the same blocks for A and B. A complete "
    "grid does not prove stationarity or nominal coverage; significance is "
    "conditional on the selected pair.",
    "The audit preserves original UTC timestamps and gaps. Descriptive bootstrap "
    "resamples jointly valid observations as adjacent, including across gaps.",
    "A descriptive comparison reports p as a percentile label only; it does "
    "not support a significance claim.",
    "Matching signal settings do not verify the instrument, dataset or actual "
    "label periods. Different dataset/model IDs do not establish a holdout "
    "or the absence of tuning.",
    "Interpret each source using its cost_basis. Saved run returns include "
    "execution costs; pointwise realized_return is the saved forward return.",
    "A zero-cost price benchmark is unavailable unless a verified raw price "
    "artifact is present; a saved net benchmark cannot be reversed into closes.",
    "Historical open positions keep their saved mark; no exit fill is invented.",
)

_NEXT = {
    "no_common_timestamps": (
        "Choose two sources with at least one shared UTC timestamp."
    ),
    "insufficient_observations": (
        f"Use longer saved series; the paired interval needs at least "
        f"{MIN_BOOTSTRAP_OBSERVATIONS} jointly valid observations."
    ),
    "no_valid_observations": (
        "Choose series with jointly valid observations at shared timestamps; "
        "warm-up values are kept at their original coordinates but are not paired."
    ),
    "frequency_unknown": "Choose sources with verifiable sampling frequencies.",
    "frequency_mismatch": (
        "Choose compatible sources with the same verifiable sampling frequency."
    ),
    "incompatible_definitions": (
        "Choose the same IC or saved forward-return definition, or compatible "
        "run and benchmark returns. Check the frozen evaluation settings."
    ),
    "cadence_gap_unsupported": (
        "Use a complete exact UTC daily or hourly pair for inference; a "
        "gap-aware resampler is not part of this first version."
    ),
    "scope_has_no_observations": (
        "Use find_runs to select an original walk-forward fold such as fold/0/test."
    ),
    "source_qualification_unknown": (
        "Use saved sources with an explicit producer and evaluation identity."
    ),
    "zero_cost_prices_unavailable": (
        'Use list_artifacts(artifact_type="raw_price_series") or ask the workspace '
        "operator to register a price file. Its JSON needs a nonempty source, "
        "unique increasing fixed dates in timestamps (all timezone-aware or all "
        "naive), and equally many finite positive closes. Verify price provenance "
        "and relevance to the selected run separately; the hash verifies file bytes."
    ),
    "undefined_statistic": (
        "Inspect the paired sample: its estimated statistic or difference is "
        "undefined or nonfinite."
    ),
    "no_valid_resample": (
        "Inspect the series or set an explicit block size; no bootstrap draw "
        "produced a defined statistic."
    ),
    "comparison_error": ("Inspect the saved inputs and comparison settings."),
}


@dataclass(frozen=True)
class _LoadedSource:
    series: pd.Series
    label: str
    identity: dict[str, Any]
    settings: dict[str, JsonValue]
    cadence: str
    definition: str
    claim_scope: str
    signal_reference: dict[str, Any] | None = None


@dataclass(frozen=True)
class _LoadFailure:
    reason: str
    detail: str


type _PriceSnapshots = dict[str | None, _LoadedSource | _LoadFailure]


class PairedComparisonError(ValueError):
    """An operation failed because of invalid options or incomplete publication."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PairedComparisonService:
    """One shared entry point for MCP and any future CLI consumer."""

    def __init__(
        self,
        *,
        workspace: WorkspacePaths | None = None,
        store: SQLiteStore | None = None,
        history: TradeHistoryService | None = None,
    ) -> None:
        self._workspace = workspace or WorkspacePaths()
        self._store = store or get_sqlite_store(self._workspace)
        self._history = history or TradeHistoryService(
            workspace=self._workspace, store=self._store
        )

    def compare(
        self,
        a: SeriesSelection | dict[str, Any],
        b: SeriesSelection | dict[str, Any],
        *,
        mode: ComparisonMode = "descriptive",
        reps: int = DEFAULT_REPS,
        seed: int = DEFAULT_SEED,
        block_size: int | None = None,
        confidence: float = DEFAULT_CONFIDENCE,
        save_artifact: bool = False,
    ) -> dict[str, Any]:
        """Compare two saved series without changing either source."""
        left = (
            a if isinstance(a, SeriesSelection) else SeriesSelection.model_validate(a)
        )
        right = (
            b if isinstance(b, SeriesSelection) else SeriesSelection.model_validate(b)
        )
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
        if block_size is not None and (
            type(block_size) is not int
            or block_size < 1
            or not is_finite_number(block_size)
        ):
            raise PairedComparisonError(
                "invalid_comparison_request",
                "block_size must be a positive integer representable as a finite float",
            )
        if not isinstance(confidence, float) or not 0.0 < confidence < 1.0:
            raise PairedComparisonError(
                "invalid_comparison_request", "confidence must be between 0 and 1"
            )
        if not isinstance(save_artifact, bool):
            raise PairedComparisonError(
                "invalid_comparison_request", "save_artifact must be a boolean"
            )

        # Resolve repeated run and price IDs against the same version in this call.
        run_snapshots: dict[str, LoadedHistoryRun] = {}
        price_snapshots: _PriceSnapshots = {}
        left_loaded = self._load(left, run_snapshots, price_snapshots)
        right_loaded = self._load(right, run_snapshots, price_snapshots)
        if isinstance(left_loaded, _LoadFailure):
            return self._unavailable_payload(
                left_loaded,
                mode,
                [_unavailable_identity(left), _unavailable_identity(right)],
                [],
            )
        if isinstance(right_loaded, _LoadFailure):
            return self._unavailable_payload(
                right_loaded,
                mode,
                [_unavailable_identity(left), _unavailable_identity(right)],
                [],
            )

        sources = [left_loaded, right_loaded]
        reply_sources = [
            source.signal_reference or source.identity for source in sources
        ]
        problem = self._incompatible(left_loaded, right_loaded)
        if problem is not None:
            return self._unavailable_payload(
                _LoadFailure(*problem),
                mode,
                reply_sources,
                [],
            )

        try:
            aligned = align_masked_pair(
                left_loaded.series, right_loaded.series, cadence=left_loaded.cadence
            )
        except ValueError as exc:
            return self._unavailable_payload(
                _LoadFailure("comparison_error", str(exc)),
                mode,
                reply_sources,
                [],
            )
        if aligned.overlap == 0:
            return self._unavailable_payload(
                _LoadFailure(
                    "no_common_timestamps", "the two series share no UTC timestamp"
                ),
                mode,
                reply_sources,
                [],
                aligned,
            )
        if aligned.valid_count == 0:
            return self._unavailable_payload(
                _LoadFailure(
                    "no_valid_observations", "no paired value is jointly valid"
                ),
                mode,
                reply_sources,
                [],
                aligned,
            )
        if aligned.valid_count < MIN_BOOTSTRAP_OBSERVATIONS:
            return self._unavailable_payload(
                _LoadFailure(
                    "insufficient_observations",
                    f"{aligned.valid_count} jointly valid observations",
                ),
                mode,
                reply_sources,
                [],
                aligned,
            )
        interior_gaps = sum(aligned.gap_excluded.values())
        if mode == "inferential" and (
            not aligned.cadence_complete or interior_gaps > 0
        ):
            return self._unavailable_payload(
                _LoadFailure(
                    "cadence_gap_unsupported",
                    f"{len(aligned.missing_timestamps)} missing calendar periods, "
                    f"{interior_gaps} interior invalid observations",
                ),
                mode,
                reply_sources,
                [],
                aligned,
            )
        if mode == "inferential" and any(
            not _producer_tag_allows_inference(source.identity.get("producer_source"))
            for source in sources
        ):
            return self._unavailable_payload(
                _LoadFailure(
                    "source_qualification_unknown",
                    "one side has no recorded producer",
                ),
                mode,
                reply_sources,
                [],
                aligned,
            )

        pair_a = aligned.paired["a"]
        pair_b = aligned.paired["b"]
        try:
            outcome = difference_interval_outcome(
                pair_a,
                pair_b,
                np.mean,
                reps=reps,
                confidence=confidence,
                seed=seed,
                block_size=block_size,
            )
        except ValueError as exc:
            return self._unavailable_payload(
                _LoadFailure("comparison_error", str(exc)),
                mode,
                reply_sources,
                [],
                aligned,
            )
        if isinstance(outcome, IntervalUnavailable):
            reason = str(outcome.reason)
            return self._unavailable_payload(
                _LoadFailure(reason, f"{outcome.observations} observations"),
                mode,
                reply_sources,
                [],
                aligned,
            )

        claim_scope = (
            "verified_out_of_sample"
            if left_loaded.claim_scope == "verified_out_of_sample"
            and right_loaded.claim_scope == "verified_out_of_sample"
            else "in_sample_or_unknown"
        )
        payload: dict[str, Any] = {
            "success": True,
            "schema_version": SCHEMA_VERSION,
            "algorithm_version": ALGORITHM_VERSION,
            "mode": mode,
            "statistic": "mean",
            "difference_direction": "a_minus_b",
            "claim_scope": claim_scope,
            "qualification": {
                "both_snapshots_verified": True,
                "shared_index": True,
                "calendar_complete": aligned.cadence_complete,
                "definitions_compatible": True,
                "p_value_interpretation": (
                    "conditional_percentile"
                    if mode == "inferential"
                    else "descriptive_only"
                ),
                "multiple_comparison_correction": False,
            },
            "status": "available",
            "result": {
                "estimate": outcome.difference,
                "estimate_a": outcome.estimate_a,
                "estimate_b": outcome.estimate_b,
                "lower": outcome.lower,
                "upper": outcome.upper,
                "p_value": outcome.p_value,
                "p_value_interpretation": (
                    "conditional_percentile"
                    if mode == "inferential"
                    else "descriptive_only"
                ),
                "confidence": outcome.confidence,
                "reps": outcome.reps,
                "valid_reps": outcome.valid_reps,
                "seed": seed,
                "block_size": outcome.block_size,
                "correlation": outcome.correlation,
            },
            "unavailable": None,
            "alignment": self._alignment(aligned),
            "sources": reply_sources,
            "limitations": list(_LIMITATIONS),
            "artifact": None,
            "html_artifact": None,
        }
        if save_artifact:
            try:
                audit = {
                    "valid_mask": list(aligned.valid_mask),
                    "paired_observations": _paired_observations(aligned.paired),
                    "excluded": [
                        {
                            "timestamp": item.timestamp,
                            "absent_from": item.absent_from,
                            "reason": item.reason,
                        }
                        for item in aligned.excluded
                    ],
                    "missing_timestamps": list(aligned.missing_timestamps),
                }
                complete = payload | {
                    "sources": [source.identity for source in sources]
                }
                markdown, html = self._publish_artifacts(complete, audit)
                payload["artifact"] = markdown
                payload["html_artifact"] = html
            except Exception as exc:  # noqa: BLE001 - publication is an operation boundary
                _LOG.exception("Paired comparison artifact publication failed")
                raise PairedComparisonError(
                    "artifact_publication_failed",
                    "Could not publish both reports. For fresh statistics, repeat "
                    "with save_artifact=false. To recover registered files, use "
                    "list_artifacts without run_id for each artifact_type "
                    "(paired_comparison, paired_comparison_html). Check each "
                    "file via get_artifact with include_content=true, passing its "
                    "registered sha256 as expected_sha256. Match the requested sources "
                    "and settings, then compare both full results and audits. "
                    "Matching content does not establish the same publication call. "
                    "Unregistered files require workspace operator inspection. "
                    "If these tools are absent, ask the operator for help. Check "
                    "the server log. Creating files requires hard-link support. "
                    "Resolve the publication error before retrying.",
                ) from exc
        return payload

    # -- source resolution -------------------------------------------------

    def _run_snapshot(
        self, run_id: str, snapshots: dict[str, LoadedHistoryRun]
    ) -> LoadedHistoryRun:
        if run_id not in snapshots:
            snapshots[run_id] = self._history.load_run(run_id)
        return snapshots[run_id]

    def _load(
        self,
        selection: SeriesSelection,
        snapshots: dict[str, LoadedHistoryRun],
        price_snapshots: _PriceSnapshots,
    ) -> _LoadedSource | _LoadFailure:
        try:
            if selection.kind == "run":
                return self._run_source(selection, snapshots)
            if selection.kind == "benchmark":
                return self._benchmark_source(selection, snapshots, price_snapshots)
            return self._signal_source(selection)
        except HistoryReadError as exc:
            return _LoadFailure(exc.code, str(exc))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return _LoadFailure("comparison_error", str(exc))

    def _run_source(
        self, selection: SeriesSelection, snapshots: dict[str, LoadedHistoryRun]
    ) -> _LoadedSource | _LoadFailure:
        assert selection.run_id is not None
        loaded = self._run_snapshot(selection.run_id, snapshots)
        scope = self._history.select_scope(
            loaded, selection.scope or loaded.performance.default_scope
        )
        if scope.performance.kind != "backtest":
            raise HistoryReadError(
                "scope_has_no_observations",
                "fold summaries have no observation series",
                list(loaded.observations.scopes),
            )
        if scope.performance.mode != "signal":
            return _LoadFailure(
                "not_applicable",
                "volume-mode cumulative P&L has no capital-relative return",
            )
        values = _run_returns(scope)
        if values is None:
            return _LoadFailure(
                "not_applicable", "saved observations cannot reconstruct returns"
            )
        timestamps = scope.observations.timestamps
        if timestamps is None or len(timestamps) != len(values):
            return _LoadFailure(
                "timestamps_unavailable", "saved observations have no aligned UTC times"
            )
        series = pd.Series(
            values,
            index=pd.to_datetime(timestamps, utc=True, format="ISO8601"),
            name="run_return",
        )
        settings = _run_settings(scope)
        identity = _run_identity(loaded, scope, settings)
        return _LoadedSource(
            series=series,
            label=identity["label"],
            identity=identity,
            settings=settings,
            cadence=_declared_cadence(settings.get("frequency")),
            definition="cost_bearing_trade_return",
            claim_scope=_run_claim_scope(scope),
        )

    def _benchmark_source(
        self,
        selection: SeriesSelection,
        snapshots: dict[str, LoadedHistoryRun],
        price_snapshots: _PriceSnapshots,
    ) -> _LoadedSource | _LoadFailure:
        assert selection.run_id is not None
        loaded = self._run_snapshot(selection.run_id, snapshots)
        if selection.benchmark_mode == "zero_cost":
            artifact_id = selection.price_artifact_id
            if artifact_id not in price_snapshots:
                price_snapshots[artifact_id] = self._zero_cost_source(selection)
            return price_snapshots[artifact_id]
        scope_id = selection.scope or loaded.performance.default_scope
        scope = self._history.select_scope(loaded, scope_id)
        benchmark = loaded.performance.benchmarks.get(scope_id)
        if benchmark is None or benchmark.status != "available":
            reason = (
                benchmark.reason if benchmark is not None else "benchmark_unavailable"
            )
            return _LoadFailure(str(reason), "saved product benchmark is unavailable")
        if benchmark.timestamps is None or benchmark.equity_curve is None:
            return _LoadFailure(
                "benchmark_unavailable", "saved product benchmark has no series"
            )
        starting_capital = benchmark.init_cash if benchmark.returns is None else None
        if benchmark.returns is None and (
            not starting_capital or starting_capital <= 0
        ):
            return _LoadFailure(
                "benchmark_unavailable",
                "benchmark has no capital basis for returns",
            )
        observations = (
            benchmark.returns
            if benchmark.returns is not None
            else benchmark.equity_curve
        )
        if len(observations) != len(benchmark.timestamps):
            return _LoadFailure(
                "benchmark_unavailable", "benchmark series lengths differ"
            )
        series: pd.Series[float] = pd.Series(
            observations,
            index=pd.to_datetime(benchmark.timestamps, utc=True, format="ISO8601"),
            dtype="float64",
            name="benchmark_return",
        )
        if starting_capital is not None:
            equity = series.sort_index()
            series = pd.Series(
                _returns_from_equity(equity.tolist(), starting_capital),
                index=equity.index,
                name="benchmark_return",
            )
        settings = _run_settings(scope)
        identity = _run_identity(loaded, scope, settings, benchmark)
        identity.update(
            {
                "kind": "benchmark",
                "label": f"{selection.run_id}#{scope_id}:product_benchmark",
                "benchmark_definition": (
                    benchmark.definition.id if benchmark.definition else None
                ),
                "benchmark_costs": json.dumps(
                    {"fees": benchmark.fees, "slippage": benchmark.slippage},
                    sort_keys=True,
                ),
            }
        )
        return _LoadedSource(
            series=series,
            label=identity["label"],
            identity=identity,
            settings=settings,
            cadence=_declared_cadence(settings.get("frequency")),
            definition="cost_bearing_benchmark_return",
            claim_scope="in_sample_or_unknown",
        )

    def _zero_cost_source(
        self, selection: SeriesSelection
    ) -> _LoadedSource | _LoadFailure:
        artifact_id = selection.price_artifact_id
        if not artifact_id:
            return _LoadFailure(
                "zero_cost_prices_unavailable", "no price artifact was selected"
            )
        record = self._store.get_artifact(artifact_id)
        if record is None or record.get("artifact_type") != RAW_PRICE_ARTIFACT_TYPE:
            return _LoadFailure(
                "zero_cost_prices_unavailable",
                "no registered verified raw price artifact",
            )
        path = Path(str(record.get("path", "")))
        if not path.is_file() or not path.resolve().is_relative_to(
            self._workspace.root
        ):
            return _LoadFailure(
                "zero_cost_prices_unavailable", "price artifact file is unavailable"
            )
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            return _LoadFailure(
                "zero_cost_prices_unavailable", "registered price file cannot be read"
            )
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha != record.get("sha256"):
            return _LoadFailure(
                "zero_cost_prices_unavailable", "price artifact hash differs"
            )
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
            prices = raw["closes"]
            timestamps = raw["timestamps"]
            if not isinstance(timestamps, list) or not all(
                isinstance(stamp, str) for stamp in timestamps
            ):
                raise ValueError("timestamps must be a JSON array of date strings")
            if not all(_has_fixed_price_date(stamp) for stamp in timestamps):
                raise ValueError(
                    "each price timestamp must specify a fixed calendar date"
                )
            source = raw["source"]
            if not isinstance(source, str) or not source:
                raise ValueError("source is absent")
            series = buy_and_hold_returns(
                prices, timestamps=timestamps, frequency="daily"
            )
        except OverflowError:
            return _LoadFailure(
                "zero_cost_prices_unavailable",
                "a price or timestamp is outside the supported numeric range",
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return _LoadFailure(
                "zero_cost_prices_unavailable", f"unverifiable price series: {exc}"
            )
        cadence = "1d"
        identity = {
            "kind": "benchmark",
            "label": f"zero_cost:{artifact_id}",
            "artifact_id": artifact_id,
            "source_hash": sha,
            "benchmark_definition": "zero_cost_buy_and_hold",
            "benchmark_costs": "fees=0,slippage=0",
            "cost_basis": "zero_cost_price",
            "producer_source": "verified_raw_price_artifact",
            "settings": {"start": series.index[0].isoformat(), "costs": 0},
        }
        return _LoadedSource(
            series=series,
            label=str(identity["label"]),
            identity=identity,
            settings={"start": series.index[0].isoformat(), "costs": 0},
            cadence=cadence,
            definition="zero_cost_price_return",
            claim_scope="in_sample_or_unknown",
        )

    def _signal_source(
        self, selection: SeriesSelection
    ) -> _LoadedSource | _LoadFailure:
        from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore

        assert selection.artifact_id is not None and selection.column is not None
        store = EvaluationSeriesStore(self._workspace.ml_evaluation_series)
        try:
            bundle = store.load(selection.artifact_id)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return _LoadFailure("series_unavailable", str(exc))
        manifest = bundle.manifest
        if selection.column not in manifest.columns:
            return _LoadFailure(
                "series_unavailable", f"column {selection.column} is not saved"
            )
        column = selection.column
        raw = bundle.frame[column]
        if not (
            pd.api.types.is_integer_dtype(raw.dtype)
            or pd.api.types.is_float_dtype(raw.dtype)
        ):
            return _LoadFailure(
                "series_unavailable", f"column {column} has no real numeric dtype"
            )
        timestamps = bundle.frame["timestamp"]
        series = pd.Series(
            raw.to_numpy(dtype="float64", na_value=np.nan),
            index=pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)),
            name=column,
        )
        settings = dict(manifest.settings)
        fold_range = _fold_range(manifest, bundle.frame)
        identity = {
            "kind": "signal",
            "label": f"{selection.artifact_id}:{column}",
            "artifact_id": selection.artifact_id,
            "column": column,
            "dataset_id": manifest.dataset_id,
            "dataset_hash": manifest.dataset_hash,
            "entry_id": manifest.entry_id,
            "producer_source": manifest.producer_source,
            "signal_fingerprint": manifest.signal_fingerprint,
            "training_dataset_id": manifest.training_dataset_id,
            "training_status": manifest.training_status,
            "holdout_relationship": manifest.holdout_relationship,
            "fold_range": fold_range,
            "source_hash": manifest.content_hash,
            "settings": settings,
        }
        if column == "realized_return":
            definition = "zero_cost_signal_simulation"
            identity["cost_basis"] = "saved_forward_return_without_execution_costs"
        else:
            definition = f"signal_{column}"
            identity["cost_basis"] = "not_applicable_information_coefficient"
        # A saved pointwise series records a relationship, not an OOS warrant:
        # different dataset IDs and training flags never prove a true holdout.
        claim_scope = "in_sample_or_unknown"
        return _LoadedSource(
            series=series,
            label=str(identity["label"]),
            identity=identity,
            settings={
                key: value for key, value in settings.items() if key != "candidate"
            },
            signal_reference=_signal_reference(identity, manifest),
            cadence=_infer_cadence(pd.DatetimeIndex(series.index)),
            definition=definition,
            claim_scope=claim_scope,
        )

    # -- compatibility, payload and artifact ------------------------------

    def _incompatible(
        self, a: _LoadedSource, b: _LoadedSource
    ) -> tuple[str, str] | None:
        allowed = {
            ("cost_bearing_trade_return", "cost_bearing_trade_return"),
            ("cost_bearing_trade_return", "cost_bearing_benchmark_return"),
            ("cost_bearing_benchmark_return", "cost_bearing_trade_return"),
            ("cost_bearing_benchmark_return", "cost_bearing_benchmark_return"),
            ("zero_cost_price_return", "cost_bearing_trade_return"),
            ("cost_bearing_trade_return", "zero_cost_price_return"),
            ("zero_cost_price_return", "zero_cost_price_return"),
            ("signal_pearson_ic", "signal_pearson_ic"),
            ("signal_spearman_ic", "signal_spearman_ic"),
            ("zero_cost_signal_simulation", "zero_cost_signal_simulation"),
        }
        pair = (a.definition, b.definition)
        if pair not in allowed:
            return (
                "incompatible_definitions",
                f"{a.definition} cannot be compared with {b.definition}",
            )
        if "unsupported" in (a.cadence, b.cadence):
            return (
                "frequency_unknown",
                "a saved source has no verifiable sampling frequency",
            )
        if a.cadence != b.cadence:
            return (
                "frequency_mismatch",
                f"{a.cadence} versus {b.cadence}",
            )
        settings_paired = (
            pair[0].startswith("signal_") or "zero_cost_signal_simulation" in pair
        )
        if settings_paired:
            # JSON also distinguishes booleans from numbers in saved definitions.
            if json.dumps(a.settings, sort_keys=True) != json.dumps(
                b.settings, sort_keys=True
            ):
                return (
                    "incompatible_definitions",
                    "saved signal evaluation settings differ",
                )
            horizon = a.settings.get("horizon")
            window = a.settings.get("window")
            if (
                type(horizon) is not int
                or horizon < 1
                or type(window) is not int
                or window < 2
            ):
                return (
                    "incompatible_definitions",
                    "saved signal evaluation horizon or window is missing or invalid",
                )
        # A verified zero-cost price benchmark has no capital basis of its own;
        # it inherits the evaluation period from its timestamps, not a run's
        # initial cash or annualisation setting.
        capital_paired = not settings_paired and "zero_cost_price_return" not in pair
        if capital_paired:
            for key in ("init_cash", "periods_per_year", "risk_free_rate"):
                if a.settings.get(key) != b.settings.get(key):
                    return (
                        "incompatible_definitions",
                        f"frozen {key} differs between saved sources",
                    )
        return None

    @staticmethod
    def _alignment(aligned: MaskedPairAlignment) -> dict[str, Any]:
        common = aligned.common.index
        excluded_sample = [
            {
                "timestamp": item.timestamp,
                "absent_from": item.absent_from,
                "reason": item.reason,
            }
            for item in aligned.excluded[:MAX_EXCLUDED_IN_RESPONSE]
        ]
        counts: dict[str, int] = {}
        for item in aligned.excluded:
            key = f"{item.reason}:{item.absent_from}"
            counts[key] = counts.get(key, 0) + 1
        return {
            "calendar_policy": aligned.calendar_policy,
            "cadence": aligned.cadence,
            "cadence_complete": aligned.cadence_complete,
            "original_lengths": dict(aligned.original_lengths),
            "overlap": aligned.overlap,
            "valid_observations": aligned.valid_count,
            "common_period": {
                "start": common[0].isoformat() if len(common) else None,
                "end": common[-1].isoformat() if len(common) else None,
            },
            "excluded_counts": counts,
            "excluded_sample": excluded_sample,
            "missing_timestamps_count": len(aligned.missing_timestamps),
            "missing_timestamps_sample": list(
                aligned.missing_timestamps[:MAX_MISSING_IN_RESPONSE]
            ),
            "valid_mask_count": sum(aligned.valid_mask),
        }

    def _unavailable_payload(
        self,
        failure: _LoadFailure,
        mode: ComparisonMode,
        sources: list[dict[str, Any]],
        limitations: list[str],
        aligned: MaskedPairAlignment | None = None,
    ) -> dict[str, Any]:
        if aligned is None:
            detail = f"{failure.detail} (before alignment; counts are placeholders)"
            empty_alignment: dict[str, Any] = {
                "calendar_policy": "exact_utc_intersection_no_fill",
                "cadence": "unsupported",
                "cadence_complete": False,
                "original_lengths": {"a": 0, "b": 0},
                "overlap": 0,
                "valid_observations": 0,
                "common_period": {"start": None, "end": None},
                "excluded_counts": {},
                "excluded_sample": [],
                "missing_timestamps_count": 0,
                "missing_timestamps_sample": [],
                "valid_mask_count": 0,
            }
        else:
            detail = failure.detail
            empty_alignment = self._alignment(aligned)
        return {
            "success": True,
            "schema_version": SCHEMA_VERSION,
            "algorithm_version": ALGORITHM_VERSION,
            "mode": mode,
            "statistic": "mean",
            "difference_direction": "a_minus_b",
            "claim_scope": "in_sample_or_unknown",
            "qualification": {"both_snapshots_verified": False},
            "status": "unavailable",
            "result": None,
            "unavailable": {
                "reason": failure.reason,
                "next_step": _NEXT.get(
                    failure.reason, "Inspect the saved sources and settings."
                ),
                "source": "saved_sources",
                "detail": detail,
            },
            "alignment": empty_alignment,
            "sources": sources,
            "limitations": list(_LIMITATIONS),
            "artifact": None,
            "html_artifact": None,
        }

    def _publish_artifacts(
        self, payload: dict[str, Any], audit: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Publish immutable Markdown and self-contained HTML from one payload."""
        body = dict(payload)
        body["artifact"] = None
        body["html_artifact"] = None
        body["audit"] = audit
        # Preflight both targets before writing either one, so a known file or
        # registry conflict cannot leave a half-published pair.
        markdown_text = _render_markdown(body)
        html_text = render_paired_comparison_html(body)
        self._check_publication_target(
            markdown_text,
            "paired-comparison",
            ".md",
            ARTIFACT_TYPE,
            "text/markdown",
            payload,
        )
        self._check_publication_target(
            html_text,
            "paired-comparison-html",
            ".html",
            HTML_ARTIFACT_TYPE,
            "text/html",
            payload,
        )
        markdown = self._publish_text(
            body,
            document=markdown_text,
            prefix="paired-comparison",
            suffix=".md",
            artifact_type=ARTIFACT_TYPE,
            media_type="text/markdown",
            payload=payload,
        )
        html = self._publish_text(
            body,
            document=html_text,
            prefix="paired-comparison-html",
            suffix=".html",
            artifact_type=HTML_ARTIFACT_TYPE,
            media_type="text/html",
            payload=payload,
        )
        return markdown, html

    def _check_publication_target(
        self,
        document: str,
        prefix: str,
        suffix: str,
        artifact_type: str,
        media_type: str,
        payload: dict[str, Any],
    ) -> None:
        content = document.encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        artifact_id = f"{prefix}:{digest[:16]}"
        path = self._workspace.root / "paired_comparisons" / f"{digest[:16]}{suffix}"
        if path.is_symlink() or not path.resolve().is_relative_to(self._workspace.root):
            raise ValueError("comparison artifact path leaves the workspace")
        if path.exists() and (not path.is_file() or path.read_bytes() != content):
            raise ValueError("existing comparison artifact differs")
        existing = self._store.get_artifact(artifact_id)
        if existing is not None and (
            existing["run_id"] is not None
            or existing["artifact_type"] != artifact_type
            or existing["path"] != str(path)
            or existing["sha256"] != digest
            or existing["metadata"] != _publication_metadata(payload, media_type)
        ):
            raise ValueError("registered comparison artifact identity differs")

    def _publish_text(
        self,
        body: dict[str, Any],
        *,
        document: str,
        prefix: str,
        suffix: str,
        artifact_type: str,
        media_type: Literal["text/markdown", "text/html"],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        content = document.encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        artifact_id = f"{prefix}:{digest[:16]}"
        path = self._workspace.root / "paired_comparisons" / f"{digest[:16]}{suffix}"
        if path.is_symlink() or not path.resolve().is_relative_to(self._workspace.root):
            raise ValueError("comparison artifact path leaves the workspace")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if not path.is_file() or path.read_bytes() != content:
                raise ValueError("existing comparison artifact differs")
        else:
            temporary: Path | None = None
            try:
                with NamedTemporaryFile(
                    mode="wb", dir=path.parent, delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    if path.is_symlink() or path.read_bytes() != content:
                        raise ValueError(
                            "existing comparison artifact differs"
                        ) from None
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        self._store.create_artifact(
            artifact_id=artifact_id,
            run_id=None,
            artifact_type=artifact_type,
            path=path,
            sha256=digest,
            require_match=True,
            metadata=_publication_metadata(payload, media_type),
        )
        return {
            "artifact_id": artifact_id,
            "sha256": digest,
            "media_type": media_type,
        }


def _publication_metadata(payload: dict[str, Any], media_type: str) -> dict[str, Any]:
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "mode": payload["mode"],
        "claim_scope": payload["claim_scope"],
        "status": payload["status"],
        "media_type": media_type,
    }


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


def _declared_cadence(frequency: JsonValue | None) -> str:
    if not isinstance(frequency, str):
        return "unsupported"
    duration = bar_duration_ns(frequency)
    if duration is not None:
        return _fixed_cadence(duration)
    return calendar_month_frequency(frequency) or "unsupported"


def _fixed_cadence(nanoseconds: int) -> str:
    if nanoseconds == pd.Timedelta(days=1).value:
        return "1d"
    if nanoseconds == pd.Timedelta(hours=1).value:
        return "1h"
    return f"{nanoseconds}ns"


def _infer_cadence(index: pd.DatetimeIndex) -> str:
    """Retain the actual regular UTC interval for frequency compatibility."""
    if len(index) < 2:
        return "unsupported"
    deltas = index[1:] - index[:-1]
    if deltas.nunique() != 1:
        return "unsupported"
    step = deltas[0]
    return _fixed_cadence(step.value) if step > pd.Timedelta(0) else "unsupported"


def _producer_tag_allows_inference(tag: str | None) -> bool:
    return tag not in {None, "", "unknown"}


def _signal_reference(
    identity: dict[str, Any], manifest: EvaluationSeriesManifest
) -> dict[str, Any] | None:
    encoded = json.dumps(
        identity, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    size = len(encoded.encode("utf-8"))
    if size <= MAX_INLINE_SIGNAL_SOURCE_BYTES:
        return None
    producer = manifest.producer_source
    return SignalSourceReference(
        metadata_utf8_bytes=size,
        label=identity["label"],
        artifact_id=manifest.artifact_id,
        column=identity["column"],
        source_hash=manifest.content_hash,
        cost_basis=identity["cost_basis"],
        series_kind=manifest.kind,
        training_status=manifest.training_status,
        holdout_relationship=manifest.holdout_relationship,
        producer_source=(
            producer
            if len(producer.encode("utf-8")) <= MAX_INLINE_PRODUCER_TAG_BYTES
            else None
        ),
        producer_tag_allows_inference=_producer_tag_allows_inference(producer),
        manifest_row_count=manifest.row_count,
        next_step=(
            "Read the verified manifest, including settings, with "
            "get_evaluation_series_page(artifact_id, offset=manifest_row_count, "
            "limit=1). It returns the whole manifest. For a fold range also read "
            "its first row. Published analysis files contain the full source identity. "
            "If the tool, row format or client capacity prevents reading, ask the "
            "workspace operator to load the saved bundle by artifact_id."
        ),
    ).model_dump(mode="json")


def _unavailable_identity(selection: SeriesSelection) -> dict[str, Any]:
    """Keep the two-side contract intact even when a source cannot load."""
    return {
        "kind": selection.kind,
        "label": f"{selection.kind}:unavailable",
        "source_hash": "unavailable",
        "run_id": selection.run_id,
        "scope": selection.scope,
        "artifact_id": (
            selection.price_artifact_id
            if selection.kind == "benchmark" and selection.benchmark_mode == "zero_cost"
            else selection.artifact_id
        ),
        "column": selection.column,
    }


def _paired_observations(paired: pd.DataFrame) -> list[dict[str, str | float | None]]:
    """Serialize the valid UTC rows supplied to the paired statistic."""
    rows = []
    for stamp, a, b in zip(
        pd.DatetimeIndex(paired.index), paired["a"], paired["b"], strict=True
    ):
        difference = a - b
        rows.append(
            {
                "timestamp": stamp.isoformat(),
                "a": a,
                "b": b,
                # A difference can overflow even when both observations are finite.
                "difference": difference if math.isfinite(difference) else None,
            }
        )
    return rows


def _render_markdown(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
    )
    return (
        "# TradingDev paired comparison\n\n"
        f"Algorithm: `{payload['algorithm_version']}`. "
        "This is a derived, immutable analysis of two already saved series. "
        "It does not rerun a strategy, train a model, download data, or alter "
        "either source artifact or any older report.\n\n"
        f"Mode: `{payload['mode']}`. "
        f"Claim scope: `{payload['claim_scope']}`. "
        f"Statistic: mean(a) - mean(b) on the shared valid index.\n\n"
        "## Limits\n\n"
        + "\n".join(f"- {line}" for line in payload["limitations"])
        + "\n\n## Result\n\n```json\n"
        + encoded
        + "\n```\n"
    )


def _run_settings(scope: LoadedHistoryScope) -> dict[str, JsonValue]:
    metadata = scope.performance.metadata
    raw = metadata.get("settings")
    settings = dict(raw) if isinstance(raw, dict) else {}
    result: dict[str, JsonValue] = {}
    for key in (
        "frequency",
        "periods_per_year",
        "risk_free_rate",
        "return_std_ddof",
        "terminal_close_policy",
        "trade_scope",
        "calendar_timezone",
    ):
        if key in settings:
            result[key] = settings[key]
    result["init_cash"] = scope.observations.init_cash
    return result


def _run_returns(scope: LoadedHistoryScope) -> list[float] | None:
    observations = scope.observations
    if observations.returns is not None:
        if len(observations.returns) != len(observations.equity_curve):
            return None
        return [
            float(value) if value is not None and np.isfinite(value) else np.nan
            for value in observations.returns
        ]
    capital = observations.init_cash
    if not is_finite_number(capital) or not capital or capital <= 0:
        return None
    return _returns_from_equity(observations.equity_curve, float(capital))


def _returns_from_equity(equity: Iterable[float | None], capital: float) -> list[float]:
    result: list[float] = []
    previous: float | None = capital
    for value in equity:
        if value is None or not np.isfinite(value):
            result.append(np.nan)
            # Do not bridge a missing observation: the next interval has no
            # trustworthy previous close and must stay unavailable too.
            previous = None
            continue
        current = float(value)
        if previous is None or previous == 0:
            result.append(np.nan)
        else:
            result.append(current / previous - 1.0)
        previous = current
    return result


def _run_identity(
    loaded: LoadedHistoryRun,
    scope: LoadedHistoryScope,
    settings: dict[str, JsonValue],
    benchmark: BenchmarkScope | None = None,
) -> dict[str, Any]:
    payload = {
        "run": {
            key: loaded.run.get(key)
            for key in (
                "run_id",
                "job_id",
                "strategy_id",
                "revision_id",
                "manifest_hash",
                "dataset_id",
                "created_at",
            )
        },
        "bundle": {
            "default_scope": loaded.performance.default_scope,
            "selected_train_scope": loaded.performance.selected_train_scope,
        },
        "scope": scope.scope_id,
        "performance": scope.performance.model_dump(mode="json"),
        "observations": scope.observations.model_dump(mode="json"),
        "parameters": scope.parameters,
    }
    if benchmark is not None:
        payload["benchmark"] = benchmark.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()
    return {
        "kind": "run",
        "label": f"{loaded.run['run_id']}#{scope.scope_id}@{digest[:12]}",
        "source_hash": digest,
        "run_id": str(loaded.run["run_id"]),
        "scope": scope.scope_id,
        "manifest_hash": loaded.performance.manifest_hash,
        "dataset_id": loaded.run.get("dataset_id"),
        "mode": scope.performance.mode,
        "frequency": settings["frequency"]
        if isinstance(settings.get("frequency"), str)
        else None,
        "capital_basis": benchmark.capital_basis if benchmark else "account_equity",
        "cost_basis": (
            "saved_execution_with_costs"
            if benchmark is None
            else "saved_product_benchmark_with_costs"
        ),
        "producer_source": "saved_backtest_observations",
        "settings": settings,
    }


def _run_claim_scope(scope: LoadedHistoryScope) -> str:
    if scope.performance.split == "test" and scope.research_evidence is not None:
        return "verified_out_of_sample"
    return "in_sample_or_unknown"


def _fold_range(manifest: Any, frame: pd.DataFrame) -> dict[str, JsonValue] | None:
    if manifest.kind != "fold_validation" or frame.empty:
        return None
    columns = ("train_start", "train_end", "eval_start", "eval_end")
    if not set(columns).issubset(frame.columns):
        return None
    return {
        key: str(frame.iloc[0][key]) if pd.notna(frame.iloc[0][key]) else None
        for key in columns
    }
