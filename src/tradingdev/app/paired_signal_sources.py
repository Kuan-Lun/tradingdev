"""Load pointwise signal observations with their frozen evaluation identity."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.app.contracts.paired_comparison import (
    MAX_INLINE_PRODUCER_TAG_BYTES,
    MAX_INLINE_SIGNAL_SOURCE_BYTES,
    SignalSourceReference,
)
from tradingdev.app.paired_sources import LoadedSource
from tradingdev.app.trade_history_service import HistoryReadError
from tradingdev.domain.statistics.alignment import infer_cadence

if TYPE_CHECKING:
    from pydantic import JsonValue

    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.app.contracts.paired_comparison import SeriesSelection
    from tradingdev.domain.ml.evaluation.series import EvaluationSeriesManifest


def load_signal_source(
    workspace: WorkspacePaths, selection: SeriesSelection
) -> LoadedSource:
    """Read a verified saved bundle and keep its full identity for this comparison."""
    assert selection.artifact_id is not None and selection.column is not None
    try:
        bundle = EvaluationSeriesStore(workspace.ml_evaluation_series).load(
            selection.artifact_id
        )
    except (ValueError, TypeError, KeyError, OSError, RecursionError) as exc:
        raise HistoryReadError("series_unavailable", str(exc)) from exc
    manifest = bundle.manifest
    if selection.column not in manifest.columns:
        raise HistoryReadError(
            "series_unavailable", f"column {selection.column} is not saved"
        )
    column = selection.column
    raw = bundle.frame[column]
    if not (
        pd.api.types.is_integer_dtype(raw.dtype)
        or pd.api.types.is_float_dtype(raw.dtype)
    ):
        raise HistoryReadError(
            "series_unavailable", f"column {column} has no real numeric dtype"
        )
    timestamps = bundle.frame["timestamp"]
    series = pd.Series(
        raw.to_numpy(dtype="float64", na_value=np.nan),
        index=pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True, format="mixed")),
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
        definition = "saved_forward_market_return"
        identity["cost_basis"] = "saved_forward_return_without_execution_costs"
    else:
        definition = f"signal_{column}"
        identity["cost_basis"] = "not_applicable_information_coefficient"
    # A saved pointwise series records a relationship, not an OOS warrant:
    # different dataset IDs and training flags never prove a true holdout.
    return LoadedSource(
        series=series,
        identity=identity,
        settings={key: value for key, value in settings.items() if key != "candidate"},
        signal_reference=_signal_reference(identity, manifest),
        cadence=infer_cadence(pd.DatetimeIndex(series.index)),
        definition=definition,
        claim_scope="in_sample_or_unknown",
    )


def incompatible_signal_settings(
    a: LoadedSource, b: LoadedSource
) -> tuple[str, str] | None:
    """Validate the complete evaluation definition of a same-column signal pair."""
    # JSON distinguishes numbers from booleans and integers from floats.
    if json.dumps(a.settings, sort_keys=True) != json.dumps(b.settings, sort_keys=True):
        return "incompatible_definitions", "saved signal evaluation settings differ"
    horizon = a.settings.get("horizon")
    window = a.settings.get("window")
    if type(horizon) is not int or horizon < 1 or type(window) is not int or window < 2:
        return (
            "incompatible_definitions",
            "saved signal evaluation horizon or window is missing or invalid",
        )
    return None


def producer_tag_allows_inference(tag: str | None) -> bool:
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
    range_lookup = (
        " For fold bounds ask the operator to inspect the first row with "
        "bundle.frame.iloc[0]. Extra fold columns fail MCP row validation."
        if manifest.kind == "fold_validation"
        else ""
    )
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
        producer_tag_allows_inference=producer_tag_allows_inference(producer),
        manifest_row_count=manifest.row_count,
        next_step=(
            "Read the full manifest with get_evaluation_series_page(artifact_id, "
            "offset=manifest_row_count, limit=1). If unavailable or too large, ask "
            "the operator to check the workspace used for this comparison. Set "
            "store = EvaluationSeriesStore(workspace.ml_evaluation_series), then "
            "bundle = store.load(artifact_id). Inspect bundle.manifest.settings "
            f"and bundle.manifest.producer_source.{range_lookup}"
        ),
    ).model_dump(mode="json")


def _fold_range(
    manifest: EvaluationSeriesManifest, frame: pd.DataFrame
) -> dict[str, JsonValue] | None:
    if manifest.kind != "fold_validation" or frame.empty:
        return None
    columns = ("train_start", "train_end", "eval_start", "eval_end")
    if not set(columns).issubset(frame.columns):
        return None
    return {
        key: str(frame.iloc[0][key]) if pd.notna(frame.iloc[0][key]) else None
        for key in columns
    }
