"""Public Python comparisons of verified pointwise evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
from pydantic import ValidationError
from tests.app.test_paired_runs import _publish_run, _timestamps

from tradingdev.adapters.storage import evaluation_series
from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.paired_comparison import (
    PairedComparisonResponse,
    SeriesSelection,
)
from tradingdev.app.paired_comparison_service import PairedComparisonService
from tradingdev.domain.ml.evaluation.series import (
    build_bundle,
    build_fold_series,
    build_signal_series,
    compute_artifact_id,
    frame_bytes,
)
from tradingdev.domain.performance.artifacts import BenchmarkScope

if TYPE_CHECKING:
    from pathlib import Path


type SignalContext = tuple[WorkspacePaths, PairedComparisonService]


def _publish_series(
    workspace: WorkspacePaths,
    name: str,
    *,
    ic: list[float | None],
    timestamps: list[str] | None = None,
    settings: dict[str, Any] | None = None,
    holdout: bool = False,
    dataset_id: str = "dataset-a",
    boolean_returns: bool = False,
    return_offset: float = 0.0,
    producer_source: str = "saved_evaluation",
    spearman: list[float | None] | None = None,
) -> str:
    count = len(ic)
    frame = build_signal_series(
        [float(i % 5) for i in range(count)],
        [return_offset + 0.01 * (i % 3 + 1) for i in range(count)],
        _timestamps(count) if timestamps is None else timestamps,
        window=3,
        pearson_ic=pd.Series(ic, dtype="float64"),
        spearman_ic=pd.Series(ic if spearman is None else spearman, dtype="float64"),
    )
    if timestamps is not None:
        # A custom producer may preserve different ISO precisions per row.
        frame["timestamp"] = timestamps
    if boolean_returns:
        frame["realized_return"] = True
    bundle = build_bundle(
        frame,
        kind="signal_evaluation",
        evaluation_id=f"eval-{name}",
        dataset_id=dataset_id,
        dataset_hash=f"hash-{dataset_id.removeprefix('dataset-')}",
        settings={"horizon": 1, "window": 3, "n_quantiles": 5}
        if settings is None
        else settings,
        method_family="rule",
        producer_source=producer_source,
        signal_fingerprint=f"fingerprint-{name}",
        entry_id=f"entry-{name}",
        training_dataset_id="dataset-train" if holdout else dataset_id,
        training_status="fitted" if holdout else "no_fitting",
        created_at="2024-02-01T00:00:00+00:00",
    )
    return EvaluationSeriesStore(workspace.ml_evaluation_series).save(bundle)


def _select(artifact: str, column: str = "pearson_ic") -> dict[str, str]:
    return {"kind": "signal", "artifact_id": artifact, "column": column}


@pytest.fixture
def service(tmp_path: Path) -> SignalContext:
    workspace = WorkspacePaths(tmp_path)
    return workspace, PairedComparisonService(
        workspace=workspace, store=SQLiteStore(workspace)
    )


@pytest.mark.parametrize(
    ("selector", "field", "value"),
    [
        (_select("signal"), "run_id", "run"),
        (_select("signal"), "scope", ""),
        (_select("signal"), "benchmark_mode", "product"),
        (_select("signal"), "price_artifact_id", "price"),
        ({"kind": "run", "run_id": "run"}, "column", "pearson_ic"),
        (
            {"kind": "benchmark", "run_id": "run", "benchmark_mode": "product"},
            "artifact_id",
            "",
        ),
    ],
)
def test_foreign_selector_fields_fail_before_source_lookup(
    service: SignalContext, selector: dict[str, str], field: str, value: str
) -> None:
    _, comparison = service
    with pytest.raises(ValidationError, match=field):
        comparison.compare(_select("missing"), {**selector, field: value})


def test_default_selector_dumps_keep_source_specific_failure_identities(
    service: SignalContext,
) -> None:
    _, comparison = service
    signal = SeriesSelection.model_validate(_select("0" * 64))
    run = SeriesSelection(kind="run", run_id="absent", scope="full")
    result = comparison.compare(
        json.loads(signal.model_dump_json()), json.loads(run.model_dump_json())
    )
    assert result["unavailable"]["reason"] == "series_unavailable"
    signal_source, run_source = result["sources"]
    assert signal_source["artifact_id"] == signal.artifact_id
    assert signal_source["column"] == "pearson_ic"
    assert "run_id" not in signal_source and "scope" not in signal_source
    assert run_source["run_id"] == "absent" and run_source["scope"] == "full"
    assert run_source["artifact_id"] is None and "column" not in run_source


def test_candidates_can_differ_when_the_evaluation_is_the_same(
    service: SignalContext,
) -> None:
    workspace, comparison = service
    evaluation = {"horizon": 1, "window": 3, "n_quantiles": 5}
    candidates = [
        {"model_id": "a", "method_name": "fast", "parameters": {"days": 10}},
        {"model_id": "b", "method_name": "slow", "parameters": {"days": 30}},
    ]
    a, b = [
        _publish_series(
            workspace,
            str(i),
            ic=[0.1 * i] * 30,
            spearman=[0.2 * (1 - i)] * 30,
            return_offset=0.04 * i,
            settings={**evaluation, "candidate": candidate},
            dataset_id=f"dataset-{i}",
        )
        for i, candidate in enumerate(candidates)
    ]
    for column, delta in (
        ("pearson_ic", -0.1),
        ("spearman_ic", 0.2),
        ("realized_return", -0.04),
    ):
        result = comparison.compare(_select(a, column), _select(b, column))
        assert result["status"] == "available", result
        assert result["result"]["estimate"] == pytest.approx(delta)
        if column == "realized_return":
            assert all(
                s["cost_basis"] == "saved_forward_return_without_execution_costs"
                for s in result["sources"]
            )
            limitations = " ".join(result["limitations"])
            assert "Standard signal evaluation on a standard dataset" in limitations
            assert "expected basis" in limitations
            assert "custom datasets or artifacts" in limitations
            assert "check with the producer" in limitations
            assert "whether costs are already included" in limitations
        assert not any("recorded costs" in text for text in result["limitations"])
        assert [s["settings"]["candidate"] for s in result["sources"]] == candidates
    for left, right in (
        ("pearson_ic", "spearman_ic"),
        ("pearson_ic", "realized_return"),
    ):
        mixed = comparison.compare(_select(a, left), _select(b, right))
        assert mixed["unavailable"]["reason"] == "incompatible_definitions"
        assert "same column" in mixed["unavailable"]["next_step"]


def test_forward_returns_are_distinct_from_saved_accounts_and_price_benchmarks(
    service: SignalContext,
) -> None:
    from tests.app.test_paired_benchmarks import (
        PRICE,
        PRODUCT,
        RUN,
        _prices,
        _product,
        _register,
    )

    workspace, comparison = service
    store = SQLiteStore(workspace)
    _publish_run(workspace, store, "run", benchmark=_product())
    _register((workspace, store, comparison), _prices())
    signal = _select(
        _publish_series(workspace, "market", ic=[0.2] * 30), "realized_return"
    )
    for source in (RUN, PRODUCT, PRICE):
        for a, b in ((signal, source), (source, signal)):
            result = comparison.compare(a, b)
            assert result["unavailable"]["reason"] == "incompatible_definitions"
            labels = result["unavailable"]["detail"].split()
            assert "saved_forward_market_return" in labels
            assert not any("signal" in label and "_" in label for label in labels)


@pytest.mark.parametrize(
    "reason", ["series_unavailable", "source_qualification_unknown"]
)
def test_saved_benchmark_reason_does_not_trigger_signal_guidance(
    service: SignalContext, reason: str
) -> None:
    from tests.app.test_paired_benchmarks import PRODUCT

    workspace, comparison = service
    _publish_run(
        workspace,
        SQLiteStore(workspace),
        PRODUCT["run_id"],
        benchmark=BenchmarkScope(status="undefined", reason=reason),
    )
    signal = _select(_publish_series(workspace, "valid", ic=[0.2] * 30))
    for a, b in ((PRODUCT, PRODUCT), (PRODUCT, signal), (signal, PRODUCT)):
        result = comparison.compare(a, b)
        failure = result["unavailable"]
        assert failure["reason"] == reason
        assert "saved product benchmark" in failure["detail"]
        assert "evidence" in failure["next_step"]
        assert "EvaluationSeriesStore" not in failure["next_step"]
        assert "producer tag" not in failure["next_step"]
        assert all(s["source_hash"] == "unavailable" for s in result["sources"])


@pytest.mark.parametrize(
    ("column", "change"),
    [
        ("pearson_ic", {"window": 5}),
        ("pearson_ic", {"return_basis": "log"}),
        pytest.param(
            "pearson_ic", {"evaluation": {"version": True}}, id="nested-bool-versus-int"
        ),
        ("pearson_ic", {"horizon": True}),
        ("pearson_ic", {"window": 3.0}),
        ("realized_return", {"horizon": 2}),
    ],
)
def test_evaluation_differences_block_both_orders(
    service: SignalContext, column: str, change: dict[str, Any]
) -> None:
    workspace, comparison = service
    settings = {"horizon": 1, "window": 3, "evaluation": {"version": 1}}
    left = _select(
        _publish_series(workspace, "a", ic=[0.1] * 30, settings=settings), column
    )
    right = _select(
        _publish_series(workspace, "b", ic=[0.1] * 30, settings={**settings, **change}),
        column,
    )
    for a, b in ((left, right), (right, left)):
        assert (
            comparison.compare(a, b)["unavailable"]["reason"]
            == "incompatible_definitions"
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"window": 3},
        {"horizon": 1},
        {"horizon": 0, "window": 3},
        {"horizon": 1, "window": 1},
    ],
)
def test_matching_incomplete_or_invalid_evaluation_is_unusable(
    service: SignalContext, settings: dict[str, Any]
) -> None:
    workspace, comparison = service
    side = _select(
        _publish_series(workspace, "invalid", ic=[0.1] * 30, settings=settings)
    )
    failure = comparison.compare(side, side)["unavailable"]
    assert failure["reason"] == "incompatible_definitions"
    assert "horizon" in failure["next_step"] and "window" in failure["next_step"]


def test_verified_mixed_iso_precision_keeps_the_same_grid(
    service: SignalContext,
) -> None:
    workspace, comparison = service
    times = _timestamps(30)
    times[9] = times[9].replace("+00:00", ".000Z")
    a = _publish_series(workspace, "mixed", ic=[0.3] * 30, timestamps=times)
    b = _publish_series(workspace, "uniform", ic=[0.1] * 30)
    result = comparison.compare(_select(a), _select(b))
    assert result["status"] == "available", result.get("unavailable")
    assert result["alignment"]["overlap"] == 30
    assert result["result"]["estimate"] == pytest.approx(0.2)


def test_cadence_uses_each_original_utc_series(service: SignalContext) -> None:
    workspace, comparison = service

    def signal(name: str, minutes: int, *, gap: bool = False) -> dict[str, str]:
        times = pd.date_range("2024-01-01", periods=60, freq=f"{minutes}min", tz="UTC")
        if gap:
            times = times.delete(7)
        artifact = _publish_series(
            workspace,
            name,
            ic=[0.2] * len(times),
            timestamps=[t.isoformat() for t in times],
        )
        return _select(artifact)

    a = signal("15min", 15)
    regular = comparison.compare(a, a)
    assert (
        regular["status"] == "available"
        and regular["alignment"]["valid_observations"] == 58
    )
    assert regular["alignment"]["cadence_complete"] is False
    assert (
        comparison.compare(a, signal("30min", 30))["unavailable"]["reason"]
        == "frequency_mismatch"
    )
    irregular = signal("irregular", 30, gap=True)
    assert (
        comparison.compare(irregular, irregular)["unavailable"]["reason"]
        == "frequency_unknown"
    )
    hourly = signal("hourly", 60)
    # The missing 03:30 UTC leaves all 30 whole hours in the intersection.
    for first, second in ((hourly, irregular), (irregular, hourly)):
        for result in (
            comparison.compare(first, second, mode="descriptive"),
            comparison.compare(first, second, mode="inferential"),
        ):
            assert result["status"] == "unavailable"
            assert result["unavailable"]["reason"] == "frequency_unknown"


@pytest.mark.parametrize("missing_ic", [False, True], ids=["grid-only", "grid-and-gap"])
def test_four_hour_signal_grid_cannot_be_fixed_by_switching_columns(
    service: SignalContext, missing_ic: bool
) -> None:
    workspace, comparison = service
    grid = pd.date_range("2024-01-01", periods=60, freq="4h", tz="UTC")
    times = [t.isoformat() for t in grid]
    ic: list[float | None] = [0.2] * 60
    left = _select(_publish_series(workspace, "4h-a", ic=ic, timestamps=times))
    if missing_ic:
        ic[11] = None
    right = _select(_publish_series(workspace, "4h-b", ic=ic, timestamps=times))
    assert left["artifact_id"] != right["artifact_id"]
    descriptive = comparison.compare(left, right, mode="descriptive")
    assert descriptive["status"] == "available"
    inferential = comparison.compare(left, right, mode="inferential")
    assert inferential["status"] == "unavailable"
    assert inferential["unavailable"]["reason"] == "cadence_gap_unsupported"
    alignment = inferential["alignment"]
    assert alignment["cadence_complete"] is False
    assert alignment["excluded_counts"].get("interior_gap:b", 0) == int(missing_ic)
    guidance = inferential["unavailable"]["next_step"]
    assert "alignment.cadence_complete" in guidance
    assert "UTC hourly or daily" in guidance
    assert "changing columns cannot fix the grid" in guidance
    assert "same eligible column" not in guidance
    assert 'mode="descriptive"' in guidance


def test_partially_overlapping_daily_signals_use_shared_utc_dates(
    service: SignalContext,
) -> None:
    workspace, comparison = service
    a = _select(_publish_series(workspace, "a", ic=[i / 100 for i in range(30)]))
    ic_b: list[float | None] = [i / 100 for i in range(31)]
    ic_b[12] = None
    b = _select(
        _publish_series(workspace, "b", ic=ic_b, timestamps=_timestamps(31, start=2))
    )

    descriptive = comparison.compare(a, b, mode="descriptive")
    assert descriptive["status"] == "available"
    alignment = descriptive["alignment"]
    assert alignment["common_period"] == {
        "start": "2024-01-02T00:00:00+00:00",
        "end": "2024-01-30T00:00:00+00:00",
    }
    assert alignment["original_lengths"] == {"a": 30, "b": 31}
    assert alignment["overlap"] == 29
    assert alignment["cadence_complete"] is True
    assert alignment["excluded_counts"] == {
        "not_in_b:b": 1,
        "not_in_a:a": 2,
        "warmup:a": 1,
        "warmup:b": 2,
        "interior_gap:b": 1,
    }
    assert alignment["valid_observations"] == 26
    assert descriptive["result"]["estimate"] == pytest.approx(0.01)
    inferential = comparison.compare(a, b, mode="inferential")
    assert inferential["status"] == "unavailable"
    assert inferential["unavailable"]["reason"] == "cadence_gap_unsupported"
    guidance = inferential["unavailable"]["next_step"]
    assert "alignment.excluded_counts" in guidance
    assert "no missing values after warm-up" in guidance
    assert "signal artifacts" in guidance and "same eligible column" in guidance
    assert "switch both sides to the same eligible column" in guidance


def test_warmup_and_holdout_are_read_from_the_saved_pair(
    service: SignalContext,
) -> None:
    workspace, comparison = service
    a = _publish_series(workspace, "a", ic=[0.1] * 30)
    ic: list[float | None] = [0.2] * 30
    ic[15] = None
    b = _publish_series(
        workspace, "b", ic=ic, holdout=True, producer_source="caller_array"
    )
    response = PairedComparisonResponse.model_validate(
        comparison.compare(_select(a), _select(b))
    )
    assert (
        response.status == "available" and response.alignment.valid_observations == 27
    )
    assert response.alignment.overlap == 30
    assert response.alignment.excluded_counts is not None
    assert (
        response.alignment.excluded_counts["warmup:a"]
        == response.alignment.excluded_counts["warmup:b"]
        == 2
    )
    assert [s.holdout_relationship for s in response.sources] == [
        "not_applicable",
        "different_dataset",
    ]
    assert response.claim_scope == "in_sample_or_unknown"
    only_missing_row: list[float | None] = [None] * 30
    only_missing_row[15] = 0.3
    disjoint = _publish_series(workspace, "disjoint", ic=only_missing_row)
    reason = comparison.compare(_select(b), _select(disjoint))["unavailable"]
    assert reason["reason"] == "no_valid_observations"
    guidance = reason["next_step"]
    assert "saved signal evaluations" in guidance
    assert "same eligible column on both sides" in guidance
    assert "paired finite observations" in guidance and "shared timestamps" in guidance


@pytest.mark.parametrize("producer", ["", "unknown"])
def test_unqualified_producer_allows_only_descriptive_results(
    service: SignalContext, producer: str
) -> None:
    workspace, comparison = service
    a = _select(
        _publish_series(workspace, "ok", ic=[0.2] * 30, producer_source="caller_array")
    )
    b = _select(
        _publish_series(
            workspace, "unqualified", ic=[0.1] * 30, producer_source=producer
        )
    )
    qualified = comparison.compare(a, a, mode="inferential")
    assert qualified["status"] == "available"
    assert qualified["claim_scope"] == "in_sample_or_unknown"
    descriptive = comparison.compare(a, b)
    assert (
        descriptive["status"] == "available"
        and descriptive["sources"][1]["producer_source"] == producer
    )
    for left, right in ((a, b), (b, a)):
        failure = comparison.compare(left, right, mode="inferential")["unavailable"]
        assert failure["reason"] == "source_qualification_unknown"
        assert "declared producer tag" in failure["next_step"]


@pytest.mark.parametrize(
    ("alteration", "detail"),
    [
        ("missing-producer", "producer_source"),
        ("invalid-producer", "producer_source"),
        ("altered-settings", "manifest identity"),
        ("decoder-recursion", "JSON decoder recursion"),
        ("substituted-parquet", "content hash"),
        ("missing-required-column", "availability_reason"),
        ("missing-required-column", "pearson_availability_reason"),
        ("missing-required-column", "spearman_availability_reason"),
        ("missing-parquet", "incomplete"),
    ],
)
def test_unverifiable_bundles_are_unavailable_in_both_modes(
    service: SignalContext,
    alteration: str,
    detail: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, comparison = service
    side = _select(_publish_series(workspace, "saved", ic=[0.1] * 30))
    store = EvaluationSeriesStore(workspace.ml_evaluation_series)
    path = store.path_for(side["artifact_id"])
    manifest_path = path / "manifest.json"
    if alteration in {"missing-producer", "invalid-producer", "altered-settings"}:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if alteration == "missing-producer":
            del manifest["producer_source"]
        elif alteration == "invalid-producer":
            manifest["producer_source"] = 7
        else:
            manifest["settings"]["horizon"] = 9
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    elif alteration == "decoder-recursion":
        saved_manifest = manifest_path.read_text(encoding="utf-8")
        error: RuntimeError = RecursionError(detail)

        def decode(text: str) -> object:
            if text == saved_manifest:
                raise error
            return json.loads(text)

        monkeypatch.setattr(evaluation_series, "json", SimpleNamespace(loads=decode))
    elif alteration == "substituted-parquet":
        other = _publish_series(workspace, "other", ic=[0.8] * 30)
        (path / "series.parquet").write_bytes(
            (store.path_for(other) / "series.parquet").read_bytes()
        )
    elif alteration == "missing-required-column":
        saved = store.load(side["artifact_id"])
        frame = saved.frame.drop(columns=[detail])
        raw = frame_bytes(frame)
        manifest = saved.manifest.model_dump()
        manifest.update(
            columns=tuple(frame.columns), content_hash=hashlib.sha256(raw).hexdigest()
        )
        manifest["artifact_id"] = compute_artifact_id(manifest)
        path = store.path_for(manifest["artifact_id"])
        path.mkdir()
        (path / "series.parquet").write_bytes(raw)
        (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        side = _select(manifest["artifact_id"], "realized_return")
    else:
        (path / "series.parquet").unlink()
    for result in (
        comparison.compare(side, side),
        comparison.compare(side, side, mode="inferential"),
    ):
        assert result["status"] == "unavailable" and result["result"] is None
        assert result["unavailable"]["reason"] == "series_unavailable"
        assert detail in result["unavailable"]["detail"]
        next_step = result["unavailable"]["next_step"]
        assert "EvaluationSeriesStore(workspace.ml_evaluation_series)" in next_step
        assert "store.load(artifact_id)" in next_step
        assert "docs/paired_comparison.md#比較已保存的-ml-訊號" in next_step
        assert "docs/paired_comparison.md#核驗與復原訊號來源" in next_step
        assert "version is unconfirmed" in next_step
        assert "original series_artifact_id" in next_step
        assert "independent evidence" in next_step
        if alteration == "missing-required-column":
            assert "original signal_evaluation lacks any required column" in next_step
            assert "select another verified evaluation" in next_step
        assert result["qualification"]["both_snapshots_verified"] is False
        assert result["claim_scope"] == "in_sample_or_unknown"
        response = PairedComparisonResponse.model_validate(result)
        assert [(s.artifact_id, s.column, s.source_hash) for s in response.sources] == [
            (side["artifact_id"], side["column"], "unavailable"),
            (side["artifact_id"], side["column"], "unavailable"),
        ]
    if alteration == "decoder-recursion":
        error = RuntimeError("unexpected decoder failure")
        with pytest.raises(RuntimeError, match="unexpected decoder failure"):
            comparison.compare(side, side)


def test_all_missing_pearson_does_not_block_saved_spearman(
    service: SignalContext,
) -> None:
    workspace, comparison = service
    artifact = _publish_series(
        workspace, "partial", ic=[None] * 30, spearman=[0.4] * 30
    )
    other = _publish_series(workspace, "reference", ic=[0.1] * 30)
    saved = EvaluationSeriesStore(workspace.ml_evaluation_series).load(artifact)
    pearson = saved.frame["pearson_ic"]
    assert pearson.isna().all()
    assert not pd.api.types.is_numeric_dtype(pearson.dtype)

    failure = comparison.compare(_select(artifact), _select(other))["unavailable"]
    assert failure["reason"] == "series_unavailable"
    assert "column pearson_ic has no real numeric dtype" in failure["detail"]
    result = comparison.compare(
        _select(artifact, "spearman_ic"), _select(other, "spearman_ic")
    )
    assert result["status"] == "available"
    assert result["result"]["estimate"] == pytest.approx(0.3)


def test_only_saved_numeric_columns_can_be_compared(service: SignalContext) -> None:
    description = SeriesSelection.model_json_schema()["$defs"]["ComparisonColumn"][
        "description"
    ]
    assert "Standard signal evaluation on a standard dataset" in description
    assert "pre-cost forward market return" in description
    assert "without auditing" in description
    assert "custom datasets or artifacts" in description
    assert "check the producer's cost basis" in description
    workspace, comparison = service
    artifact = _publish_series(workspace, "bool", ic=[0.1] * 30, boolean_returns=True)
    side = _select(artifact, "realized_return")
    result = comparison.compare(side, side)
    assert result["unavailable"]["reason"] == "series_unavailable"
    assert "numeric dtype" in result["unavailable"]["detail"]
    guidance = result["unavailable"]["next_step"]
    assert "eligible signal column saved on both sides" in guidance
    assert "change artifacts" in guidance

    fold = build_fold_series(
        [
            {
                "fold": 0,
                "source_row": 1,
                "train_start_row": 0,
                "train_end_row": 0,
                "eval_start_row": 1,
                "eval_end_row": 1,
                "timestamp": "2024-01-01",
                "forward_return": 0.3,
            }
        ]
    )
    bundle = build_bundle(
        fold,
        kind="fold_validation",
        evaluation_id="fold",
        dataset_id="dataset",
        dataset_hash="hash",
        settings={"horizon": 1, "window": 3},
        method_family="model",
        producer_source="saved_model",
        created_at="2024-02-01T00:00:00+00:00",
    )
    fold_id = EvaluationSeriesStore(workspace.ml_evaluation_series).save(bundle)
    selected = _select(fold_id, "realized_return")
    rejected = comparison.compare(selected, selected)
    assert (
        rejected["unavailable"]["reason"] == "series_unavailable"
        and "column realized_return is not saved" in rejected["unavailable"]["detail"]
    )
    guidance = rejected["unavailable"]["next_step"]
    assert "forward_return, not realized_return" in guidance
    assert "store.rows_page(artifact_id, offset=...)" in guidance
    assert "store.export(artifact_id)" in guidance
    assert "not a signal comparison" in guidance
    with pytest.raises(ValidationError):
        SeriesSelection.model_validate(_select(fold_id, "forward_return"))
    for missing in ({"artifact_id": fold_id}, {"column": "pearson_ic"}):
        with pytest.raises(ValidationError):
            SeriesSelection.model_validate({"kind": "signal", **missing})


@pytest.mark.parametrize(
    "missing_parquet", [False, True], ids=["complete", "incomplete"]
)
def test_signal_guidance_in_restored_workspace(
    tmp_path: Path, missing_parquet: bool
) -> None:
    original = WorkspacePaths(tmp_path / "original")
    restored = WorkspacePaths(tmp_path / "restored")
    source = EvaluationSeriesStore(original.ml_evaluation_series)
    store = EvaluationSeriesStore(restored.ml_evaluation_series)
    settings = {"horizon": 1, "window": 3, "candidate": "x" * 5000}
    a = _publish_series(original, "large", ic=[0.3] * 30, settings=settings)
    b = _publish_series(
        original, "small", ic=[0.1] * 30, settings={**settings, "candidate": "small"}
    )
    for artifact_id in (a, b):
        source.path_for(artifact_id).rename(store.path_for(artifact_id))
    comparison = PairedComparisonService(
        workspace=restored, store=SQLiteStore(restored)
    )
    if missing_parquet:
        (store.path_for(a) / "series.parquet").unlink()
    result = comparison.compare(_select(a), _select(b))
    if missing_parquet:
        failure = result["unavailable"]
        assert failure["reason"] == "series_unavailable"
        assert "incomplete" in failure["detail"]
        guidance = failure["next_step"]
        assert "read access" in guidance
        assert "manifest.json" in guidance and "series.parquet" in guidance
        assert "Only for a missing or damaged copy" in guidance
        assert "trusted, complete original with the same ID" in guidance
        assert "store.path_for(artifact_id)" in guidance
    else:
        assert result["status"] == "available"
        assert result["result"]["estimate"] == pytest.approx(0.2)
        assert result["claim_scope"] == "in_sample_or_unknown"
        reference = result["sources"][0]
        assert reference["metadata_status"] == "referenced"
        assert reference["artifact_id"] == a
        assert store.load(reference["artifact_id"]).manifest.settings == settings
        guidance = reference["next_step"]
    assert "workspace used for this comparison" in guidance


def test_large_signal_identity_at_the_utf8_boundary(
    service: SignalContext,
) -> None:
    workspace, comparison = service

    def select(candidate: str, *, producer: str = "saved_evaluation") -> dict[str, str]:
        artifact = _publish_series(
            workspace,
            "boundary",
            ic=[0.3] * 30,
            settings={"horizon": 1, "window": 3, "candidate": candidate},
            producer_source=producer,
        )
        return _select(artifact)

    small = select("")
    baseline = comparison.compare(small, small, mode="inferential")
    side = baseline["sources"][0]
    size = len(json.dumps(side, ensure_ascii=False, separators=(",", ":")).encode())
    remaining = 4096 - size
    assert remaining > 0
    candidate = "價" * (remaining // 3) + "x" * (remaining % 3)
    exact = select(candidate)
    over = select(candidate + "!")
    response = comparison.compare(exact, over, mode="inferential")
    PairedComparisonResponse.model_validate(response)
    assert response["result"] == baseline["result"]
    assert response["qualification"] == baseline["qualification"]
    assert response["claim_scope"] == baseline["claim_scope"]
    left, right = response["sources"]
    assert left["settings"]["candidate"] == candidate
    assert right["metadata_status"] == "referenced"
    assert right["metadata_utf8_bytes"] == 4097
    guidance = right["next_step"]
    assert "fold" not in guidance.lower()
    assert "EvaluationSeriesStore(workspace.ml_evaluation_series)" in guidance
    assert "store.load(artifact_id)" in guidance
    assert "bundle.manifest.settings" in guidance
    assert "bundle.manifest.producer_source" in guidance
    assert "settings" not in right
    assert right["artifact_id"] == over["artifact_id"]
    assert right["producer_source"] == "saved_evaluation"
    store = EvaluationSeriesStore(workspace.ml_evaluation_series)
    bundle = store.load(right["artifact_id"])
    assert right["manifest_row_count"] == len(bundle.frame)
    parquet = store.path_for(right["artifact_id"]) / "series.parquet"
    assert right["source_hash"] == hashlib.sha256(parquet.read_bytes()).hexdigest()
    assert bundle.manifest.settings["candidate"] == candidate + "!"
    long_tag = "源" * 43  # 129 UTF-8 bytes
    tagged = select(candidate, producer=long_tag)
    result = comparison.compare(small, tagged, mode="inferential")
    assert result["status"] == "available"
    reference = result["sources"][1]
    assert reference["metadata_status"] == "referenced"
    assert reference["producer_source"] is None
    assert reference["producer_tag_allows_inference"] is True
    assert store.load(reference["artifact_id"]).manifest.producer_source == long_tag
    other = _publish_series(
        workspace,
        "different-evaluation",
        ic=[0.3] * 30,
        settings={"horizon": 1, "window": 3, "evaluation_method": candidate + "!"},
    )
    unavailable = comparison.compare(over, {**over, "artifact_id": other})
    assert unavailable["unavailable"]["reason"] == "incompatible_definitions"
    assert all(s["metadata_status"] == "referenced" for s in unavailable["sources"])
