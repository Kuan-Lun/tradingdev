"""Application contract for paired comparison of saved series."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING, Any

import pytest
from tests.strategy_fixtures import GENERATED_PROGRAM

from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths, sha256_text
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.paired_comparison import (
    MAX_EXCLUDED_IN_RESPONSE,
    MAX_MISSING_IN_RESPONSE,
    PairedComparisonResponse,
    SeriesSelection,
)
from tradingdev.app.paired_comparison_service import (
    RAW_PRICE_ARTIFACT_TYPE,
    PairedComparisonError,
    PairedComparisonService,
)
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.ml.evaluation.series import build_bundle, build_signal_series
from tradingdev.domain.performance.artifacts import (
    BenchmarkCoverage,
    BenchmarkDefinitionSnapshot,
    BenchmarkScope,
    PerformanceScope,
    ScopeObservations,
    build_artifacts,
)
from tradingdev.domain.strategies.execution import StrategyExecution

if TYPE_CHECKING:
    from collections.abc import Sequence

FIRST = "2024-01-01T00:00:00+00:00"


def _timestamps(count: int, *, start: int = 1, skip: int | None = None) -> list[str]:
    import pandas as pd

    first = pd.Timestamp("2024-01-01", tz="UTC")
    return [
        (first + pd.Timedelta(days=day)).isoformat()
        for day in range(start - 1, start - 1 + count)
        if day + 1 != skip
    ]


def _settings(**changes: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "frequency": "1d",
        "periods_per_year": 365.0,
        "risk_free_rate": 0.0,
        "return_std_ddof": 1,
        "terminal_close_policy": "saved_as_executed",
        "trade_scope": "closed",
        "calendar_timezone": "UTC",
    }
    values.update(changes)
    return values


def _publish_run(
    workspace: WorkspacePaths,
    store: SQLiteStore,
    run_id: str,
    *,
    returns: Sequence[float | None] | None = None,
    equity: list[float | None] | None = None,
    timestamps: list[str] | None = None,
    mode: str = "signal",
    settings: dict[str, Any] | None = None,
    scopes: list[str] | None = None,
    benchmark: BenchmarkScope | None = None,
) -> None:
    timestamps = _timestamps(30) if timestamps is None else timestamps
    if equity is None:
        equity = [1000.0 + index for index in range(len(timestamps))]
        if returns is None:
            returns = [0.01] * len(timestamps)
    config: dict[str, Any] = {
        "strategy": {"id": "fixture", "parameters": {"fast": 12}},
        "backtest": {
            "symbol": "BTC/USDT",
            "timeframe": "1d",
            "start_date": "2024-01-01",
            "end_date": "2024-03-01",
            "mode": mode,
            "init_cash": None if mode == "volume" else 1000.0,
            "periods_per_year": 365.0,
            "risk_free_rate": 0.0,
        },
    }
    manifest = ExecutionManifest.create(
        kind="backtest",
        config=config,
        strategy_execution=StrategyExecution(
            kind="generated", program=GENERATED_PROGRAM, constructor_kwargs={"fast": 12}
        ),
    )
    store.create_run(
        run_id=run_id,
        job_id=run_id,
        strategy_id="fixture",
        artifact_dir=workspace.runs / run_id,
        metrics={"total_pnl": 1.0},
        manifest_hash=manifest.manifest_hash,
        dataset_id="dataset-a",
    )
    ExecutionManifestStore(workspace).publish(run_id, manifest)
    scope_names = ["full"] if scopes is None else scopes
    performance: dict[str, PerformanceScope] = {}
    observations: dict[str, ScopeObservations] = {}
    for name in scope_names:
        performance[name] = PerformanceScope.model_validate(
            {
                "mode": mode,
                "values": {"total_pnl": 1.0},
                "parameters": {"fast": 12},
                "metadata": {"settings": settings or _settings()},
            }
        )
        observations[name] = ScopeObservations(
            init_cash=None if mode == "volume" else 1000.0,
            equity_curve=equity,
            returns=None if returns is None else list(returns),
            timestamps=timestamps,
            trades=[],
        )
    artifacts = build_artifacts(
        run_id,
        manifest.manifest_hash,
        scope_names[0],
        performance,
        observations,
        benchmarks={"full": benchmark} if benchmark is not None else None,
    )
    PerformanceStore(workspace, store).publish(artifacts)


def _publish_series(
    workspace: WorkspacePaths,
    artifact_id_name: str,
    *,
    ic: list[float | None],
    timestamps: list[str] | None = None,
    settings: dict[str, Any] | None = None,
    holdout: bool = False,
    boolean_returns: bool = False,
    producer_source: str = "saved_evaluation",
) -> str:
    length = len(ic)
    frame = build_signal_series(
        [float(index % 5) for index in range(length)],
        [0.01 * (index % 3 + 1) for index in range(length)],
        _timestamps(length) if timestamps is None else timestamps,
        window=3,
        # The builder accepts null IC values at runtime; its annotation is too narrow.
        pearson_ic=ic,  # type: ignore[arg-type]
        spearman_ic=ic,  # type: ignore[arg-type]
    )
    if boolean_returns:
        frame["realized_return"] = True
    bundle = build_bundle(
        frame,
        kind="signal_evaluation",
        evaluation_id=f"eval-{artifact_id_name}",
        dataset_id="dataset-a",
        dataset_hash="hash-a",
        settings=settings or {"horizon": 1, "window": 3, "n_quantiles": 5},
        method_family="rule",
        producer_source=producer_source,
        signal_fingerprint=f"fingerprint-{artifact_id_name}",
        entry_id=f"entry-{artifact_id_name}",
        training_dataset_id="dataset-train" if holdout else "dataset-a",
        training_status="fitted" if holdout else "no_fitting",
        created_at="2024-02-01T00:00:00+00:00",
    )
    return EvaluationSeriesStore(workspace.ml_evaluation_series).save(bundle)


@pytest.fixture
def service(
    tmp_path: Path,
) -> tuple[WorkspacePaths, SQLiteStore, PairedComparisonService]:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    return (
        workspace,
        store,
        PairedComparisonService(workspace=workspace, store=store),
    )


def test_two_runs_use_one_shared_index_and_reported_direction(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    a_returns = [0.01] * 30
    b_returns = [0.02 + (0.001 if index % 2 == 0 else -0.001) for index in range(30)]
    _publish_run(workspace, store, "run-a", returns=a_returns)
    _publish_run(
        workspace,
        store,
        "run-b",
        returns=b_returns,
        timestamps=_timestamps(30, start=2),
    )
    registry = store.list_artifacts()
    stored = {
        path: path.read_bytes() for path in workspace.runs.rglob("*") if path.is_file()
    }
    payload = comparison.compare(
        SeriesSelection(kind="run", run_id="run-a", scope="full"),
        SeriesSelection(kind="run", run_id="run-b", scope="full"),
    )
    assert store.list_artifacts() == registry
    assert {
        path: path.read_bytes() for path in workspace.runs.rglob("*") if path.is_file()
    } == stored
    response = PairedComparisonResponse.model_validate(payload)
    assert response.status == "available"
    assert response.result is not None
    # Hand-computed on the 29 shared dates: b keeps 15 positive and 14
    # negative offsets, so mean(b) = 0.02 + 0.001/29 and a - b is its negative.
    assert response.result.estimate == pytest.approx(-0.01 - 0.001 / 29, abs=1e-12)
    assert response.result.lower <= response.result.estimate <= response.result.upper
    assert response.statistic == "mean"
    assert response.difference_direction == "a_minus_b"
    assert response.result.seed == 20261127
    assert response.alignment.overlap == 29
    assert response.alignment.valid_observations == 29
    assert response.alignment.excluded_counts["not_in_a:a"] == 1
    assert response.alignment.excluded_counts["not_in_b:b"] == 1
    assert {source.cost_basis for source in response.sources} == {
        "saved_execution_with_costs"
    }
    assert response.sources[0].source_hash != response.sources[1].source_hash


def test_alignment_summary_bounds_samples_and_retains_full_counts(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    timestamps = _timestamps(70)
    _publish_run(workspace, store, "daily", timestamps=timestamps)
    _publish_run(workspace, store, "gaps", timestamps=timestamps[::2])
    result = comparison.compare(
        {"kind": "run", "run_id": "daily"},
        {"kind": "run", "run_id": "gaps"},
        reps=100,
    )
    assert result["status"] == "available"
    audit = result["alignment"]
    assert audit["valid_observations"] == 35
    assert audit["excluded_counts"] == {"not_in_b:b": 35}
    assert audit["missing_timestamps_count"] == 34
    omitted = timestamps[1::2]
    assert [row["timestamp"] for row in audit["excluded_sample"]] == omitted[
        :MAX_EXCLUDED_IN_RESPONSE
    ]
    assert audit["missing_timestamps_sample"] == omitted[:MAX_MISSING_IN_RESPONSE]


def test_two_days_are_insufficient_without_padding(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(
        workspace,
        store,
        "run-a",
        returns=[0.01, 0.02, 0.03],
        timestamps=_timestamps(3),
    )
    _publish_run(
        workspace,
        store,
        "run-b",
        returns=[0.04, 0.05, 0.06],
        timestamps=_timestamps(3, start=2),
    )
    payload = comparison.compare(
        {"kind": "run", "run_id": "run-a"},
        {"kind": "run", "run_id": "run-b"},
    )
    assert payload["status"] == "unavailable"
    assert payload["unavailable"]["reason"] == "insufficient_observations"
    assert payload["alignment"]["original_lengths"] == {"a": 3, "b": 3}
    assert payload["alignment"]["overlap"] == 2
    assert payload["alignment"]["valid_observations"] == 2
    assert payload["result"] is None


def test_no_common_dates_has_its_own_reason(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(
        workspace, store, "run-a", returns=[0.01] * 30, timestamps=_timestamps(30)
    )
    _publish_run(
        workspace,
        store,
        "run-b",
        returns=[0.02] * 30,
        timestamps=_timestamps(30, start=40),
    )
    payload = comparison.compare(
        {"kind": "run", "run_id": "run-a"},
        {"kind": "run", "run_id": "run-b"},
    )
    assert payload["unavailable"]["reason"] == "no_common_timestamps"


def test_two_scopes_of_one_run_are_distinct_sources(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(
        workspace,
        store,
        "run-a",
        returns=[0.01] * 30,
        scopes=["train", "test"],
        settings=_settings(),
    )
    payload = comparison.compare(
        {"kind": "run", "run_id": "run-a", "scope": "train"},
        {"kind": "run", "run_id": "run-a", "scope": "test"},
    )
    assert payload["status"] == "available"
    assert [source["scope"] for source in payload["sources"]] == ["train", "test"]
    assert payload["sources"][0]["source_hash"] != payload["sources"][1]["source_hash"]


def test_incompatible_settings_and_frequency_are_refused(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    _publish_run(
        workspace,
        store,
        "run-b",
        returns=[0.02] * 30,
        settings=_settings(frequency="1h"),
    )
    _publish_run(
        workspace,
        store,
        "run-c",
        returns=[0.02] * 30,
        settings=_settings(risk_free_rate=0.01),
    )
    assert (
        comparison.compare(
            {"kind": "run", "run_id": "run-a"},
            {"kind": "run", "run_id": "run-b"},
        )["unavailable"]["reason"]
        == "frequency_mismatch"
    )
    assert (
        comparison.compare(
            {"kind": "run", "run_id": "run-a"},
            {"kind": "run", "run_id": "run-c"},
        )["unavailable"]["reason"]
        == "incompatible_definitions"
    )


def test_corrupted_snapshot_is_unavailable_not_recomputed(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    _publish_run(workspace, store, "run-b", returns=[0.02] * 30)
    target = next((workspace.runs / "run-b").glob("performance*.json"))
    target.write_text("{", encoding="utf-8")
    payload = comparison.compare(
        {"kind": "run", "run_id": "run-a"},
        {"kind": "run", "run_id": "run-b"},
    )
    assert payload["status"] == "unavailable"
    assert len(payload["sources"]) == 2
    assert all(source["source_hash"] == "unavailable" for source in payload["sources"])
    PairedComparisonResponse.model_validate(payload)


def test_volume_mode_and_zero_cost_benchmark_are_explicitly_unavailable(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    _publish_run(workspace, store, "volume", returns=None, mode="volume")
    volume = comparison.compare(
        {"kind": "run", "run_id": "volume"},
        {"kind": "run", "run_id": "run-a"},
    )
    assert volume["unavailable"]["reason"] == "not_applicable"
    zero = comparison.compare(
        {"kind": "run", "run_id": "run-a"},
        {
            "kind": "benchmark",
            "run_id": "run-a",
            "benchmark_mode": "zero_cost",
            "price_artifact_id": "missing",
        },
    )
    assert zero["unavailable"]["reason"] == "zero_cost_prices_unavailable"


@pytest.fixture
def saved_product_benchmark() -> BenchmarkScope:
    return BenchmarkScope(
        status="available",
        definition=BenchmarkDefinitionSnapshot(
            id="saved-product",
            asset_class="crypto",
            symbol="BTC/USDT",
            label="product benchmark",
            weighting="equal",
            rationale="saved by producer",
        ),
        capital_basis="run_init_cash",
        init_cash=1000.0,
        metadata={"settings": _settings()},
        fees=0.0006,
        slippage=0.0005,
        coverage=BenchmarkCoverage(
            scope_bars=30, aligned_bars=30, missing_bars=0, complete=True
        ),
        timestamps=_timestamps(30),
        equity_curve=[1000.0 + index for index in range(30)],
        returns=[0.02 + (0.001 if index % 2 else -0.001) for index in range(30)],
    )


def test_volume_product_benchmark_keeps_its_normalized_capital_basis(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
) -> None:
    workspace, store, comparison = service
    benchmark = saved_product_benchmark.model_copy(
        update={
            "capital_basis": "normalized_unit",
            "init_cash": 1.0,
            "equity_curve": [1.0 + index / 1000 for index in range(30)],
            "returns": None,
        }
    )
    for run_id in ("volume-a", "volume-b"):
        _publish_run(workspace, store, run_id, mode="volume", benchmark=benchmark)
    payload = comparison.compare(
        {"kind": "benchmark", "run_id": "volume-a", "benchmark_mode": "product"},
        {"kind": "benchmark", "run_id": "volume-b", "benchmark_mode": "product"},
    )
    assert payload["status"] == "available"
    assert [side["settings"]["init_cash"] for side in payload["sources"]] == [1.0, 1.0]
    assert [side["capital_basis"] for side in payload["sources"]] == [
        "normalized_unit",
        "normalized_unit",
    ]


def test_named_scopes_do_not_fall_back_to_the_saved_default(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", benchmark=saved_product_benchmark)
    for source in (
        {"kind": "run", "run_id": "run-a"},
        {"kind": "benchmark", "run_id": "run-a", "benchmark_mode": "product"},
    ):
        default = comparison.compare({**source, "scope": None}, source, reps=100)
        assert default["status"] == "available"
        assert [side["scope"] for side in default["sources"]] == ["full", "full"]
        empty = comparison.compare({**source, "scope": ""}, source, reps=100)
        assert empty["unavailable"]["reason"] == "unknown_history_scope"


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"init_cash": 2000.0}, "incompatible_definitions"),
        (
            {"metadata": {"settings": _settings(risk_free_rate=0.06)}},
            "incompatible_definitions",
        ),
        ({"metadata": {"settings": _settings(frequency="1h")}}, "frequency_mismatch"),
        ({"metadata": {}}, "frequency_unknown"),
    ],
)
def test_product_benchmark_uses_its_own_frozen_settings(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
    updates: dict[str, Any],
    reason: str,
) -> None:
    workspace, store, comparison = service
    for name, benchmark in (
        ("a", saved_product_benchmark),
        ("b", saved_product_benchmark.model_copy(update=updates)),
    ):
        _publish_run(workspace, store, name, benchmark=benchmark)
    right = {"kind": "benchmark", "benchmark_mode": "product", "run_id": "b"}
    for left in ({"kind": "run", "run_id": "a"}, {**right, "run_id": "a"}):
        result = comparison.compare(left, right, reps=100)
        assert result["unavailable"]["reason"] == reason
        assert result["sources"][0]["settings"]["init_cash"] == 1000
        assert result["sources"][1]["settings"]["init_cash"] == updates.get(
            "init_cash", 1000.0
        )
        assert result["sources"][1]["settings"].get("frequency") == updates.get(
            "metadata", {"settings": _settings()}
        ).get("settings", {}).get("frequency")


def test_saved_run_and_benchmark_accept_mixed_iso_dates(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
) -> None:
    workspace, store, comparison = service
    times = _timestamps(30)
    times[0] = "2024-01-01"
    times[1] = "2024-01-02T08:00:00+08:00"
    _publish_run(
        workspace,
        store,
        "mixed-dates",
        timestamps=times,
        benchmark=saved_product_benchmark.model_copy(update={"timestamps": times}),
    )
    payload = comparison.compare(
        {"kind": "run", "run_id": "mixed-dates"},
        {"kind": "benchmark", "run_id": "mixed-dates", "benchmark_mode": "product"},
    )
    assert payload["status"] == "available"
    assert payload["alignment"]["valid_observations"] == 30
    assert payload["result"]["estimate"] == pytest.approx(-0.01)


@pytest.mark.parametrize("relative", ["now", "today"])
def test_saved_run_and_product_refuse_clock_relative_observations(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
    relative: str,
) -> None:
    workspace, store, comparison = service
    timestamps = [*_timestamps(29), relative]
    _publish_run(
        workspace,
        store,
        "relative",
        timestamps=timestamps,
        benchmark=saved_product_benchmark.model_copy(update={"timestamps": timestamps}),
    )
    for source in (
        {"kind": "run", "run_id": "relative"},
        {"kind": "benchmark", "run_id": "relative", "benchmark_mode": "product"},
    ):
        payload = comparison.compare(source, source, reps=100)
        assert payload["status"] == "unavailable"
        assert payload["unavailable"]["reason"] == "timestamps_unavailable"
        assert payload["result"] is None


def test_saved_product_benchmark_binds_its_costs_and_observations(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    monkeypatch: pytest.MonkeyPatch,
    saved_product_benchmark: BenchmarkScope,
) -> None:
    workspace, store, comparison = service
    benchmark = saved_product_benchmark
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30, benchmark=benchmark)
    run = {"kind": "run", "run_id": "run-a"}
    product = {"kind": "benchmark", "run_id": "run-a", "benchmark_mode": "product"}
    payload = comparison.compare(run, product)
    assert payload["status"] == "available"
    assert payload["sources"][0]["capital_basis"] == "account_equity"
    assert payload["sources"][1]["capital_basis"] == "run_init_cash"
    assert payload["sources"][1]["cost_basis"] == "saved_product_benchmark_with_costs"
    assert payload["sources"][1]["benchmark_definition"] == "saved-product"
    assert "0.0006" in payload["sources"][1]["benchmark_costs"]
    assert payload["result"]["estimate"] == pytest.approx(-0.01, abs=1e-12)

    # Keep the run and all other verified data identical across both reads.
    loaded = comparison._history.load_run("run-a")
    changed_benchmark = benchmark.model_copy(update={"returns": [0.03] * 30})
    changed_performance = loaded.performance.model_copy(
        update={"benchmarks": {"full": changed_benchmark}}
    )
    monkeypatch.setattr(
        comparison._history,
        "load_run",
        lambda _: replace(loaded, performance=changed_performance),
    )
    updated = comparison.compare(run, product)
    assert updated["result"]["estimate"] == pytest.approx(-0.02)
    assert updated["sources"][0]["source_hash"] == payload["sources"][0]["source_hash"]
    assert updated["sources"][1]["source_hash"] != payload["sources"][1]["source_hash"]


def test_run_rejects_unordered_equity_even_with_a_matching_file_hash(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a")
    path = workspace.runs / "run-a" / "observations.json"
    bundle = json.loads(path.read_bytes())
    scope = bundle["scopes"]["full"]
    scope["returns"] = None
    scope["timestamps"].reverse()
    scope["equity_curve"].reverse()
    content = json.dumps(bundle).encode("utf-8")
    path.write_bytes(content)
    with store.connection() as connection:
        updated = connection.execute(
            "update artifacts set sha256 = ? where artifact_id = ?",
            (hashlib.sha256(content).hexdigest(), "run-a:observations_json"),
        )
        assert updated.rowcount == 1

    run = {"kind": "run", "run_id": "run-a"}
    payload = comparison.compare(run, run)
    assert payload["status"] == "unavailable"
    assert payload["unavailable"]["reason"] == "performance_artifact_invalid"
    assert payload["result"] is None


def test_product_benchmark_uses_chronological_equity_to_recover_returns(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
) -> None:
    workspace, store, comparison = service
    timestamps = _timestamps(30)
    # The account doubles on the second date, then stays flat.
    benchmark = saved_product_benchmark.model_copy(
        update={
            "returns": None,
            "timestamps": [timestamps[1], timestamps[0], *timestamps[2:]],
            "equity_curve": [2000.0, 1000.0, *([2000.0] * 28)],
        }
    )
    _publish_run(workspace, store, "run-a", returns=[0.0] * 30, benchmark=benchmark)
    payload = comparison.compare(
        {"kind": "benchmark", "run_id": "run-a", "benchmark_mode": "product"},
        {"kind": "run", "run_id": "run-a"},
    )
    assert payload["status"] == "available"
    assert payload["alignment"]["valid_observations"] == 30
    assert payload["result"]["estimate"] == pytest.approx(1.0 / 30)


@pytest.mark.parametrize(
    ("tail", "saved", "expected"),
    [
        ([-100.0, -110.0], None, None),
        ([1000.0, -100.0], None, None),
        ([0.0, 100.0], None, None),
        ([1000.0, 0.0], None, -1.0 / 30),
        ([-100.0, -110.0], [0.005] * 30, 0.005),
    ],
)
def test_equity_eligibility_for_run_and_product_returns(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    saved_product_benchmark: BenchmarkScope,
    tail: list[float],
    saved: list[float] | None,
    expected: float | None,
) -> None:
    workspace, store, comparison = service
    equity: list[float | None] = [*([1000.0] * 28), *tail]
    benchmark = saved_product_benchmark.model_copy(
        update={"returns": saved, "equity_curve": equity, "init_cash": 1000.0}
    )
    _publish_run(
        workspace, store, "run-a", returns=saved, equity=equity, benchmark=benchmark
    )
    for source in (
        {"kind": "run", "run_id": "run-a"},
        {"kind": "benchmark", "run_id": "run-a", "benchmark_mode": "product"},
    ):
        payload = comparison.compare(source, source, reps=100)
        if expected is None:
            assert payload["status"] == "unavailable"
            assert payload["result"] is None
            assert payload["unavailable"]["reason"] == "nonpositive_capital"
            assert "compare_runs" in payload["unavailable"]["next_step"]
            assert "total_pnl" in payload["unavailable"]["next_step"]
        else:
            assert payload["status"] == "available"
            assert payload["result"]["estimate_a"] == pytest.approx(expected)
            assert payload["alignment"]["valid_observations"] == 30


def test_signal_warm_up_keeps_coordinates_and_records_provenance(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, _, comparison = service
    ic_a = [None, None] + [0.01 + 0.001 * (index % 3) for index in range(28)]
    ic_b = [None, None] + [0.02 + 0.001 * (index % 2) for index in range(28)]
    ic_b[15] = None
    a_id = _publish_series(workspace, "a", ic=ic_a)
    b_id = _publish_series(workspace, "b", ic=ic_b, holdout=True)
    payload = comparison.compare(
        {"kind": "signal", "artifact_id": a_id, "column": "pearson_ic"},
        {"kind": "signal", "artifact_id": b_id, "column": "pearson_ic"},
    )
    response = PairedComparisonResponse.model_validate(payload)
    assert response.status == "available", payload
    assert response.alignment.overlap == 30
    assert response.alignment.valid_observations == 27
    assert response.alignment.excluded_counts["warmup:a"] == 2
    assert response.alignment.excluded_counts["warmup:b"] == 2
    assert response.sources[0].holdout_relationship == "not_applicable"
    assert response.sources[1].holdout_relationship == "different_dataset"
    assert response.claim_scope == "in_sample_or_unknown"


@pytest.mark.parametrize(
    ("interval_a", "interval_b", "expected_status"),
    [(15, 30, "unavailable"), (15, 15, "available")],
)
def test_regular_intraday_signal_cadences(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    interval_a: int,
    interval_b: int,
    expected_status: str,
) -> None:
    import pandas as pd

    workspace, _, comparison = service

    def signal(name: str, minutes: int) -> dict[str, str]:
        index = pd.date_range("2024-01-01", periods=60, freq=f"{minutes}min", tz="UTC")
        artifact = _publish_series(
            workspace,
            name,
            ic=[0.2] * len(index),
            timestamps=[stamp.isoformat() for stamp in index],
        )
        return {"kind": "signal", "artifact_id": artifact, "column": "pearson_ic"}

    result = comparison.compare(signal("a", interval_a), signal("b", interval_b))
    assert result["status"] == expected_status
    if expected_status == "unavailable":
        assert result["unavailable"]["reason"] == "frequency_mismatch"
    else:
        assert result["alignment"]["valid_observations"] == 58  # two warm-up rows
        assert result["alignment"]["cadence_complete"] is False


def test_frequency_evidence_is_required_even_for_descriptive_comparisons(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    irregular = _timestamps(32, skip=9)
    artifact = _publish_series(
        workspace, "irregular", ic=[0.2] * len(irregular), timestamps=irregular
    )
    signal = {"kind": "signal", "artifact_id": artifact, "column": "pearson_ic"}
    _publish_run(workspace, store, "unknown", settings={"frequency": 17})
    run = {"kind": "run", "run_id": "unknown"}
    for source in (signal, run):
        result = comparison.compare(source, source, save_artifact=True)
        PairedComparisonResponse.model_validate(result)
        assert result["status"] == "unavailable"
        assert result["unavailable"]["reason"] == "frequency_unknown"
        assert result["artifact"] is result["html_artifact"] is None
    assert not (workspace.root / "paired_comparisons").exists()


def test_equivalent_declared_frequencies_keep_daily_inference(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    for name, frequency in (("daily", "1d"), ("hours", "24h")):
        _publish_run(workspace, store, name, settings=_settings(frequency=frequency))
    result = comparison.compare(
        {"kind": "run", "run_id": "daily"},
        {"kind": "run", "run_id": "hours"},
        mode="inferential",
    )
    assert result["status"] == "available"
    assert result["alignment"]["cadence"] == "1d"
    assert result["sources"][1]["frequency"] == "24h"


def test_monthly_comparisons_preserve_the_calendar_convention(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    import pandas as pd

    workspace, store, comparison = service
    for name, frequency in (("a", "MS"), ("b", "01MS"), ("c", "ME")):
        stamps = pd.date_range(
            "2020-01-01", periods=30, freq="ME" if name == "c" else "MS", tz="UTC"
        )
        _publish_run(
            workspace,
            store,
            name,
            timestamps=[v.isoformat() for v in stamps],
            settings=_settings(frequency=frequency),
        )
    left = {"kind": "run", "run_id": "a"}
    equal = comparison.compare(left, {"kind": "run", "run_id": "b"})
    assert equal["status"] == "available"
    different = comparison.compare(left, {"kind": "run", "run_id": "c"})
    assert different["unavailable"]["reason"] == "frequency_mismatch"


def test_different_candidates_share_an_evaluation_definition(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, _, comparison = service
    evaluation = {"horizon": 1, "window": 3, "n_quantiles": 5}
    candidates = [
        {"model_id": "a", "method_name": "fast", "parameters": {"days": 10}},
        {"model_id": "b", "method_name": "slow", "parameters": {"days": 30}},
    ]
    ids = [
        _publish_series(
            workspace,
            str(i),
            ic=[0.1 * i] * 30,
            settings={**evaluation, "candidate": candidate},
        )
        for i, candidate in enumerate(candidates)
    ]
    for column, delta in (
        ("pearson_ic", -0.1),
        ("spearman_ic", -0.1),
        ("realized_return", 0.0),
    ):
        result = comparison.compare(
            *[
                {"kind": "signal", "artifact_id": ident, "column": column}
                for ident in ids
            ]
        )
        assert result["status"] == "available"
        assert result["result"]["estimate"] == pytest.approx(delta)
        assert [
            side["settings"]["candidate"] for side in result["sources"]
        ] == candidates

    for changes in (
        {"window": 5},
        {"return_basis": "logarithmic"},
        {"horizon": True},
        {"window": 3.0},
    ):
        other = _publish_series(
            workspace, "other", ic=[0.1] * 30, settings={**evaluation, **changes}
        )
        sides = [
            {"kind": "signal", "artifact_id": ident, "column": "pearson_ic"}
            for ident in (ids[0], other)
        ]
        for first, second in (sides, sides[::-1]):
            result = comparison.compare(first, second)
            assert result["unavailable"]["reason"] == "incompatible_definitions"


def test_large_signal_identity_at_the_utf8_boundary(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service

    def select(candidate: str) -> dict[str, str]:
        artifact = _publish_series(
            workspace,
            "boundary",
            ic=[0.3] * 30,
            settings={"horizon": 1, "window": 3, "candidate": candidate},
        )
        return {"kind": "signal", "artifact_id": artifact, "column": "pearson_ic"}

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
    assert response["result"] == baseline["result"]
    assert response["qualification"] == baseline["qualification"]
    assert response["claim_scope"] == baseline["claim_scope"]
    left, right = response["sources"]
    assert left["settings"]["candidate"] == candidate
    assert right["metadata_status"] == "referenced"
    assert right["metadata_utf8_bytes"] == 4097
    assert "settings" not in right
    assert right["artifact_id"] == over["artifact_id"]
    assert right["producer_source"] == "saved_evaluation"
    bundle = EvaluationSeriesStore(workspace.ml_evaluation_series).load(
        right["artifact_id"]
    )
    assert bundle.manifest.settings["candidate"] == candidate + "!"
    other = _publish_series(
        workspace,
        "different-evaluation",
        ic=[0.3] * 30,
        settings={"horizon": 1, "window": 3, "evaluation_method": candidate + "!"},
    )
    unavailable = comparison.compare(over, {**over, "artifact_id": other})
    assert unavailable["unavailable"]["reason"] == "incompatible_definitions"
    assert all(s["metadata_status"] == "referenced" for s in unavailable["sources"])

    published = comparison.compare(exact, over, mode="inferential", save_artifact=True)
    assert published["sources"] == response["sources"]
    expected_right = left | {
        "artifact_id": over["artifact_id"],
        "label": f"{over['artifact_id']}:pearson_ic",
        "settings": left["settings"] | {"candidate": candidate + "!"},
    }
    for name in ("artifact", "html_artifact"):
        record = store.get_artifact(published[name]["artifact_id"])
        assert record is not None
        document = Path(record["path"]).read_text(encoding="utf-8")
        assert candidate + "!" in document
        assert '"metadata_status": "referenced"' not in document
        if name == "artifact":
            saved = json.loads(document.split("```json\n", 1)[1].split("\n```", 1)[0])
            assert saved["sources"] == [left, expected_right]


def test_missing_signal_evaluation_settings_do_not_establish_comparability(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, _, comparison = service
    for settings in ({"window": 3}, {"horizon": 1}):
        ident = _publish_series(
            workspace, "incomplete", ic=[0.2] * 30, settings=settings
        )
        side = {"kind": "signal", "artifact_id": ident, "column": "pearson_ic"}
        result = comparison.compare(side, side)
        assert result["unavailable"]["reason"] == "incompatible_definitions"


def test_saved_boolean_returns_cannot_become_market_returns(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, _, comparison = service
    ident = _publish_series(workspace, "boolean", ic=[0.1] * 30, boolean_returns=True)
    side = {"kind": "signal", "artifact_id": ident, "column": "realized_return"}
    rejected = comparison.compare(side, side)
    assert rejected["unavailable"]["reason"] == "series_unavailable"
    assert rejected["result"] is None


def test_realized_return_settings_must_match(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, _, comparison = service
    returns: list[float | None] = [0.01] * 30
    a_id = _publish_series(
        workspace,
        "a",
        ic=returns,
        settings={"horizon": 1, "window": 3, "n_quantiles": 5},
    )
    b_id = _publish_series(
        workspace,
        "b",
        ic=returns,
        settings={"horizon": 2, "window": 3, "n_quantiles": 5},
    )
    payload = comparison.compare(
        {"kind": "signal", "artifact_id": a_id, "column": "realized_return"},
        {"kind": "signal", "artifact_id": b_id, "column": "realized_return"},
    )
    assert payload["unavailable"]["reason"] == "incompatible_definitions"


def test_ic_and_return_are_never_mixed(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, _, comparison = service
    ic = [None, None] + [0.01] * 28
    a_id = _publish_series(workspace, "a", ic=ic)
    b_id = _publish_series(workspace, "b", ic=ic)
    payload = comparison.compare(
        {"kind": "signal", "artifact_id": a_id, "column": "pearson_ic"},
        {"kind": "signal", "artifact_id": b_id, "column": "realized_return"},
    )
    assert payload["unavailable"]["reason"] == "incompatible_definitions"


def test_inference_requires_complete_calendar_but_description_does_not(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    a_times = _timestamps(30)
    b_times = _timestamps(31, skip=10)
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30, timestamps=a_times)
    _publish_run(workspace, store, "run-b", returns=[0.02] * 30, timestamps=b_times)
    selection = (
        {"kind": "run", "run_id": "run-a"},
        {"kind": "run", "run_id": "run-b"},
    )
    descriptive = comparison.compare(*selection, mode="descriptive")
    inferential = comparison.compare(*selection, mode="inferential")
    assert descriptive["status"] == "available"
    assert descriptive["result"]["p_value_interpretation"] == "descriptive_only"
    assert inferential["status"] == "unavailable"
    assert inferential["unavailable"]["reason"] == "cadence_gap_unsupported"


@pytest.mark.parametrize(
    ("last_stamp", "last_close", "error"),
    [
        ("2024-01-30", 129, None),
        ("January 30, 2024 5:30 pm", 129, None),
        ("5:30 pm January 30, 2024", 129, None),
        ("2024Q2", 129, None),
        (2024, 129, "date strings"),
        ("2024-01-30", 10**400, "numeric range"),
        ("today", 129, "fixed"),
        ("now", 129, "fixed"),
        ("23:59:59.000000001", 129, "fixed"),
        ("12:30 2024", 129, "fixed"),
        ("01/30/24", 129, "fixed"),
        ("2024-01-30T00:00:00Z", 129, "timezone-naive and timezone-aware"),
        ("2024-01-29", 129, "strictly increasing"),
        ("2024-01-28", 129, "strictly increasing"),
    ],
    ids=[
        "valid-prices",
        "fixed-named-date",
        "clock-before-fixed-date",
        "fixed-quarter",
        "numeric-timestamp",
        "unrepresentable-close",
        "today",
        "now",
        "clock-without-date",
        "clock-without-month-or-day",
        "two-digit-year",
        "mixed-awareness",
        "duplicate",
        "out-of-order",
    ],
)
def test_zero_cost_benchmark_checks_registered_price_inputs(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    last_stamp: str | int,
    last_close: int,
    error: str | None,
) -> None:
    payload = _compare_registered_prices(
        service,
        [*(s[:10] for s in _timestamps(29)), last_stamp],
        [*range(100, 129), last_close],
    )
    if error is not None:
        assert payload["status"] == "unavailable"
        assert payload["unavailable"]["reason"] == "zero_cost_prices_unavailable"
        assert [side["artifact_id"] for side in payload["sources"]] == [
            None,
            "price-artifact",
        ]
        assert error in payload["unavailable"]["detail"]
        assert "list_artifacts_page" in payload["unavailable"]["next_step"]
        return
    assert payload["status"] == "available"
    assert payload["sources"][1]["benchmark_definition"] == "zero_cost_buy_and_hold"
    assert payload["sources"][1]["benchmark_costs"] == "fees=0,slippage=0"
    assert payload["alignment"]["valid_observations"] >= 20


def test_zero_cost_buckets_offset_prices_without_losing_nanosecond_order(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    # The first two closes are 1 ns apart, both inside January 1 in UTC.
    timestamps = [
        "2024-01-02T07:59:59.999999998+08:00",
        "2024-01-01T23:59:59.999999999Z",
        *_timestamps(29, start=2),
    ]
    payload = _compare_registered_prices(service, timestamps, [100, *([120] * 30)])
    assert payload["status"] == "available"
    assert payload["alignment"]["valid_observations"] == 30
    assert payload["result"]["estimate_b"] == pytest.approx(0.20 / 30)


def _compare_registered_prices(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    timestamps: Sequence[str | int],
    closes: Sequence[int],
) -> dict[str, Any]:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    document = json.dumps(
        {
            "timestamps": timestamps,
            "closes": closes,
            "source": "verified-fixture",
        },
        sort_keys=True,
    )
    path = workspace.root / "raw_prices" / "prices.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    store.create_artifact(
        artifact_id="price-artifact",
        run_id=None,
        artifact_type=RAW_PRICE_ARTIFACT_TYPE,
        path=path,
        sha256=sha256_text(document),
        metadata={},
    )
    return comparison.compare(
        {"kind": "run", "run_id": "run-a"},
        {
            "kind": "benchmark",
            "run_id": "run-a",
            "benchmark_mode": "zero_cost",
            "price_artifact_id": "price-artifact",
        },
    )


def test_price_registration_is_frozen_per_comparison_after_run_validation(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, comparison = service
    for run_id in ("run-a", "run-b"):
        _publish_run(workspace, store, run_id)

    def register(filename: str, closes: list[int], artifact_id: str = "prices") -> str:
        data = json.dumps(
            {"timestamps": _timestamps(30), "closes": closes, "source": "fixture"}
        ).encode()
        path = workspace.root / filename
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        store.create_artifact(
            artifact_id=artifact_id,
            run_id=None,
            artifact_type=RAW_PRICE_ARTIFACT_TYPE,
            path=path,
            sha256=digest,
        )
        return digest

    first_hash = register("original.json", [100] * 30)
    get_artifact = store.get_artifact

    def replace_after_lookup(artifact_id: str) -> dict[str, Any] | None:
        record = get_artifact(artifact_id)
        if artifact_id == "prices" and record and record["sha256"] == first_hash:
            register("replacement.json", list(range(100, 130)))
        return record

    left = {
        "kind": "benchmark",
        "benchmark_mode": "zero_cost",
        "price_artifact_id": "prices",
        "run_id": "run-a",
    }
    right = {**left, "run_id": "run-b"}
    with monkeypatch.context() as patch:
        patch.setattr(store, "get_artifact", replace_after_lookup)
        first = comparison.compare(left, right)
    assert first["status"] == "available"
    assert [s["source_hash"] for s in first["sources"]] == [first_hash, first_hash]
    assert first["result"]["estimate"] == 0.0

    record = get_artifact("prices")
    assert record is not None and record["sha256"] != first_hash
    second = comparison.compare(left, right)
    assert [s["source_hash"] for s in second["sources"]] == [record["sha256"]] * 2
    assert second["result"]["estimate_a"] > first["result"]["estimate_a"]

    other_hash = register("other.json", [200] * 30, "other-prices")
    different = comparison.compare(left, {**right, "price_artifact_id": "other-prices"})
    assert [s["source_hash"] for s in different["sources"]] == [
        record["sha256"],
        other_hash,
    ]

    missing_run = comparison.compare(left, {**right, "run_id": "absent"})
    assert missing_run["unavailable"]["reason"] == "run_not_found"


def test_missing_product_benchmark_is_unavailable(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    payload = comparison.compare(
        {"kind": "run", "run_id": "run-a"},
        {
            "kind": "benchmark",
            "run_id": "run-a",
            "benchmark_mode": "product",
        },
    )
    assert payload["unavailable"]["reason"] == "benchmark_unavailable"


def test_block_size_can_exceed_the_sample_but_must_fit_bootstrap_arithmetic(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    selection = {"kind": "run", "run_id": "run-a"}
    result = comparison.compare(selection, selection, reps=100, block_size=31)
    assert result["status"] == "available"
    assert result["result"]["block_size"] == 31
    with pytest.raises(PairedComparisonError) as overflow:
        comparison.compare(selection, selection, reps=100, block_size=10**310)
    assert overflow.value.code == "invalid_comparison_request"


def test_invalid_request_arguments_are_operation_errors(
    service: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    _, _, comparison = service
    selection = {"kind": "run", "run_id": "run-a"}
    with pytest.raises(PairedComparisonError, match="unknown comparison mode"):
        comparison.compare(selection, selection, mode="bad")  # type: ignore[arg-type]
    with pytest.raises(PairedComparisonError, match="reps must be"):
        comparison.compare(selection, selection, reps=1)
    with pytest.raises(PairedComparisonError, match="seed must be"):
        comparison.compare(selection, selection, seed=-1)
    with pytest.raises(PairedComparisonError, match="block_size must be"):
        comparison.compare(selection, selection, block_size=0)
    with pytest.raises(PairedComparisonError, match="confidence must be"):
        comparison.compare(selection, selection, confidence=1.0)
