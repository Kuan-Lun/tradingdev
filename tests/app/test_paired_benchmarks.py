"""Compare saved product and registered-price benchmarks through the Python API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path  # noqa: TC003
from statistics import fmean
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from tests.app.test_backtest_service import _raw_config, _service
from tests.app.test_paired_runs import _publish_run, _settings, _timestamps

from tradingdev.adapters.storage import benchmark_prices
from tradingdev.adapters.storage.benchmark_prices import RAW_PRICE_ARTIFACT_TYPE
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.artifact_service import ArtifactService
from tradingdev.app.contracts.paired_comparison import (
    PairedComparisonResponse,
    SeriesSelection,
)
from tradingdev.app.job_store import JobStore
from tradingdev.app.paired_comparison_service import PairedComparisonService
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.domain.performance.artifacts import BenchmarkScope

type Context = tuple[WorkspacePaths, SQLiteStore, PairedComparisonService]

RUN = {"kind": "run", "run_id": "run"}
PRODUCT = {"kind": "benchmark", "benchmark_mode": "product", "run_id": "run"}
PRICE = {
    "kind": "benchmark",
    "benchmark_mode": "zero_cost",
    "run_id": "run",
    "price_artifact_id": "price",
}


@pytest.fixture
def context(tmp_path: Path) -> Context:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    history = TradeHistoryService(workspace=workspace, store=store)
    return workspace, store, PairedComparisonService(history=history)


def _product(**changes: Any) -> BenchmarkScope:
    evidence = {
        "status": "available",
        "definition": {
            "id": "saved-product",
            "asset_class": "crypto",
            "symbol": "BTC/USDT",
            "label": "product",
            "weighting": "equal",
            "rationale": "saved by producer",
        },
        "capital_basis": "run_init_cash",
        "init_cash": 1000.0,
        "fees": 0.0006,
        "slippage": 0.0005,
        "metadata": {"settings": _settings()},
        "timestamps": _timestamps(30),
        "equity_curve": [1000.0] * 30,
        "returns": [0.02] * 30,
    }
    return BenchmarkScope.model_validate(evidence | changes)


def _register(
    context: Context,
    data: object,
    *,
    artifact_id: str = "price",
    file: Path | None = None,
    kind: str = RAW_PRICE_ARTIFACT_TYPE,
) -> tuple[Path, str]:
    workspace, store, _ = context
    path = file or workspace.root / (artifact_id + ".json")
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    store.create_artifact(
        artifact_id=artifact_id,
        run_id=None,
        artifact_type=kind,
        path=path,
        sha256=digest,
    )
    return path, digest


def _prices(**changes: Any) -> dict[str, Any]:
    return {
        "source": "saved-feed",
        "timestamps": _timestamps(30),
        "closes": [100] * 30,
    } | changes


def test_paired_product_uses_published_walk_forward_test_fold(tmp_path: Path) -> None:
    backtest, *_ = _service(tmp_path, rows=72)
    config = _raw_config(
        validation={"mode": "automatic", "n_splits": 2, "train_ratio": 0.5}
    )
    config["backtest"].update(end_date="2024-01-03", fees=0.001, slippage=0.002)
    run = backtest.run_raw_config(config, walk_forward=True)
    manifest = run.pipeline.execution_manifest
    assert manifest is not None
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    jobs.create_job(job_id="run", manifest=manifest)
    jobs.save_result("run", run.metrics, pipeline=run.pipeline)

    history = TradeHistoryService(workspace=jobs.workspace, store=jobs.store)
    saved = history.load_run("run")
    scope = "fold/1/test"
    observed = saved.observations.scopes[scope]
    benchmark = saved.performance.benchmarks[scope]
    assert observed.timestamps == benchmark.timestamps
    assert observed.returns is not None and benchmark.returns is not None
    differences = [
        a - b
        for a, b in zip(observed.returns, benchmark.returns, strict=True)
        if a is not None and b is not None
    ]
    expected_difference = fmean(differences)
    assert expected_difference < 0  # Buy-and-hold outperforms alternating signals.

    response = PairedComparisonService(history=history).compare(
        {**RUN, "scope": scope}, {**PRODUCT, "scope": scope}, reps=100
    )
    assert response["status"] == "available", response
    strategy, product = response["sources"]
    assert strategy["scope"] == product["scope"] == scope
    assert response["alignment"]["common_period"] == {
        "start": "2024-01-03T00:00:00+00:00",
        "end": "2024-01-03T23:00:00+00:00",
    }
    assert response["alignment"]["valid_observations"] == len(differences) == 24
    assert response["result"]["estimate"] == pytest.approx(expected_difference)
    assert product["producer_source"] == "saved_product_benchmark"
    assert product["settings"]["frequency"] == "1h"
    assert product["settings"]["init_cash"] == benchmark.init_cash == 10_000
    costs = json.loads(product["benchmark_costs"])
    assert costs["fees"] == benchmark.fees == 0.001
    assert costs["slippage"] == benchmark.slippage == 0.002


@pytest.mark.parametrize("benchmark_dataset", ["btc-dataset", None])
def test_product_identity_uses_only_the_saved_benchmark_dataset(
    context: Context, benchmark_dataset: str | None
) -> None:
    workspace, store, comparison = context
    _publish_run(
        workspace,
        store,
        "run",
        benchmark=_product(dataset_id=benchmark_dataset, reused_run_frame=False),
    )
    with store.connection() as conn:
        conn.execute("update runs set dataset_id='eth-dataset' where run_id='run'")
    response = comparison.compare(
        {**RUN, "benchmark_mode": None, "price_artifact_id": None},
        {**PRODUCT, "price_artifact_id": None},
        reps=100,
    )
    assert response["status"] == "available"
    run, product = response["sources"]
    assert run["run_id"] == product["run_id"] == "run"
    assert run["scope"] == product["scope"] == "full"
    assert run["dataset_id"] == "eth-dataset"
    assert product["dataset_id"] == benchmark_dataset
    assert run["producer_source"] == "saved_backtest_observations"
    assert product["producer_source"] == "saved_product_benchmark"


def test_saved_product_uses_its_own_costs_and_verified_observations(
    context: Context,
) -> None:
    workspace, store, comparison = context
    partial = _product(
        coverage={
            "scope_bars": 30,
            "aligned_bars": 25,
            "missing_bars": 5,
            "complete": False,
        },
        timestamps=_timestamps(25),
        equity_curve=[1000.0] * 25,
        returns=[0.02] * 25,
    )
    _publish_run(workspace, store, "run", returns=[0.01] * 30, benchmark=partial)
    payload = comparison.compare(RUN, PRODUCT)
    PairedComparisonResponse.model_validate(payload)
    run, product = payload["sources"]
    assert payload["result"]["estimate"] == pytest.approx(-0.01)
    assert payload["alignment"]["valid_observations"] == 25
    assert payload["claim_scope"] == "in_sample_or_unknown"
    assert product["capital_basis"] == "run_init_cash"
    assert product["cost_basis"] == "saved_product_benchmark_with_costs"
    assert product["benchmark_definition"] == "saved-product"
    assert json.loads(product["benchmark_costs"]) == {
        "fees": 0.0006,
        "slippage": 0.0005,
    }
    assert (
        comparison.compare({**PRODUCT, "scope": ""}, RUN)["unavailable"]["reason"]
        == "unknown_history_scope"
    )

    # Replace only the verified product observations for the same temporary run.
    record = store.get_artifact("run:performance_json")
    assert record is not None
    path = Path(record["path"])
    raw = json.loads(path.read_bytes())
    raw["benchmarks"]["full"]["returns"] = [0.04] * 25
    content = json.dumps(raw).encode()
    path.write_bytes(content)
    store.create_artifact(
        artifact_id=record["artifact_id"],
        run_id="run",
        artifact_type=record["artifact_type"],
        path=path,
        sha256=hashlib.sha256(content).hexdigest(),
        metadata=record["metadata"],
    )
    updated = comparison.compare(RUN, PRODUCT)
    assert updated["result"]["estimate"] == pytest.approx(-0.03)
    assert updated["sources"][0]["source_hash"] == run["source_hash"]
    assert updated["sources"][1]["source_hash"] != product["source_hash"]


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"init_cash": 2000.0}, "incompatible_definitions"),
        (
            {"metadata": {"settings": _settings(risk_free_rate=0.06)}},
            "incompatible_definitions",
        ),
        (
            {"metadata": {"settings": _settings(periods_per_year=252)}},
            "incompatible_definitions",
        ),
        ({"metadata": {"settings": _settings(frequency="1h")}}, "frequency_mismatch"),
        ({"metadata": {}}, "frequency_unknown"),
        ({"metadata": {"settings": {"frequency": "1d"}}}, "incompatible_definitions"),
        ({"init_cash": None}, "incompatible_definitions"),
    ],
)
def test_product_compatibility_uses_its_own_frozen_settings(
    context: Context, updates: dict[str, Any], reason: str
) -> None:
    workspace, store, comparison = context
    _publish_run(workspace, store, "run", benchmark=_product())
    _publish_run(workspace, store, "other", benchmark=_product(**updates))
    for left in (RUN, PRODUCT):
        result = comparison.compare(left, {**PRODUCT, "run_id": "other"})
        assert result["unavailable"]["reason"] == reason
        assert result["sources"][1]["settings"]["init_cash"] == updates.get(
            "init_cash", 1000.0
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [("risk_free_rate", False), ("risk_free_rate", -1), ("periods_per_year", 0)],
)
def test_invalid_product_settings_reject_even_self_comparison(
    context: Context, key: str, value: float | bool
) -> None:
    workspace, store, comparison = context
    benchmark = _product(metadata={"settings": _settings(**{key: value})})
    _publish_run(workspace, store, "run", benchmark=benchmark)
    result = comparison.compare(PRODUCT, PRODUCT)
    assert result["unavailable"]["reason"] == "incompatible_definitions"
    assert key in result["unavailable"]["detail"]
    assert all(side["source_hash"] == "unavailable" for side in result["sources"])


def test_product_saved_returns_do_not_require_unrecorded_settings(
    context: Context,
) -> None:
    workspace, store, comparison = context
    benchmark = _product(init_cash=None, metadata={"settings": {"frequency": "24h"}})
    _publish_run(workspace, store, "run", benchmark=benchmark)
    result = comparison.compare(PRODUCT, PRODUCT, reps=100)
    assert result["result"]["estimate_a"] == pytest.approx(0.02)
    assert result["sources"][0]["settings"] == {"frequency": "24h", "init_cash": None}


def test_volume_benchmark_uses_its_unit_capital_and_can_compare_with_another_product(
    context: Context,
) -> None:
    workspace, store, comparison = context
    for run_id in ("run", "other"):
        _publish_run(
            workspace,
            store,
            run_id,
            mode="volume",
            benchmark=_product(
                init_cash=1.0,
                capital_basis="normalized_unit",
                equity_curve=[1.0] * 30,
                returns=None,
            ),
        )
    result = comparison.compare(PRODUCT, {**PRODUCT, "run_id": "other"})
    assert result["result"]["estimate"] == 0
    assert all(
        s["settings"]["init_cash"] == 1.0 and s["capital_basis"] == "normalized_unit"
        for s in result["sources"]
    )


def test_product_recovers_from_utc_ordered_equity_and_its_initial_capital(
    context: Context,
) -> None:
    workspace, store, comparison = context
    times = _timestamps(30)
    times[:2] = ["2024-01-02T08:00:00+08:00", "2024-01-01"]
    benchmark = _product(
        timestamps=times, equity_curve=[2400, 1200, *([2400] * 28)], returns=None
    )
    _publish_run(workspace, store, "run", returns=[0.0] * 30, benchmark=benchmark)
    result = comparison.compare(PRODUCT, RUN)
    # First period earns 20%, second earns 100%.
    assert result["result"]["estimate"] == pytest.approx(1.2 / 30)
    assert result["alignment"]["valid_observations"] == 30


@pytest.mark.parametrize(
    ("benchmark", "reason", "expected"),
    [
        (None, "benchmark_unavailable", None),
        (
            BenchmarkScope(status="undefined", reason="no_definition"),
            "no_definition",
            None,
        ),
        (_product(returns=None, init_cash=None), "benchmark_unavailable", None),
        (
            _product(returns=None, equity_curve=[1000] * 29 + [-100]),
            "nonpositive_capital",
            None,
        ),
        (
            _product(returns=None, equity_curve=[1000] * 28 + [0, 1]),
            "nonpositive_capital",
            None,
        ),
        (_product(returns=None, equity_curve=[1000] * 29 + [0]), None, -1 / 30),
        (_product(returns=[0.02] * 30, equity_curve=[-100] * 30), None, 0.02),
        (
            _product(returns=[None] * 30, equity_curve=[1000] * 30),
            "no_valid_observations",
            None,
        ),
        (
            _product(timestamps=[*_timestamps(29), "today"]),
            "timestamps_unavailable",
            None,
        ),
        (
            _product(timestamps=[*_timestamps(29), _timestamps(29)[-1]]),
            "comparison_error",
            None,
        ),
    ],
)
def test_product_saved_series_and_failure_causes(
    context: Context,
    benchmark: BenchmarkScope | None,
    reason: str | None,
    expected: float | None,
) -> None:
    workspace, store, comparison = context
    _publish_run(workspace, store, "run", benchmark=benchmark)
    result = comparison.compare(PRODUCT, PRODUCT)
    if reason is None:
        assert result["result"]["estimate_a"] == pytest.approx(expected)
    else:
        assert result["unavailable"]["reason"] == reason
        if reason == "nonpositive_capital":
            assert "total_pnl" in result["unavailable"]["next_step"]


@pytest.mark.parametrize(
    ("stamp", "error"),
    [
        ("2024-01-30", None),
        ("January 30, 2024 5:30 pm", None),
        ("5:30 pm January 30, 2024", None),
        ("2024Q2", None),
        (2024, "date strings"),
        ("today", "fixed"),
        ("now", "fixed"),
        ("23:59:59.000000001", "fixed"),
        ("12:30 2024", "fixed"),
        ("01/30/24", "fixed"),
        ("2024-01-30T00:00:00Z", "timezone-naive and timezone-aware"),
        ("2024-01-29", "strictly increasing"),
        ("2024-01-28", "strictly increasing"),
    ],
)
def test_zero_cost_accepts_only_fixed_dates_and_keeps_supported_formats(
    context: Context, stamp: str | int, error: str | None
) -> None:
    workspace, store, comparison = context
    _publish_run(workspace, store, "run")
    _register(context, _prices(timestamps=[*(v[:10] for v in _timestamps(29)), stamp]))
    result = comparison.compare(RUN, PRICE, reps=100)
    if error is None:
        assert result["status"] == "available"
        assert result["result"]["estimate_b"] == 0
    else:
        assert result["unavailable"]["reason"] == "zero_cost_prices_unavailable"
        assert error in result["unavailable"]["detail"]
        assert result["sources"][1]["artifact_id"] == "price"


def test_zero_cost_uses_daily_labels_and_observed_closes_after_missing_days(
    context: Context,
) -> None:
    workspace, store, comparison = context
    _publish_run(
        workspace,
        store,
        "run",
        settings=_settings(risk_free_rate=0.03, periods_per_year=240),
        backtest={"risk_free_rate": 0.03, "periods_per_year": 240},
    )
    # Jan 1's two intraday observations are one nanosecond apart. Jan 2 has no price.
    stamps = [
        "2024-01-02T07:59:59.999999998+08:00",
        "2024-01-01T23:59:59.999999999Z",
        *_timestamps(28, start=3),
    ]
    _, digest = _register(
        context, _prices(timestamps=stamps, closes=[100, 120, *([90] * 28)])
    )
    registry = ArtifactService(workspace=workspace, store=store).list_artifacts_page(
        artifact_type=RAW_PRICE_ARTIFACT_TYPE
    )
    assert [(item.artifact_id, item.run_id) for item in registry.items] == [
        ("price", None)
    ]
    result = comparison.compare(RUN, {**PRICE, "scope": "unused"}, reps=100)
    PairedComparisonResponse.model_validate(result)
    assert result["alignment"]["valid_observations"] == 29
    assert result["result"]["estimate_b"] == pytest.approx((0.20 - 0.25) / 29)
    assert result["sources"][1]["source_hash"] == digest
    assert result["sources"][1]["benchmark_costs"] == "fees=0,slippage=0"
    assert result["claim_scope"] == "in_sample_or_unknown"
    assert result["sources"][1]["settings"]["start"] == "2024-01-01T00:00:00+00:00"
    assert (
        comparison.compare(RUN, PRICE, mode="inferential")["unavailable"]["reason"]
        == "cadence_gap_unsupported"
    )


def test_zero_cost_does_not_exempt_run_from_validating_its_saved_rate(
    context: Context,
) -> None:
    workspace, store, comparison = context
    _publish_run(workspace, store, "run", settings=_settings(risk_free_rate=False))
    _register(context, _prices())
    result = comparison.compare(PRICE, RUN)
    assert result["unavailable"]["reason"] == "incompatible_definitions"
    assert "risk_free_rate" in result["unavailable"]["detail"]
    assert all(side["source_hash"] == "unavailable" for side in result["sources"])


@pytest.mark.parametrize(
    "failure",
    [
        "not_registered",
        "wrong_type",
        "missing_file",
        "outside_workspace",
        "changed_content",
        "unreadable",
        "empty_label",
        "invalid_json",
        "timeless",
        "negative",
        "oversized",
        "different_lengths",
    ],
)
def test_zero_cost_requires_a_verified_workspace_price_file(
    context: Context, failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace, store, comparison = context
    _publish_run(workspace, store, "run")
    data = _prices()
    if failure == "empty_label":
        data["source"] = ""
    elif failure == "timeless":
        data["timestamps"] = []
    elif failure == "negative":
        data["closes"][-1] = -1
    elif failure == "oversized":
        data["closes"][-1] = 10**400
    elif failure == "different_lengths":
        data["closes"].pop()
    if failure != "not_registered":
        path, _ = _register(
            context,
            data,
            file=tmp_path / "outside.json" if failure == "outside_workspace" else None,
            kind="other" if failure == "wrong_type" else RAW_PRICE_ARTIFACT_TYPE,
        )
        if failure == "missing_file":
            path.unlink()
        elif failure == "changed_content":
            path.write_bytes(b"changed after registration")
        elif failure == "invalid_json":
            raw = b"not JSON"
            path.write_bytes(raw)
            store.create_artifact(
                artifact_id="price",
                run_id=None,
                artifact_type=RAW_PRICE_ARTIFACT_TYPE,
                path=path,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        elif failure == "unreadable":
            read = Path.read_bytes

            def deny_price(file: Path) -> bytes:
                if file == path:
                    raise PermissionError("no access to prices")
                return read(file)

            monkeypatch.setattr(Path, "read_bytes", deny_price)
    result = comparison.compare(PRICE, RUN)
    assert result["unavailable"]["reason"] == "zero_cost_prices_unavailable"
    assert "list_artifacts_page" in result["unavailable"]["next_step"]


def test_zero_cost_price_json_recursion_is_reported_as_unavailable(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, store, comparison = context
    _publish_run(workspace, store, "run")
    path, _ = _register(context, _prices())
    registered_prices = path.read_text(encoding="utf-8")

    def decode(text: str) -> object:
        if text == registered_prices:
            raise RecursionError("simulated JSON decoder recursion")
        return json.loads(text)

    monkeypatch.setattr(benchmark_prices, "json", SimpleNamespace(loads=decode))
    result = comparison.compare(RUN, PRICE)

    assert result["status"] == "unavailable"
    assert result["unavailable"]["reason"] == "zero_cost_prices_unavailable"
    assert "json" in result["unavailable"]["detail"].lower()


def test_one_price_snapshot_per_call_preserves_bytes_and_validates_each_run(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, store, comparison = context
    for name in ("run", "other"):
        _publish_run(workspace, store, name, benchmark=_product())
    path, first = _register(context, _prices())
    read = Path.read_bytes
    reads = 0

    def change_after_read(file: Path) -> bytes:
        nonlocal reads
        raw = read(file)
        if file == path:
            reads += 1
            _register(context, _prices(closes=list(range(100, 130))))
        return raw

    other = {**PRICE, "run_id": "other"}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", change_after_read)
        original = comparison.compare(PRICE, other)
    assert reads == 1
    assert original["result"]["estimate_a"] == original["result"]["estimate_b"] == 0
    assert [side["source_hash"] for side in original["sources"]] == [first, first]
    current = comparison.compare(PRICE, other)
    assert current["result"]["estimate_a"] > 0
    assert current["sources"][0]["source_hash"] != first
    assert (
        comparison.compare(PRICE, {**PRICE, "run_id": "absent"})["unavailable"][
            "reason"
        ]
        == "run_not_found"
    )
    _, other_digest = _register(
        context, _prices(closes=[200] * 30), artifact_id="independent"
    )
    distinct = comparison.compare(PRICE, {**other, "price_artifact_id": "independent"})
    assert distinct["result"]["estimate"] > 0
    assert distinct["sources"][1]["source_hash"] == other_digest
    for left, right in [(PRODUCT, PRICE), (PRICE, PRODUCT)]:
        unavailable = comparison.compare(left, right)["unavailable"]
        assert unavailable["reason"] == "incompatible_definitions"
        guidance = unavailable["next_step"]
        assert "Replace one benchmark with a compatible saved run" in guidance
        assert "same benchmark_mode" in guidance


def test_zero_cost_has_daily_frequency(context: Context) -> None:
    workspace, store, comparison = context
    _publish_run(
        workspace,
        store,
        "run",
        settings=_settings(frequency="1h"),
        backtest={"timeframe": "1h"},
    )
    _register(context, _prices())
    assert (
        comparison.compare(RUN, PRICE)["unavailable"]["reason"] == "frequency_mismatch"
    )


@pytest.mark.parametrize(
    ("selector", "field"),
    [
        ({**RUN, "benchmark_mode": "zero_cost"}, "benchmark_mode"),
        ({**RUN, "price_artifact_id": ""}, "price_artifact_id"),
        (
            SeriesSelection.model_validate(PRODUCT).model_copy(
                update={"price_artifact_id": "other-price"}
            ),
            "price_artifact_id",
        ),
        ({"kind": "benchmark", "run_id": "run"}, "benchmark_mode"),
        ({**PRICE, "price_artifact_id": None}, "price_artifact_id"),
    ],
)
def test_invalid_benchmark_selection_precedes_run_lookup(
    context: Context, selector: SeriesSelection | dict[str, Any], field: str
) -> None:
    _, _, comparison = context
    with pytest.raises(ValidationError, match=field):
        comparison.compare({**RUN, "run_id": "missing"}, selector)
