"""Public comparison of saved run scopes, including historical and numeric failures."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING, Any, Literal

import pytest
from pydantic import ValidationError
from tests.app.test_selection_evidence import _publish as _publish_search
from tests.domain.test_confirmation_presentation import _manifest

from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.paired_comparison import (
    MAX_EXCLUDED_IN_RESPONSE,
    MAX_MISSING_IN_RESPONSE,
    PairedComparisonResponse,
    SeriesSelection,
)
from tradingdev.app.paired_comparison_service import (
    PairedComparisonError,
    PairedComparisonService,
)
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.performance.artifacts import (
    BenchmarkScope,
    PerformanceScope,
    ScopeObservations,
    build_artifacts,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

type Services = tuple[WorkspacePaths, SQLiteStore, PairedComparisonService]


def _timestamps(count: int, *, start: int = 1, skip: int | None = None) -> list[str]:
    first = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        (first + timedelta(days=i - 1)).isoformat()
        for i in range(start, start + count)
        if i != skip
    ]


_DEFAULT_DATES = tuple(_timestamps(30))


def _settings(**changes: Any) -> dict[str, Any]:
    return {
        "frequency": "1d",
        "periods_per_year": 365.0,
        "risk_free_rate": 0.0,
        **changes,
    }


def _publish_run(
    workspace: WorkspacePaths,
    store: SQLiteStore,
    run_id: str,
    *,
    returns: Sequence[float | None] | None = None,
    equity: list[float | None] | None = None,
    timestamps: Sequence[str] | None = _DEFAULT_DATES,
    mode: Literal["signal", "volume"] = "signal",
    settings: dict[str, Any] | None = None,
    scopes: Sequence[str] = ("full",),
    init_cash: float | None = 1000.0,
    benchmark: BenchmarkScope | None = None,
    backtest: dict[str, Any] | None = None,
    with_manifest: bool = True,
    omitted_manifest_fields: Sequence[str] = (),
    context: dict[str, Any] | None = None,
) -> None:
    if equity is None:
        count = len(timestamps) if timestamps is not None else 30
        equity = [1000.0] * count
        if returns is None:
            returns = [0.01] * count
    # The execution config remains valid even when testing a legacy observation
    # whose own capital is missing or unusable.
    manifest = _manifest(
        "backtest",
        backtest={
            "mode": mode,
            "timeframe": "1d",
            "init_cash": init_cash if init_cash and init_cash > 0 else 1000.0,
            **(backtest or {}),
        },
    )
    if omitted_manifest_fields:
        payload = manifest.model_dump(mode="json", exclude={"manifest_hash"})
        for field in omitted_manifest_fields:
            del payload["config"]["backtest"][field]
        manifest = ExecutionManifest.model_validate(
            {**payload, "manifest_hash": ExecutionManifest._digest(payload)}
        )
    store.create_run(
        run_id=run_id,
        job_id=run_id,
        strategy_id="fixture",
        artifact_dir=workspace.runs / run_id,
        metrics={},
        manifest_hash=manifest.manifest_hash if with_manifest else None,
    )
    if with_manifest:
        ExecutionManifestStore(workspace).publish(run_id, manifest)
    performance = PerformanceScope(
        mode=mode,
        values={},
        parameters=manifest.strategy_execution.constructor_kwargs,
        metadata={
            "settings": _settings() if settings is None else settings,
            **({"execution_context": context} if context is not None else {}),
        },
    )
    observations = ScopeObservations(
        init_cash=init_cash,
        equity_curve=equity,
        returns=None if returns is None else list(returns),
        timestamps=None if timestamps is None else list(timestamps),
        trades=[],
    )
    PerformanceStore(workspace, store).publish(
        build_artifacts(
            run_id,
            manifest.manifest_hash if with_manifest else None,
            scopes[0],
            dict.fromkeys(scopes, performance),
            dict.fromkeys(scopes, observations),
            benchmarks={scopes[0]: benchmark} if benchmark is not None else None,
        )
    )


@pytest.fixture
def service(tmp_path: Path) -> Services:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    return workspace, store, PairedComparisonService(workspace, store=store)


def _run(run_id: str, scope: str | None = None) -> SeriesSelection:
    return SeriesSelection(kind="run", run_id=run_id, scope=scope)


def test_different_runs_use_only_joint_observations_without_changing_saved_artifacts(
    service: Services,
) -> None:
    workspace, store, compare = service
    _publish_run(workspace, store, "a", returns=[0.01] * 30)
    _publish_run(
        workspace,
        store,
        "b",
        returns=[0.021, 0.019] * 15,
        timestamps=_timestamps(30, start=2),
    )
    files = {p: p.read_bytes() for p in workspace.runs.rglob("*") if p.is_file()}
    registered = store.list_artifacts()
    result = PairedComparisonResponse.model_validate(
        compare.compare(_run("a"), _run("b"))
    )
    assert result.status == "available" and result.result is not None
    # The 29 shared bars of B contain 15 larger and 14 smaller returns.
    assert result.result.estimate == pytest.approx(-0.01 - 0.001 / 29)
    assert result.result.lower <= result.result.estimate <= result.result.upper
    assert result.result.p_value_interpretation == "descriptive_only"
    assert result.alignment.valid_observations == result.alignment.overlap == 29
    assert result.alignment.excluded_counts == {"not_in_a:a": 1, "not_in_b:b": 1}
    assert result.sources[0].source_hash != result.sources[1].source_hash
    assert all(s.cost_basis == "saved_execution_with_costs" for s in result.sources)
    limitations = " ".join(result.limitations).lower()
    assert "open positions are retained" not in limitations
    for term in (
        "each source",
        "positions at period end",
        "recorded costs",
        "valuation",
        "instruments",
        "periods",
    ):
        assert term in limitations
    assert store.list_artifacts() == registered
    assert {
        p: p.read_bytes() for p in workspace.runs.rglob("*") if p.is_file()
    } == files


def test_named_and_default_scopes_share_a_verified_snapshot(
    service: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, store, _ = service
    _publish_run(workspace, store, "r", scopes=["first", "second"])
    history = TradeHistoryService(workspace=workspace, store=store)
    calls: list[str] = []
    load = history.load_run

    def record(run_id: str) -> Any:
        calls.append(run_id)
        return load(run_id)

    monkeypatch.setattr(history, "load_run", record)
    comparison = PairedComparisonService(history=history)
    result = comparison.compare(_run("r"), _run("r", "second"), reps=100)
    assert calls == ["r"]
    first, second = result["sources"]
    assert [first["scope"], second["scope"]] == ["first", "second"]
    assert first["source_hash"] != second["source_hash"]
    repeated = comparison.compare(
        _run("r", "first"), {"kind": "run", "run_id": "r"}, reps=100
    )
    assert [s["source_hash"] for s in repeated["sources"]] == [first["source_hash"]] * 2
    assert calls == ["r", "r"]
    assert (
        comparison.compare(_run("r", ""), _run("r"))["unavailable"]["reason"]
        == "unknown_history_scope"
    )


@pytest.mark.parametrize(
    ("equity", "saved", "cash", "expected", "mean", "valid"),
    [
        (
            [1000.0] * 28 + [-100.0, -110.0],
            None,
            1000.0,
            "nonpositive_capital",
            None,
            None,
        ),
        ([1000.0] * 28 + [0.0, 100.0], None, 1000.0, "nonpositive_capital", None, None),
        ([1000.0] * 29 + [0.0], None, 1000.0, None, -1 / 30, 30),
        ([2000.0] * 30, None, 1000.0, None, 1 / 30, 30),
        ([1000.0] * 28 + [-100.0, -110.0], [0.005] * 30, 1000.0, None, 0.005, 30),
        ([1000.0] * 12 + [None] + [2000.0] * 17, None, 1000.0, None, 0.0, 28),
        ([1000.0] * 30, [None] * 30, 1000.0, "no_valid_observations", None, 0),
        ([1000.0] * 30, None, None, "not_applicable", None, None),
        ([1000.0] * 30, [0.005] * 30, None, None, 0.005, 30),
        ([1000.0] * 30, None, 0.0, "nonpositive_capital", None, None),
    ],
    ids=[
        "negative-equity",
        "zero-denominator",
        "terminal-zero",
        "initial-capital",
        "saved-priority",
        "no-bridge",
        "saved-all-null",
        "missing-capital",
        "saved-without-observation-capital",
        "zero-capital",
    ],
)
def test_saved_and_reconstructed_returns(
    service: Services,
    equity: list[float | None],
    saved: list[float | None] | None,
    cash: float | None,
    expected: str | None,
    mean: float | None,
    valid: int | None,
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "r", equity=equity, returns=saved, init_cash=cash)
    result = comparison.compare(_run("r"), _run("r"), reps=100)
    assert result["alignment"]["valid_observations"] == valid
    if expected:
        assert result["result"] is None and result["unavailable"]["reason"] == expected
        if expected == "nonpositive_capital":
            assert "total_pnl" in result["unavailable"]["next_step"]
    else:
        assert result["result"]["estimate_a"] == pytest.approx(mean)
        assert result["result"]["estimate"] == 0


@pytest.mark.parametrize(
    ("settings", "backtest", "reason"),
    [
        (_settings(frequency="24h"), {}, None),
        (_settings(frequency="1h"), {"timeframe": "1h"}, "frequency_mismatch"),
        ({}, None, "frequency_unknown"),
        (
            _settings(risk_free_rate=0.07),
            {"risk_free_rate": 0.07},
            "incompatible_definitions",
        ),
        (
            _settings(periods_per_year=252),
            {"periods_per_year": 252},
            "incompatible_definitions",
        ),
    ],
)
def test_frozen_settings_determine_comparability(
    service: Services,
    settings: dict[str, Any],
    backtest: dict[str, Any] | None,
    reason: str | None,
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "a")
    _publish_run(
        workspace,
        store,
        "b",
        settings=settings,
        backtest=backtest,
        with_manifest=backtest is not None,
    )
    result = comparison.compare(_run("a"), _run("b"), mode="inferential", reps=100)
    if reason:
        assert result["unavailable"]["reason"] == reason
        assert result["sources"][1]["source_hash"] != "unavailable"
        assert result["alignment"]["overlap"] is None
        assert result["alignment"]["original_lengths"] is None
        if backtest and "risk_free_rate" in backtest:
            assert "risk_free_rate" in result["unavailable"]["detail"]
            guidance = result["unavailable"]["next_step"].lower()
            assert "detail" in guidance and "saved scopes" in guidance
            assert "matching" in guidance
    else:
        assert result["result"]["p_value_interpretation"] == "conditional_percentile"
        assert result["alignment"]["cadence"] == "1d"
        assert result["sources"][1]["frequency"] == "24h"


@pytest.mark.parametrize(
    ("key", "left", "right", "comparable"),
    [
        ("risk_free_rate", False, 0.0, False),
        ("risk_free_rate", "0", "0", False),
        ("risk_free_rate", -1, -1, False),
        ("periods_per_year", 0, 0, False),
        ("risk_free_rate", 0, 0.0, True),
        ("periods_per_year", None, None, True),
    ],
)
def test_frozen_numeric_settings_require_valid_values_on_both_sides(
    service: Services, key: str, left: Any, right: Any, comparable: bool
) -> None:
    workspace, store, comparison = service
    for run_id, value in (("a", left), ("b", right)):
        _publish_run(
            workspace,
            store,
            run_id,
            settings=_settings(**{key: value}),
            with_manifest=False,
        )
    result = comparison.compare(_run("a"), _run("b"), reps=100)
    if comparable:
        assert result["status"] == "available"
    else:
        assert result["unavailable"]["reason"] == "incompatible_definitions"
        assert key in result["unavailable"]["detail"]


@pytest.mark.parametrize(
    ("settings", "context", "key"),
    [
        ({"periods_per_year": None}, {}, "periods_per_year"),
        ({}, {"risk_free_rate": 0.03}, "risk_free_rate"),
        ({"frequency": "1h"}, {}, "frequency"),
        ({"initial_cash": 2000}, {}, "init_cash"),
    ],
)
def test_conflicting_evidence_in_one_source_prevents_self_comparison(
    service: Services, settings: dict[str, Any], context: dict[str, Any], key: str
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "r", settings=settings, context=context)
    result = comparison.compare(_run("r"), _run("r"), reps=100)
    assert result["result"] is None
    assert result["unavailable"]["reason"] == (
        "frequency_mismatch" if key == "frequency" else "incompatible_definitions"
    )
    assert key in result["unavailable"]["detail"]


def test_configured_cash_cannot_replace_missing_observation_capital(
    service: Services,
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "unknown", init_cash=None)
    _publish_run(workspace, store, "known")
    result = comparison.compare(_run("unknown"), _run("known"))
    assert result["unavailable"]["reason"] == "incompatible_definitions"
    assert [side["settings"]["init_cash"] for side in result["sources"]] == [None, 1000]


def test_partial_historical_manifest_uses_only_recorded_fields(
    service: Services,
) -> None:
    workspace, store, comparison = service
    _publish_run(
        workspace,
        store,
        "old",
        settings={},
        context={"risk_free_rate": 0.03},
        omitted_manifest_fields=("risk_free_rate", "periods_per_year"),
    )
    _publish_run(
        workspace,
        store,
        "legacy",
        settings={"frequency": "24h", "risk_free_rate": 0.03},
        with_manifest=False,
    )
    result = comparison.compare(_run("old"), _run("legacy"), reps=100)
    assert result["status"] == "available", result
    assert result["sources"][0]["settings"] == {
        "frequency": "1d",
        "risk_free_rate": 0.03,
        "init_cash": 1000,
    }


def test_optimization_splits_use_their_own_dates_and_shared_backtest_settings(
    service: Services,
) -> None:
    workspace, store, comparison = service
    _publish_search(workspace, store, "search", 3)
    result = comparison.compare(_run("search", "trial/0/train"), _run("search"))
    # The actual split windows differ; neither dates nor trial parameters
    # are definitions of per-bar returns.
    assert result["unavailable"]["reason"] == "no_common_timestamps"
    train, test = result["sources"]
    assert (train["scope"], test["scope"]) == ("trial/0/train", "test")
    assert train["source_hash"] != test["source_hash"]
    expected_settings = {
        "frequency": "1d",
        "periods_per_year": 365,
        "risk_free_rate": 0,
        "init_cash": 1000,
    }
    assert train["settings"] == expected_settings
    assert test["settings"] == expected_settings


def test_date_exclusions_keep_full_counts_and_bound_the_response(
    service: Services,
) -> None:
    workspace, store, comparison = service
    days = _timestamps(70)
    _publish_run(workspace, store, "daily", timestamps=days)
    _publish_run(workspace, store, "gaps", timestamps=days[::2])
    pair = (_run("daily"), _run("gaps"))
    summary = comparison.compare(*pair, reps=100)
    audit = summary["alignment"]
    assert summary["status"] == "available"
    assert audit["valid_observations"] == 35 and audit["excluded_counts"] == {
        "not_in_b:b": 35
    }
    assert audit["missing_timestamps_count"] == 34
    assert [r["timestamp"] for r in audit["excluded_sample"]] == days[1::2][
        :MAX_EXCLUDED_IN_RESPONSE
    ]
    assert audit["missing_timestamps_sample"] == days[1::2][:MAX_MISSING_IN_RESPONSE]
    rejected = comparison.compare(*pair, mode="inferential")
    assert rejected["alignment"] == audit
    assert rejected["unavailable"]["reason"] == "cadence_gap_unsupported"
    assert rejected["qualification"]["both_snapshots_verified"] is False


@pytest.mark.parametrize(
    ("a", "b", "reason", "overlap"),
    [
        (_timestamps(3), _timestamps(3, start=2), "insufficient_observations", 2),
        (_timestamps(3), _timestamps(3, start=100), "no_common_timestamps", 0),
    ],
)
def test_short_or_disjoint_histories_do_not_pad_the_sample(
    service: Services, a: list[str], b: list[str], reason: str, overlap: int
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "a", timestamps=a)
    _publish_run(workspace, store, "b", timestamps=b)
    result = comparison.compare(_run("a"), _run("b"))
    assert result["unavailable"]["reason"] == reason
    assert result["alignment"]["overlap"] == overlap


def test_dates_keep_coordinates_and_only_leading_warmup_allows_inference(
    service: Services,
) -> None:
    workspace, store, comparison = service
    days = _timestamps(30)
    days[:2] = ["2024-01-01", "2024-01-02T08:00:00+08:00"]
    for name, returns in [
        ("warmup", [None] + [0.1] * 29),
        ("inside", [0.1, None] + [0.1] * 28),
    ]:
        _publish_run(workspace, store, name, returns=returns, timestamps=days)
    warmup = comparison.compare(
        _run("warmup"), _run("warmup"), mode="inferential", reps=100
    )
    assert warmup["status"] == "available"
    assert warmup["alignment"]["excluded_counts"] == {"warmup:a": 1, "warmup:b": 1}
    inside = comparison.compare(_run("warmup"), _run("inside"), mode="inferential")
    assert inside["unavailable"]["reason"] == "cadence_gap_unsupported"
    assert inside["alignment"]["excluded_counts"]["interior_gap:b"] == 1
    hint = inside["unavailable"]["next_step"]
    assert "excluded_counts" in hint and "warm-up" in hint
    assert "descriptive" in hint and "UTC" in hint


def test_invalid_or_missing_times_and_volume_are_explicit(service: Services) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "missing-times", timestamps=None)
    _publish_run(workspace, store, "volume", mode="volume")
    for run_id, reason in [
        ("missing-times", "timestamps_unavailable"),
        ("volume", "not_applicable"),
        ("missing-run", "run_not_found"),
    ]:
        result = comparison.compare(_run(run_id), _run(run_id))
        assert result["unavailable"]["reason"] == reason
        assert all(s["source_hash"] == "unavailable" for s in result["sources"])
        assert result["alignment"]["valid_observations"] is None


def test_registered_observations_bind_values_and_reject_unordered_dates(
    service: Services,
) -> None:
    workspace, store, comparison = service
    _publish_run(workspace, store, "a")
    _publish_run(workspace, store, "b")
    pair = (_run("a"), _run("b"))
    original = comparison.compare(*pair, reps=100)
    path = workspace.runs / "b" / "observations.json"
    data = json.loads(path.read_bytes())

    def update_observations() -> None:
        content = json.dumps(data).encode()
        path.write_bytes(content)
        with store.connection() as db:
            changed = db.execute(
                "update artifacts set sha256=? where artifact_id=?",
                (hashlib.sha256(content).hexdigest(), "b:observations_json"),
            )
            assert changed.rowcount == 1

    data["scopes"]["full"]["returns"] = [0.03] * 30
    update_observations()
    updated = comparison.compare(*pair, reps=100)
    assert updated["result"]["estimate"] == pytest.approx(-0.02)
    assert updated["sources"][0] == original["sources"][0]
    assert updated["sources"][1]["source_hash"] != original["sources"][1]["source_hash"]

    data["scopes"]["full"]["returns"] = None
    data["scopes"]["full"]["timestamps"].reverse()
    update_observations()
    invalid = comparison.compare(*pair)
    assert invalid["unavailable"]["reason"] == "performance_artifact_invalid"
    assert all(s["source_hash"] == "unavailable" for s in invalid["sources"])
    assert invalid["result"] is None


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "unknown"},
        {"reps": True},
        {"reps": 99},
        {"reps": 10001},
        {"seed": -1},
        {"block_size": 0},
        {"block_size": 10**310},
        {"confidence": 1.0},
    ],
)
def test_invalid_options_are_request_errors(
    service: Services, options: dict[str, Any]
) -> None:
    with pytest.raises(PairedComparisonError) as err:
        service[2].compare(_run("r"), _run("r"), **options)
    assert err.value.code == "invalid_comparison_request"


def test_unusable_selector_raises_before_reading(service: Services) -> None:
    selection = SeriesSelection(kind="run", run_id="r")
    selection.run_id = ""
    for selector in (
        {"kind": "run", "run_id": ""},
        {"kind": "run", "run_id": "r", "unknown_field": "x"},
        selection,
        SeriesSelection(kind="run", run_id="r").model_copy(update={"scope": 1}),
    ):
        with pytest.raises(ValidationError):
            service[2].compare(_run("missing"), selector)
