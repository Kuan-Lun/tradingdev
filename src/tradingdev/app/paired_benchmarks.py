"""Read saved product benchmarks and registered zero-cost price histories."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import pandas as pd

from tradingdev.adapters.storage.benchmark_prices import read_benchmark_prices
from tradingdev.app.paired_sources import (
    LoadedSource,
    load_run_snapshot,
    observation_index,
    returns_from_equity,
    run_identity,
    source_settings,
)
from tradingdev.app.trade_history_service import HistoryReadError
from tradingdev.domain.statistics.alignment import declared_cadence

if TYPE_CHECKING:
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore
    from tradingdev.app.contracts.paired_comparison import SeriesSelection
    from tradingdev.app.trade_history_service import (
        LoadedHistoryRun,
        TradeHistoryService,
    )


def load_benchmark_source(
    selection: SeriesSelection,
    history: TradeHistoryService,
    run_snapshots: dict[str, LoadedHistoryRun],
    price_snapshots: dict[str, LoadedSource],
) -> LoadedSource:
    """Verify the selected run even when the price snapshot has already been read."""
    assert selection.run_id is not None
    loaded = load_run_snapshot(history, selection.run_id, run_snapshots)
    if selection.benchmark_mode == "zero_cost":
        artifact_id = selection.price_artifact_id
        assert artifact_id is not None
        if artifact_id not in price_snapshots:
            price_snapshots[artifact_id] = _zero_cost_source(
                history.workspace, history.store, artifact_id
            )
        return price_snapshots[artifact_id]

    scope_id = (
        loaded.performance.default_scope if selection.scope is None else selection.scope
    )
    scope = history.select_scope(loaded, scope_id)
    benchmark = loaded.performance.benchmarks.get(scope_id)
    if benchmark is None:
        raise HistoryReadError("benchmark_unavailable", "no saved product benchmark")
    if benchmark.status != "available":
        # BenchmarkScope verifies that an unavailable/undefined product has a reason.
        assert benchmark.reason is not None
        raise HistoryReadError(
            benchmark.reason, "saved product benchmark is unavailable"
        )
    # The verified BenchmarkScope guarantees both arrays and their aligned lengths.
    assert benchmark.timestamps is not None and benchmark.equity_curve is not None
    if benchmark.returns is not None:
        series = pd.Series(
            benchmark.returns,
            index=observation_index(benchmark.timestamps),
            dtype="float64",
        )
    else:
        capital = benchmark.init_cash
        if capital is None or not math.isfinite(capital):
            raise HistoryReadError(
                "benchmark_unavailable", "benchmark has no capital basis for returns"
            )
        equity = pd.Series(
            benchmark.equity_curve,
            index=observation_index(benchmark.timestamps),
            dtype="float64",
        ).sort_index()
        series = pd.Series(
            returns_from_equity(equity.tolist(), capital), index=equity.index
        )

    settings = source_settings(benchmark.metadata, benchmark.init_cash)
    identity = run_identity(loaded, scope, settings, benchmark)
    assert benchmark.definition is not None
    identity.update(
        kind="benchmark",
        label=f"{selection.run_id}#{scope_id}:product_benchmark",
        benchmark_definition=benchmark.definition.id,
        benchmark_costs=json.dumps(
            {"fees": benchmark.fees, "slippage": benchmark.slippage}, sort_keys=True
        ),
    )
    return LoadedSource(
        series=series.rename("benchmark_return"),
        identity=identity,
        settings=settings,
        cadence=declared_cadence(settings.get("frequency")),
        claim_scope="in_sample_or_unknown",
        definition="cost_bearing_benchmark_return",
    )


def _zero_cost_source(
    workspace: WorkspacePaths, store: SQLiteStore, artifact_id: str
) -> LoadedSource:
    try:
        series, digest = read_benchmark_prices(workspace, store, artifact_id)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        raise HistoryReadError("zero_cost_prices_unavailable", str(error)) from error
    identity = {
        "kind": "benchmark",
        "label": f"zero_cost:{artifact_id}",
        "artifact_id": artifact_id,
        "source_hash": digest,
        "benchmark_definition": "zero_cost_buy_and_hold",
        "benchmark_costs": "fees=0,slippage=0",
        "cost_basis": "zero_cost_price",
        "producer_source": "verified_raw_price_artifact",
        "settings": {"start": series.index[0].isoformat(), "costs": 0},
    }
    return LoadedSource(
        series=series,
        identity=identity,
        settings={"start": series.index[0].isoformat(), "costs": 0},
        cadence="1d",
        claim_scope="in_sample_or_unknown",
        definition="zero_cost_price_return",
    )
