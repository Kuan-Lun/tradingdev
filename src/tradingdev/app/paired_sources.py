"""Read selected run observations once per comparison and bind their identities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tradingdev.app.trade_history_service import HistoryReadError
from tradingdev.domain.statistics.alignment import declared_cadence

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import JsonValue

    from tradingdev.app.contracts.paired_comparison import ClaimScope, SeriesSelection
    from tradingdev.app.trade_history_service import (
        LoadedHistoryRun,
        LoadedHistoryScope,
        TradeHistoryService,
    )
    from tradingdev.domain.performance.artifacts import BenchmarkScope


@dataclass(frozen=True)
class LoadedSource:
    series: pd.Series
    identity: dict[str, Any]
    settings: dict[str, JsonValue]
    cadence: str
    claim_scope: ClaimScope
    definition: str
    signal_reference: dict[str, Any] | None = None


def load_run_snapshot(
    history: TradeHistoryService, run_id: str, snapshots: dict[str, LoadedHistoryRun]
) -> LoadedHistoryRun:
    if run_id not in snapshots:
        snapshots[run_id] = history.load_run(run_id)
    return snapshots[run_id]


def load_run_source(
    selection: SeriesSelection,
    history: TradeHistoryService,
    snapshots: dict[str, LoadedHistoryRun],
) -> LoadedSource:
    assert selection.run_id is not None
    loaded = load_run_snapshot(history, selection.run_id, snapshots)
    scope = history.select_scope(
        loaded,
        loaded.performance.default_scope
        if selection.scope is None
        else selection.scope,
    )
    if scope.performance.mode != "signal":
        raise HistoryReadError(
            "not_applicable",
            "Volume-mode cumulative P&L has no capital-relative return",
        )
    observed = scope.observations
    if observed.returns is not None:
        values = [
            value if value is not None else math.nan for value in observed.returns
        ]
    elif observed.init_cash is None:
        raise HistoryReadError(
            "not_applicable", "Saved observations have no starting capital"
        )
    else:
        values = returns_from_equity(observed.equity_curve, observed.init_cash)
    if observed.timestamps is None:
        raise HistoryReadError(
            "timestamps_unavailable", "Saved observations have no UTC timestamps"
        )
    settings = source_settings(scope.performance.metadata, observed.init_cash)
    return LoadedSource(
        series=pd.Series(
            values,
            index=observation_index(observed.timestamps),
            name="run_return",
            dtype="float64",
        ),
        identity=run_identity(loaded, scope, settings),
        definition="cost_bearing_trade_return",
        settings=settings,
        cadence=declared_cadence(settings.get("frequency")),
        claim_scope="verified_out_of_sample"
        if scope.performance.split == "test" and scope.research_evidence is not None
        else "in_sample_or_unknown",
    )


def observation_index(timestamps: list[str]) -> pd.DatetimeIndex:
    # The ISO parser also accepts "now" and "today" and would resolve them
    # against a different clock on each read of the same saved snapshot.
    if any(not re.match(r"\s*[+-]?[0-9]{4}", stamp) for stamp in timestamps):
        raise HistoryReadError(
            "timestamps_unavailable", "Each observation must have a fixed ISO date."
        )
    try:
        return pd.to_datetime(timestamps, utc=True, format="ISO8601")
    except (ValueError, OverflowError) as exc:
        raise HistoryReadError("timestamps_unavailable", str(exc)) from exc


def source_settings(
    metadata: dict[str, JsonValue], capital: float | None
) -> dict[str, JsonValue]:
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
    result["init_cash"] = capital
    return result


def returns_from_equity(equity: Iterable[float | None], capital: float) -> list[float]:
    if capital <= 0:
        raise HistoryReadError(
            "nonpositive_capital",
            "Percentage returns require positive starting capital.",
        )
    result: list[float] = []
    previous: float | None = capital
    for value in equity:
        # A final drop to zero is a -100% return. Any later interval would
        # start from zero and no longer has a percentage denominator.
        if previous == 0 or (value is not None and value < 0):
            raise HistoryReadError(
                "nonpositive_capital",
                "A percentage series cannot be inferred from negative equity "
                "or an interval starting at zero.",
            )
        if value is None or not np.isfinite(value):
            result.append(np.nan)
            # Do not bridge a missing observation: the next interval has no
            # trustworthy previous close and must stay unavailable too.
            previous = None
            continue
        current = float(value)
        if previous is None:
            result.append(np.nan)
        else:
            result.append(current / previous - 1.0)
        previous = current
    return result


def run_identity(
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
        "capital_basis": benchmark.capital_basis
        if benchmark is not None
        else "account_equity",
        "cost_basis": (
            "saved_product_benchmark_with_costs"
            if benchmark is not None
            else "saved_execution_with_costs"
        ),
        "producer_source": "saved_backtest_observations",
        "settings": settings,
    }
