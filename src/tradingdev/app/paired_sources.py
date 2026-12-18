"""Read selected run observations once per comparison and bind their identities."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import TypeAdapter, ValidationError

from tradingdev.app.trade_history_service import HistoryReadError
from tradingdev.domain.backtest.schemas import BacktestConfig
from tradingdev.domain.performance.artifacts import observation_time_index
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
    settings = source_settings(scope)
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
    try:
        return observation_time_index(timestamps)
    except (ValueError, OverflowError) as exc:
        raise HistoryReadError("timestamps_unavailable", str(exc)) from exc


_ANNUAL_SETTINGS = {
    key: TypeAdapter[float | None](
        BacktestConfig.model_fields[key].rebuild_annotation()
    )
    for key in ("periods_per_year", "risk_free_rate")
}


def _definition_value(key: str, value: JsonValue) -> str | float | None:
    if key == "frequency":
        cadence = declared_cadence(value)
        if cadence == "unsupported":
            raise HistoryReadError("frequency_unknown", "Invalid frozen frequency")
        return cadence
    if key in _ANNUAL_SETTINGS:
        try:
            _ANNUAL_SETTINGS[key].validate_python(value, strict=True)
        except ValidationError as exc:
            raise HistoryReadError(
                "incompatible_definitions", f"Invalid frozen {key}"
            ) from exc
    if value is None or (
        isinstance(value, (float, int)) and not isinstance(value, bool)
    ):
        return value
    raise HistoryReadError("incompatible_definitions", f"Invalid frozen {key}")


def source_settings(scope: LoadedHistoryScope) -> dict[str, JsonValue]:
    # optimization_backtest changes only the split dates. Read the common
    # frozen fields directly: constructing BacktestConfig would add defaults.
    return _saved_settings(
        scope.performance.metadata,
        scope.observations.init_cash,
        f"{scope.run['run_id']}#{scope.scope_id}",
        backtest=(scope.execution_config or {}).get("backtest"),
    )


def benchmark_settings(benchmark: BenchmarkScope) -> dict[str, JsonValue]:
    return _saved_settings(benchmark.metadata, benchmark.init_cash, "product benchmark")


def _saved_settings(
    metadata: dict[str, JsonValue],
    capital: float | None,
    source: str,
    *,
    backtest: JsonValue = None,
) -> dict[str, JsonValue]:
    metric = metadata.get("settings")
    metric = metric if isinstance(metric, dict) else {}
    context = metadata.get("execution_context")
    execution = [record for record in (context, backtest) if isinstance(record, dict)]
    result: dict[str, JsonValue] = {
        key: metric[key]
        for key in (
            "return_std_ddof",
            "terminal_close_policy",
            "trade_scope",
            "calendar_timezone",
        )
        if key in metric
    }
    for key, metric_key, execution_key in (
        ("frequency", "frequency", "timeframe"),
        ("periods_per_year", "periods_per_year", "periods_per_year"),
        ("risk_free_rate", "risk_free_rate", "risk_free_rate"),
        ("init_cash", "initial_cash", "init_cash"),
    ):
        values = [metric[metric_key]] if metric_key in metric else []
        values.extend(
            record[execution_key] for record in execution if execution_key in record
        )
        if key == "init_cash":
            values = [value for value in [capital, *values] if value is not None]
        if not values:
            continue
        if len({_definition_value(key, value) for value in values}) != 1:
            raise HistoryReadError(
                "frequency_mismatch"
                if key == "frequency"
                else "incompatible_definitions",
                f"Conflicting frozen {key} in {source}",
            )
        result[key] = values[0]
    # Configured capital is corroboration, never a replacement denominator.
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
        "dataset_id": benchmark.dataset_id
        if benchmark is not None
        else loaded.run.get("dataset_id"),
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
        "producer_source": "saved_product_benchmark"
        if benchmark is not None
        else "saved_backtest_observations",
        "settings": settings,
    }
