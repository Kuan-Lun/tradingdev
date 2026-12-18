"""Recorded evaluations remain readable after their producer disappears."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from tests.data_cache import seed_market_cache

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.ml_service import MLService
from tradingdev.app.paired_comparison_service import PairedComparisonService
from tradingdev.domain.ml.registry import LeaderboardStore

if TYPE_CHECKING:
    from pathlib import Path

_ROWS = 300


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspacePaths:
    paths = WorkspacePaths(tmp_path / "workspace")
    paths.ensure()
    positions = np.arange(_ROWS, dtype=float)
    close = 100.0 + 10.0 * np.sin(positions / 5.0) + positions * 0.01
    seed_market_cache(
        paths.processed_data,
        pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=_ROWS, freq="h", tz="UTC"
                ),
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": np.full(_ROWS, 10.0),
            }
        ),
    )
    return paths


def _dataset(service: MLService) -> str:
    result = service.build_dataset(
        symbol="BTC/USDT",
        timeframe="1h",
        start_date="2024-01-01",
        end_date="2024-01-31",
        feature_set="returns",
        horizon=1,
    )
    return str(result["dataset"]["dataset_id"])


def test_publication_and_leaderboard_update_share_the_series_lock(
    workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    original = LeaderboardStore.record

    def record(self: LeaderboardStore, entry: object) -> bool:
        assert service.series_store.lock.is_locked
        return original(self, entry)  # type: ignore[arg-type]

    monkeypatch.setattr(LeaderboardStore, "record", record)

    assert service.evaluate_signal(
        [value * 0.5 for value in realized],
        realized,
        dataset_id=dataset_id,
        window=20,
        record=True,
    )["recorded"]["series_artifact_id"]


def test_leaderboard_response_exposes_the_current_series_id(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    recorded = service.evaluate_signal(
        [value * 0.5 for value in realized],
        realized,
        dataset_id=dataset_id,
        window=20,
        record=True,
    )
    artifact_id = str(recorded["series_artifact_id"])

    payload = service.leaderboard("ic_mean")
    rows = [*payload["ranked"], *payload["skipped"]]
    row = next(
        item for item in rows if item["entry_id"] == recorded["recorded"]["entry_id"]
    )

    assert row["series_artifact_id"] == artifact_id


def test_saved_series_matches_the_dataset_rows_independently(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    signal = [value * 0.5 for value in realized]

    recorded = service.evaluate_signal(
        signal,
        realized,
        dataset_id=dataset_id,
        window=20,
        n_quantiles=5,
        record=True,
    )
    artifact_id = recorded["series_artifact_id"]
    assert recorded["producer_source"] == "caller_array"
    exported = service.evaluation_series_export(str(artifact_id))
    assert exported["manifest"]["producer_source"] == "caller_array"
    assert exported["manifest"]["entry_id"] == recorded["recorded"]["entry_id"]
    assert exported["manifest"]["training_status"] == "unknown"
    assert exported["manifest"]["holdout_relationship"] == "unknown"

    rows = exported["rows"]
    assert len(rows) == len(frame)
    assert [row["source_row"] for row in rows] == list(range(len(frame)))
    assert [row["timestamp"] for row in rows] == [
        timestamp.isoformat()
        for timestamp in pd.to_datetime(frame["timestamp"], utc=True)
    ]
    assert [row["signal"] for row in rows] == pytest.approx(signal)
    assert [row["realized_return"] for row in rows] == pytest.approx(realized)
    assert all(row["pearson_ic"] is None for row in rows[:19])
    assert rows[19]["pearson_ic"] is not None


def test_paired_realized_returns_ignore_opposite_signals(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    timestamps = [
        timestamp.isoformat()
        for timestamp in pd.to_datetime(frame["timestamp"], utc=True)
    ]
    magnitude = [(1 + i % 5) / 5 for i in range(len(frame))]

    def record(signal: list[float]) -> tuple[str, str]:
        response = service.evaluate_signal(
            signal, realized, dataset_id=dataset_id, window=20, record=True
        )
        exported = service.evaluation_series_export(str(response["series_artifact_id"]))
        manifest = exported["manifest"]
        assert manifest["artifact_id"] == response["series_artifact_id"]
        rows = exported["rows"]
        assert [row["signal"] for row in rows] == pytest.approx(signal)
        assert [row["timestamp"] for row in rows] == timestamps
        assert [row["realized_return"] for row in rows] == pytest.approx(realized)
        return manifest["artifact_id"], manifest["content_hash"]

    a, hash_a = record(magnitude)
    b, hash_b = record([-value for value in magnitude])
    assert a != b
    result = PairedComparisonService(workspace=workspace).compare(
        {"kind": "signal", "artifact_id": a, "column": "realized_return"},
        {"kind": "signal", "artifact_id": b, "column": "realized_return"},
    )
    assert result["status"] == "available", result
    assert [
        (source["artifact_id"], source["column"], source["source_hash"])
        for source in result["sources"]
    ] == [(a, "realized_return", hash_a), (b, "realized_return", hash_b)]
    assert result["alignment"]["valid_observations"] == len(frame)
    expected_mean = float(frame["forward_return"].mean())
    assert result["result"]["estimate_a"] == pytest.approx(expected_mean)
    assert result["result"]["estimate_b"] == pytest.approx(expected_mean)
    assert result["result"]["estimate"] == 0.0


def test_recorded_constant_windows_reproduce_the_scored_ic_summaries(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    signal = [0.2, 0.3] + [0.1] * (len(frame) - 2)

    recorded = service.evaluate_signal(
        signal, realized, dataset_id=dataset_id, window=3, record=True
    )
    rows = service.evaluation_series_export(str(recorded["series_artifact_id"]))["rows"]

    assert all(row["availability_reason"] == "constant_window" for row in rows[4:])
    assert all(row["pearson_ic"] is None for row in rows[4:])
    assert all(row["spearman_ic"] is None for row in rows[4:])
    for column, prefix in (("pearson_ic", ""), ("spearman_ic", "rank_")):
        expected = []
        # Only the two windows containing the varying prefix can be scored.
        for start in (0, 1):
            left = pd.Series(signal[start : start + 3])
            right = pd.Series(realized[start : start + 3])
            if column == "spearman_ic":
                left, right = left.rank(), right.rank()
            expected.append(float(np.corrcoef(left, right)[0, 1]))
        saved = [row[column] for row in rows if row[column] is not None]
        assert saved == pytest.approx(expected)
        mean = float(np.mean(expected))
        spread = float(np.std(expected, ddof=1))
        assert recorded["metrics"][prefix + "ic_mean"] == pytest.approx(mean)
        assert recorded["metrics"][prefix + "ic_std"] == pytest.approx(spread)
        assert recorded["metrics"][prefix + "icir"] == pytest.approx(mean / spread)


def test_manifest_binds_candidate_identity_and_declared_settings(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    recorded = service.evaluate_signal(
        [value * 0.5 for value in realized],
        realized,
        dataset_id=dataset_id,
        window=20,
        method_family="rule",
        method_name="rsi14",
        method_parameters={"threshold": 50.0},
        record=True,
    )
    manifest = service.evaluation_series_export(str(recorded["series_artifact_id"]))[
        "manifest"
    ]

    assert manifest["settings"]["candidate"] == {
        "model_id": "",
        "method_name": "rsi14",
        "parameters": {"threshold": 50.0},
    }


def test_caller_array_with_model_id_keeps_training_relationship_unknown(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    trained = service.train_model(
        dataset_id=dataset_id,
        model_kind="lightgbm_direction",
        parameters={"n_estimators": 12, "max_depth": 3, "n_jobs": 1},
    )
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    recorded = service.evaluate_signal(
        [value * 0.5 for value in realized],
        realized,
        model_id=str(trained["model"]["model_id"]),
        dataset_id=dataset_id,
        window=20,
        record=True,
    )
    manifest = service.evaluation_series_export(str(recorded["series_artifact_id"]))[
        "manifest"
    ]

    assert recorded["producer_source"] == "caller_array"
    assert manifest["training_status"] == "unknown"
    assert manifest["holdout_relationship"] == "unknown"


def test_recording_reuses_scoring_rolling_ic(
    workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tradingdev.domain.ml.evaluation.series as series_module

    def forbidden(*args: Any, **kwargs: Any) -> float:
        raise AssertionError("series recording recomputed rolling IC")

    monkeypatch.setattr(series_module, "_correlation", forbidden)
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()

    recorded = service.evaluate_signal(
        [value * 0.5 for value in realized],
        realized,
        dataset_id=dataset_id,
        window=20,
        record=True,
    )

    assert recorded["series_artifact_id"]


def test_legacy_backend_model_without_binding_keeps_unknown_status(
    workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    trained = service.train_model(
        dataset_id=dataset_id,
        model_kind="lightgbm_direction",
        parameters={"n_estimators": 12, "max_depth": 3, "n_jobs": 1},
    )
    original_identity = service._candidate_identity

    def legacy_identity(*args: Any, **kwargs: Any) -> tuple[str, dict[str, Any], str]:
        label, parameters, _ = original_identity(*args, **kwargs)
        return label, parameters, ""

    monkeypatch.setattr(service, "_candidate_identity", legacy_identity)
    recorded = service.evaluate_prediction(
        model_id=str(trained["model"]["model_id"]),
        dataset_id=dataset_id,
        window=20,
        record=True,
    )
    manifest = service.evaluation_series_export(str(recorded["series_artifact_id"]))[
        "manifest"
    ]

    assert manifest["training_status"] == "unknown"
    assert manifest["holdout_relationship"] == "unknown"


def test_series_survives_model_removal_and_reports_legacy_absence(
    workspace: WorkspacePaths,
) -> None:
    service = MLService(workspace=workspace)
    dataset_id = _dataset(service)
    trained = service.train_model(
        dataset_id=dataset_id,
        model_kind="lightgbm_direction",
        parameters={"n_estimators": 12, "max_depth": 3, "n_jobs": 1},
    )
    model_id = str(trained["model"]["model_id"])
    model_path = workspace.models / f"{model_id}.bin"
    recorded: dict[str, Any] = service.evaluate_prediction(
        model_id=model_id, dataset_id=dataset_id, window=20, record=True
    )
    artifact_id = str(recorded["series_artifact_id"])
    manifest = service.evaluation_series_export(artifact_id)["manifest"]

    assert manifest["training_dataset_id"] == dataset_id
    assert manifest["training_status"] == "fitted"
    assert manifest["holdout_relationship"] == "in_sample"

    model_path.unlink()
    loaded = service.evaluation_series_export(artifact_id)
    assert len(loaded["rows"]) == len(
        pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    )
    with pytest.raises(ValueError, match="unavailable"):
        service.evaluation_series_export("0" * 64)
