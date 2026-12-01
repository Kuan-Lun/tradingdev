"""Saved walk-forward scope identity through historical queries and reports."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from tests.app.test_submitted_research import approve
from tests.domain.test_research_walk_forward import _EXPLICIT, _artifacts

from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths, sha256_file
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.submitted_research import SubmittedResearchStore
from tradingdev.app.job_store import JobStore
from tradingdev.app.report_service import ReportService
from tradingdev.app.statistics_service import StatisticsService
from tradingdev.app.trade_history_service import HistoryReadError, TradeHistoryService
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.performance.artifacts import build_artifacts

if TYPE_CHECKING:
    from pathlib import Path

    from tradingdev.domain.performance.artifacts import (
        ObservationsBundle,
        PerformanceArtifacts,
    )


def _save_fold_run(
    jobs: JobStore,
    run_id: str,
    manifest: ExecutionManifest,
    artifacts: PerformanceArtifacts,
    *,
    with_evidence: bool,
) -> None:
    workspace = jobs.workspace
    jobs.create_job(job_id=run_id, manifest=manifest)
    jobs.store.create_run(
        run_id=run_id,
        job_id=run_id,
        strategy_id="fixture",
        artifact_dir=workspace.runs / run_id,
        metrics={},
        manifest_hash=manifest.manifest_hash,
    )
    ExecutionManifestStore(workspace).publish(run_id, manifest)
    PerformanceStore(workspace, jobs.store).publish(
        build_artifacts(
            run_id,
            manifest.manifest_hash,
            "test_summary",
            artifacts.performance.scopes,
            artifacts.observations.scopes,
        )
    )
    if not with_evidence:
        return
    evidence = approve(manifest)
    jobs.update_job(run_id, research_evidence_hash=evidence.content_hash)
    research = SubmittedResearchStore(workspace)
    path = research.publish_run(run_id, run_id, evidence, manifest)
    jobs.store.create_artifact(
        artifact_id=f"{run_id}:research_evidence",
        run_id=run_id,
        artifact_type="research_evidence",
        path=path,
        sha256=sha256_file(path),
        metadata={"job_id": run_id, "research_evidence_hash": evidence.content_hash},
    )


@pytest.mark.parametrize(
    "validation",
    [
        {"mode": "automatic", "n_splits": 3},
        _EXPLICIT,
        {"mode": "purged", "n_splits": 3, "label_horizon": 1},
    ],
)
def test_saved_flat_settings_survive_trade_queries_and_html_without_reexecution(
    tmp_path: Path,
    validation: dict[str, Any],
) -> None:
    current, artifacts = _artifacts(validation)
    flat = {
        "train_start": None,
        "train_end": None,
        "test_start": None,
        "test_end": None,
        "n_splits": 3,
        "train_ratio": 0.8,
        "expanding": False,
        "target_metric": "sharpe_ratio",
        "label_horizon": 0,
        "embargo_bars": 0,
        "purged_split": validation["mode"] == "purged",
        **{
            key: value
            for key, value in current.config_copy()["validation"].items()
            if key != "mode"
        },
    }
    if validation["mode"] == "purged":
        # Old purged runs accepted and ignored even reversed/partial dates.
        flat.update(train_start="2030-01-01", train_end="2020-01-01")
    payload = current.model_dump(mode="json", exclude={"manifest_hash"})
    payload["config"]["validation"] = flat
    manifest = ExecutionManifest.model_validate(
        {
            **payload,
            "manifest_hash": ExecutionManifest._digest(payload),
        }
    )
    frozen = manifest.model_dump(mode="json")
    with pytest.raises(ValueError, match="mode"):
        manifest.config_for_execution()
    with pytest.raises(ValueError, match="mode"):
        ExecutionManifest.create(
            kind="walk_forward",
            config=manifest.config_copy(),
            strategy_execution=manifest.strategy_execution,
        )
    workspace = WorkspacePaths(tmp_path / "workspace")
    jobs = JobStore(workspace=workspace)
    _save_fold_run(jobs, "job", manifest, artifacts, with_evidence=True)
    saved = {
        path: path.read_bytes()
        for path in (workspace.runs / "job").iterdir()
        if path.is_file()
    }
    history = TradeHistoryService(workspace=workspace, store=jobs.store)
    loaded = history.load_run("job")
    assert loaded.manifest is not None
    assert loaded.manifest.model_dump(mode="json") == frozen
    trades = history.get_run_trades("job", scope="fold/0/test")
    assert trades["success"], trades
    report = ReportService(workspace=workspace, store=jobs.store).generate_report(
        ["job"],
        sections=["settings", "research", "trades"],
    )
    assert report["success"], report
    assert all(path.read_bytes() == content for path, content in saved.items())
    assert manifest.model_dump(mode="json") == frozen


@pytest.mark.parametrize(
    ("approved", "invalid"),
    [(True, "today"), (False, "2024-02"), (False, "2024-02-01T00:00:00Z")],
)
def test_unselected_invalid_bar_time_blocks_structured_reads(
    tmp_path: Path, approved: bool, invalid: str
) -> None:
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    manifest, artifacts = _artifacts(_EXPLICIT)
    _save_fold_run(jobs, "old", manifest, artifacts, with_evidence=approved)
    history = TradeHistoryService(workspace=jobs.workspace, store=jobs.store)
    assert history.load_scope("old", "fold/0/test").scope_id == "fold/0/test"

    # Simulate registered historical bytes from before fixed dates were required.
    path = jobs.workspace.runs / "old" / "observations.json"
    saved = json.loads(path.read_bytes())
    saved["scopes"]["fold/0/train"]["timestamps"][-1] = invalid
    path.write_text(json.dumps(saved), encoding="utf-8")
    digest = sha256_file(path)
    with jobs.store.connection() as connection:
        updated = connection.execute(
            "UPDATE artifacts SET sha256=? WHERE artifact_id=?",
            (digest, "old:observations_json"),
        )
        assert updated.rowcount == 1

    with pytest.raises(HistoryReadError, match="fixed ISO date|canonical UTC") as exc:
        history.load_scope("old", "fold/0/test")
    assert exc.value.code == "performance_artifact_invalid"
    assert "get_run_metrics" in str(exc.value)
    statistics = StatisticsService(workspace=jobs.workspace, store=jobs.store)
    result = statistics.analyze("old", "fold/0/test")
    assert result["success"] is False and result["code"] == exc.value.code
    reports = ReportService(workspace=jobs.workspace, store=jobs.store)
    report = reports.generate_report(["old"], sections=[])
    assert report["success"] is False and report["code"] == exc.value.code
    assert not (jobs.workspace.root / "reports").exists()
    assert not any(
        item["artifact_type"] == "research_report_html"
        for item in jobs.store.list_artifacts()
    )
    assert sha256_file(path) == digest


def test_changed_performance_file_preserves_its_own_history_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    manifest, artifacts = _artifacts(_EXPLICIT)
    _save_fold_run(jobs, "old", manifest, artifacts, with_evidence=False)
    read_observations = PerformanceStore.load_observations

    def change_performance(store: PerformanceStore, run_id: str) -> ObservationsBundle:
        (jobs.workspace.runs / run_id / "performance.json").write_bytes(b"{}")
        return read_observations(store, run_id)

    monkeypatch.setattr(PerformanceStore, "load_observations", change_performance)
    history = TradeHistoryService(workspace=jobs.workspace, store=jobs.store)
    with pytest.raises(HistoryReadError, match="valid performance artifact") as exc:
        history.load_scope("old", "fold/0/test")
    assert exc.value.code == "performance_artifact_invalid"
    assert "get_run_metrics" not in str(exc.value)
