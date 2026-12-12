"""Saved walk-forward scope identity through historical queries and reports."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from tests.app.test_submitted_research import approve
from tests.domain.test_research_walk_forward import _EXPLICIT, _artifacts

from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths, sha256_file
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.submitted_research import SubmittedResearchStore
from tradingdev.app.artifact_service import ArtifactService
from tradingdev.app.job_store import JobStore
from tradingdev.app.paired_comparison_service import PairedComparisonService
from tradingdev.app.report_service import ReportService
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.performance.artifacts import ScopeObservations, build_artifacts

if TYPE_CHECKING:
    from pathlib import Path

    from tradingdev.domain.performance.artifacts import PerformanceArtifacts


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


def _paired_fold_artifacts(
    periods_per_year: float = 365,
) -> tuple[ExecutionManifest, PerformanceArtifacts]:
    manifest, artifacts = _artifacts(_EXPLICIT)
    config = manifest.config_copy()
    config["backtest"]["periods_per_year"] = periods_per_year
    manifest = ExecutionManifest.create(
        kind="walk_forward",
        config=config,
        strategy_execution=manifest.strategy_execution,
    )
    config = manifest.config_copy()
    for scope_id, month in (("fold/0/train", 1), ("fold/0/test", 7)):
        start = datetime(2024, month, 1, tzinfo=UTC)
        timestamps = [(start + timedelta(hours=i)).isoformat() for i in range(30)]
        artifacts.performance.scopes[scope_id].metadata["settings"] = {
            "frequency": "1h"
        }
        artifacts.performance.scopes[scope_id].metadata["execution_context"] = {
            **config["backtest"],
            "random_seed": config["random_seed"],
        }
        artifacts.observations.scopes[scope_id] = ScopeObservations(
            init_cash=10000,
            equity_curve=[10000] * len(timestamps),
            returns=[0.0] * len(timestamps),
            timestamps=timestamps,
            trades=[],
        )
    return manifest, build_artifacts(
        "job",
        manifest.manifest_hash,
        "test_summary",
        artifacts.performance.scopes,
        artifacts.observations.scopes,
    )


def test_approved_test_folds_with_different_annual_counts_are_incompatible(
    tmp_path: Path,
) -> None:
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    comparison = PairedComparisonService(workspace=jobs.workspace, store=jobs.store)
    for run_id, periods in (("a", 252), ("b", 365)):
        manifest, artifacts = _paired_fold_artifacts(periods)
        _save_fold_run(jobs, run_id, manifest, artifacts, with_evidence=True)
    result = comparison.compare(
        {"kind": "run", "run_id": "a", "scope": "fold/0/test"},
        {"kind": "run", "run_id": "b", "scope": "fold/0/test"},
        mode="inferential",
        reps=100,
    )
    assert result["status"] == "unavailable", result
    assert result["unavailable"]["reason"] == "incompatible_definitions"
    assert result["result"] is None and result["claim_scope"] == "in_sample_or_unknown"
    assert [source["settings"]["periods_per_year"] for source in result["sources"]] == [
        252,
        365,
    ]


def test_paired_scope_requires_verified_research_for_both_runs(tmp_path: Path) -> None:
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    comparison = PairedComparisonService(workspace=jobs.workspace, store=jobs.store)
    manifest, artifacts = _paired_fold_artifacts()
    for run_id in ("verified-a", "verified-b", "legacy"):
        _save_fold_run(
            jobs, run_id, manifest, artifacts, with_evidence=run_id != "legacy"
        )
    for a, b, scope_id, expected in (
        ("verified-a", "verified-b", "fold/0/test", "verified_out_of_sample"),
        ("verified-a", "legacy", "fold/0/test", "in_sample_or_unknown"),
        ("legacy", "verified-b", "fold/0/test", "in_sample_or_unknown"),
        ("verified-a", "verified-b", "fold/0/train", "in_sample_or_unknown"),
    ):
        result = comparison.compare(
            {"kind": "run", "run_id": a, "scope": scope_id},
            {"kind": "run", "run_id": b, "scope": scope_id},
            mode="inferential",
            reps=100,
        )
        assert result["status"] == "available", result
        assert result["claim_scope"] == expected


@pytest.mark.parametrize(("approved", "relative"), [(True, "today"), (False, "now")])
def test_unselected_relative_time_invalidates_registered_observations(
    tmp_path: Path, approved: bool, relative: str
) -> None:
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    manifest, artifacts = _paired_fold_artifacts()
    _save_fold_run(jobs, "old", manifest, artifacts, with_evidence=approved)
    history = TradeHistoryService(workspace=jobs.workspace, store=jobs.store)
    assert history.load_scope("old", "fold/0/test").scope_id == "fold/0/test"
    comparison = PairedComparisonService(history=history)
    selection = {"kind": "run", "run_id": "old", "scope": "fold/0/test"}
    assert comparison.compare(selection, selection, reps=100)["status"] == "available"

    # Simulate registered historical bytes from before fixed dates were required.
    path = jobs.workspace.runs / "old" / "observations.json"
    saved = json.loads(path.read_bytes())
    saved["scopes"]["fold/0/train"]["timestamps"][-1] = relative
    digest = _replace_registered_observations(jobs, "old", json.dumps(saved).encode())

    rejected = comparison.compare(selection, selection, reps=100)
    assert rejected["status"] == "unavailable"
    assert rejected["unavailable"]["reason"] == "performance_artifact_invalid"
    assert rejected["result"] is None

    failure = history.get_run_equity("old", scope="fold/0/test")
    assert failure["code"] == "performance_artifact_invalid"
    assert "fixed ISO date" in failure["error"]
    assert "fold/0/train" in failure["error"]
    assert "before scope selection" in failure["error"]
    artifact_id = "old:observations_json"
    assert (
        f"get_artifact(artifact_id='{artifact_id}', include_content=true, "
        f"expected_sha256='{digest}')"
    ) in failure["error"]
    reader = ArtifactService(workspace=jobs.workspace, store=jobs.store)
    raw = reader.get_artifact(artifact_id, include_content=True, expected_sha256=digest)
    assert relative in raw["content"]
    assert sha256_file(path) == digest

    path.write_text("{}", encoding="utf-8")
    changed = reader.get_artifact(
        artifact_id, include_content=True, expected_sha256=digest
    )
    assert changed["code"] == "artifact_content_changed"
    assert "content" not in changed


def test_non_utf8_observations_do_not_offer_text_recovery(tmp_path: Path) -> None:
    jobs = JobStore(workspace=WorkspacePaths(tmp_path / "workspace"))
    manifest, artifacts = _artifacts(_EXPLICIT)
    _save_fold_run(jobs, "old", manifest, artifacts, with_evidence=False)
    _replace_registered_observations(jobs, "old", b"\xff")
    history = TradeHistoryService(workspace=jobs.workspace, store=jobs.store)
    failure = history.get_run_equity("old", scope="fold/0/test")
    assert failure["code"] == "performance_artifact_invalid"
    assert "get_artifact" not in failure["error"]


def _replace_registered_observations(
    jobs: JobStore, run_id: str, content: bytes
) -> str:
    path = jobs.workspace.runs / run_id / "observations.json"
    path.write_bytes(content)
    digest = sha256_file(path)
    with jobs.store.connection() as connection:
        updated = connection.execute(
            "UPDATE artifacts SET sha256=? WHERE artifact_id=?",
            (digest, f"{run_id}:observations_json"),
        )
        assert updated.rowcount == 1
    return digest
