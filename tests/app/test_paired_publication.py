"""Verify saved bytes, recovery, and conflicts across the two paired outputs."""

from __future__ import annotations

import hashlib
import html
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path  # noqa: TC003
from tempfile import NamedTemporaryFile
from threading import Barrier
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from tests.app.test_paired_runs import _publish_run, _timestamps
from tests.app.test_paired_signals import _publish_series, _select

from tradingdev.adapters.reporting import paired_publication
from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.artifact_service import ArtifactService
from tradingdev.app.contracts.paired_comparison import PairedComparisonResponse
from tradingdev.app.paired_comparison_service import (
    PairedComparisonError,
    PairedComparisonService,
)
from tradingdev.app.trade_history_service import TradeHistoryService

_A = {"kind": "run", "run_id": "a"}
_B = {"kind": "run", "run_id": "b"}


@pytest.fixture
def publication(
    tmp_path: Path,
) -> tuple[WorkspacePaths, SQLiteStore, PairedComparisonService]:
    workspace = WorkspacePaths(tmp_path)
    store = SQLiteStore(workspace)
    values: list[float | None] = [index / 128 for index in range(30)]
    values[3] = None
    _publish_run(workspace, store, "a", returns=values)
    _publish_run(
        workspace,
        store,
        "b",
        returns=[0.03125] * 30,
        timestamps=_timestamps(30, start=2),
    )
    return workspace, store, PairedComparisonService(workspace=workspace, store=store)


def _read_evidence(text: str, kind: str) -> dict[str, Any]:
    if kind == "artifact":
        encoded = text.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    else:
        body = text.split('<pre id="paired-analysis">', 1)[1].split("</pre>", 1)[0]
        encoded = html.unescape(
            body.replace('<span id="paired-observation-data">', "").replace(
                "</span>", ""
            )
        )
    return json.loads(encoded)  # type: ignore[no-any-return]


def test_saved_evidence_matches_the_statistic_and_each_published_hash(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def windows_default_newlines(mode: str = "w+b", **kwargs: Any) -> Any:
        if "b" not in mode and kwargs.get("newline") is None:
            kwargs["newline"] = "\r\n"
        return NamedTemporaryFile(mode=mode, **kwargs)

    monkeypatch.setattr(
        paired_publication, "NamedTemporaryFile", windows_default_newlines
    )
    workspace, store, service = publication
    lookup = ArtifactService(workspace=workspace, store=store)
    summary = service.compare(_A, _B)
    assert summary["artifact"] is summary["html_artifact"] is None
    assert not (workspace.root / "paired_comparisons").exists()
    read = TradeHistoryService.load_run
    loaded: list[str] = []

    def once(history: TradeHistoryService, run_id: str) -> Any:
        assert run_id not in loaded, "publication reread a selected run"
        loaded.append(run_id)
        return read(history, run_id)

    with monkeypatch.context() as patch:
        patch.setattr(TradeHistoryService, "load_run", once)
        first = service.compare(
            _A, _B, save_artifact=True, confidence=0.9999999999999999
        )
    assert loaded == ["a", "b"]
    again = service.compare(_A, _B, save_artifact=True, confidence=0.9999999999999999)
    changed = service.compare(_A, _B, save_artifact=True, confidence=0.90)
    saved = []
    for kind in ("artifact", "html_artifact"):
        reference = first[kind]
        assert reference == again[kind] and reference != changed[kind]
        record = store.get_artifact(reference["artifact_id"])
        assert record is not None and record["run_id"] is None
        data = Path(record["path"]).read_bytes()
        assert (
            hashlib.sha256(data).hexdigest() == record["sha256"] == reference["sha256"]
        )
        pages = []
        offset: int | None = 0
        while offset is not None:
            page = lookup.get_artifact(
                reference["artifact_id"],
                include_content=True,
                offset=offset,
                limit=512,
                expected_sha256=reference["sha256"],
            )
            assert page["success"] and page["content_page"]["offset"] == offset
            pages.append(page["content"])
            offset = page["content_page"]["next_offset"]
        document = "".join(pages)
        assert len(pages) > 1 and document.encode("utf-8") == data
        if kind == "html_artifact":
            assert "<th>99.99999999999999% 區間</th>" in document
        saved.append(_read_evidence(document, kind))
    assert saved[0] == saved[1]
    evidence = saved[0]
    audit = evidence.pop("audit")
    assert "audit" not in first
    assert evidence == first | {"artifact": None, "html_artifact": None}
    assert (
        len(audit["paired_observations"])
        == first["alignment"]["valid_observations"]
        == 28
    )
    assert audit["valid_mask"] == [index != 3 for index in range(1, 30)]
    assert sorted(item["timestamp"] for item in audit["excluded"]) == [
        _timestamps(30)[0],
        _timestamps(30)[3],
        _timestamps(31)[-1],
    ]
    expected = [
        {"timestamp": stamp, "a": i / 128, "b": 0.03125, "difference": (i - 4) / 128}
        for i, stamp in enumerate(_timestamps(30))
        if i not in (0, 3)
    ]
    assert audit["paired_observations"] == expected


def test_publication_includes_both_complete_signal_identities(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path)
    store = SQLiteStore(workspace)
    series = EvaluationSeriesStore(workspace.ml_evaluation_series)
    candidates = ["價" * 1600, "量" * 1600]
    ids = [
        _publish_series(
            workspace,
            str(i),
            ic=[0.1 * i] * 30,
            settings={"horizon": 1, "window": 3, "candidate": candidate},
        )
        for i, candidate in enumerate(candidates)
    ]
    result = PairedComparisonService(workspace, store=store).compare(
        _select(ids[0]), _select(ids[1]), save_artifact=True
    )
    assert all(
        source["metadata_status"] == "referenced" for source in result["sources"]
    )
    expected_hashes = [
        hashlib.sha256(
            (series.path_for(artifact_id) / "series.parquet").read_bytes()
        ).hexdigest()
        for artifact_id in ids
    ]
    for kind in ("artifact", "html_artifact"):
        record = store.get_artifact(result[kind]["artifact_id"])
        assert record is not None
        data = _read_evidence(Path(record["path"]).read_text(encoding="utf-8"), kind)
        assert [side["artifact_id"] for side in data["sources"]] == ids
        assert [side["settings"]["candidate"] for side in data["sources"]] == candidates
        assert [side["source_hash"] for side in data["sources"]] == expected_hashes
        assert data["result"] == result["result"]


def test_response_contract_validates_both_published_references(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, service = publication
    with pytest.raises(PairedComparisonError, match="save_artifact"):
        service.compare(_A, _B, save_artifact=1)  # type: ignore[arg-type]
    assert not (workspace.root / "paired_comparisons").exists()
    published = service.compare(_A, _B, save_artifact=True)
    PairedComparisonResponse.model_validate(published)
    for key, wrong_format in (
        ("artifact", "text/html"),
        ("html_artifact", "text/markdown"),
    ):
        with pytest.raises(ValidationError):
            PairedComparisonResponse.model_validate(published | {key: None})
        ref = published[key]
        for change in (
            {"media_type": wrong_format},
            {"sha256": "A" * 64},
            {"sha256": "0" * 63},
            {"sha256": "0" * 65},
            {"sha256": "z" * 64},
        ):
            with pytest.raises(ValidationError):
                PairedComparisonResponse.model_validate(published | {key: ref | change})
    registry = store.list_artifacts()
    unavailable = service.compare(
        _A, {"kind": "run", "run_id": "missing"}, save_artifact=True
    )
    assert unavailable["status"] == "unavailable"
    assert unavailable["artifact"] is unavailable["html_artifact"] is None
    assert store.list_artifacts() == registry
    PairedComparisonResponse.model_validate(unavailable)
    with pytest.raises(ValidationError):
        PairedComparisonResponse.model_validate(
            unavailable | {key: published[key] for key in ("artifact", "html_artifact")}
        )


def test_nonfinite_difference_preserves_both_finite_observations(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
) -> None:
    workspace, store, service = publication
    for name, value in (("positive", 1e308), ("negative", -1e308)):
        _publish_run(workspace, store, name, returns=[0.0] * 29 + [value])
    with np.errstate(over="ignore", invalid="ignore"):
        result = service.compare(
            _A | {"run_id": "positive"},
            _B | {"run_id": "negative"},
            block_size=1,
            reps=100,
            seed=11,
            save_artifact=True,
        )
    record = store.get_artifact(result["artifact"]["artifact_id"])
    assert record
    rows = _read_evidence(Path(record["path"]).read_text("utf-8"), "artifact")["audit"][
        "paired_observations"
    ]
    assert rows[-1] == {
        "timestamp": _timestamps(30)[-1],
        "a": 1e308,
        "b": -1e308,
        "difference": None,
    }


def test_partial_publication_can_be_verified_and_retried(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    workspace, store, service = publication
    register = store.create_artifact

    def reject_html_registration(**kwargs: Any) -> None:
        if kwargs["artifact_type"] == "paired_comparison_html":
            raise OSError("registry offline")
        register(**kwargs)

    with monkeypatch.context() as outage:
        outage.setattr(store, "create_artifact", reject_html_registration)
        with pytest.raises(PairedComparisonError) as failed:
            service.compare(_A, _B, save_artifact=True)
    assert failed.value.code == "artifact_publication_failed"
    assert "save_artifact=False" in str(failed.value)
    assert (
        "registry offline" not in str(failed.value)
        and "registry offline" in caplog.text
    )
    lookup = ArtifactService(workspace=workspace, store=store)
    (markdown,) = lookup.list_artifacts_page(artifact_type="paired_comparison").items
    assert lookup.list_artifacts_page(artifact_type="paired_comparison_html").total == 0
    assert markdown.sha256
    old = lookup.get_artifact(
        markdown.artifact_id,
        include_content=True,
        limit=1,
        expected_sha256=markdown.sha256,
    )
    assert old["success"] and old["content_page"]["content_sha256"] == markdown.sha256
    (orphan,) = (workspace.root / "paired_comparisons").glob("*.html")
    digest = hashlib.sha256(orphan.read_bytes()).hexdigest()
    retry = service.compare(_A, _B, save_artifact=True)
    assert (retry["artifact"]["artifact_id"], retry["artifact"]["sha256"]) == (
        markdown.artifact_id,
        markdown.sha256,
    )
    assert retry["html_artifact"]["sha256"] == digest
    html_file = lookup.get_artifact(
        retry["html_artifact"]["artifact_id"],
        include_content=True,
        limit=1,
        expected_sha256=digest,
    )
    assert (
        html_file["success"] and html_file["content_page"]["content_sha256"] == digest
    )


@pytest.mark.parametrize("conflict", ["content", "registration", "symlink"])
def test_known_html_conflict_prevents_writing_either_file(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    conflict: str,
) -> None:
    workspace, store, service = publication
    first = service.compare(_A, _B, save_artifact=True)
    md_ref, html_ref = first["artifact"], first["html_artifact"]
    md_record = store.get_artifact(md_ref["artifact_id"])
    html_record = store.get_artifact(html_ref["artifact_id"])
    assert md_record and html_record
    Path(md_record["path"]).unlink()
    html_path = Path(html_record["path"])
    with store.connection() as conn:
        conn.execute(
            "delete from artifacts where artifact_id = ?", (md_ref["artifact_id"],)
        )
    original_file = workspace.root / "original.html"
    if conflict == "symlink":
        html_path.rename(original_file)
        html_path.symlink_to(original_file)
    elif conflict == "content":
        html_path.write_bytes(b"unrelated content")
    else:
        html_path.unlink()
        store.create_artifact(
            artifact_id=html_ref["artifact_id"],
            run_id=None,
            artifact_type="paired_comparison_html",
            path=html_path,
            sha256=html_ref["sha256"],
            metadata={"owner": "unrelated"},
        )
    original = store.list_artifacts()
    with pytest.raises(PairedComparisonError) as failure:
        service.compare(_A, _B, save_artifact=True)
    assert failure.value.code == "artifact_publication_failed"
    assert store.list_artifacts() == original
    assert not Path(md_record["path"]).exists()
    if conflict == "symlink":
        assert html_path.is_symlink() and html_path.samefile(original_file)
        assert (
            hashlib.sha256(original_file.read_bytes()).hexdigest() == html_ref["sha256"]
        )
    elif conflict == "content":
        assert html_path.read_bytes() == b"unrelated content"
    else:
        assert not html_path.exists()


@pytest.mark.parametrize("matching", [True, False], ids=["same-bytes", "other-bytes"])
def test_file_created_during_publication_is_preserved(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    monkeypatch: pytest.MonkeyPatch,
    matching: bool,
) -> None:
    workspace, store, service = publication
    winner = workspace.root / "competing.md"
    link = os.link

    def competing_link(source: Path, destination: Path) -> None:
        if destination.suffix == ".md":
            winner.write_bytes(source.read_bytes() if matching else b"different")
            link(winner, destination)
        link(source, destination)

    monkeypatch.setattr(os, "link", competing_link)
    if matching:
        result = service.compare(_A, _B, save_artifact=True)
        assert (
            result["artifact"]["sha256"]
            == hashlib.sha256(winner.read_bytes()).hexdigest()
        )
        assert store.get_artifact(result["html_artifact"]["artifact_id"])
    else:
        original = store.list_artifacts()
        with pytest.raises(PairedComparisonError) as failure:
            service.compare(_A, _B, save_artifact=True)
        assert failure.value.code == "artifact_publication_failed"
        assert store.list_artifacts() == original
        assert winner.read_bytes() == b"different"
    (published,) = (workspace.root / "paired_comparisons").glob("*.md")
    assert published.samefile(winner)


def test_staging_failure_cleans_files_and_leaves_registry_unchanged(
    publication: tuple[WorkspacePaths, SQLiteStore, PairedComparisonService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, service = publication
    original = store.list_artifacts()

    def disk_failure(_: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", disk_failure)
    with pytest.raises(PairedComparisonError) as failure:
        service.compare(_A, _B, save_artifact=True)
    assert failure.value.code == "artifact_publication_failed"
    assert list((workspace.root / "paired_comparisons").iterdir()) == []
    assert store.list_artifacts() == original


def test_concurrent_immutable_registrations_preserve_the_winner(tmp_path: Path) -> None:
    store = SQLiteStore(WorkspacePaths(tmp_path))
    ready = Barrier(2)

    def register(claim: str) -> None:
        ready.wait(timeout=10)
        store.create_artifact(
            artifact_id="same",
            artifact_type="paired_comparison",
            path=tmp_path / "report.md",
            run_id=None,
            require_match=True,
            metadata={"claim": claim},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {claim: pool.submit(register, claim) for claim in ("first", "second")}
    (winner,) = (claim for claim, result in jobs.items() if result.exception() is None)
    (loser,) = (result for claim, result in jobs.items() if claim != winner)
    with pytest.raises(ValueError, match="identity differs"):
        loser.result()
    record = store.get_artifact("same")
    assert record and record["metadata"] == {"claim": winner}
