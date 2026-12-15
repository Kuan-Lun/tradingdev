"""ML report selection and bounded results through real MCP registration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from mcp.server import MCPServer
from mcp_types import CallToolResult
from tests.data_cache import seed_market_cache

from tradingdev.adapters.storage.filesystem import WorkspacePaths, sha256_file
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.artifact_service import ArtifactService
from tradingdev.app.contracts.reports import ReportResponse
from tradingdev.app.ml_service import MLService
from tradingdev.app.report_service import ReportService
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.domain.ml.leaderboard import (
    EvaluationContext,
    LeaderboardEntry,
    ProducerSource,
)
from tradingdev.domain.ml.registry import LeaderboardStore
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import artifacts, history, ml


@pytest.fixture(params=[MCPServer, StrictMCPServer], ids=["sdk", "strict"])
def context(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService]:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    reports = ReportService(workspace=workspace, store=store)
    server: MCPServer = request.param("ml-report-test")
    history.register(
        server, TradeHistoryService(workspace=workspace, store=store), reports
    )
    return workspace, store, server, reports


async def _call(
    server: MCPServer, arguments: dict[str, Any], name: str = "generate_report"
) -> dict[str, Any]:
    result = await server.call_tool(name, arguments)
    assert isinstance(result, CallToolResult)
    payload = result.structured_content
    assert isinstance(payload, dict)
    tool = next(tool for tool in await server.list_tools() if tool.name == name)
    assert tool.output_schema is not None
    Draft202012Validator(tool.output_schema).validate(payload)
    response = payload.get("result", payload)
    assert isinstance(response, dict)
    return response


def _record(
    workspace: WorkspacePaths,
    scores: tuple[tuple[str, float | None], ...] = (
        ("candidate", 0.2),
        ("unavailable", None),
    ),
) -> list[str]:
    board = LeaderboardStore(workspace.ml_leaderboard)
    for entry_id, score in scores:
        board.record(
            LeaderboardEntry(
                entry_id=entry_id,
                label=f"候選 {entry_id}",
                context=EvaluationContext(
                    symbol="BTC/USDT",
                    timeframe="1h",
                    start_date="2024-01-01",
                    end_date="2024-02-01",
                    horizon=1,
                    window=20,
                    feature_set="returns",
                    code_fingerprint="recorded-feature-code",
                    data_fingerprint="recorded-data-content",
                ),
                metrics={"ic_mean": score, "beta": 1.2},
                n_observations=200,
                model_id=f"model-{entry_id}",
                dataset_id="recorded-dataset",
                signal_fingerprint=f"signal-{entry_id}",
                producer_source=(
                    ProducerSource.CALLER_ARRAY
                    if entry_id == "candidate"
                    else ProducerSource.UNKNOWN
                ),
            )
        )
    return [entry_id for entry_id, _ in scores]


def test_ml_report_schema_discovers_selection_and_limits(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
) -> None:
    workspace, _, server, _ = context
    ml.register(server, MLService(workspace))

    async def check() -> None:
        tools = {tool.name: tool for tool in await server.list_tools()}
        tool = tools["generate_report"]
        Draft202012Validator.check_schema(tool.input_schema)
        properties = tool.input_schema["properties"]
        assert properties["ml_ranking_metric"]["default"] == "ic_mean"
        assert properties["ml_allow_parameter_axes"]["default"] is False
        assert properties["ml_entry_ids"]["default"] is None
        Draft202012Validator(tool.input_schema).validate(
            {"ml_entry_ids": ["candidate"], "sections": ["ml"]}
        )
        assert tool.description is not None
        assert "rank_candidates" in tool.description
        assert "signal." in tool.description
        assert "bare name as ml_ranking_metric" in tool.description
        assert "leaderboard" not in tool.description
        assert "evaluate_signal" in tool.description
        assert "1..50 distinct" in tool.description
        assert "not a backtest" in tool.description
        description = " ".join(tool.description.lower().split())
        assert "without a series reference" in description
        assert "saved metrics" in description
        assert "publication" in description and "reuse" in description
        assert re.search(r"recheck.*current.*references", description)
        assert re.search(r"mismatch.*block both", description)
        assert "report_generation_failed" in description and "ic reason" in description
        assert "operator" in description and "original reference" in description
        assert "stop attributing" in description
        assert "original html" in description and "readable" in description
        assert "never regenerate" in description
        assert "may cite another version" in description
        assert "omits per-point ml rows" in description
        assert "final answer" in description
        contract = await _call(server, {}, "get_ml_contract")
        links = set(re.findall(r"\bguidance\.(\w+)", description))
        for key in (
            "reports",
            "ranking",
            "evaluation_series",
            "evaluation_series_recovery",
        ):
            assert key in links
            assert contract["guidance"][key]
        assert "guidance.ranking with ml_" in description
        assert "market_comparison" in description and "skips and caveats" in description
        reports = contract["guidance"]["reports"].lower()
        parts = reports.split(". ")
        for name in ("get_report_sections", "generate_report"):
            assert name in tools and name in reports
        for text in (description, reports):
            assert "n_quantiles" not in text
        assert re.search(r"scope checks?.*ids.*provenance", reports)
        for term in ("row count", "method", "parameters", "python equality", "scoring"):
            assert term in reports
        assert re.search(r"skip\w*.*kind.*dataset_hash.*data_fingerprint", reports)
        assert re.search(r"custom fold\w*.*may pass", reports)
        errors = next(part for part in parts if "uncoded" in part)
        assert (
            ("invalid" in errors or "malformed" in errors)
            and "metadata" in errors
            and "fold" in errors
        )
        assert "no version proof" in reports
        assert "ml_entry_ids from rank_candidates" in description
        assert "section ids with get_report_sections" in description
        assert "never regenerate" in reports and "report:<report_id>:html" in reports
        assert re.search(r"only if.*unknown.*list_artifacts", reports)
        assert "research_report_html" in reports and "without run_id" in reports
        trust = next(part for part in parts if "artifact.sha256" in part)
        assert "no expected_sha256" in trust
        assert (
            "match artifact.sha256 to trusted original html publication hash" in trust
        )
        failure = next(part for part in parts if "mismatch" in part)
        assert all(term in failure for term in ("missing", "stop", "unconfirmed"))
        page = next(p for p in parts if "get_artifact(include_content=true)" in p)
        for term in ("same artifact_id", "trusted expected_sha256", "each page"):
            assert term in page
        assert all(t in page for t in ("offset 0", "content_page.next_offset", "null"))
        assert "utf-8" in reports and "unchanged" in reports
        fallback = next(part for part in parts if "get_artifact_download" in part)
        assert re.search(r"capacity.*http only.*get_artifact_download", fallback)
        assert all(term in fallback for term in ("same id/hash", "help", "limits"))
        download = next(part for part in parts if "full download" in part)
        assert re.search(r"verify.*download.*host file hash.*unconfirmed", download)
        assert re.search(r"link only if[^.]*reader can open", reports)
        assert "ml.scopes[scope_id=entry_id].metadata.series_artifact_id" in reports
        assert "evaluate_signal(record=true).series_artifact_id" in reports
        assert "independent report/version/evaluation link" in reports
        assert "manifest.kind=signal_evaluation" in reports
        attribution = next(part for part in parts if "unreadable" in part)
        for term in ("wrong kind", "id/summary/hash alone", "attribution unconfirmed"):
            assert term in attribution

    asyncio.run(check())


@pytest.mark.parametrize(
    "selection", [{}, {"run_ids": ["run"]}, {"comparison_job_id": "comparison"}]
)
def test_ml_report_tool_delegates_explicit_selection_and_preserves_summary(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
    monkeypatch: pytest.MonkeyPatch,
    selection: dict[str, Any],
) -> None:
    response = {
        "success": True,
        "report_id": "report",
        "artifact_id": "html",
        "manifest_artifact_id": "manifest",
        "path": "報告.html",
        "sha256": "digest",
        "run_ids": selection.get("run_ids", []),
        "ml_entry_ids": ["candidate", "unavailable"],
        "comparison_job_id": selection.get("comparison_job_id"),
        "navigation_instructions": "查看 ML 候選與缺值。",
        "scope_count": 2,
    }

    def generate(run_ids: list[str] | None, **options: Any) -> dict[str, Any]:
        assert run_ids == selection.get("run_ids")
        assert options == {
            "sections": ["ml"],
            "commentary": [{"title": "觀察", "text": "保留缺值。"}],
            "analysis": None,
            "comparison_job_id": selection.get("comparison_job_id"),
            "ml_entry_ids": ["candidate", "unavailable"],
            "ml_ranking_metric": "rank_ic_mean",
            "ml_allow_parameter_axes": True,
            "ml_allow_mixed": False,
            "ml_require_verified_baseline": True,
        }
        return response

    monkeypatch.setattr(context[3], "generate_report", generate)
    payload = asyncio.run(
        _call(
            context[2],
            {
                **selection,
                "sections": ["ml"],
                "commentary": [{"title": "觀察", "text": "保留缺值。"}],
                "analysis": None,
                "ml_entry_ids": ["candidate", "unavailable"],
                "ml_ranking_metric": "rank_ic_mean",
                "ml_allow_parameter_axes": True,
                "ml_require_verified_baseline": True,
            },
        )
    )
    assert payload == response
    assert "html" not in payload and "scopes" not in payload


def test_ml_report_tool_preserves_service_failures(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = {
        "success": False,
        "code": "ml_entry_not_found",
        "error": "Saved ML entry is unavailable",
    }

    def generate(_: list[str] | None, **options: Any) -> dict[str, Any]:
        assert options["ml_entry_ids"] == ["missing"]
        return response

    monkeypatch.setattr(context[3], "generate_report", generate)
    assert asyncio.run(_call(context[2], {"ml_entry_ids": ["missing"]})) == response


def test_ml_only_report_is_a_registered_artifact_through_mcp(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
) -> None:
    workspace, store, server, _ = context
    entry_ids = _record(workspace)
    original = (workspace.ml_leaderboard / "leaderboard.jsonl").read_bytes()
    arguments = {"ml_entry_ids": entry_ids}
    report = ReportResponse.model_validate(asyncio.run(_call(server, arguments)))
    assert report.run_ids == []
    assert report.ml_entry_ids == entry_ids
    assert report.scope_count == 2
    path = Path(report.path)
    assert path.is_relative_to(workspace.root / "reports")
    assert sha256_file(path) == report.sha256
    content = path.read_text(encoding="utf-8")
    encoded = content.split("<script id='report-data' type='application/json'>", 1)[1]
    payload = json.loads(encoded.split("</script>", 1)[0])
    assert payload["runs"] == []
    assert payload["sections"] == ["ml"]
    scopes = payload["ml"]["scopes"]
    assert [scope["scope_id"] for scope in scopes] == entry_ids
    assert [scope["metadata"]["producer_source"] for scope in scopes] == [
        "caller_array",
        "unknown",
    ]
    assert scopes[1]["values"]["ic_mean"] is None
    assert scopes[1]["observations"] is None
    assert "candidate" in content and "unavailable" in content
    assert "ML" in report.navigation_instructions
    artifacts.register(server, ArtifactService(workspace=workspace, store=store))
    metadata = asyncio.run(
        _call(server, {"artifact_id": report.artifact_id}, "get_artifact")
    )
    assert metadata["artifact"]["sha256"] == report.sha256
    manifest_artifact = store.get_artifact(report.manifest_artifact_id)
    assert manifest_artifact is not None
    manifest = json.loads(Path(manifest_artifact["path"]).read_text(encoding="utf-8"))
    assert manifest["ml_entry_ids"] == entry_ids
    assert manifest["ml"] == payload["ml"]
    assert (
        ReportResponse.model_validate(asyncio.run(_call(server, arguments))) == report
    )
    assert (workspace.ml_leaderboard / "leaderboard.jsonl").read_bytes() == original


@pytest.mark.parametrize(
    "selection",
    [[], ["candidate", "candidate"], [f"candidate-{index}" for index in range(51)]],
)
def test_invalid_ml_selection_does_not_publish_a_report(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
    selection: list[str],
) -> None:
    workspace, _, server, _ = context
    _record(workspace)
    result = asyncio.run(_call(server, {"ml_entry_ids": selection}))
    assert result["success"] is False
    assert result["code"] == "invalid_report_ml_selection"
    assert not list((workspace.root / "reports").glob("**/*.html"))


def test_unknown_ml_entry_does_not_publish_a_partial_report(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
) -> None:
    workspace, _, server, _ = context
    _record(workspace)
    result = asyncio.run(_call(server, {"ml_entry_ids": ["candidate", "missing"]}))
    assert result["success"] is False
    assert result["code"] == "ml_entry_not_found"
    assert not list((workspace.root / "reports").glob("**/*.html"))


@pytest.fixture
def market_service(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
) -> MLService:
    workspace = context[0]
    close = 100 + 2 * np.sin(np.arange(90) / 4)
    seed_market_cache(
        workspace.processed_data,
        pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=90, freq="h", tz="UTC"
                ),
                "open": close,
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "volume": 25.0,
            }
        ),
    )
    return MLService(workspace)


def _dataset(service: MLService, horizon: int) -> dict[str, Any]:
    summary: dict[str, Any] = service.build_dataset(
        symbol="BTC/USDT",
        timeframe="1h",
        start_date="2024-01-01",
        end_date="2024-01-04",
        feature_set="returns",
        horizon=horizon,
    )["dataset"]
    return summary


async def _published_series_ids(
    server: MCPServer, report: dict[str, Any]
) -> dict[str, str]:
    identity = {"artifact_id": f"report:{report['report_id']}:html"}
    assert identity["artifact_id"] == report["artifact_id"]
    metadata = await _call(server, identity, "get_artifact")
    digest = metadata["artifact"]["sha256"]
    assert digest and digest == report["sha256"]
    offset = 0
    pages = []
    while True:
        page = await _call(
            server,
            {
                **identity,
                "expected_sha256": digest,
                "include_content": True,
                "offset": offset,
            },
            "get_artifact",
        )
        pages.append(page["content"])
        next_offset = page["content_page"]["next_offset"]
        if next_offset is None:
            break
        assert next_offset > offset
        offset = next_offset
    marker = "<script id='report-data' type='application/json'>"
    html = "".join(pages)
    assert hashlib.sha256(html.encode("utf-8")).hexdigest() == digest
    encoded = html.split(marker, 1)[1]
    data = json.loads(encoded.split("</script>", 1)[0])
    assert data["navigation_instructions"] == report["navigation_instructions"]
    assert data["ml"]["entry_ids"] == report["ml_entry_ids"]
    scopes = data["ml"]["scopes"]
    return {
        scope["scope_id"]: scope["metadata"]["series_artifact_id"] for scope in scopes
    }


def test_reports_cite_the_series_recorded_at_each_publication(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
    market_service: MLService,
) -> None:
    workspace, store, server, _ = context
    artifacts.register(server, ArtifactService(workspace=workspace, store=store))
    ml.register(server, market_service)
    dataset = _dataset(market_service, horizon=1)
    returns = pd.read_parquet(dataset["path"])["forward_return"].tolist()

    def publish(signal: list[float]) -> tuple[str, str, dict[str, Any]]:
        recorded = market_service.evaluate_signal(
            signal,
            returns,
            dataset_id=dataset["dataset_id"],
            window=12,
            method_name="candidate",
            record=True,
        )
        entry_id = recorded["recorded"]["entry_id"]
        report = asyncio.run(_call(server, {"ml_entry_ids": [entry_id]}))
        assert report["success"], report
        return entry_id, recorded["series_artifact_id"], report

    signal = [float(index) for index in range(len(returns))]
    entry_id, first_id, first_report = publish(signal)
    same_entry, second_id, second_report = publish([-value for value in signal])
    assert entry_id == same_entry
    assert first_id and second_id and first_id != second_id
    (market_service.series_store.path_for(first_id) / "series.parquet").unlink()
    for expected, report in ((first_id, first_report), (second_id, second_report)):
        citations = asyncio.run(_published_series_ids(server, report))
        assert citations == {entry_id: expected}
        page = asyncio.run(
            _call(
                server,
                {"artifact_id": citations[entry_id], "limit": 1},
                "get_evaluation_series_page",
            )
        )
        if expected == first_id:
            assert page["success"] is False and page["code"] == "series_unavailable"
        else:
            assert page["success"] and len(page["rows"]) == 1
            assert page["manifest"]["kind"] == "signal_evaluation"


def test_mcp_horizon_check_is_frozen_in_the_report(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
    market_service: MLService,
) -> None:
    workspace, store, server, _ = context
    ml.register(server, market_service)
    artifacts.register(server, ArtifactService(workspace=workspace, store=store))
    series_ids: dict[str, str] = {}
    for horizon in (1, 3):
        summary = _dataset(market_service, horizon)
        values = pd.read_parquet(summary["path"])["forward_return"].tolist()
        result = market_service.evaluate_signal(
            values, values, window=12, record=True, dataset_id=summary["dataset_id"]
        )
        series_ids[result["recorded"]["entry_id"]] = result["series_artifact_id"]

    async def workflow() -> None:
        board = await server.call_tool(
            "rank_candidates",
            {
                "metric": "signal.ic_mean",
                "allow_parameter_axes": True,
                "require_verified_baseline": True,
                "limit": 1,
            },
        )
        assert isinstance(board, CallToolResult)
        assert isinstance(board.structured_content, dict)
        response = board.structured_content.get("result", board.structured_content)
        assert response["success"], response
        assert response["n_candidates"] == 2 and len(response["ranked"]) == 1
        comparison = response["market_comparison"]
        assert comparison["raw_baseline"]["status"] == "verified"
        assert comparison["evaluation_rows"]["status"] == "mismatch"
        options = {
            "ml_entry_ids": list(reversed(series_ids)),
            "ml_allow_parameter_axes": True,
            "ml_require_verified_baseline": True,
        }
        report = await _call(server, options)
        assert report["success"], report
        html_path = Path(report["path"])
        manifest_path = html_path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["ml"]["market_comparison"] == comparison
        original = html_path.read_text()
        assert "共用原始行情基線" in original
        assert "實際評估列一致性" in original
        # Corrupt the source after publication. The fixed comparison is preserved,
        # while a newly requested report must refuse the corrupted source.
        parquet = Path(summary["path"])
        parquet.write_bytes(parquet.read_bytes() + b"modified")
        rejected = await _call(server, options)
        assert rejected["code"] == "report_ml_evidence_invalid"
        assert html_path.read_text() == original
        assert json.loads(manifest_path.read_text()) == manifest
        listed = await _call(
            server, {"artifact_type": "research_report_html"}, "list_artifacts"
        )
        candidates = {item["artifact_id"] for item in listed["items"]}
        assert report["artifact_id"] in candidates
        assert await _published_series_ids(server, report) == series_ids
        with html_path.open("ab") as file:
            file.write(b"changed after publication")
        changed = await _call(
            server,
            {
                "artifact_id": report["artifact_id"],
                "expected_sha256": report["sha256"],
                "include_content": True,
            },
            "get_artifact",
        )
        assert changed["success"] is False
        assert changed["code"] == "artifact_content_changed"

    asyncio.run(workflow())


def test_rank_candidates_and_report_agree_on_the_same_saved_set(
    context: tuple[WorkspacePaths, SQLiteStore, MCPServer, ReportService],
) -> None:
    workspace, _, server, _ = context
    entry_ids = _record(
        workspace,
        (("second", 0.2), ("unavailable", None), ("third", 0.1), ("first", 0.2)),
    )
    ml.register(server, MLService(workspace))

    async def workflow() -> None:
        board = await server.call_tool(
            "rank_candidates", {"metric": "signal.ic_mean", "limit": 50}
        )
        assert isinstance(board, CallToolResult)
        assert isinstance(board.structured_content, dict)
        ranking = board.structured_content.get("result", board.structured_content)
        assert ranking["success"], ranking
        report = await _call(server, {"ml_entry_ids": entry_ids})
        assert report["success"], report
        manifest = json.loads(
            (Path(report["path"]).parent / "manifest.json").read_text(encoding="utf-8")
        )
        block = manifest["ml"]
        expected_ranks = {"first": 1, "second": 1, "third": 3}
        assert {
            row["entry_id"]: row["rank"] for row in ranking["ranked"]
        } == expected_ranks
        html = Path(report["path"]).read_text(encoding="utf-8")
        table = html.split("<h3>候選排名與未排名原因</h3>", 1)[1].split("</table>", 1)[
            0
        ]
        assert re.findall(
            r"<tr><td>([^<]+)</td><th><a[^>]*>[^<]*</a>"
            r"<code class='ml-id'>([^<]+)</code>",
            table,
        ) == [
            ("1", "first"),
            ("1", "second"),
            ("3", "third"),
            ("未排名", "unavailable"),
        ]
        assert block["ranking"]["rank_by_scope_id"] == expected_ranks
        assert block["market_comparison"] is ranking["market_comparison"] is None
        assert [row["entry_id"] for row in ranking["ranked"]] == block["ranking"][
            "ranked_scope_ids"
        ]
        assert [(row["entry_id"], row["reason"]) for row in ranking["skipped"]] == [
            (row["scope_id"], row["reason"]) for row in block["ranking"]["skipped"]
        ]
        assert ranking["caveats"] == block["caveats"]
        assert ranking["n_candidates"] == len(block["scopes"])

    asyncio.run(workflow())
