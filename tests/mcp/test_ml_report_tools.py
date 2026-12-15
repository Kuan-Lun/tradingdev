"""ML report selection and bounded results through real MCP registration."""

from __future__ import annotations

import asyncio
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
        assert "repeated requests" in description and "recheck" in description
        assert "publication and reuse" in description
        assert "missing required columns return report_generation_failed" in description
        assert "required columns" in description and re.search(r"\bic\b", description)
        assert "get_ml_contract" in description
        assert "series_artifact_id" in description
        assert re.search(
            r"\bhtml omits\b[^.]*\bper-point\b[^.]*\bml series\b", description
        )
        assert "scope mismatch" in description
        assert "independent" in description and "unconfirmed" in description
        assert re.search(
            r"\. to verify a historical ml citation, [^.]*guidance\.reports"
            r"[^.]*complete original html",
            description,
        )
        assert "guidance.reports: text pages" in description
        assert "new and existing reports" in description
        assert re.search(
            r"for http[^.]*get_artifact_download[^.]*original artifact_id", description
        )
        assert "trusted sha-256" in description and "obtain or refresh" in description
        assert re.search(
            r"without http[^.]*exact returned path[^.]*user can open", description
        )
        assert re.search(r"neither link needs paging[^.]*regeneration", description)
        assert "local path needs no download" in description
        assert re.search(
            r"local report[^.]*current bytes[^.]*trusted original", description
        )
        assert re.search(
            r"get_artifact\b[^.]*original artifact_id[^.]*include_content=true"
            r"[^.]*expected_sha256[^.]*limit=1",
            description,
        )
        assert re.search(
            r"if neither works[^.]*get_artifact\b[^.]*same id and hash", description
        )
        assert "verified copy" in description
        assert "delivery is impossible" in description
        assert re.search(
            r"without the original response[^.]*:manifest[^.]*own registered sha-256"
            r"[^.]*text pages[^.]*verified host copy[^.]*no get_artifact_download"
            r"[^.]*or html artifact discovery",
            description,
        )
        assert re.search(
            r"match report_id and html_sha256[^.]*navigation_instructions"
            r"[^.]*available_scopes[^.]*ml_entry_ids",
            description,
        )
        assert re.search(
            r"fixed comparisons[^.]*original comparison_job_id", description
        )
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
        recovery = contract["guidance"]["reports"]
        assert "generate_report" in recovery
        assert re.search(r"rank_candidates\b[^;.]*\bml_entry_ids\b", recovery)
        assert re.search(r"get_report_sections\b[^;.]*\bsections\b", recovery)
        assert re.search(
            r"ml_ranking_metric[^;]*signal\.rank_ic_mean[^;]*\brank_ic_mean\b", recovery
        )
        _, text_pages = recovery.split("Text pages:", 1)
        text_pages, citations = text_pages.split("ML citations:", 1)
        assert "expected_sha256" in text_pages and "artifact.sha256" in text_pages
        assert re.search(r"receipt[^.]*conflict[^.]*stop[^.]*unconfirmed", text_pages)
        assert re.search(
            r"HTML artifact_id unknown[^.]*"
            r"list_artifacts\(artifact_type=research_report_html\)",
            text_pages,
        )
        assert "omit run_id" in text_pages
        assert re.search(
            r"every get_artifact\(include_content=true\)[^.]*artifact_id"
            r"[^.]*expected_sha256[^.]*offset 0",
            text_pages.lower(),
        )
        assert "content_page.next_offset to null" in text_pages
        assert "verify UTF-8 bytes" in text_pages
        assert "unchanged in order" in text_pages
        assert "capacity" in text_pages and "hash-verified HTTP/host copy" in text_pages
        assert "report-data" not in text_pages and "ml.scopes" not in text_pages
        assert re.search(r"report-data JSON[^.]*embedded[^.]*HTML", citations)
        assert "ml.scopes" in citations and "metadata.series_artifact_id" in citations
        assert re.search(
            r"evaluate_signal\(record=True\)[^.;]*(?<![\w.])series_artifact_id\b",
            citations,
        )
        assert re.search(
            r"independent[^.]*version[^.]*report[^.]*evaluation", citations
        )
        assert "unconfirmed" in citations and "readability" in citations
        assert "final answer" in tool.description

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
    identity = {"artifact_id": report["artifact_id"]}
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
    encoded = "".join(pages).split(marker, 1)[1]
    scopes = json.loads(encoded.split("</script>", 1)[0])["ml"]["scopes"]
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
