"""MCP exploration entry points share one paired-comparison service."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import TYPE_CHECKING, Any, cast

import pytest
from jsonschema import Draft202012Validator
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from tests.app.test_paired_runs import _publish_run, _timestamps
from tests.app.test_paired_signals import _publish_series
from tests.app.test_saved_walk_forward import _paired_fold_artifacts, _save_fold_run

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.artifact_service import ArtifactService
from tradingdev.app.job_store import JobStore
from tradingdev.app.ml_service import MLService
from tradingdev.app.paired_comparison_service import PairedComparisonService
from tradingdev.app.run_service import RunService
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import artifacts, ml, runs

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(params=[MCPServer, StrictMCPServer], ids=["sdk", "strict"])
def server(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[MCPServer, WorkspacePaths]:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    paired = PairedComparisonService(workspace=workspace, store=store)
    instance: MCPServer = request.param("paired-contract-test")
    runs.register(instance, RunService(workspace=workspace, store=store), paired)
    ml.register(
        instance,
        MLService(workspace=workspace),
        paired,
    )
    _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
    _publish_run(workspace, store, "run-b", returns=[0.02] * 30)
    return instance, workspace


async def _call(
    server: MCPServer, name: str, arguments: dict[str, object]
) -> dict[str, Any]:
    result = await server.call_tool(name, arguments)
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        inner = structured.get("result")
        if isinstance(inner, dict):
            return cast("dict[str, Any]", inner)
        return cast("dict[str, Any]", structured)
    content = list(getattr(result, "content", ()))
    assert content
    text = getattr(content[0], "text", None)
    assert isinstance(text, str)
    return cast("dict[str, Any]", json.loads(text))


def test_tools_advertise_constrained_schemas(
    server: tuple[MCPServer, WorkspacePaths],
) -> None:
    instance, _ = server

    async def check() -> None:
        tools = {tool.name: tool for tool in await instance.list_tools()}
        for name in ("compare_saved_series", "compare_signal_series"):
            assert name in tools
            tool = tools[name]
            assert tool.output_schema is not None
            Draft202012Validator.check_schema(tool.input_schema)
            Draft202012Validator.check_schema(tool.output_schema)
            # An input-only chat client may expose just this one tool.
            options = tool.input_schema["properties"]
            block = Draft202012Validator(options["block_size"])
            assert block.is_valid(None) and block.is_valid(1)
            assert not block.is_valid(1.5)
            mode = options["mode"]["description"]
            assert "int>=1 (finite as float)" in mode
            assert (
                "full shared UTC" in mode
                and "each side finite after its warm-up" in mode
            )
            delivery = options["save_artifact"]["description"]
            assert (
                "Keep IDs/hashes" in delivery and "Lost IDs: list_artifacts" in delivery
            )
            inputs = json.dumps(tool.input_schema)
            for clue in (
                "candidate",
                "get_evaluation_series_page",
                "horizon",
                "window",
                "forward market return",
                "forward_return",
                "regular UTC",
                "Row-wise parsing",
                "day/month ambiguities",
                "saved timestamps via get_evaluation_series_page",
                "operator to check verified times",
                "pd.to_datetime(...,utc=True,format='mixed')",
                "caller_array",
                "10000",
                "signed URL",
                "saved copy",
                "get_artifact",
                "operator",
            ):
                assert clue in inputs, (name, clue)
            if name == "compare_saved_series":
                help_text = " ".join((tool.description or "").split())
                assert "Only run/product pairs must match init_cash" in help_text
                assert "run or another zero_cost" in help_text
                assert "Intraday closes" in help_text
                assert "daily returns labeled at UTC midnight" in help_text
                selector = tool.input_schema["$defs"]["SeriesSelection"]
                required = " ".join(selector["description"].split())
                for rule in (
                    "run: run_id",
                    "signal: artifact_id + column",
                    "only with a same-column signal",
                    "benchmark: run_id + benchmark_mode",
                    "price_artifact_id for zero_cost",
                ):
                    assert rule in required
            else:
                flat_help = tool.description or ""
                assert "rolling IC" in flat_help
                assert "forward market returns" in flat_help
            definitions = tool.output_schema["$defs"]
            response = definitions["PairedComparisonResponse"]
            for field, mime in (
                ("artifact", "text/markdown"),
                ("html_artifact", "text/html"),
            ):
                variants = response["properties"][field]["anyOf"]
                file_ref = next(item["$ref"] for item in variants if "$ref" in item)
                file_schema = definitions[file_ref.rsplit("/", 1)[-1]]
                assert file_schema["properties"]["media_type"]["const"] == mime
            for clue in ("expected_sha256", "next_offset", "UTF-8", "lookup"):
                assert clue in response["description"]
            hints = tools[name].annotations
            assert hints is not None
            assert (
                hints.read_only_hint,
                hints.destructive_hint,
                hints.idempotent_hint,
                hints.open_world_hint,
            ) == (False, False, True, False)

    asyncio.run(check())


@pytest.mark.parametrize(
    ("tool", "producer"),
    [("compare_signal_series", "研究" * 1024), ("compare_saved_series", "unknown")],
    ids=["flat-oversized-tag", "nested-unqualified"],
)
def test_referenced_signal_manifest_is_recoverable_without_publishing(
    tmp_path: Path, tool: str, producer: str
) -> None:
    workspace = WorkspacePaths(tmp_path / "study")
    candidate = "x" * 65536 if producer == "unknown" else "small"
    settings = {"horizon": 1, "window": 3, "candidate": candidate}
    artifact = _publish_series(
        workspace, "large", ic=[0.1] * 30, settings=settings, producer_source=producer
    )
    host = StrictMCPServer("references")
    ml.register(host, MLService(workspace=workspace))
    runs.register(host, RunService(workspace=workspace, store=SQLiteStore(workspace)))

    async def check() -> None:
        selection: dict[str, object]
        if tool == "compare_signal_series":
            selection = {
                "artifact_id_a": artifact,
                "artifact_id_b": artifact,
                "column_a": "pearson_ic",
                "column_b": "pearson_ic",
            }
        else:
            side = {"kind": "signal", "artifact_id": artifact, "column": "pearson_ic"}
            selection = {"a": side, "b": side}
        response = await _call(
            host,
            tool,
            selection | {"mode": "inferential", "save_artifact": producer == "unknown"},
        )
        if producer == "unknown":
            assert response["unavailable"]["reason"] == "source_qualification_unknown"
        else:
            assert response["status"] == "available"
        assert len(json.dumps(response, ensure_ascii=False).encode()) < 8192
        ref = response["sources"][0]
        assert ref == response["sources"][1]
        assert ref["series_kind"] == "signal_evaluation"
        assert ref["training_status"] == "no_fitting"
        assert ref["producer_tag_allows_inference"] == (producer != "unknown")
        assert ref["producer_source"] == ("unknown" if producer == "unknown" else None)
        assert ref["artifact_id"] == artifact and ref["manifest_row_count"] == 30
        assert "get_evaluation_series_page" in ref["next_step"]
        page = await _call(
            host,
            "get_evaluation_series_page",
            {
                "artifact_id": ref["artifact_id"],
                "offset": ref["manifest_row_count"],
                "limit": 1,
            },
        )
        assert page["rows"] == []
        manifest = page["manifest"]
        assert manifest["settings"] == settings
        assert manifest["producer_source"] == producer
        assert manifest["content_hash"] == ref["source_hash"]
        assert manifest["artifact_id"] == artifact
        assert not (workspace.root / "paired_comparisons").exists()

    asyncio.run(check())


def test_signal_page_preserves_the_label_that_comparison_parses_as_utc(
    server: tuple[MCPServer, WorkspacePaths],
) -> None:
    instance, workspace = server
    stamps = _timestamps(30)
    stamps[9] = "2024-01-10T08:00:00.000+08:00"
    left = _publish_series(workspace, "offset", ic=[0.2] * 30, timestamps=stamps)
    right = _publish_series(workspace, "utc", ic=[0.1] * 30)

    async def check() -> None:
        page = await _call(
            instance,
            "get_evaluation_series_page",
            {"artifact_id": left, "offset": 9, "limit": 1},
        )
        assert page["rows"][0]["timestamp"] == stamps[9]
        pair = await _call(
            instance,
            "compare_signal_series",
            {
                "artifact_id_a": left,
                "artifact_id_b": right,
                "column_a": "pearson_ic",
                "column_b": "pearson_ic",
            },
        )
        assert pair["status"] == "available"
        assert pair["alignment"]["overlap"] == len(stamps)

    asyncio.run(check())


def test_compare_saved_series_through_real_dispatch(
    server: tuple[MCPServer, WorkspacePaths],
) -> None:
    instance, _ = server

    async def check() -> None:
        payload = await _call(
            instance,
            "compare_saved_series",
            {
                "a": {"kind": "run", "run_id": "run-a"},
                "b": {"kind": "run", "run_id": "run-b"},
                "mode": "descriptive",
            },
        )
        assert payload["success"] is True
        assert payload["status"] == "available"
        assert payload["result"]["estimate"] < 0
        assert payload["alignment"]["valid_observations"] == 30
        # An incomplete selector fails input validation before any service
        # call, so it is an operation error rather than a data-driven absence.
        with pytest.raises(ToolError, match="signal sources require"):
            await _call(
                instance,
                "compare_saved_series",
                {
                    "a": {"kind": "signal"},
                    "b": {"kind": "run", "run_id": "run-b"},
                },
            )

    asyncio.run(check())


@pytest.mark.parametrize(
    ("tool", "selection", "option"),
    [
        (
            "compare_saved_series",
            {
                "a": {"kind": "run", "run_id": "run-a"},
                "b": {"kind": "run", "run_id": "run-b"},
            },
            {"seed": True},
        ),
        (
            "compare_signal_series",
            {
                "artifact_id_a": "a",
                "artifact_id_b": "b",
                "column_a": "pearson_ic",
                "column_b": "pearson_ic",
            },
            {"save_artifact": "false"},
        ),
    ],
)
def test_comparison_tools_reject_coercible_options(
    server: tuple[MCPServer, WorkspacePaths],
    tool: str,
    selection: dict[str, object],
    option: dict[str, object],
) -> None:
    instance, _ = server
    with pytest.raises(ToolError, match=next(iter(option))):
        asyncio.run(_call(instance, tool, selection | option))


def test_run_only_host_recovers_from_walk_forward_summary(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    jobs = JobStore(workspace=workspace)
    manifest, artifacts = _paired_fold_artifacts()
    run_id = "walk-forward"
    _save_fold_run(jobs, run_id, manifest, artifacts, with_evidence=False)
    host = StrictMCPServer("run-only")
    runs.register(host, RunService(workspace=workspace, store=jobs.store))

    async def check() -> None:
        tools = {tool.name for tool in await host.list_tools()}
        assert "find_runs" not in tools
        selector = {"kind": "run", "run_id": run_id}
        first = await _call(
            host, "compare_saved_series", {"a": selector, "b": selector}
        )
        assert first["unavailable"]["reason"] == "scope_has_no_observations"
        assert re.search(r"\bget_run\b", first["unavailable"]["next_step"])

        run = (await _call(host, "get_run", {"run_id": run_id}))["run"]
        assert run["default_scope"] == "test_summary"
        scope = next(name for name in run["available_scopes"] if name.endswith("/test"))
        fold = {**selector, "scope": scope}
        retried = await _call(host, "compare_saved_series", {"a": fold, "b": fold})
        assert retried["status"] == "available", retried
        assert [source["scope"] for source in retried["sources"]] == [scope, scope]

    asyncio.run(check())


def test_direct_tool_registration_reads_only_the_injected_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = tmp_path / "unused-default"
    monkeypatch.setenv("TRADINGDEV_WORKSPACE", str(default))
    workspace = WorkspacePaths(tmp_path / "study")
    store = SQLiteStore(workspace)
    _publish_run(workspace, store, "saved-run", returns=[0.01] * 30)
    left = _publish_series(workspace, "left", ic=[0.2] * 30)
    right = _publish_series(workspace, "right", ic=[0.1] * 30)
    run_server = StrictMCPServer("run-only")
    runs.register(run_server, RunService(workspace=workspace, store=store))
    ml_server = StrictMCPServer("ml-only")
    ml.register(ml_server, MLService(workspace=workspace))

    async def check() -> None:
        for host, name in (
            (run_server, "compare_saved_series"),
            (ml_server, "compare_signal_series"),
        ):
            tools = {tool.name: tool for tool in await host.list_tools()}
            tool = tools[name]
            guidance = tool.description or ""
            if host is run_server:
                assert {
                    "get_evaluation_series_page",
                    "find_runs",
                    "get_run_equity",
                }.isdisjoint(tools)
                assert "known IDs/scopes" in guidance and "full server" in guidance
            assert tool.output_schema is not None
            result = tool.output_schema["$defs"]["ComparisonResult"]["properties"]
            assert "unannualized" in result["estimate"]["description"]
            assert "constant" in result["correlation"]["description"]
            p_value_help = result["p_value"]["description"]
            assert "0 < p < min(1, 2 / (valid_reps - 1))" in p_value_help
            assert "p_value < 1 - confidence" in p_value_help
            assert "finite" in result["valid_reps"]["description"]
            source = tool.output_schema["$defs"]["SourceIdentity"]["properties"]
            assert "Parquet" in source["source_hash"]["description"]
            assert "artifact_id" in source["source_hash"]["description"]
            assert "expected_sha256" in source["source_hash"]["description"]
            assert "run linkage" in source["source_hash"]["description"]
            assert "execution_manifest" in source["cost_basis"]["description"]
            assert "manifest_hash" in source["cost_basis"]["description"]
            alignment = tool.output_schema["$defs"]["AlignmentRecord"]["properties"]
            assert "unsupported" in alignment["cadence"]["description"]
        run = {"kind": "run", "run_id": "saved-run", "scope": "full"}
        pair = await _call(run_server, "compare_saved_series", {"a": run, "b": run})
        assert pair["status"] == "available"
        pointwise = {"kind": "signal", "column": "pearson_ic"}
        options = {"reps": 100, "seed": 42, "block_size": 3}
        signal_pair = await _call(
            run_server,
            "compare_saved_series",
            {
                "a": {**pointwise, "artifact_id": left},
                "b": {**pointwise, "artifact_id": right},
                **options,
            },
        )
        assert signal_pair["status"] == "available"
        assert signal_pair["result"]["estimate"] == pytest.approx(0.1)
        selection: dict[str, object] = {
            "artifact_id_a": left,
            "column_a": "pearson_ic",
            "artifact_id_b": right,
            "column_b": "pearson_ic",
            **options,
        }
        (workspace.root / "paired_comparisons").write_text("Occupied output path")
        failure = await _call(
            ml_server, "compare_signal_series", {**selection, "save_artifact": True}
        )
        assert failure["code"] == "artifact_publication_failed"
        assert "save_artifact=false" in failure["error"]
        assert "hard-link" in failure["error"]
        assert "operator" in failure["error"]
        signal = await _call(ml_server, "compare_signal_series", selection)
        assert signal == signal_pair

    asyncio.run(check())
    assert not default.exists()


def test_copy_both_published_artifacts_through_hash_checked_mcp_pages(
    server: tuple[MCPServer, WorkspacePaths], tmp_path: Path
) -> None:
    instance, workspace = server
    artifacts.register(instance, ArtifactService(workspace=workspace))

    async def copy() -> None:
        descriptions = {
            tool.name: tool.description for tool in await instance.list_tools()
        }
        lookup_help = descriptions["list_artifacts"] or ""
        assert "omit run_id" in lookup_help
        assert "each readable verified file even if one fails" in " ".join(
            lookup_help.split()
        )
        response = await _call(
            instance,
            "compare_saved_series",
            {
                "a": {"kind": "run", "run_id": "run-a"},
                "b": {"kind": "run", "run_id": "run-b"},
                "save_artifact": True,
            },
        )
        for key, ext, artifact_type in (
            ("artifact", "md", "paired_comparison"),
            ("html_artifact", "html", "paired_comparison_html"),
        ):
            ref = response[key]
            assert artifact_type in lookup_help
            discovery = await _call(
                instance, "list_artifacts", {"artifact_type": artifact_type}
            )
            assert discovery["total"] == 1
            record = discovery["items"][0]
            assert record["run_id"] is None
            assert (record["artifact_id"], record["sha256"]) == (
                ref["artifact_id"],
                ref["sha256"],
            )
            parts: list[str] = []
            offset = 0
            while True:
                page = await _call(
                    instance,
                    "get_artifact",
                    {
                        "artifact_id": ref["artifact_id"],
                        "expected_sha256": ref["sha256"],
                        "offset": offset,
                        "limit": 1024,
                        "include_content": True,
                    },
                )
                assert (
                    page["success"]
                    and page["content_page"]["content_sha256"] == ref["sha256"]
                )
                parts.append(page["content"])
                next_offset = page["content_page"]["next_offset"]
                if next_offset is None:
                    break
                assert next_offset > offset
                offset = next_offset
            assert len(parts) > 1
            target = tmp_path / f"client-copy.{ext}"
            target.write_bytes("".join(parts).encode("utf-8"))
            assert hashlib.sha256(target.read_bytes()).hexdigest() == ref["sha256"]

    asyncio.run(copy())
