"""Verify advertised contracts and error boundaries over real stdio MCP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from jsonschema import Draft202012Validator, ValidationError, validate
from mcp import ClientSession
from mcp_types import TextContent

from tests.integration.execution_fixtures import (
    research_arguments,
    research_input,
)

if TYPE_CHECKING:
    from mcp_types import ListToolsResult, PaginatedRequestParams

    from tests.integration.mcp_harness import MCPWorkspace

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

_READ_ONLY_TOOLS = {
    "get_strategy_contract",
    "list_strategies",
    "get_strategy",
    "get_execution_plan",
    "get_execution_plan_cases",
    "list_available_data",
    "list_data_sources",
    "inspect_dataset",
    "list_jobs",
    "list_runs",
    "get_run",
    "get_metric_catalog",
    "get_parameter_plateau",
    "get_run_metrics",
    "get_optimization_trials",
    "get_selection_evidence",
    "find_runs",
    "get_run_trades",
    "get_run_equity",
    "get_run_executions",
    "get_run_account_history",
    "get_run_cases",
    "get_report_sections",
    "get_research_notes",
    "get_strategy_representatives",
    "get_research_archive",
    "get_run_diagnostics",
    "compare_runs",
    "list_artifacts",
    "get_artifact",
    "list_feature_requests",
    "get_ml_contract",
    "get_evaluation_series_page",
    "export_evaluation_series",
    "predict",
    "rank_candidates",
}

# Both comparison tools can publish a derived Markdown artifact, so they are
# idempotent but not advertised as read-only.
_PAIR_COMPARISON_HINTS = {
    "compare_saved_series": (False, False, True, False),
    "compare_signal_series": (False, False, True, False),
}

# readOnly, destructive, idempotent, openWorld: expected public behavior,
# intentionally independent of the server's annotation helper.
_MUTATING_HINTS = {
    "analyze_parameter_plateau": (False, False, True, False),
    "save_strategy": (False, True, False, False),
    "save_research_evidence": (False, False, False, False),
    "validate_strategy": (False, True, False, True),
    "dry_run_strategy": (False, True, False, True),
    "promote_strategy": (False, True, True, False),
    "cleanup_strategy_drafts": (False, True, True, False),
    "ensure_data": (False, True, False, True),
    "prepare_backtest": (False, False, False, True),
    "prepare_comparison": (False, False, False, True),
    "prepare_walk_forward": (False, False, False, True),
    "prepare_optimization": (False, False, False, True),
    "get_job_status": (False, True, True, False),
    "submit_execution_decision": (False, True, True, True),
    "cancel_execution_plan": (False, True, True, False),
    "cancel_job": (False, True, True, False),
    "record_feature_request": (False, False, False, False),
    "generate_report": (False, False, True, False),
    # Optional derived artifact write; identical input reuses one artifact.
    "analyze_run_statistics": (False, False, True, False),
    "save_research_note": (False, True, False, False),
    "create_strategy_representative": (False, False, False, False),
    "revise_strategy_representative": (False, True, False, False),
    "export_research_note": (False, False, True, False),
    # Recording can replace an evaluation; dataset/panel builds can evict
    # feature caches, and training rewrites stored model artifacts. Stable
    # identities do not remove these operations' destructive side effects.
    "evaluate_signal": (False, True, False, False),
    "build_dataset": (False, True, True, False),
    "build_panel": (False, True, True, False),
    "train_model": (False, True, False, False),
}


def _assert_constrained_objects(node: object, location: str) -> None:
    """Allow typed dynamic maps, but never arbitrary dict[str, Any] objects."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" not in node:
            values = node.get("additionalProperties")
            assert isinstance(values, dict) and values, location
        for key, value in node.items():
            _assert_constrained_objects(value, f"{location}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _assert_constrained_objects(value, f"{location}/{index}")


async def test_discovery_collects_output_schemas_across_pages(
    mcp_workspace: MCPWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_list_tools = ClientSession.list_tools
    cursors: list[str | None] = []
    expected_names: set[str] = set()

    async def paginated_tools(
        session: ClientSession, *, params: PaginatedRequestParams
    ) -> ListToolsResult:
        # Use real server schemas, split into pages at the client boundary.
        # The replacement accepts only the SDK's supported pagination API.
        result = await original_list_tools(session)
        expected_names.update(tool.name for tool in result.tools)
        cursors.append(params.cursor)
        assert params.cursor in {None, "next-page"}
        midpoint = len(result.tools) // 2
        assert midpoint > 0
        first_page = params.cursor is None
        return result.model_copy(
            update={
                "tools": result.tools[:midpoint]
                if first_page
                else result.tools[midpoint:],
                "next_cursor": "next-page" if first_page else None,
            }
        )

    monkeypatch.setattr(ClientSession, "list_tools", paginated_tools)
    async with mcp_workspace.connect() as client:
        assert cursors == [None, "next-page"]
        assert client.output_schemas.keys() == expected_names
        assert (await client.call("list_jobs"))["items"] == []


async def test_all_tools_advertise_constrained_output_schemas_and_hints(
    mcp_workspace: MCPWorkspace,
) -> None:
    expected_hints = {
        **dict.fromkeys(_READ_ONLY_TOOLS, (True, False, True, False)),
        **_MUTATING_HINTS,
        **_PAIR_COMPARISON_HINTS,
        # URL expiry changes across reads without modifying saved artifacts.
        "get_artifact_download": (True, False, False, False),
    }
    malformed_payloads: list[dict[str, object]] = [
        {},
        {"result": {}},
        {"result": [{}]},
    ]
    async with mcp_workspace.connect() as client:
        tools = {tool.name: tool for tool in (await client.session.list_tools()).tools}
        # Counted from the inventory above rather than from a literal, so the
        # number cannot drift away from the hints that are actually declared.
        # A tool that is advertised but not listed still fails, on the
        # equality check just below.
        assert len(tools) == len(expected_hints)
        assert (
            not {
                "start_backtest",
                "start_walk_forward",
                "start_optimization",
                "confirm_optimization",
            }
            & tools.keys()
        )
        assert tools.keys() == expected_hints.keys() == client.output_schemas.keys()
        for name, tool in tools.items():
            assert tool.description and tool.description.strip(), name
            Draft202012Validator.check_schema(tool.input_schema)
            assert tool.input_schema.get("additionalProperties") is False, name
            assert tool.annotations is not None, name
            annotations = tool.annotations
            assert (
                annotations.read_only_hint,
                annotations.destructive_hint,
                annotations.idempotent_hint,
                annotations.open_world_hint,
            ) == expected_hints[name], name

            schema = client.output_schemas[name]
            assert schema == tool.output_schema
            Draft202012Validator.check_schema(schema)
            assert schema["type"] == "object", name
            assert schema.get("properties"), name
            _assert_constrained_objects(schema, name)
            # A fixed record or a list of fixed records must not degrade to an
            # arbitrary JSON container, including inside the SDK's result wrap.
            for malformed in malformed_payloads:
                with pytest.raises(ValidationError):
                    validate(instance=malformed, schema=schema)


async def test_application_errors_follow_advertised_output_schemas(
    mcp_workspace: MCPWorkspace,
) -> None:
    missing_strategy = {"strategy_id": "missing_strategy"}
    missing_job = {"job_id": "missing_job"}
    run_arguments = {
        **missing_strategy,
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "start_date": "2024-01-01",
        "end_date": "2024-01-08",
        "evidence_id": "0" * 32,
    }
    failures: list[tuple[str, dict[str, Any], str, object]] = [
        (name, missing_strategy, "success", False)
        for name in (
            "get_strategy",
            "validate_strategy",
            "dry_run_strategy",
            "promote_strategy",
        )
    ]
    failures.extend(
        [
            ("get_run", {"run_id": "missing_run"}, "success", False),
            (
                "cleanup_strategy_drafts",
                {"strategy_id": "missing_strategy", "apply": True},
                "success",
                False,
            ),
            ("get_run_metrics", {"run_id": "missing_run"}, "success", False),
            ("get_optimization_trials", missing_job, "success", False),
            (
                "get_selection_evidence",
                {"run_id": "missing_run", "performance_sha256": "0" * 64},
                "code",
                "selection_evidence_unavailable",
            ),
            (
                "get_artifact",
                {"artifact_id": "missing_artifact"},
                "success",
                False,
            ),
            (
                "compare_runs",
                {"selections": [{"run_id": "missing_a"}, {"run_id": "missing_b"}]},
                "success",
                False,
            ),
            ("get_job_status", missing_job, "status", "not_found"),
            ("cancel_job", missing_job, "success", False),
            ("get_execution_plan", {"plan_id": "missing_plan"}, "success", False),
            (
                "submit_execution_decision",
                {"plan_id": "missing_plan", "decision": "approve"},
                "success",
                False,
            ),
            ("prepare_backtest", research_arguments(run_arguments), "success", False),
            (
                "prepare_walk_forward",
                research_arguments(run_arguments),
                "success",
                False,
            ),
            (
                "prepare_optimization",
                {
                    **missing_strategy,
                    "research": research_input(
                        end_date="2024-01-08T23:59:59.999999999"
                    ),
                    "param_ranges": {"fast_period": [3, 5]},
                    "optimization_metric": "sharpe_ratio",
                    "train_start": "2024-01-01",
                    "train_end": "2024-01-03",
                    "test_start": "2024-01-04",
                    "test_end": "2024-01-08",
                    "evidence_id": "0" * 32,
                },
                "success",
                False,
            ),
            (
                "save_strategy",
                {
                    "strategy_id": "invalid_strategy",
                    "code": "def broken(:",
                    "yaml_config": "strategy: {}",
                    "research": research_input(),
                },
                "success",
                False,
            ),
        ]
    )
    async with mcp_workspace.connect() as client:
        for name, arguments, field, expected in failures:
            # The harness checks the original structuredContent, before
            # unwrapping unions, and rejects MCP isError application replies.
            response = await client.call(name, **arguments)
            assert response[field] == expected, (name, response)
            assert isinstance(response["code"], str) and response["code"], name
            assert response.get("error") or response.get("message"), name
        assert (await client.call("list_jobs"))["items"] == []
        assert (await client.call("list_runs"))["items"] == []


async def test_missing_required_inputs_are_mcp_errors_without_side_effects(
    mcp_workspace: MCPWorkspace,
) -> None:
    async with mcp_workspace.connect() as client:
        tools = (await client.session.list_tools()).tools
        required_tools = [tool for tool in tools if tool.input_schema.get("required")]
        assert {"save_strategy", "prepare_backtest", "record_feature_request"} <= {
            tool.name for tool in required_tools
        }
        for tool in required_tools:
            result = await client.session.call_tool(tool.name, {})
            assert result.is_error, (tool.name, result)
            assert result.content, tool.name
            assert result.structured_content is None, tool.name
        assert (await client.call("list_jobs"))["items"] == []
        assert (await client.call("list_runs"))["items"] == []
        assert await client.call("list_feature_requests") == []
        assert not list(mcp_workspace.workspace.rglob("*.py"))


async def test_paired_instructions_distinguish_signal_and_publication_ids(
    mcp_workspace: MCPWorkspace,
) -> None:
    from tests.app.test_paired_signals import _publish_series
    from tradingdev.adapters.storage.filesystem import WorkspacePaths

    workspace = WorkspacePaths(mcp_workspace.workspace)
    left = _publish_series(workspace, "left", ic=[0.2] * 30)
    right = _publish_series(workspace, "right", ic=[0.1] * 30)
    async with mcp_workspace.connect() as client:
        guidance = " ".join(client.instructions.split())
        assert (
            "Use supplied IDs with compare_saved_series or compare_signal_series"
            in guidance
        )
        assert (
            "Missing signal IDs: get_evaluation_series_page(); "
            "ask only if still unclear." in guidance
        )
        assert "Published file IDs: list_artifacts" in guidance
        assert "In the final reply link each readable verified file" in guidance
        assert (
            "Omit sections for the full standard report unless the user explicitly "
            "selects them" in guidance
        )

        assert not (await client.call("list_artifacts"))["items"]
        signals = await client.call("get_evaluation_series_page")
        assert {item["artifact_id"] for item in signals["items"]} == {left, right}
        pair = await client.call(
            "compare_signal_series",
            artifact_id_a=left,
            artifact_id_b=right,
            column_a="pearson_ic",
            column_b="pearson_ic",
            save_artifact=True,
        )
        assert pair["status"] == "available"
        files = await client.call("list_artifacts")
        assert {item["artifact_id"] for item in files["items"]} == {
            pair["artifact"]["artifact_id"],
            pair["html_artifact"]["artifact_id"],
        }


async def test_paired_result_and_error_boundaries_over_stdio(
    mcp_workspace: MCPWorkspace,
) -> None:
    from tests.app.test_paired_runs import _publish_run
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore

    workspace = WorkspacePaths(mcp_workspace.workspace)
    _publish_run(workspace, SQLiteStore(workspace), "saved-run")
    saved = {"kind": "run", "run_id": "saved-run"}
    missing = {"kind": "run", "run_id": "missing-run"}
    async with mcp_workspace.connect() as client:
        malformed = await client.session.call_tool(
            "compare_saved_series", {"a": {"kind": "signal"}, "b": saved}
        )
        assert malformed.is_error and malformed.structured_content is None

        signal = {
            "artifact_id_a": "a",
            "column_a": "pearson_ic",
            "artifact_id_b": "b",
            "column_b": "pearson_ic",
        }
        for field, value in (
            ("artifact_id_a", ""),
            ("artifact_id_b", ""),
            ("confidence", "0.95"),
            ("confidence", True),
        ):
            response = await client.session.call_tool(
                "compare_signal_series", {**signal, field: value}
            )
            assert response.is_error and response.structured_content is None
            assert any(
                isinstance(item, TextContent) and field in item.text
                for item in response.content
            ), response.content

        for out_of_range in ({"reps": 1}, {"confidence": 1}):
            rejected = await client.call(
                "compare_signal_series", **signal, **out_of_range
            )
            assert rejected["success"] is False
            assert rejected["code"] == "invalid_comparison_request"

        unavailable = await client.call("compare_saved_series", a=saved, b=missing)
        assert unavailable["success"] is True and unavailable["status"] == "unavailable"
        assert unavailable["unavailable"]["reason"] == "run_not_found"

        (workspace.root / "paired_comparisons").write_text("Occupied output path")
        failed = await client.call(
            "compare_saved_series", a=saved, b=saved, save_artifact=True
        )
        assert failed["success"] is False
        assert failed["code"] == "artifact_publication_failed"
        assert "save_artifact=false" in failed["error"]
        assert "list_artifacts" in failed["error"] and "get_artifact" in failed["error"]
        recovered = await client.call(
            "compare_saved_series", a=saved, b=saved, save_artifact=False
        )
        assert recovered["success"] is True and recovered["status"] == "available"
        assert recovered["result"]["estimate"] == 0.0
        assert recovered["artifact"] is None and recovered["html_artifact"] is None


async def test_cleanup_previews_then_deletes_only_explicit_unused_drafts(
    mcp_workspace: MCPWorkspace,
) -> None:
    async with mcp_workspace.connect() as client:
        arguments = {
            "strategy_id": "cleanup_fixture",
            "code": "class Fixture: pass\n",
            "yaml_config": (
                "strategy:\n  class_name: Fixture\n"
                "data:\n  source: binance_vision\n  market_type: futures/um\n"
            ),
            "research": research_input(),
        }
        first = await client.call("save_strategy", **arguments)
        current = await client.call(
            "save_strategy", **arguments, expected_revision_id=first["revision_id"]
        )
        assert first["success"] and current["success"]
        preview = await client.call(
            "cleanup_strategy_drafts", strategy_id="cleanup_fixture"
        )
        assert preview["success"] and not preview["applied"]
        outcomes = {
            item["revision_id"]: item["outcome"] for item in preview["revisions"]
        }
        assert outcomes == {
            first["revision_id"]: "eligible",
            current["revision_id"]: "protected",
        }
        preserved = await client.call(
            "get_strategy",
            strategy_id="cleanup_fixture",
            revision_id=first["revision_id"],
        )
        assert preserved["success"]
        rejected = await client.call(
            "cleanup_strategy_drafts", strategy_id="cleanup_fixture", apply=True
        )
        assert not rejected["success"]
        assert rejected["code"] == "cleanup_revision_ids_required"
        deleted = await client.call(
            "cleanup_strategy_drafts",
            strategy_id="cleanup_fixture",
            revision_ids=[first["revision_id"]],
            apply=True,
        )
        assert deleted["success"] and deleted["applied"]
        assert deleted["revisions"] == [
            {"revision_id": first["revision_id"], "outcome": "deleted", "reasons": []}
        ]
        missing = await client.call(
            "get_strategy",
            strategy_id="cleanup_fixture",
            revision_id=first["revision_id"],
        )
        assert not missing["success"]
        protected = await client.call(
            "cleanup_strategy_drafts",
            strategy_id="cleanup_fixture",
            revision_ids=[current["revision_id"]],
            apply=True,
        )
        assert not protected["success"]
        assert protected["revisions"][0]["reasons"] == ["current_revision"]
        selected = await client.call("get_strategy", strategy_id="cleanup_fixture")
        assert selected["success"] and selected["revision_id"] == current["revision_id"]


@pytest.mark.parametrize("apply", [False, True], ids=["preview", "apply"])
async def test_unknown_cleanup_strategy_is_error_without_creating_lifecycle_lock(
    mcp_workspace: MCPWorkspace,
    apply: bool,
) -> None:
    strategy_id = "cleanup_unknown_apply" if apply else "cleanup_unknown_preview"
    generated = mcp_workspace.workspace / "generated_strategies"
    async with mcp_workspace.connect() as client:
        before = set(generated.rglob("*"))
        response = await client.call(
            "cleanup_strategy_drafts",
            strategy_id=strategy_id,
            revision_ids=["00000000000040008000000000000000"] if apply else None,
            apply=apply,
        )
        assert response["success"] is False, response
        assert response["code"] == "strategy_not_found", response
        assert not (generated / ".locks" / f"{strategy_id}.lock").exists()
        assert set(generated.rglob("*")) == before

        rejected = await client.call(
            "cleanup_strategy_drafts",
            strategy_id=strategy_id,
            apply=True,
        )
        assert rejected["success"] is False, rejected
        assert rejected["code"] == "cleanup_revision_ids_required", rejected
        assert set(generated.rglob("*")) == before
