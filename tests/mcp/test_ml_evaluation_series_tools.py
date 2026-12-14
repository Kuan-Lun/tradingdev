"""Real MCP discovery, bounded row reads and verified export for issue #62."""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import UnexpectedToolError
from mcp_types import CallToolResult
from pydantic import ValidationError
from tests.data_cache import seed_market_cache

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.ml_datasets import MLDatasetStore
from tradingdev.app.ml_service import MLService
from tradingdev.domain.ml.evaluation.series import (
    EvaluationSeriesBundle,
    EvaluationSeriesManifest,
    compute_artifact_id,
    frame_bytes,
)
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import ml

if TYPE_CHECKING:
    from pathlib import Path

_ROWS = 300


def _dispatch(
    server: MCPServer, name: str, arguments: dict[str, object]
) -> dict[str, Any]:
    async def call() -> dict[str, Any]:
        result = await server.call_tool(name, arguments)
        assert isinstance(result, CallToolResult)
        payload = result.structured_content
        assert isinstance(payload, dict)
        response = payload.get("result", payload)
        assert isinstance(response, dict)
        return response

    return asyncio.run(call())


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


def test_mcp_pages_rows_and_reports_missing_evidence(workspace: WorkspacePaths) -> None:
    service = MLService(workspace=workspace)
    server = MCPServer("ml-series-tool-test")
    ml.register(server, service)
    built = service.build_dataset(
        symbol="BTC/USDT",
        timeframe="1h",
        start_date="2024-01-01",
        end_date="2024-01-31",
        feature_set="returns",
        horizon=1,
    )
    dataset_id = str(built["dataset"]["dataset_id"])
    frame, manifest = MLDatasetStore(workspace.ml_datasets).load(dataset_id)
    column = str(manifest["feature_columns"][0])

    recorded = _dispatch(
        server,
        "evaluate_signal",
        {
            "dataset_id": dataset_id,
            "column": column,
            "threshold": float(frame[column].median()),
            "window": 20,
            "record": True,
        },
    )
    artifact_id = str(recorded["series_artifact_id"])
    assert recorded["producer_source"] == "backend_rule"

    count = recorded["n_observations"]
    end = _dispatch(
        server,
        "get_evaluation_series_page",
        {"artifact_id": artifact_id, "offset": count},
    )
    assert end["mode"] == "rows" and end["manifest"]["artifact_id"] == artifact_id
    assert end["offset"] == end["total"] == end["manifest"]["row_count"] == count
    assert end["rows"] == [] and end["next_offset"] is None

    discovered = _dispatch(server, "get_evaluation_series_page", {})
    assert discovered["mode"] == "discovery"
    (item,) = discovered["items"]
    assert (item["artifact_id"], item["row_count"]) == (artifact_id, count)

    pages = [
        _dispatch(
            server,
            "get_evaluation_series_page",
            {"artifact_id": artifact_id, "offset": offset, "limit": 100},
        )
        for offset in (0, 100, 200)
    ]
    assert [page["mode"] for page in pages] == ["rows", "rows", "rows"]
    assert [page["next_offset"] for page in pages] == [100, 200, None]
    assembled = [row for page in pages for row in page["rows"]]

    exported = _dispatch(
        server, "export_evaluation_series", {"artifact_id": artifact_id}
    )
    assert assembled == exported["rows"]
    assert len(exported["rows"]) == len(frame) == count
    assert {"raw_row", "label_start", "label_end"}.issubset(frame.columns)
    assert {"raw_row", "label_start", "label_end"}.isdisjoint(assembled[0])
    assert all(row["pearson_ic"] is None for row in exported["rows"][:19])
    assert exported["rows"][19]["pearson_ic"] is not None

    missing = _dispatch(server, "export_evaluation_series", {"artifact_id": "0" * 64})
    assert missing["success"] is False
    assert "unavailable" in missing["error"]


def test_mcp_series_schema_and_recovery_guidance(tmp_path: Path) -> None:
    service = MLService(workspace=WorkspacePaths(tmp_path))
    server = StrictMCPServer("ml-series-recovery")
    ml.register(server, service)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    row_types = ("EvaluationSeriesSignalRow", "EvaluationSeriesFoldRow")
    for name, response in (
        ("get_evaluation_series_page", "EvaluationSeriesReadResponse"),
        ("export_evaluation_series", "EvaluationSeriesExportResponse"),
    ):
        schema = tools[name].output_schema
        assert schema is not None
        definitions = schema["$defs"]
        items = definitions[response]["properties"]["rows"]["items"]
        assert {branch["$ref"] for branch in items["anyOf"]} == {
            f"#/$defs/{row_type}" for row_type in row_types
        }
        for row_type in row_types:
            assert definitions[row_type]["additionalProperties"] is False

    contract = _dispatch(server, "get_ml_contract", {})
    guidance = contract["guidance"]
    page_description = tools["get_evaluation_series_page"].description or ""
    for topic in (
        "evaluation_series",
        "evaluation_series_rows",
        "evaluation_series_recovery",
    ):
        assert re.search(rf"\b{topic}\b", page_description)
        assert topic in guidance
    for entry in (
        "get_ml_contract",
        "rank_candidates",
        "analyze_parameter_plateau",
        "next_offset",
        "series_artifact_id",
        "n_observations",
        "offset=row_count",
    ):
        assert entry in page_description
    assert re.search(r"\bentry_id\b", page_description)
    assert re.search(r"\boffset\s*==\s*total\b", page_description)
    series = guidance["evaluation_series"]
    for entry in ("get_evaluation_series_page", "export_evaluation_series"):
        assert entry in series
    assert "evaluation_series_limits" in series
    assert "row paging and export verify" in series
    assert "Parquet" in series and "signature" in series
    assert "discovery" in series.lower() and "only manifests" in series
    assert "evaluation_series_limits" in contract
    assert "outputSchema" in series and "memory" in series
    rows = guidance["evaluation_series_rows"]
    assert "realized_return" in rows and "pre-cost" in rows
    assert "decision" in rows and "knowable" in rows
    assert "standard datasets" in rows and "custom" in rows.lower()
    assert "producer evidence" in rows and "availability_reason" in rows
    recovery = guidance["evaluation_series_recovery"]
    assert "signal_evaluation" in recovery and "default prune" in recovery
    assert "fold_validation" in recovery and "unfiltered" in recovery
    assert "series_unavailable" in recovery and "get_evaluation_series_page" in recovery
    export_description = tools["export_evaluation_series"].description or ""
    assert "tool error" in export_description
    assert "get_evaluation_series_page" in export_description


@pytest.mark.parametrize(
    ("extra_column", "extra_value"),
    [("pearson_ic", 0.5), ("custom_scores", [0.2, 0.4])],
    ids=["extra-scalar", "non-scalar-conversion"],
)
def test_mcp_guides_manifest_recovery_for_nonstandard_rows(
    tmp_path: Path, extra_column: str, extra_value: float | list[float]
) -> None:
    service = MLService(workspace=WorkspacePaths(tmp_path))
    server = StrictMCPServer("ml-series-recovery")
    ml.register(server, service)
    stamp = "2024-01-02T00:00:00Z"
    train = "2024-01-01T00:00:00Z"
    frame = pd.DataFrame(
        [
            {
                "fold": 0,
                "source_row": 1,
                "symbol": "BTC/USDT",
                "timestamp": stamp,
                "prediction": 0.2,
                "target": 0.1,
                "forward_return": 0.1,
                "train_start_row": 0,
                "train_end_row": 0,
                "eval_start_row": 1,
                "eval_end_row": 1,
                "train_start": train,
                "train_end": train,
                "eval_start": stamp,
                "eval_end": stamp,
                extra_column: extra_value,
            }
        ]
    )
    fields = {
        "kind": "fold_validation",
        "evaluation_id": "custom-fold",
        "dataset_id": "saved-data",
        "dataset_hash": "a" * 64,
        "settings": {},
        "method_family": "custom",
        "producer_source": "custom",
        "columns": tuple(frame.columns),
        "row_count": len(frame),
        "content_hash": hashlib.sha256(frame_bytes(frame)).hexdigest(),
        "created_at": stamp,
    }
    manifest = EvaluationSeriesManifest.from_record({**fields, "artifact_id": "0" * 64})
    manifest = manifest.model_copy(
        update={"artifact_id": compute_artifact_id(manifest.model_dump())}
    )
    store = service.series_store
    store.save(EvaluationSeriesBundle(manifest, frame))

    tool = "get_evaluation_series_page"
    (summary,) = _dispatch(server, tool, {})["items"]
    artifact_id = summary["artifact_id"]
    rejected = _dispatch(server, tool, {"artifact_id": artifact_id})
    assert rejected["code"] == "series_unavailable"
    if extra_column == "pearson_ic":
        assert "EvaluationSeriesFoldRow.pearson_ic" in rejected["error"]
        assert "extra_forbidden" in rejected["error"]
        with pytest.raises(UnexpectedToolError) as caught:
            asyncio.run(
                server.call_tool(
                    "export_evaluation_series", {"artifact_id": artifact_id}
                )
            )
        cause = caught.value.__cause__
        assert isinstance(cause, ValidationError)
        assert any(
            issue["type"] == "extra_forbidden" and issue["loc"][-1] == "pearson_ic"
            for issue in cause.errors()
        )
    else:
        assert "truth value of an array" in rejected["error"]

    beyond = _dispatch(
        server, tool, {"artifact_id": artifact_id, "offset": len(frame) + 1}
    )
    assert beyond["code"] == "series_unavailable"
    assert re.search(rf"row count\D*\b{len(frame)}\b", beyond["error"])

    end = {"artifact_id": artifact_id, "offset": summary["row_count"]}
    page = _dispatch(server, tool, end)
    assert page["rows"] == [] and page["next_offset"] is None
    assert page["manifest"] == manifest.model_dump(mode="json")

    replacement = tmp_path / "replacement.parquet"
    replacement.write_bytes(frame_bytes(frame.drop(columns=[extra_column])))
    replacement.replace(store.path_for(artifact_id) / "series.parquet")
    damaged = _dispatch(server, tool, end)
    assert damaged["code"] == "series_unavailable"
    assert "content hash" in damaged["error"]
