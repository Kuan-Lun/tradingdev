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
        signal, fold = (definitions[row_type] for row_type in row_types)
        assert {
            "source_row",
            "realized_return",
            "pearson_ic",
            "spearman_ic",
            "availability_reason",
        } <= set(signal["required"])
        assert {"fold", "source_row", "train_end_row", "eval_start_row"} <= set(
            fold["required"]
        )
        signal_doc = " ".join(signal["description"].split())
        assert "raw_row" in signal_doc and "horizon" in signal_doc
        assert "missing IC is null, not zero" in signal_doc
        assert signal["properties"]["availability_reason"]["type"] == "string"
        for family in ("pearson", "spearman"):
            reason = signal["properties"][f"{family}_availability_reason"]
            assert reason["default"] == ""
        for term in (
            "does not check it against the ICs",
            "absent separate reason defaults to an empty string",
            "manifest.kind = signal_evaluation",
            "both separate reasons saved",
            "combined reason is not checked",
            "With neither, read the combined reason",
            "one separate reason column",
            "get_ml_contract",
            "guidance.evaluation_series",
        ):
            assert term in signal_doc
        assert "membership" in fold["description"]
        if name == "get_evaluation_series_page":
            read = " ".join(definitions[response]["description"].split())
            assert "dataset level" in read and "test rows" in read
            assert "identifiers may be blank" in read
            assert "signal_fingerprint for anonymous signals" in read
            assert "settings.model_kind" in read and "estimator kind" in read

    page_tool = tools["get_evaluation_series_page"]
    inputs = page_tool.input_schema["properties"]
    assert {"artifact_id", "offset", "limit"} <= inputs.keys()
    page = " ".join((page_tool.description or "").split())
    export = " ".join((tools["export_evaluation_series"].description or "").split())
    for description in (page, export):
        assert "series_unavailable" in description and "tool error" in description
    unavailable = ("export bounds", "row JSON conversion", "series_unavailable")
    assert any(
        all(term in sentence for term in unavailable) for sentence in export.split(".")
    )
    for term in (
        "MCP row validation can raise a tool error",
        "either tool",
        "act on the diagnostic",
        "confirmed row error",
        "get_evaluation_series_page",
        "isolate affected rows",
        "manifest on an empty end page",
        "including empty pages",
        "same file checks",
        "unchanged signatures",
        "cache reuse without rereading bytes",
        "validate returned rows",
        "get_ml_contract",
        "guidance.evaluation_series_recovery",
    ):
        assert term in export
    assert re.search(r"\bguidance\.evaluation_series\b", export)
    evidence = ("candidate", "producer", "settings", "created_at", "fingerprint")
    assert any(
        all(term in sentence for term in evidence)
        for sentence in page.split(".")
        if "compare" in sentence and "evidence from the attempt" in sentence
    )
    for entry in (
        "next_offset",
        "schema-invalid",
        "evaluate_signal(record=True)",
        "rank_candidates",
        "one valid signal.<name>",
        "producer_source",
        "original",
        "series_artifact_id",
        "no series was saved",
        "discovery is empty",
        "series_artifact_id is blank",
        "ranked and skipped signal rows",
        "entry_id for analyze_parameter_plateau's entry_ids",
        "not a version",
        "cannot be used for pairing",
        "model.validation.fold_series_artifact_id",
        "lost or never returned",
        "unfiltered summaries",
        "matching kind and dataset_id",
        "plausible manifest",
        "version is not proof",
        "uncertain matches unresolved",
        "never replace a known ID",
        "workspace Python operator",
        "two standard signal_evaluation artifact IDs",
        "two signal selectors",
        "same field",
        "both sides",
        "pearson_ic",
        "spearman_ic",
        "realized_return",
        "standard fold_validation",
        "cannot substitute",
        "PairedComparisonService.compare",
        "requested ID",
        "error diagnostics",
        "workspace operator",
        "original files",
        "permissions to create directories",
        "read both files",
        "get_ml_contract",
    ):
        assert entry in page
    contract = _dispatch(server, "get_ml_contract", {})
    assert "evaluation_series_limits" in contract
    topics = {
        "evaluation_series": (
            "exports exceed evaluation_series_limits, use row pages",
            "page carries the full manifest",
            "caps rows, not bytes",
            "cache miss",
            "signature change",
            "row reads and exports",
            "both files",
            "mtime_ns",
            "size",
            "inode",
            "cached reads may be stale",
            "even end pages",
            "Only signal_evaluation file reads check IC consistency",
            "regardless of MCP row shape",
            "fold_validation needs unique source_row",
            "manifest.columns",
            "pearson_availability_reason without spearman_availability_reason fails",
            "the end page",
            "each IC is finite exactly when its reason is ok",
            "combined reason is unchecked",
            "Without Pearson use only availability_reason",
            "return a Spearman-only reason unchecked",
            "empty strings",
            "both ICs finite",
            "neither is finite",
        ),
        "evaluation_series_rows": (
            "outputSchema",
            "standard recordings on standard datasets",
            "settings.candidate",
            "effective parameters",
            "IDs may be blank",
            "realized_return",
            "pre-cost market return, not position return",
            "close[raw_row+horizon]/close[raw_row]-1 on original bars",
            "UTC decision label need not mark the close",
            "Pages and exports omit label_start and label_end",
            "do not count saved rows to infer intervals",
            "operator to check the original dataset if available",
            "last decision row",
            "training_dataset_id",
            "unknown training_status",
            "no_fitting",
            "Standard fold models",
            "predict their test rows",
            "Standard in_sample",
            "shared dataset",
            "source_row indexes the original dataset",
            "empty symbol",
            "Inclusive train/eval endpoints do not prove membership",
            "same-name custom fields with the producer",
            "relationships or costs",
        ),
        "evaluation_series_recovery": (
            "get_evaluation_series_page",
            "same artifact_id, offset=page total",
            "n_observations",
            "offset == total",
            "Ranked counts are hints",
            "if high use the error's count",
            "Probe higher only on confirmed row JSON conversion",
            "MCP row validation",
            "Stop on file, integrity, permission or manifest decoding",
            "no offset helps",
            "file checks still apply",
            "series_unavailable or tool error, read the diagnostic",
            "partial cleanup",
            "evaluate_signal(record=True)",
            "series first",
            "leaderboard write",
            "unreferenced",
            "unprotected",
            "default cleanup",
            "read-only",
            "fold validation protects its series",
            "saving fails",
            "generate_report",
            "permanently protects",
            "block reports",
            "Legacy rows",
        ),
    }
    for topic, terms in topics.items():
        assert re.search(rf"\b{topic}\b", page)
        guidance = " ".join(contract["guidance"][topic].split())
        for term in terms:
            assert term in guidance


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
        exported = _dispatch(
            server, "export_evaluation_series", {"artifact_id": artifact_id}
        )
        assert exported["code"] == "series_unavailable"
        assert "truth value of an array" in exported["error"]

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
