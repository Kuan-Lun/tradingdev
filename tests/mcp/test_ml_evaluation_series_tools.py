"""Real MCP discovery, bounded row reads and verified export for issue #62."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from mcp.server import MCPServer
from mcp_types import CallToolResult
from tests.data_cache import seed_market_cache

from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.ml_datasets import MLDatasetStore
from tradingdev.app.ml_service import MLService
from tradingdev.domain.ml.evaluation.series import compute_artifact_id, frame_bytes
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


@pytest.fixture(params=[MCPServer, StrictMCPServer], ids=["sdk", "strict"])
def server(request: pytest.FixtureRequest) -> MCPServer:
    instance: MCPServer = request.param("ml-series-tool-test")
    return instance


def test_mcp_pages_rows_and_reports_missing_evidence(
    workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch, server: MCPServer
) -> None:
    service = MLService(workspace=workspace)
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

    discovered = _dispatch(server, "get_evaluation_series_page", {})
    assert discovered["mode"] == "discovery"
    assert artifact_id in {item["artifact_id"] for item in discovered["items"]}

    exported = _dispatch(
        server, "export_evaluation_series", {"artifact_id": artifact_id}
    )
    with monkeypatch.context() as patch:
        patch.setattr(EvaluationSeriesStore, "MAX_EXPORT_BYTES", 1)
        overflow = _dispatch(
            server, "export_evaluation_series", {"artifact_id": artifact_id}
        )
        assert overflow["success"] is False and overflow["code"] == "series_unavailable"
        assert "byte bound" in overflow["error"]

    with monkeypatch.context() as patch:
        patch.setattr(EvaluationSeriesStore, "MAX_EXPORT_ROWS", len(frame) - 1)
        overflow = _dispatch(
            server, "export_evaluation_series", {"artifact_id": artifact_id}
        )
        assert overflow["success"] is False and "export bound" in overflow["error"]
        for offset in (0, len(frame) - 2):
            sample = _dispatch(
                server,
                "get_evaluation_series_page",
                {"artifact_id": artifact_id, "offset": offset, "limit": 2},
            )
            assert sample["total"] == len(frame)
            assert sample["rows"] == exported["rows"][offset : offset + 2]

        offset = 0
        assembled: list[dict[str, Any]] = []
        for expected_next in (100, 200, None):
            page = _dispatch(
                server,
                "get_evaluation_series_page",
                {"artifact_id": artifact_id, "offset": offset, "limit": 100},
            )
            assert page["mode"] == "rows" and page["next_offset"] == expected_next
            assembled.extend(page["rows"])
            offset = page["next_offset"]
        assert assembled == exported["rows"]
        assert len(exported["rows"]) == len(frame)
        assert all(row["pearson_ic"] is None for row in exported["rows"][:19])
        assert exported["rows"][19]["pearson_ic"] is not None

    missing = _dispatch(server, "export_evaluation_series", {"artifact_id": "0" * 64})
    assert missing["success"] is False
    assert "unavailable" in missing["error"]

    store = EvaluationSeriesStore(workspace.ml_evaluation_series)
    saved = store.load(artifact_id)
    for absent in (
        ["pearson_availability_reason", "spearman_availability_reason"],
        ["availability_reason"],
    ):
        incomplete = saved.frame.drop(columns=absent)
        raw = frame_bytes(incomplete)
        fields = saved.manifest.model_dump()
        fields.update(
            columns=tuple(incomplete.columns),
            content_hash=hashlib.sha256(raw).hexdigest(),
        )
        incomplete_id = compute_artifact_id(fields)
        path = store.path_for(incomplete_id)
        path.mkdir()
        (path / "series.parquet").write_bytes(raw)
        (path / "manifest.json").write_text(
            json.dumps({**fields, "artifact_id": incomplete_id}), encoding="utf-8"
        )
        discovery = _dispatch(server, "get_evaluation_series_page", {})
        assert incomplete_id in {item["artifact_id"] for item in discovery["items"]}
        for name in ("get_evaluation_series_page", "export_evaluation_series"):
            rejected = _dispatch(server, name, {"artifact_id": incomplete_id})
            assert rejected["success"] is False
            assert rejected["code"] == "series_unavailable"
            for field in absent:
                assert re.search(rf"\b{field}\b", rejected["error"])

    contract = _dispatch(server, "get_ml_contract", {})
    guidance = contract["guidance"]
    recovery = guidance["evaluation_series_recovery"].lower()
    retry = next(part for part in recovery.split(".") if "retry same id" in part)
    bounds, _, files = retry.partition(";")
    assert "fix invalid offset/limit" in bounds and "restor" not in bounds
    assert all(
        term in files
        for term in ("missing/damaged files", "operator", "complete valid originals")
    )
    assert "restores" in files and "first" in files
    assert re.search(
        r"originally incomplete[^.]*keep id[^.]*rows unavailable", recovery
    )
    assert "separate evidence, never replace" in recovery
    series = guidance["evaluation_series"]
    overflow_read = contract["evaluation_series_limits"]["overflow_read"]
    assert "get_evaluation_series_page" in overflow_read
    assert re.search(r"get_evaluation_series_page[^;]*cache", series)
    assert re.search(r"get_evaluation_series_page help:[^;]*current references", series)
    assert re.search(r"export_evaluation_series[^.]*custom rows/timestamps", series)
    assert "evaluation_series_limits.overflow_read" in series
    assert "guidance.evaluation_series_recovery" in series
    assert "series_artifact_id" in series
    assert "never rerun" in series and "guidance.reports" in series
    reports = guidance["reports"]
    assert "saved evaluate_signal(record=True).series_artifact_id" in reports
    assert "independent report/version/evaluation link" in reports
    assert re.search(
        r"series missing required signal_evaluation columns "
        r"\(legacy per-ic reasons\) may still be listed",
        recovery,
    )
    assert "legacy" in recovery and "ic reasons" in recovery
    assert re.search(r"rows[^.]*export[^.]*series_unavailable", recovery)
    rows = guidance["evaluation_series_rows"].lower()
    assert re.search(r"check original[^.]*unknown", rows)
    assert re.search(r"standard writer[^.]*utc iso", rows)
    assert "source_row" in rows and "original dataset" in rows
    assert "raw market" in rows and "fold-local" in rows
    assert re.search(r"train_model[^.]*absent symbol[^.]*''", rows)
    assert "each fold's model" in rows and "predicts" in rows
    assert "build_fold_series" not in rows
    assert re.search(r"fold holdout_relationship=in_sample[^.]*same dataset id", rows)
    assert re.search(r"not[^.]*final full-data model predictions", rows)
    assert "standard writer" in rows and "availability_reason=partial" in rows
    assert "differing ic reasons" in rows and "independently" in rows
    assert re.search(r"custom[^.]*finite iff reason=ok[^.]*combined unchanged", rows)
    assert "inclusive train/eval row/time bounds" in rows and "not membership" in rows
    assert re.search(
        r"signal training_status[^.]*backend_model=fitted[^.;]*training_dataset_id"
        r"[^.;]*\bnonempty\b[^.]*else unknown",
        rows,
    )
    assert re.search(r"blank per-ic[^.]*explicit custom[^.]*old reply defaults", rows)
    assert "never infer from combined" in rows
    assert re.search(r"verified version.*authorized re-recording with inputs", recovery)
    assert re.search(r"failed leaderboard[^.]*may[^.]*prunable orphans", recovery)
    assert re.search(
        r"published folds[^.]*stay protected[^.]*final model save failure", recovery
    )
    assert re.search(r"pruning[^.]*partial", recovery)
    assert "protection survives report failure" in recovery
    assert "no removal api" in recovery
    assert "failed train_model: list unfiltered" in recovery
    assert "fold_validation" in recovery and "dataset_id" in recovery
    assert "clues only" in recovery and "read by id" in recovery
    assert "independently verify attempt" in recovery


def test_mcp_series_tools_describe_read_limits_and_require_signal_reasons(
    tmp_path: Path, server: MCPServer
) -> None:
    ml.register(server, MLService(workspace=WorkspacePaths(tmp_path)))
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    export_description = (tools["export_evaluation_series"].description or "").lower()
    warning = " ".join(export_description.split())
    paging = " ".join((tools["get_evaluation_series_page"].description or "").split())
    assert re.search(
        r"signal history[^.]*saved evaluate_signal\(record=True\)"
        r"[^.]*series_artifact_id or independently verified report citation "
        r"\(get_ml_contract guidance\.reports\)",
        paging,
        re.I,
    )
    assert re.search(
        r"only[^.]*stability[^.]*numeric grid[^.]*selected entry_ids"
        r"[^.]*analyze_parameter_plateau",
        paging,
        re.I,
    )
    ranking = re.search(r"rank_candidates\s+signal\.<metric>([^.]*)", paging)
    assert ranking is not None
    assert re.search(r"ranked/skipped[^;]*\bentry_id\b[^;]*without series", ranking[1])
    assert all(term in ranking[1] for term in ("current", "series_artifact_id"))
    assert re.search(r"nonempty series ID[^.]*\bartifact_id\b[^.]*read rows", paging)
    assert "never rebuild missing references" in paging.lower()
    assert re.search(r"custom fold_validation[^.]*missing required mcp fields", warning)
    assert re.search(r"prediction.*pass storage.*manifest.*fail mcp row", warning)
    assert re.search(r"standard series[^.]*candidate/effective settings", paging, re.I)
    assert "reads need no saved model" in paging
    assert re.search(
        r"omit artifact_id[^.]*signal/fold[^.]*pass it for rows", paging, re.I
    )
    assert "series_artifact_id" in paging and "readability unchecked" in paging
    assert "without manifest.json" in paging and "fail the whole page" in paging
    assert "neither manifest identity nor Parquet hash" in paging
    cache = paging.lower()
    assert "discovery only" in cache
    assert re.search(r"discovery[^.]*live[^.]*not[^.]*snapshot[^.]*pages", cache)
    assert "limits rows returned" in cache and "small sample" in cache
    assert "small sample or export can read/decode the entire parquet" in cache
    assert "verify its bytes and manifest identity" in cache
    assert "cache miss" in cache and "either file signature change" in cache
    assert re.search(r"rewrite[^.]*may[^.]*cached snapshot in use", cache)
    assert re.search(r"in row mode[^.]*sample[^.]*offset/limit", cache)
    for term in ("sample", "requested", "offset", "limit", "ranges", "incomplete"):
        assert term in paging
    assert "actually read" in paging
    assert re.search(
        r"full read[^.]*rows[^.]*artifact_id[^.]*fixed[^.]*0[^.]*next_offset[^.]*null",
        cache,
    )
    for term in ("complete", "row", "byte", "series_unavailable", "artifact_id"):
        assert term in export_description
    assert "get_evaluation_series_page" in export_description
    assert re.search(r"custom columns.*timestamps[^.]*export_evaluation_series", cache)
    assert re.search(
        r"native parquet[^.]*timestamps[^.]*pass storage[^.]*paging and export"
        r"[^.]*series_unavailable",
        warning,
    )
    assert re.search(r"custom signal timestamps[^.]*utc[^.]*only[^.]*order", warning)
    assert "iso text" in warning and "offset" in warning
    assert "same layout and precision across rows" in warning
    assert re.search(r"pages and exports[^.]*original text", warning)
    assert "normalize before cross-zone" in warning
    assert "typeerror" not in warning and "json.dumps" not in warning
    assert "extra custom columns" in warning
    assert re.search(r"tools/list[^.]*required[^.]*both[^.]*outputschema", warning)
    assert re.search(
        r"paging returns series_unavailable.*export may fail response validation"
        r"[^.]*without a structured error",
        warning,
    )
    assert "does not indicate corruption" in warning and "paging cannot help" in warning
    assert "workspace operator" in warning and "python" in warning
    for name in ("get_evaluation_series_page", "export_evaluation_series"):
        description = tools[name].description or ""
        assert "get_ml_contract" in description
        assert "guidance.evaluation_series_recovery" in description
        assert "guidance.evaluation_series_rows" in description
        for term in (
            "coordinates",
            "independent ICs",
            "partial",
            "blank reasons",
            "fold bounds",
        ):
            assert term in description
        schema = tools[name].output_schema
        assert schema is not None
        fold = schema["$defs"]["EvaluationSeriesFoldRow"]
        assert {"symbol", "prediction"} <= set(fold["required"])
        assert fold["properties"]["symbol"]["type"] == "string"
        row = schema["$defs"]["EvaluationSeriesSignalRow"]
        for field in (
            "availability_reason",
            "pearson_availability_reason",
            "spearman_availability_reason",
        ):
            assert field in row["required"]
            assert row["properties"][field]["type"] == "string"
