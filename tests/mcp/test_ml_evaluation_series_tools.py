"""Real MCP discovery, bounded row reads and verified export for issue #62."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from mcp.server import MCPServer
from mcp_types import CallToolResult
from tests.adapters.test_evaluation_series_store import _bundle, _fail_manifest_decode
from tests.data_cache import seed_market_cache
from tests.domain.ml.test_evaluation_series import _rebound

from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.ml_datasets import MLDatasetStore
from tradingdev.app.ml_service import MLService
from tradingdev.domain.ml.evaluation.series import (
    EvaluationSeriesBundle,
    compute_artifact_id,
    frame_bytes,
)
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import ml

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
    limits = contract["evaluation_series_limits"]
    assert limits["max_export_rows"] == EvaluationSeriesStore.MAX_EXPORT_ROWS
    assert limits["max_export_bytes"] == EvaluationSeriesStore.MAX_EXPORT_BYTES
    assert "get_evaluation_series_page" in limits["overflow_read"]


def test_mcp_series_tools_describe_read_limits_and_require_signal_reasons(
    tmp_path: Path, server: MCPServer
) -> None:
    ml.register(server, MLService(workspace=WorkspacePaths(tmp_path)))
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    export = tools["export_evaluation_series"].description or ""
    assert "get_evaluation_series_page" in export
    assert "evaluation_series_limits" in export
    paging = tools["get_evaluation_series_page"].description or ""
    assert "next_offset" in paging and "series_unavailable" in paging
    for name in ("get_evaluation_series_page", "export_evaluation_series"):
        schema = tools[name].output_schema
        assert schema is not None
        fold = schema["$defs"]["EvaluationSeriesFoldRow"]
        assert {"pearson_ic", "spearman_ic"}.isdisjoint(fold["properties"])
        row = schema["$defs"]["EvaluationSeriesSignalRow"]
        for field in (
            "availability_reason",
            "pearson_availability_reason",
            "spearman_availability_reason",
        ):
            assert field in row["required"]
            assert row["properties"][field]["type"] == "string"
            assert field not in fold["properties"]


@pytest.mark.parametrize(
    "fault", ["extra", "nested", "manifest", "permission", "missing"]
)
def test_mcp_page_and_export_agree_on_unavailable_rows(
    tmp_path: Path, server: MCPServer, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = WorkspacePaths(tmp_path)
    store = EvaluationSeriesStore(workspace.ml_evaluation_series)
    bundle = _bundle()
    if fault in {"extra", "nested"}:
        frame = bundle.frame.assign(
            extra=7
            if fault == "extra"
            else pd.Series([[{"value": 7}] for _ in bundle.frame.index], dtype=object)
        )
        bundle = EvaluationSeriesBundle(
            _rebound(
                bundle.manifest,
                columns=tuple(frame.columns),
                content_hash=hashlib.sha256(frame_bytes(frame)).hexdigest(),
            ),
            frame,
        )
    artifact_id = store.save(bundle)
    path = store.path_for(artifact_id)
    parquet = path / "series.parquet"
    ml.register(server, MLService(workspace=workspace))
    tools = ("export_evaluation_series", "get_evaluation_series_page")
    args: dict[str, object] = {"artifact_id": artifact_id}
    if fault == "manifest":
        _fail_manifest_decode(path / "manifest.json", monkeypatch)
        discovery = _dispatch(server, "get_evaluation_series_page", {})
        assert discovery["code"] == "series_unavailable"
        assert artifact_id in discovery["error"]
    elif fault == "missing":
        parquet.unlink()
    elif fault in {"extra", "nested"}:
        expected_extra = 7 if fault == "extra" else {"value": 7}
        extra = store.export(artifact_id)["rows"][0]["extra"]
        assert extra == expected_extra and type(extra) is type(expected_extra)

    mode = parquet.stat().st_mode if fault == "permission" else None
    try:
        with monkeypatch.context() as patch:
            if mode is not None:
                parquet.chmod(0)
                # Elevated and Windows users can still read files after chmod.
                if os.access(parquet, os.R_OK):
                    original = Path.read_bytes

                    def read_bytes(file: Path) -> bytes:
                        if file == parquet:
                            raise PermissionError("permission denied")
                        return original(file)

                    patch.setattr(Path, "read_bytes", read_bytes)
            for name in tools:
                rejected = _dispatch(server, name, args)
                assert rejected["success"] is False
                assert rejected["code"] == "series_unavailable"
                expected = {
                    "manifest": artifact_id,
                    "permission": "permission",
                    "extra": "schema",
                    "nested": "schema",
                    "missing": "incomplete",
                }
                assert expected[fault] in rejected["error"]
    finally:
        if mode is not None:
            parquet.chmod(mode)
    if fault == "permission":
        for name in tools:
            assert _dispatch(server, name, args)["success"] is True
