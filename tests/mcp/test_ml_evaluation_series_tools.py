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
    assert "shared publish/protect/prune lock" in recovery
    assert "30s default timeout" in recovery and "retry after release" in recovery
    retry = next(part for part in recovery.split(".") if "retry same id" in part)
    bounds, _, files = retry.partition(";")
    assert "fix invalid offset/limit" in bounds and "restor" not in bounds
    assert "missing/damaged files" in files
    assert re.search(r"operator restores.*valid originals.*first", files)
    assert re.search(r"incomplete original[^.]*keep id", recovery)
    assert re.search(
        r"verified alternative.*authorized re-recording with inputs.*separate evidence",
        recovery,
    )
    series = guidance["evaluation_series"].lower()
    limits = contract["evaluation_series_limits"]
    assert limits["max_export_rows"] == EvaluationSeriesStore.MAX_EXPORT_ROWS
    assert limits["max_export_bytes"] == EvaluationSeriesStore.MAX_EXPORT_BYTES
    assert "get_evaluation_series_page" in limits["overflow_read"]
    assert "get_evaluation_series_page" in series and "discovery" in series
    assert "export_evaluation_series" in series and "compatib" in series
    assert "unsupported" in series and "operator" in series
    for term in ("manifest id", "parquet hash", "cached", "mtime_ns", "size", "inode"):
        assert term in series
    assert "both files" in series
    rows = guidance["evaluation_series_rows"].lower()
    signal = next(part for part in rows.split(". ") if "old replies" in part)
    assert "signals" in signal and "need per-ic keys" in signal
    assert "missing per-ic columns" in signal and "block reads" in signal
    assert re.search(r"blanks[^.]*custom[^.]*old defaults", rows)
    assert "reread by id or report unknown" in rows
    assert "never infer from combined" in rows
    assert "standard: utc iso" in rows
    assert re.search(r"differing ic reasons[^.]*availability_reason=partial", rows)
    assert "source_row" in rows and "original dataset" in rows
    assert "raw market" in rows and "fold-local" in rows
    fold = next(part for part in rows.split(". ") if "train_model" in part)
    for term in ("folds", "no ics", "each fold model", "held-out rows"):
        assert term in fold
    assert "no dataset symbol column: ''" in rows
    assert "build_fold_series" not in rows
    assert re.search(r"holdout_relationship=in_sample[^.]*same dataset id only", rows)
    assert "guidance.validation" in rows
    validation = guidance["validation"]
    assert "not out-of-sample predictions of the saved all-row artifact" in validation
    assert re.search(r"purged_kfold[^.]*later dates[^.]*retrospective", validation)
    assert "ics independently" in rows
    assert re.search(r"custom[^.]*finite iff reason=ok[^.]*combined unchanged", rows)
    assert "inclusive train/eval row/time bounds" in rows and "not membership" in rows
    assert re.search(
        r"signal training_status[^.]*backend_model=fitted[^.;]*training_dataset_id"
        r"[^.;]*\bnonempty\b[^.]*else unknown",
        rows,
    )
    assert "orphans prunable" in recovery
    assert re.search(r"published folds protected[^.]*model save failure", recovery)
    assert re.search(r"pruning[^.]*partial", recovery)
    assert re.search(r"protect cited series[^.]*before publication", recovery)
    assert re.search(r"failure can leave[^.]*permanent markers", recovery)
    assert "no removal api" in recovery
    assert re.search(
        r"failed leaderboard write[^.]*train_model[^.]*fold_validation[^.]*"
        r"may leave series[^.]*get_evaluation_series_page unfiltered"
        r"[^.]*then[^.]*artifact_id",
        recovery,
    )
    assert "kind/dataset_id: clues only" in recovery
    assert "verify attempt independently" in recovery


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
    assert "train_model's model.validation.fold_series_artifact_id" in paging
    assert "never rebuild missing references" in paging.lower()
    assert re.search(r"standard series[^.]*candidate/effective settings", paging, re.I)
    assert "reads need no saved model" in paging
    assert re.search(
        r"omit artifact_id[^.]*signal/fold[^.]*pass it for rows", paging, re.I
    )
    assert "readability unchecked" in ranking[1]
    cache = paging.lower()
    for hint in (
        "live page",
        "no hash checks",
        "no readability guarantee or cross-page snapshot",
        "signal_evaluation missing required columns",
        "legacy per-ic reasons",
        "may still be listed; rows/export: series_unavailable",
        "limits rows returned",
        "small page or export may read/decode the entire parquet",
        "reuse cached rows after a rewrite",
    ):
        assert hint in cache
    assert re.search(r"skip\w*.*absent manifest\.json", cache)
    assert re.search(r"inaccessible paths may[^.]*appear absent[^.]*be skipped", cache)
    assert "once a manifest is found, a read error" in cache
    assert "schema-invalid" in cache
    assert "directory id mismatch" in cache
    assert "fails page" in cache
    assert re.search(r"in row mode[^.]*sample[^.]*offset/limit", cache)
    for term in ("sample", "requested", "offset", "limit", "ranges", "incomplete"):
        assert term in paging
    assert "actually read" in paging
    assert re.search(
        r"full read[^.]*rows[^.]*artifact_id[^.]*fixed[^.]*0[^.]*next_offset[^.]*null",
        cache,
    )
    assert all(term in warning for term in ("complete", "verified", "row", "byte"))
    assert re.search(
        r"byte[^.]*compact utf-8 json[^.]*manifest[^.]*rows[^.]*before mcp wrapping",
        warning,
    )
    assert "same artifact_id" in warning and "get_evaluation_series_page" in warning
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
    assert "fold_validation" in warning and "prediction or symbol" in warning
    assert "declared kind" in warning and "row shape" in warning
    assert re.search(r"get_ml_contract[^;]*\bevaluation_series_limits\b", warning)
    assert re.search(r"tools/list outputschema[^.]*\.[^.]*hidden[^.]*operator", warning)
    assert re.search(r"export may fail.*without.*structured error", warning)
    assert re.search(r"page with an incompatible row[^.]*series_unavailable", warning)
    assert re.search(r"cannot fix that row[^.]*other pages may[^.]*incomplete", warning)
    assert "not proof of corruption" in warning
    assert "workspace operator" in warning and "python" in warning
    for name in ("get_evaluation_series_page", "export_evaluation_series"):
        description = tools[name].description or ""
        assert "get_ml_contract" in description and "get_ml_contract" in tools
        links = set(re.findall(r"\bguidance\.(\w+)", description))
        assert {
            "evaluation_series",
            "evaluation_series_recovery",
            "evaluation_series_rows",
        } <= links
        assert re.search(
            r"guidance\.evaluation_series_rows[^.]*coordinates[^.]*signal IC fields"
            r"[^.]*fold bounds",
            description,
        )
        assert "verification" in description and "cache" in description
        schema = tools[name].output_schema
        assert schema is not None
        fold = schema["$defs"]["EvaluationSeriesFoldRow"]
        assert {"pearson_ic", "spearman_ic"}.isdisjoint(fold["properties"])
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
            assert field not in fold["properties"]
