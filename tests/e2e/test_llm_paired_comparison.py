"""Natural discovery, interpretation and local delivery of a saved comparison."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.app.test_paired_comparison import _publish_run
from tests.e2e.conversation import links_to_file, visible_text
from tests.e2e.test_llm_comparison import _run
from tests.integration.mcp_harness import temporary_mcp_workspace
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore

if TYPE_CHECKING:
    from tests.e2e.conversation import ModelTurn
    from tests.e2e.llm_client import ToolCall


REQUEST = (
    "我想知道已保存的 run-a 平均每期報酬比 run-b 高或低多少。"
    "請以共同日期做描述性比較，說明排除情況，以及這個差額能支持什麼結論。"
    "另附一個 JSON 物件方便我記錄，欄位為「A減B百分點」、「共同有效筆數」、"
    "「排除筆數」、「報酬已含成交成本」。前三欄用數字，末欄用布林值。"
    "請保存 Markdown 和可離線開啟的 HTML 分析報告，在回覆中連結兩份檔案。"
    "我在同一台電腦，可直接開啟工作區檔案。只用既有資料。"
)


@pytest.mark.live_llm
def test_natural_request_uses_saved_paired_comparison(
    pytestconfig: pytest.Config,
) -> None:
    with temporary_mcp_workspace() as harness:
        workspace = WorkspacePaths(harness.workspace)
        store = SQLiteStore(workspace)
        _publish_run(workspace, store, "run-a", returns=[0.01] * 30)
        _publish_run(workspace, store, "run-b", returns=[0.02] * 30)
        turns: list[ModelTurn] = []
        calls: list[ToolCall] = []

        async def receive(turn: ModelTurn) -> None:
            print(turn.text, flush=True)
            turns.append(turn)

        readonly = asyncio.run(_run(harness, pytestconfig, receive, calls, REQUEST))
        assert len(turns) == 1
        assert all(
            call.name in readonly | {"compare_saved_series"} and call.name != "predict"
            for call in calls
        ), calls
        results = [
            call.result
            for call in calls
            if call.name == "compare_saved_series"
            and isinstance(call.result, dict)
            and call.result.get("status") == "available"
            and call.result.get("artifact")
            and call.result.get("html_artifact")
        ]
        assert results, calls
        result = results[-1]
        assert result["mode"] == "descriptive"
        sources = [source["run_id"] for source in result["sources"]]
        assert sources == ["run-a", "run-b"]
        assert result["result"]["estimate"] == pytest.approx(-0.01)
        assert result["alignment"]["valid_observations"] == 30
        assert result["alignment"]["excluded_counts"] == {}
        assert result["result"]["p_value_interpretation"] == "descriptive_only"
        response = turns[0].text
        text = visible_text(response)
        record = next(
            json.loads(item)
            for item in re.findall(r"\{[^{}]+\}", text)
            if '"A減B百分點"' in item
        )
        assert record["A減B百分點"] == pytest.approx(-1.0)
        assert record["共同有效筆數"] == 30 and record["排除筆數"] == 0
        assert record["報酬已含成交成本"] is True
        for term in ("run-a", "run-b"):
            assert term in text
        assert "描述" in text or "descriptive" in text.lower()
        for key in ("artifact", "html_artifact"):
            reference = result[key]
            record = store.get_artifact(reference["artifact_id"])
            assert record is not None
            path = Path(record["path"])
            assert path.is_relative_to(workspace.root)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
            assert links_to_file(response, path), response
    assert not harness.root.exists()
