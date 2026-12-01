"""Natural discovery, interpretation and local delivery of a saved comparison."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.app.test_paired_comparison import _publish_run, _publish_series, _timestamps
from tests.e2e.conversation import links_to_file, visible_text
from tests.e2e.report_delivery import verify_report_delivery
from tests.e2e.test_llm_comparison import _run
from tests.integration.mcp_harness import temporary_mcp_workspace
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.domain.presentation.reports import REPORT_RECIPES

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
@pytest.mark.parametrize("interpret_run", [False, True], ids=["pair-only", "with-risk"])
def test_natural_request_uses_saved_paired_comparison(
    pytestconfig: pytest.Config,
    interpret_run: bool,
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

        request = REQUEST
        allowed_writes = {"compare_saved_series"}
        if interpret_run:
            request += (
                "另外我也想了解 run-a 本身的績效與風險。"
                "請解讀其損益與回撤，並說明保存資料的限制。"
            )
            allowed_writes.add("generate_report")
        readonly = asyncio.run(_run(harness, pytestconfig, receive, calls, request))
        assert len(turns) == 1
        assert all(
            call.name in readonly | allowed_writes and call.name != "predict"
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
        verified_originals = {
            (call.arguments.get("artifact_id"), call.arguments.get("expected_sha256"))
            for call in turns[0].calls
            if call.name == "get_artifact"
            and call.arguments.get("include_content") is True
            and isinstance(call.result, dict)
            and call.result.get("success") is True
            and isinstance(page := call.result.get("content_page"), dict)
            and page["content_sha256"] == call.arguments.get("expected_sha256")
        }
        for key in ("artifact", "html_artifact"):
            reference = result[key]
            assert (reference["artifact_id"], reference["sha256"]) in verified_originals
            record = store.get_artifact(reference["artifact_id"])
            assert record is not None
            path = Path(record["path"])
            assert path.is_relative_to(workspace.root)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
            assert links_to_file(response, path), response
        if interpret_run:
            verify_report_delivery(
                workspace,
                turns[0],
                "run-a",
                expected_sections=list(REPORT_RECIPES["standard"]),
                expected_commentary=None,
                required_analysis_refs={("run-a", "full")},
            )
    assert not harness.root.exists()


@pytest.mark.live_llm
def test_natural_paired_comparison_of_distinct_saved_signals(
    pytestconfig: pytest.Config,
) -> None:
    with temporary_mcp_workspace() as harness:
        workspace = WorkspacePaths(harness.workspace)
        ids = []
        for days, level, stamps in (
            (10, 0.2, _timestamps(32)),
            (30, 0.1, _timestamps(32)),
            (60, 0.3, _timestamps(33, skip=9)),
        ):
            ids.append(
                _publish_series(
                    workspace,
                    str(days),
                    ic=[level] * len(stamps),
                    timestamps=stamps,
                    settings={
                        "horizon": 1,
                        "window": 3,
                        "n_quantiles": 5,
                        "candidate": {
                            "method_name": "moving_average",
                            "parameters": {"days": days},
                        },
                    },
                )
            )
        request = (
            f"這三份已保存的均線訊號分別是 10 日（{ids[0]}）、30 日（{ids[1]}）、"
            f"60 日（{ids[2]}）。請分別告訴我，10 日相對 30 日、10 日相對 60 日，"
            "共同觀察的平均 Pearson IC 各高出多少。請使用既有資料做描述性比較。"
            "無法比較的組合請說明原因。直接在這裡給我結果即可。"
        )
        turns: list[ModelTurn] = []
        calls: list[ToolCall] = []

        async def receive(turn: ModelTurn) -> None:
            print(turn.text, flush=True)
            turns.append(turn)

        readonly = asyncio.run(_run(harness, pytestconfig, receive, calls, request))
        assert len(turns) == 1
        comparison_tools = {"compare_signal_series", "compare_saved_series"}
        results = [
            call.result
            for call in calls
            if call.name in comparison_tools and isinstance(call.result, dict)
        ]
        assert all(
            call.name in readonly | comparison_tools and call.name != "predict"
            for call in calls
        ), calls
        assert all(
            not call.arguments.get("save_artifact")
            for call in calls
            if call.name in comparison_tools
        ), calls
        assert any(
            result.get("status") == "available"
            and all(side["column"] == "pearson_ic" for side in result["sources"])
            and [side["artifact_id"] for side in result["sources"]] == ids[:2]
            and result["result"]["estimate"] == pytest.approx(0.1)
            for result in results
        ), calls
        assert any(
            result.get("status") == "unavailable"
            and all(side["column"] == "pearson_ic" for side in result["sources"])
            and {side["artifact_id"] for side in result["sources"]} == {ids[0], ids[2]}
            and result["unavailable"]["reason"] == "frequency_unknown"
            for result in results
        ), calls
        response = visible_text(turns[0].text)
        assert re.search(r"0[.]10*\b", response), response
        assert any(
            word in response.lower()
            for word in ("頻率", "取樣間隔", "採樣間隔", "frequency", "cadence")
        ), response
    assert not harness.root.exists()
