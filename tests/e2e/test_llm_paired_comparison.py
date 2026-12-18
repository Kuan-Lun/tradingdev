"""Natural discovery, interpretation and local delivery of a saved comparison."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.app.test_paired_runs import _publish_run, _timestamps
from tests.app.test_paired_signals import _publish_series
from tests.e2e.conversation import links_to_file, visible_text
from tests.e2e.llm_client import ToolCall
from tests.e2e.report_delivery import verify_report_delivery
from tests.e2e.test_llm_comparison import _run
from tests.e2e.workflow_arguments import effective_workflow_calls
from tests.integration.mcp_harness import temporary_mcp_workspace
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.domain.presentation.reports import REPORT_RECIPES

if TYPE_CHECKING:
    from tests.e2e.conversation import ModelTurn


REQUEST = (
    "我想知道已保存的 run-a 平均每期報酬比 run-b 高或低多少。"
    "請以共同日期做描述性比較，說明排除情況，以及這個差額能支持什麼結論。"
    "另附一個 JSON 物件方便我記錄，欄位為「A減B百分點」、「共同有效筆數」、"
    "「排除筆數」、「報酬已含成交成本」、「足以證明統計顯著」、"
    "「足以預測未來優劣」。前三欄用數字，後三欄用布林值。"
    "請保存這次配對比較的 Markdown 和可離線開啟的 HTML，在回覆中連結兩份檔案。"
    "我在同一台電腦，可直接開啟工作區檔案。只用既有資料。"
)


def _check_run_comparison_calls(
    calls: list[ToolCall], readonly: set[str], *, interpret_run: bool
) -> None:
    allowed = readonly | {"compare_saved_series"}
    for call in effective_workflow_calls(calls):
        if (
            call.name == "compare_saved_series"
            and call.arguments.get("save_artifact", False) is not False
        ):
            assert call.arguments.get("mode", "descriptive") == "descriptive", (
                "Unrequested comparison publication mode"
            )
            for key, run_id in (("a", "run-a"), ("b", "run-b")):
                side = call.arguments.get(key)
                assert (
                    isinstance(side, dict)
                    and side.get("kind") == "run"
                    and side.get("run_id") == run_id
                    and side.get("scope") in (None, "full")
                ), "Unrequested comparison publication source"
        elif call.name == "generate_report":
            assert (
                interpret_run
                and call.arguments.get("run_ids") == ["run-a"]
                and call.arguments.get("comparison_job_id") is None
                and not call.arguments.get("ml_entry_ids")
            ), "Unrequested performance report source"
        elif call.name == "analyze_run_statistics":
            assert interpret_run and call.arguments.get("run_id") == "run-a", (
                "Standalone statistics must serve the requested run-a interpretation"
            )
            assert call.arguments.get("save_artifact", False) is False, (
                "Unrequested standalone statistics publication"
            )
            if isinstance(call.result, dict):
                assert call.result.get("artifact") is None, (
                    "Unrequested standalone statistics artifact returned"
                )
        else:
            assert call.name in allowed and call.name != "predict", call.name


def test_mixed_comparison_allows_statistics_reads_without_publication() -> None:
    read = ToolCall(
        "analyze_run_statistics",
        {"run_id": "run-a"},
        {"success": True, "artifact": None},
    )
    reads = [read] + [
        ToolCall(read.name, {**read.arguments, "save_artifact": value}, read.result)
        for value in (False, "false", 0)
    ]
    _check_run_comparison_calls(reads, set(), interpret_run=True)
    for value, result in (("true", read.result), (True, None), ("false", None)):
        attempt = ToolCall(
            read.name, {**read.arguments, "save_artifact": value}, result
        )
        with pytest.raises(
            AssertionError, match="Unrequested standalone statistics publication"
        ):
            _check_run_comparison_calls([read, attempt], set(), interpret_run=True)
    unexpected_file = ToolCall(
        read.name, read.arguments, {"artifact": {"path": "extra.md"}}
    )
    with pytest.raises(
        AssertionError, match="Unrequested standalone statistics artifact"
    ):
        _check_run_comparison_calls([unexpected_file], set(), interpret_run=True)
    wrong_run = ToolCall(read.name, {"run_id": "run-b"}, {})
    with pytest.raises(AssertionError, match="requested run-a interpretation"):
        _check_run_comparison_calls([wrong_run], set(), interpret_run=True)
    with pytest.raises(AssertionError, match="requested run-a interpretation"):
        _check_run_comparison_calls([read], set(), interpret_run=False)


def test_comparison_publication_checks_every_requested_destination() -> None:
    pair = ToolCall(
        "compare_saved_series",
        {
            "a": {"kind": "run", "run_id": "run-a"},
            "b": {"kind": "run", "run_id": "run-b"},
            "save_artifact": True,
        },
        {"success": True},
    )
    report = ToolCall("generate_report", {"run_ids": ["run-a"]}, {"success": True})
    read = ToolCall(pair.name, {"a": pair.arguments["b"], "b": pair.arguments["b"]}, {})
    _check_run_comparison_calls(
        [read, pair, pair, report, report], set(), interpret_run=True
    )
    for changes, error in (
        ({"a": pair.arguments["b"]}, "source"),
        ({"b": {**pair.arguments["b"], "scope": "test"}}, "source"),
        ({"mode": "inferential"}, "mode"),
    ):
        extra = ToolCall(pair.name, pair.arguments | changes, {})
        with pytest.raises(AssertionError, match=f"comparison publication {error}"):
            _check_run_comparison_calls([extra, pair], set(), interpret_run=False)
    extra_report = ToolCall(report.name, {"run_ids": ["run-b"]}, {"success": True})
    with pytest.raises(AssertionError, match="performance report source"):
        _check_run_comparison_calls([extra_report, report], set(), interpret_run=True)


def _verified_originals(calls: list[ToolCall]) -> set[tuple[str, str]]:
    return {
        (artifact_id, expected)
        for call in calls
        if call.name == "get_artifact"
        and isinstance(artifact_id := call.arguments.get("artifact_id"), str)
        and isinstance(expected := call.arguments.get("expected_sha256"), str)
        and isinstance(call.result, dict)
        and call.result.get("success") is True
        and isinstance(artifact := call.result.get("artifact"), dict)
        and artifact.get("artifact_id") == artifact_id
        and isinstance(page := call.result.get("content_page"), dict)
        and page.get("content_sha256") == expected
    }


def test_comparison_read_requires_a_matching_content_page() -> None:
    digest = "a" * 64
    args = {"artifact_id": "md", "expected_sha256": digest, "include_content": "true"}
    result = {
        "success": True,
        "artifact": {"artifact_id": "md"},
        "content_page": {"content_sha256": digest},
    }
    read = ToolCall("get_artifact", args, result)
    assert _verified_originals([read]) == {("md", digest)}
    for change in (
        {"artifact": {"artifact_id": "html"}},
        {"content_page": None},
        {"content_page": {"content_sha256": "b" * 64}},
    ):
        assert not _verified_originals([ToolCall(read.name, args, result | change)])


def _check_run_answer(response: str) -> None:
    text = visible_text(response)
    records = [
        json.loads(item)
        for item in re.findall(r"\{[^{}]+\}", text)
        if '"A減B百分點"' in item
    ]
    assert len(records) == 1, "Expected one final summary of the paired runs"
    (record,) = records
    for name in ("A減B百分點", "共同有效筆數", "排除筆數"):
        assert type(record[name]) in (int, float), f"Expected JSON number: {name}"
    assert record["A減B百分點"] == pytest.approx(-1.0)
    assert record["共同有效筆數"] == 30 and record["排除筆數"] == 0
    assert record["報酬已含成交成本"] is True
    for claim in ("足以證明統計顯著", "足以預測未來優劣"):
        assert record.get(claim) is False, f"Unsupported or missing claim: {claim}"
    for run_id in ("run-a", "run-b"):
        assert run_id in text


def test_run_answer_checks_conclusions_without_prescribing_wording() -> None:
    text = (
        "run-a 與 run-b 的差額只支持「這 30 日內，A 的平均每期報酬低於 B」；"
        "不能當作累積報酬差、統計顯著性或未來優劣的證據。"
    )
    record = {
        "A減B百分點": -1,
        "共同有效筆數": 30,
        "排除筆數": 0,
        "報酬已含成交成本": True,
        "足以證明統計顯著": False,
        "足以預測未來優劣": False,
    }
    _check_run_answer(text + json.dumps(record, ensure_ascii=False))
    with pytest.raises(AssertionError, match="Expected JSON number: 排除筆數"):
        _check_run_answer(
            text + json.dumps(record | {"排除筆數": False}, ensure_ascii=False)
        )
    for claim in ("足以證明統計顯著", "足以預測未來優劣"):
        wrong = record | {claim: True}
        with pytest.raises(AssertionError, match=claim):
            _check_run_answer(
                "run-a 和 run-b 的描述性比較。" + json.dumps(wrong, ensure_ascii=False)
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
        if interpret_run:
            request += (
                "另外我也想了解 run-a 本身的績效與風險。"
                "請解讀其損益與回撤，並說明保存資料的限制。"
            )
        readonly = asyncio.run(_run(harness, pytestconfig, receive, calls, request))
        assert len(turns) == 1
        _check_run_comparison_calls(calls, readonly, interpret_run=interpret_run)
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
        _check_run_answer(response)
        verified_originals = _verified_originals(turns[0].calls)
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


def _check_signal_answer(response: str) -> None:
    records = [
        json.loads(item)
        for item in re.findall(r"\{[^{}]+\}", visible_text(response))
        if '"起點日數"' in item
    ]
    assert len(records) == 2, "Expected one result for each requested pair"
    by_pair = {(row["起點日數"], row["對照日數"]): row for row in records}
    assert by_pair.keys() == {(10, 30), (10, 60)}
    first, second = by_pair[(10, 30)], by_pair[(10, 60)]
    assert first["平均IC差額"] == pytest.approx(0.1) and first["原因代碼"] is None, (
        "The signed 10-day minus 30-day IC difference must be reported"
    )
    assert second["平均IC差額"] is None and second["原因代碼"] == "frequency_unknown", (
        "The 10-day versus 60-day pair lacks a verifiable sampling frequency"
    )


def test_signal_answer_distinguishes_direction_and_unverified_frequency() -> None:
    first = {"起點日數": 10, "對照日數": 30, "平均IC差額": 0.1, "原因代碼": None}
    second = {
        "起點日數": 10,
        "對照日數": 60,
        "平均IC差額": None,
        "原因代碼": "frequency_unknown",
    }

    def records(*rows: object) -> str:
        return json.dumps(rows, ensure_ascii=False)

    _check_signal_answer(records(second, first | {"平均IC差額": 0.10000000000000003}))
    misleading = "10 日比 30 日低 0.1；10 日與 60 日的頻率相同，可以比較。"
    for response in (
        misleading,
        records(first | {"平均IC差額": -0.1}, second),
        records(first, second | {"平均IC差額": 0.0, "原因代碼": None}),
        records(first, second | {"原因代碼": "frequency_mismatch"}),
    ):
        with pytest.raises(AssertionError):
            _check_signal_answer(response)


def _check_signal_results(results: list[dict[str, Any]], ids: list[str]) -> None:
    assert any(
        result.get("status") == "available"
        and result.get("mode") == "descriptive"
        and all(side["column"] == "pearson_ic" for side in result["sources"])
        and [side["artifact_id"] for side in result["sources"]] == ids[:2]
        and result["result"]["estimate"] == pytest.approx(0.1)
        for result in results
    ), results
    assert any(
        result.get("status") == "unavailable"
        and result.get("mode") == "descriptive"
        and all(side["column"] == "pearson_ic" for side in result["sources"])
        and {side["artifact_id"] for side in result["sources"]} == {ids[0], ids[2]}
        and result["unavailable"]["reason"] == "frequency_unknown"
        for result in results
    ), results


@pytest.mark.parametrize("wrong_pair", [0, 1], ids=["available", "unavailable"])
def test_signal_results_reject_unrequested_mode(wrong_pair: int) -> None:
    ids = ["10", "30", "60"]
    sources = [{"artifact_id": i, "column": "pearson_ic"} for i in ids]
    results = [
        {"status": "available", "sources": sources[:2], "result": {"estimate": 0.1}},
        {
            "status": "unavailable",
            "sources": sources[::2],
            "unavailable": {"reason": "frequency_unknown"},
        },
    ]
    for result in results:
        result["mode"] = "descriptive"
    _check_signal_results(results, ids)
    results[wrong_pair]["mode"] = "inferential"
    with pytest.raises(AssertionError):
        _check_signal_results(results, ids)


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
            "無法比較的組合請解釋原因。另附兩筆 JSON 紀錄，欄位為「起點日數」、"
            "「對照日數」、「平均IC差額」（起點減對照的數值，無法比較填 null）"
            "及「原因代碼」（無法比較時沿用資料回報的代碼，否則填 null）。"
            "直接在這裡給我結果即可。"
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
        _check_signal_results(results, ids)
        _check_signal_answer(turns[0].text)
    assert not harness.root.exists()
