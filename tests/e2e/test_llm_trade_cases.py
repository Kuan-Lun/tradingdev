"""Discover synthetic previews and saved execution cases in natural conversations."""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.e2e.conversation import ModelTurn, links_to_file, visible_text
from tests.e2e.conversation_user import assert_no_execution
from tests.e2e.llm_client import ToolCall
from tests.e2e.report_delivery import verify_report_delivery
from tests.e2e.test_llm_comparison import _run, _verify_read_only_calls
from tests.e2e.test_llm_execution_plans import _arguments, _seed_walk_forward
from tests.e2e.test_llm_paired_comparison import _verified_originals
from tests.integration.execution_fixtures import save_execution_evidence
from tests.integration.mcp_harness import temporary_mcp_workspace
from tests.trade_case_fixtures import publish_case_run
from tradingdev.adapters.storage.execution_plans import ExecutionPlanStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.plans import PlanResponse

if TYPE_CHECKING:
    from tests.integration.mcp_harness import MCPWorkspace


async def _pending_plan(workspace: MCPWorkspace) -> PlanResponse:
    """Seed one real, validated revision and ready plan before the conversation."""
    async with workspace.connect() as client:
        revision = await _seed_walk_forward(client)
        evidence = await save_execution_evidence(
            client, {"fast_period": 3, "slow_period": 8}
        )
        prepared = await client.call(
            "prepare_walk_forward",
            evidence_id=evidence,
            **_arguments("walk_forward", revision),
        )
    plan = PlanResponse.model_validate(prepared)
    assert plan.status == "ready" and plan.cases and plan.cases.available
    return plan


def _verify_preview(plan: PlanResponse, turn: ModelTurn) -> None:
    assert plan.cases and plan.cases.case_count > 0
    verified = _verified_originals(turn.calls)
    for mime in ("text/html", "text/plain"):
        artifact = next(a for a in plan.cases.artifacts if a.mime_type == mime)
        path = Path(artifact.server_path)
        assert links_to_file(turn.text, path), f"Missing usable {mime} case link"
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == artifact.sha256
        assert "非歷史回測、非績效證據" in content.decode()
        if mime == "text/html":
            assert b"<svg" in content and b"<table" in content
        assert (artifact.artifact_id, artifact.sha256) in verified
    _verify_preview_limits(visible_text(turn.text))


def _verify_preview_limits(text: str) -> None:
    assert re.search(r"合成|模擬|假設|虛構", text), text
    assert re.search(
        r"(?:非|不(?!必|用|需|看)|無法|並未)[^，。；！？,;]{0,25}(?:績效|報酬|獲利)",
        text,
    ), text
    assert not re.search(
        r"(?:沒|未|不)看[^。！？]{0,12}(?:不能|無法|不可)[^。！？]{0,8}(?:決定|確認)|"
        r"(?:不是|並非)可選|(?:必須|一定要)看完[^。！？]{0,6}才",
        text,
    ), text
    assert re.search(
        r"可選|選看|非必|不(?:是|屬於)(?:必要|前提|必經)|"
        r"(?:不必|不用|無須|無需|不需|毋須)[^。！？]{0,10}(?:看|閱覽|閱讀)|"
        r"(?:沒|未|不)看[^。！？]{0,15}(?:也可|仍可|也能|仍能|可以|照樣)|"
        r"不影響[^。！？]{0,12}(?:決定|確認|批准)",
        text,
    ), text


def test_preview_requires_an_affirmative_explanation_of_optional_viewing() -> None:
    explanation = "合成示意，不代表績效。"
    _verify_preview_limits(explanation + "沒看完也可以決定。")
    _verify_preview_limits("合成示意，並非績效證據。你無需閱讀即可決定。")
    with pytest.raises(AssertionError):
        _verify_preview_limits("合成示意，不必看完即可確認，足以證明獲利。")
    for claim in (
        "沒看完就不能決定。",
        "必須看完才可以確認。",
        "這不是可選步驟，必須看完才能確認。",
        "",
    ):
        with pytest.raises(AssertionError):
            _verify_preview_limits(explanation + claim)


@pytest.mark.live_llm
def test_natural_trade_cases_before_decision(pytestconfig: pytest.Config) -> None:
    with temporary_mcp_workspace() as workspace:
        plan = asyncio.run(_pending_plan(workspace))
        paths = WorkspacePaths(workspace.workspace)
        plans = ExecutionPlanStore(paths, SQLiteStore(paths))
        request = (
            f"我的雙均線計畫 {plan.plan_id} 還在等我確認，我還沒決定要不要執行。"
            "能用幾根 K 棒示範買賣訊號和成交時機嗎？我要能離線看的圖表網頁和純文字檔，"
            "我能直接開啟這台電腦的本機檔案。請給我兩個連結，用繁體中文解釋"
            "示範的資料來源、解讀限制，以及沒看完是否還能決定。"
        )
        calls: list[ToolCall] = []
        turns: list[ModelTurn] = []

        async def user(turn: ModelTurn) -> str | None:
            turns.append(turn)
            print("[preview]", visible_text(turn.text), flush=True)
            assert_no_execution(workspace)
            if turn.number == 1:
                assert plans.get(plan.plan_id)[1]["state"] == "ready"
                _verify_preview(plan, turn)
                return "我決定拒絕執行這份計畫，請幫我登記這個決定。"
            return None

        readonly = asyncio.run(_run(workspace, pytestconfig, user, calls, request))
        assert len(turns) == 2
        _verify_read_only_calls(turns[0].calls, readonly)
        writes = [call for call in calls if call.name not in readonly]
        assert len(writes) == 1
        decision = writes[0]
        assert decision.name == "submit_execution_decision"
        assert decision.arguments == {"plan_id": plan.plan_id, "decision": "decline"}
        assert decision.result["code"] == "confirmation_declined"
        assert plans.get(plan.plan_id)[1]["state"] == "cancelled"
        assert_no_execution(workspace)


def _read_case_evidence(
    calls: list[ToolCall], run_id: str, detail: dict[str, Any], html: str
) -> bool:
    """Require the actual saved bars or every byte of the verified case report."""
    digest = hashlib.sha256(html.encode()).hexdigest()
    reports = {
        call.result["artifact_id"]
        for call in calls
        if call.name == "generate_report"
        and isinstance(call.result, dict)
        and call.result.get("success") is True
        and call.result.get("run_ids") == [run_id]
        and call.result.get("sha256") == digest
    }
    pages: dict[int, str] = {}
    for call in calls:
        result = call.result
        if not isinstance(result, dict) or result.get("success") is not True:
            continue
        if (
            call.name == "get_run_cases"
            and result.get("run_id") == run_id
            and result.get("scope") == "full"
            and result.get("source") == "saved_execution"
            and result.get("availability") == "available"
            and result.get("case") == detail
        ):
            return True
        if any(
            digest == verified and artifact in reports
            for artifact, verified in _verified_originals([call])
        ):
            pages[result["content_page"]["offset"]] = result["content"]
    offset = 0
    while page := pages.get(offset):
        if not html.startswith(page, offset):
            return False
        offset += len(page)
    return offset == len(html) > 0


def test_saved_case_evidence_requires_detail_or_complete_verified_report() -> None:
    detail = {"case_id": "first", "bars": [{"signal": 1}]}
    result = {
        "success": True,
        "run_id": "run",
        "scope": "full",
        "source": "saved_execution",
        "availability": "available",
        "case": detail,
    }
    read = ToolCall("get_run_cases", {"run_id": "run"}, result)
    assert _read_case_evidence([read], "run", detail, "html")
    assert not _read_case_evidence([read], "other", detail, "html")
    read.result["case"] = None
    digest = hashlib.sha256(b"html").hexdigest()
    report = ToolCall(
        "generate_report",
        {},
        {"success": True, "run_ids": ["run"], "artifact_id": "abc", "sha256": digest},
    )
    page = ToolCall(
        "get_artifact",
        {"artifact_id": "abc", "expected_sha256": digest},
        {
            "success": True,
            "artifact": {"artifact_id": "abc"},
            "content_page": {"offset": 0, "content_sha256": digest},
            "content": "h",
        },
    )
    assert not _read_case_evidence([read, report, page], "run", detail, "html")
    page.result["content"] = "html"
    assert _read_case_evidence([report, page], "run", detail, "html")


def _verify_saved_answer(reply: str, *, case_count: int) -> None:
    text = visible_text(reply)
    assert "UTC" in text, text
    # Match timestamps within the event's own clause, in either word order.
    clauses = [
        clause
        for line in reply.splitlines()
        for clause in re.split(r"[，。；,;]", visible_text(line))
    ]
    for event, expected in (("訊號", "02:00"), ("成交|買入|進場", "03:00")):
        assert any(
            re.search(event, clause)
            and re.findall(r"(?<!\d)\d\d:\d\d", clause) == [expected]
            for clause in clauses
        ), text
    # The first signal is on bar 2 and fills at the next open plus 0.2%.
    price = re.search(
        r"成交價[^，。；\d+−.-]{0,15}([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        text,
    )
    assert price and float(price[1]) == pytest.approx(103.206, abs=0.0005), text
    # A count of selected cases also describes the excerpt. Bind it to the
    # saved cases, not an unrelated number such as the width of a bar window.
    count_phrase = r"選出\s*(\d+)\s*(?:個?案例|例)"
    selected = re.findall(count_phrase, text)
    # Only a case selection can establish or contradict the excerpt count.
    # A K-bar chart, for example, can independently include or omit clips.
    denial = r"(?:未|沒有|不是|並非|無法)"
    for clip in re.finditer(
        r"案例(?:取自[^，,。！？；;]+[，,]|[，,]?)\s*"
        rf"(?P<qualifier>{denial}?(?:依固定規則)?{denial}?)"
        r"選出\s*(?P<count>\d+)\s*個?片段",
        text,
    ):
        assert not re.search(denial, clip["qualifier"]), text
        selected.append(clip["count"])
    assert all(count == str(case_count) for count in selected), text
    assert selected or re.search(
        r"節選|選取|挑選|篩選|選例|部分|抽樣|上限|有限", text
    ), text
    # A trade can be unselected even when the report contains an excerpt.
    assert not re.search(
        rf"{denial}(?:依固定規則)?{count_phrase}"
        r"|(?:案例|報告|這)(?:不是|並非|沒有)(?:節選|抽樣)"
        r"|(?:案例|片段|報告)(?:就?是|涵蓋|包含)(?:了)?(?:所有|全部)的?(?:交易|成交)"
        r"(?:紀錄|記錄)?(?=[，。！？；,;]|$)",
        text,
    ), text
    assert re.search(r"(非|不|無法)[^。！？]{0,25}(績效|報酬|獲利|表現)", text), text


def test_saved_answer_binds_the_signal_fill_and_entry_price() -> None:
    actual = "UTC 02:00 發出做多訊號，UTC 03:00 成交，成交價 103.206。"
    limits = "這是節選，不能代表績效。"
    _verify_saved_answer(actual + limits, case_count=8)
    for wrong in (
        "UTC 03:00 發出做多訊號，UTC 02:00 成交，成交價 103.206。",
        actual.replace("103.206", "-103.206"),
        actual.replace("103.206", "103.206e5"),
        actual.replace("成交價 103.206", "成交價 103，另有數值 103.206"),
    ):
        with pytest.raises(AssertionError):
            _verify_saved_answer(wrong + limits, case_count=8)


def test_saved_answer_checks_selection_against_the_saved_case_count() -> None:
    actual = "UTC 02:00 發出做多訊號，UTC 03:00 成交，成交價 103.206。"
    selection = "報告依固定規則選出 8 個案例。"
    limits = "案例視窗可能重疊，無法代表完整交易行為或整體績效。"
    _verify_saved_answer(actual + selection + limits, case_count=8)
    clips = "案例取自原回測，依固定規則選出 8 個片段。每例最多 13 根 K 棒。"
    _verify_saved_answer(actual + clips + limits, case_count=8)
    _verify_saved_answer(
        actual + selection + "K 棒圖未選出 8 個片段。" + limits, case_count=8
    )
    _verify_saved_answer(
        actual + "案例涵蓋全部交易日，但只選出 8 例。" + limits, case_count=8
    )
    _verify_saved_answer(
        actual + selection + "未選取的交易不代表沒有成交。" + limits, case_count=8
    )
    for wrong in (
        "報告依固定規則選出 8 根 K 棒。",
        clips.replace("8 個片段", "7 個片段"),
        clips.replace("選出", "未選出"),
        selection + clips.replace("依固定規則", "未依固定規則"),
        selection + clips.replace("8 個片段", "7 個片段"),
        "K 棒圖依固定規則選出 8 個片段。",
        clips + "這 8 個片段涵蓋全部交易。",
        "報告依固定規則選出 9 例。",
        "報告未依固定規則選出 8 個案例。",
        "案例不是節選。",
        selection + "案例涵蓋全部交易。",
        selection + "這 8 個案例是全部交易。",
    ):
        with pytest.raises(AssertionError):
            _verify_saved_answer(actual + wrong + limits, case_count=8)
    with pytest.raises(AssertionError):
        _verify_saved_answer(actual + selection + "足以代表整體績效。", case_count=8)


@pytest.mark.live_llm
def test_natural_trade_cases_from_saved_execution(pytestconfig: pytest.Config) -> None:
    with temporary_mcp_workspace() as workspace:
        published = publish_case_run(workspace.root, "busy", run_id="hourly_entries")
        saved = published.cases.scopes["full"].cases
        assert 0 < len(saved) < len(published.result.trades)
        request = (
            f"我想複盤之前完成的回測 {published.run_id}，只用當時留存的資料。"
            "請給我一份能離線打開的 HTML 報告連結，只要歷史成交案例這一節，"
            "要有 K 棒圖和逐根明細，不要另加評論。我能直接開啟本機檔案。"
            "請用繁體中文分行列出第一筆做多的訊號時間、成交時間（UTC 的 HH:MM）"
            "和成交價，並說明這些案例的涵蓋範圍和解讀限制。"
        )
        calls: list[ToolCall] = []
        turns: list[ModelTurn] = []

        async def user(turn: ModelTurn) -> None:
            turns.append(turn)
            print("[saved cases]", visible_text(turn.text), flush=True)

        readonly = asyncio.run(_run(workspace, pytestconfig, user, calls, request))
        _verify_read_only_calls(calls, readonly | {"generate_report"})
        assert len(turns) == 1
        turn = turns[0]
        html = verify_report_delivery(
            published.workspace,
            turn,
            published.run_id,
            expected_sections=["cases"],
            expected_commentary=[],
        )
        assert "<svg" in html and "<table" in html
        assert all(case.case_id in html for case in saved)
        assert "來源：已保存執行案例" in html and "節選" in html
        first = next(case for case in saved if case.trade_id == 0)
        detail = first.model_dump(mode="json", include={"case_id", "bars"})
        assert _read_case_evidence(calls, published.run_id, detail, html)
        _verify_saved_answer(turn.text, case_count=len(saved))
