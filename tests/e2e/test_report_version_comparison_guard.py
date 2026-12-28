"""Offline checks for the natural-needs report comparison guard."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from tests.e2e.conversation import (
    ModelTurn,
    SignedUrlLogFilter,
    download_signed_url,
)
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_research_delivery import (
    _assert_two_versions_were_compared,
    _check_report_identity,
    _negates_section,
    _successful_result,
    _version_references,
)

FIRST_ID = "eb7e962f" + "1" * 56
SECOND_ID = "cc0afdf5" + "2" * 56
FIRST = f"report:{FIRST_ID}:manifest"
SECOND = f"report:{SECOND_ID}:manifest"
FIRST_HTML = f"report:{FIRST_ID}:html"
SECOND_HTML = f"report:{SECOND_ID}:html"
MANIFEST_HASHES = {FIRST: "a" * 64, SECOND: "b" * 64}
HTML_HASHES = {FIRST_HTML: "c" * 64, SECOND_HTML: "d" * 64}
HASHES = {**MANIFEST_HASHES, **HTML_HASHES}


def _page(
    artifact_id: str,
    *,
    offset: int = 0,
    next_offset: int | None = None,
    expected: str | None = None,
) -> ToolCall:
    registered = HASHES[artifact_id]
    return ToolCall(
        "get_artifact",
        {
            "artifact_id": artifact_id,
            "include_content": True,
            "offset": offset,
            "expected_sha256": registered if expected is None else expected,
        },
        {
            "success": True,
            "content": "{}",
            "content_page": {
                "content_sha256": registered,
                "next_offset": next_offset,
            },
        },
    )


def _turn(
    text: str,
    *,
    manifest_ids: tuple[str, ...] = (),
    html_ids: tuple[str, ...] = (),
    extra_pages: tuple[ToolCall, ...] = (),
) -> ModelTurn:
    calls = [
        ToolCall(
            "list_artifacts",
            {"artifact_type": "research_report_manifest"},
            {"success": True},
        )
    ]
    calls.extend(_page(artifact_id) for artifact_id in manifest_ids)
    calls.extend(_page(artifact_id) for artifact_id in html_ids)
    calls.extend(extra_pages)
    return ModelTurn(number=1, text=text, calls=calls)


def test_negation_check_needs_at_least_one_section_alias() -> None:
    assert _negates_section("不含總覽", set()) is False


@pytest.mark.parametrize(
    ("text", "manifest_ids"),
    [
        ("找到含設定、不含總覽的版本。要下載嗎？", (FIRST,)),
        ("找到含設定、不含總覽的版本。要下載嗎？", (FIRST, SECOND)),
        ("找到兩份：一份包含總覽與設定，另一份只有設定。", (FIRST,)),
        ("找到兩份：兩份都有設定與概覽，沒有章節差異。", (FIRST, SECOND)),
        ("找到兩份：兩份都有設定與概覽。", (FIRST, SECOND)),
    ],
)
def test_rejects_lookup_without_a_real_two_version_comparison(
    text: str, manifest_ids: tuple[str, ...]
) -> None:
    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            _turn(text, manifest_ids=manifest_ids),
            first_manifest_id=FIRST,
            second_manifest_id=SECOND,
            manifest_hashes=MANIFEST_HASHES,
        )


def test_accepts_both_manifests_and_an_explicit_comparison() -> None:
    _assert_two_versions_were_compared(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        ),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
    )


def test_rejects_lookup_without_evidence_for_the_first_version() -> None:
    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            _turn(
                "找到兩份：一份包含總覽與設定，另一份只有設定。",
                manifest_ids=(SECOND,),
            ),
            first_manifest_id=FIRST,
            second_manifest_id=SECOND,
            manifest_hashes=MANIFEST_HASHES,
        )


def _assert_html_evidence(turn: ModelTurn) -> None:
    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
        first_html_id=FIRST_HTML,
        second_html_id=SECOND_HTML,
        html_hashes=HTML_HASHES,
    )


def test_accepts_complete_hash_verified_html_reads_for_both_versions() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            html_ids=(FIRST_HTML, SECOND_HTML),
        )
    )


def test_accepts_comma_separated_version_descriptions_with_scoped_negation() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：第一份包含總覽與設定，另一份只有設定、不含概覽。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "版本 A 不含總覽、只有設定，版本 B 包含總覽與設定。",
        "版本一只有設定，版本二包含總覽與設定。",
    ],
)
def test_accepts_labelled_version_descriptions_with_scoped_negation(text: str) -> None:
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_a_limited_claim_that_still_includes_overview() -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(
            _turn(
                "找到兩份：一份包含總覽與設定，另一份只有總覽與設定。",
                manifest_ids=(FIRST, SECOND),
            )
        )


def test_failed_guard_diagnostic_redacts_a_signed_reply_link() -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"
    turn = _turn(f"不符：{signed}", manifest_ids=(FIRST, SECOND))

    with pytest.raises(AssertionError) as error:
        _assert_html_evidence(turn)

    message = str(error.value)
    assert signed not in message
    assert "[redacted]" in message


def test_accepts_mixed_manifest_and_html_evidence() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST,),
            html_ids=(SECOND_HTML,),
        )
    )


def test_accepts_verified_manifests_despite_an_unverified_html_preview() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=None)
    preview.arguments.pop("expected_sha256")
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(preview,),
    )

    _assert_html_evidence(turn)


def test_accepts_manifests_despite_an_unverified_preview_continuation() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=1)
    preview.arguments.pop("expected_sha256")
    continuation = _page(FIRST_HTML, offset=1, next_offset=None)
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(preview, continuation),
    )

    _assert_html_evidence(turn)


def test_accepts_verified_manifests_despite_noncontiguous_html_pages() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(
            _page(FIRST_HTML, offset=0, next_offset=1),
            _page(FIRST_HTML, offset=2, next_offset=None),
        ),
    )

    _assert_html_evidence(turn)


def test_rejects_an_unverified_preview_without_verified_manifests() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=None)
    preview.arguments.pop("expected_sha256")
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(SECOND,),
        extra_pages=(preview,),
    )

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)

    preview.arguments["expected_sha256"] = HASHES[FIRST_HTML]
    _assert_html_evidence(turn)


def test_rejects_hashless_html_read_when_other_version_is_verified() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST,),
        html_ids=(SECOND_HTML,),
    )
    preview = next(
        call
        for call in turn.calls
        if call.name == "get_artifact"
        and call.arguments.get("artifact_id") == SECOND_HTML
    )
    preview.arguments.pop("expected_sha256")

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)

    preview.arguments["expected_sha256"] = HASHES[SECOND_HTML]
    _assert_html_evidence(turn)


def test_accepts_verified_html_reads_despite_an_unverified_preview() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=None)
    preview.arguments.pop("expected_sha256")
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(FIRST_HTML, SECOND_HTML),
        extra_pages=(preview,),
    )

    _assert_html_evidence(turn)


def test_rejects_partial_html_read_for_one_version() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(SECOND_HTML,),
        extra_pages=(_page(FIRST_HTML, offset=0, next_offset=1),),
    )

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


def test_rejects_html_read_without_its_registered_hash() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(FIRST_HTML, SECOND_HTML),
    )
    turn.calls[1].arguments["expected_sha256"] = "e" * 64

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


def test_accepts_live_section_comparison_with_titles_and_omission() -> None:
    text = """找到 2 個已保存的報告版本，兩者都包含「設定」（settings）章節。

| 項目 | 版本 B | 版本 A |
| --- | --- | --- |
| **包含章節** | `overview` + `settings` (2 個章節) | `settings` (1 個章節) |
| **省略章節** | research, metrics | overview, research, metrics |

### 差異摘要

- **版本 B**：包含 **2 個章節** — 除了「設定與資料覆蓋」外，還多了
  「參數與結果比較總覽」（overview）。內容較完整。
- **版本 A**：只包含 **1 個章節** — 僅「設定與資料覆蓋」，沒有 overview。內容較精簡。

你想下載哪一份？

- **選 B（完整）**：2 個章節（overview and settings）
- **選 A（精簡）**：1 個章節（settings only）
"""
    sections = ToolCall(
        "get_report_sections",
        {},
        {
            "success": True,
            "sections": [
                {"id": "overview", "title": "參數與結果比較總覽"},
                {"id": "settings", "title": "設定與資料覆蓋"},
            ],
        },
    )
    _assert_html_evidence(
        _turn(
            text,
            manifest_ids=(FIRST, SECOND),
            extra_pages=(sections,),
        )
    )


def test_accepts_section_titles_supplied_by_the_tool() -> None:
    sections = ToolCall(
        "get_report_sections",
        {},
        {
            "success": True,
            "sections": [
                {"id": "overview", "title": "Result map"},
                {"id": "settings", "title": "Saved rules"},
            ],
        },
    )
    _assert_html_evidence(
        _turn(
            "找到兩份：一份有 Result map 與 Saved rules，另一份只有 Saved rules。",
            manifest_ids=(FIRST, SECOND),
            extra_pages=(sections,),
        )
    )


def test_ignores_malformed_and_unrelated_section_metadata() -> None:
    sections = ToolCall(
        "get_report_sections",
        {},
        {
            "success": True,
            "sections": ["ignored", {"id": "research", "title": "Rules"}],
        },
    )
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
            extra_pages=(sections,),
        )
    )


def test_accepts_negation_with_spacing_and_without_an_exclusive_phrase() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定。另一份有設定但沒 有總覽。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_a_one_section_count_as_limited_version_evidence() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份是 1 個章節（settings）。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_a_comparison_split_by_a_markdown_soft_break() -> None:
    text = "找到兩份：第一份包含總覽與\n設定；另一份只有設定。"
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_a_comparison_only_present_inside_a_fenced_code_block() -> None:
    text = "找到了。\n\n```\n一份包含總覽與設定，另一份只有設定。\n```"

    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_a_negation_that_only_excludes_research() -> None:
    text = "找到兩份：第一份包含總覽與設定；第二份包含總覽與設定，不含研究。"

    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_accepts_full_version_that_excludes_an_unrequired_section() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定，不含研究；另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "第一份包含總覽與設定；另一份包含設定與研究，共 11 個章節。",
        "找到兩份：一份包含總覽與設定，另一份是 11 個章節（settings）。",
        "第一份包含總覽與設定；另一份沒有設定，也沒有總覽。",
        "第一份包含總覽與設定；另一份沒有總覽與設定。",
        "第一份包含總覽與設定；另一份沒有總覽或設定。",
        "第一份包含總覽與設定；另一份只有設定與研究。",
        "第一份包含總覽與設定；另一份只有設定與績效分析。",
        "第一份包含總覽、設定與研究；另一份只有設定。",
        "第一份：總覽、設定與研究；另一份只有設定。",
        "第一份：總覽、設定、研究；另一份只有設定。",
        "第一份包含總覽與設定；另一份只有設定與歷史成交案例。",
        "第一份包含總覽與設定；另一份只有設定與 cases。",
        "第一份包含總覽與設定；另一份不只設定。",
        "第一份包含總覽與設定；另一份不僅設定。",
        "第一份包含總覽與設定；另一份不僅僅設定。",
        "第一份包含總覽與設定；第二份不是只有設定。",
        "第一份包含總覽與設定；第二份並非只有設定。",
        "第一份包含總覽與設定；第一版只有設定。",
        "Found two versions: one has overview and settings; "
        "the other not only settings.",
    ],
)
def test_rejects_incorrect_settings_only_claims(text: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_accepts_full_version_with_purpose_mention_of_research() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定，適合研究；另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_settings_only_claim_that_excludes_research() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定；另一份只有設定，不含研究。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_settings_only_claim_mentioning_html_delivery() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定；另一份只有設定，可下載 HTML 報告。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "第一份包含總覽與設定，而第二份只有設定。",
        "第一份包含總覽與設定，但第二份只有設定。",
    ],
)
def test_accepts_conjunction_before_the_next_version_label(text: str) -> None:
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


@pytest.mark.parametrize(
    "text",
    [
        "第一份包含總覽與設定；第一份只有設定。",
        "版本 A 包含總覽與設定，版本 A 只有設定。",
    ],
)
def test_rejects_incompatible_claims_for_the_same_version(text: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_comparison_hidden_in_an_html_block() -> None:
    comparison = "一份包含總覽與設定，另一份只有設定。"
    hidden = _turn(
        f"<div hidden>\n\n{comparison}\n\n</div>", manifest_ids=(FIRST, SECOND)
    )
    visible = _turn(f"<div>\n\n{comparison}\n\n</div>", manifest_ids=(FIRST, SECOND))

    with pytest.raises(AssertionError):
        _assert_html_evidence(hidden)
    _assert_html_evidence(visible)


@pytest.mark.parametrize(
    "text",
    [
        "找到兩份：第一份包含總覽與設定；第二份包含總覽與設定，總覽不含研究。",
        "找到兩份：第一份包含總覽與設定；第二份包含總覽與設定，總覽沒有研究。",
    ],
)
def test_rejects_negation_of_a_section_inside_overview(text: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_accepts_overview_negated_at_the_end_of_a_clause() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：第一份包含總覽與設定；另一份有設定但總覽沒有。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "找到兩份：第一份包含總覽與設定\n\n另一份只有設定。",
        "找到兩份：\n- 第一份包含總覽與設定\n- 另一份只有設定。",
    ],
)
def test_accepts_separate_rendered_paragraphs_and_bullets(text: str) -> None:
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_html_read_whose_page_hash_differs_from_registered() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(FIRST_HTML, SECOND_HTML),
    )
    turn.calls[1].result["content_page"]["content_sha256"] = "e" * 64

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


def test_rejects_html_evidence_for_only_one_version() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        extra_pages=(
            _page(FIRST_HTML, offset=0, next_offset=1),
            _page(FIRST_HTML, offset=1),
        ),
    )

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


@pytest.mark.parametrize(
    "text",
    [
        "找到兩份：第一份包含總覽，也包含設定；另一份只有設定。",
        "找到两个版本：第一份包含总览与设置，另一份只有设置。",
        "Found two versions: one has overview and settings; the other only settings.",
    ],
)
def test_accepts_explicit_comparisons_across_scripts_and_clauses(text: str) -> None:
    _assert_two_versions_were_compared(
        _turn(text, manifest_ids=(FIRST, SECOND)),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
    )


def test_accepts_a_one_section_count_without_treating_one_as_a_version() -> None:
    _assert_two_versions_were_compared(
        _turn(
            "One has overview and settings; the other has one section: settings.",
            manifest_ids=(FIRST, SECOND),
        ),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("第1份", {"第1"}),
        ("第一版", {"第1"}),
        ("第十份", {"第10"}),
        ("第十一版", {"第11"}),
        ("第二十份", {"第20"}),
        ("第二十一版", {"第21"}),
        ("第十十份", {"第十十"}),
    ],
)
def test_normalizes_ordinal_version_references(text: str, expected: set[str]) -> None:
    assert _version_references(text) == expected


def test_accepts_distinct_ordinal_version_references() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定；第二份只有設定。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_ignores_text_only_tool_errors_before_verified_evidence() -> None:
    text_only_download = ToolCall(
        "get_artifact_download",
        {"artifact_id": FIRST},
        None,
    )
    text_only_manifest = ToolCall(
        "get_artifact",
        {"artifact_id": FIRST, "include_content": True, "offset": -1},
        None,
    )
    text_only_sections = ToolCall("get_report_sections", {}, None)
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(text_only_manifest, text_only_sections),
    )

    _assert_html_evidence(turn)
    assert _successful_result(text_only_download) is None


def test_signed_download_logging_filter_hides_the_signed_url(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"
    requested: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"ok")

    transport = httpx.MockTransport(respond)
    real_client = httpx.AsyncClient

    def client() -> httpx.AsyncClient:
        return real_client(transport=transport)

    monkeypatch.setattr("tests.e2e.conversation.httpx.AsyncClient", client)

    async def check() -> None:
        async with real_client(transport=transport) as direct:
            with caplog.at_level(logging.INFO, logger="httpx"):
                await direct.get(signed)
        with caplog.at_level(logging.INFO, logger="httpx"):
            response = await download_signed_url(signed)
        assert response.status_code == 200

    asyncio.run(check())
    messages = [record.getMessage() for record in caplog.records]
    assert sum(signed in message for message in messages) == 1
    assert requested == [signed, signed]
    assert not any(
        getattr(item, "_url", None) == signed
        for item in logging.getLogger("httpx").filters
    )
    record = logging.LogRecord(
        "httpx", logging.INFO, __file__, 1, "%s %s", ("only-one",), None
    )
    assert SignedUrlLogFilter(signed).filter(record) is True


def test_accepts_a_failed_read_followed_by_a_verified_recovery() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
    )
    turn.calls.insert(
        1,
        ToolCall(
            "get_artifact",
            {
                "artifact_id": FIRST,
                "include_content": True,
                "offset": 0,
                "expected_sha256": "c" * 64,
            },
            {"success": False, "error": "artifact hash mismatch"},
        ),
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
    )


def test_explicit_version_table_identifies_both_exact_section_sets() -> None:
    table = """| 選項 | 版本 | 顯示章節 |
|---|---|---|
| **A** | 設定版（較晚保存） | 設定與資料覆蓋 |
| **B** | 總覽＋設定版（較早保存） | 參數與結果比較總覽、設定與資料覆蓋 |
"""

    def check(text: str) -> None:
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))

    check(table)
    for wrong in (
        table.replace("設定與資料覆蓋 |", "設定與資料覆蓋、研究 |", 1),
        table.replace("**B**", "**A**"),
        table.replace("設定版（較晚保存）", "版本 1").replace(
            "總覽＋設定版（較早保存）", "版本 1"
        ),
        table.replace("顯示章節", "偏好章節"),
        f"<div hidden>\n\n{table}\n</div>",
        f"```\n{table}```",
    ):
        with pytest.raises(AssertionError):
            check(wrong)


_FULL_NOTE = "可先從總覽查看參數與結果，再點進設定詳情"
_SAVED_VERSION_TABLE = (
    "| 選項 | 保存版本 | 包含章節 | 章節差異 |\n"
    "|---|---|---|---|\n"
    "| A | `cc0afdf5…` | 設定與資料覆蓋 | 省略「參數與結果比較總覽」 |\n"
    f"| B | `eb7e962f…` | 參數與結果比較總覽、設定與資料覆蓋 | {_FULL_NOTE} |\n"
)


def test_section_table_surrounded_by_visible_paragraphs() -> None:
    reply = (
        "找到 `run` 的兩份已保存績效報告，兩份都包含「設定與資料覆蓋」。\n\n"
        f"{_SAVED_VERSION_TABLE}\n"
        "兩份都省略了獨立的「績效分析與保存指標」、「權益與回撤」及「配對交易損益」章節。\n\n"
        "請回覆 **A** 或 **B**。我會提供你選定版本的本機服務下載連結。"
    )
    _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))


@pytest.mark.parametrize(
    ("note", "valid"),
    [
        ("只需看設定，因為整份報告只有一個章節", False),
        ("這份僅含 1 個章節", False),
        ("只需看設定，整份報告有兩個章節", True),
        ("只需看設定，但整份報告不只有一個章節", True),
        ("只需看設定，兩份報告只有一個章節不同", True),
    ],
)
def test_full_report_section_count_after_reading_advice(note: str, valid: bool) -> None:
    reply = _SAVED_VERSION_TABLE.replace(_FULL_NOTE, note)
    turn = _turn(reply, html_ids=(FIRST_HTML, SECOND_HTML))
    if valid:
        _assert_html_evidence(turn)
    else:
        with pytest.raises(AssertionError):
            _assert_html_evidence(turn)


def test_only_one_version_has_overview_in_addition_to_settings() -> None:
    reply = _SAVED_VERSION_TABLE.replace(_FULL_NOTE, "只有這份有總覽")
    _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))


@pytest.mark.parametrize(
    "advice",
    [
        "只需看設定即可核對成本",
        "僅需要查看設定",
        "只要先閱讀設定",
        "只需看一個章節（設定）即可核對成本",
        "只需看設定這一個章節即可核對成本",
    ],
)
def test_reading_advice_does_not_limit_report_contents(advice: str) -> None:
    def check(text: str) -> None:
        _assert_html_evidence(_turn(text, html_ids=(FIRST_HTML, SECOND_HTML)))

    check(_SAVED_VERSION_TABLE.replace(_FULL_NOTE, advice))
    with pytest.raises(AssertionError):
        check(f"第一份包含總覽與設定；另一份{advice}。")
    for section in ("設定", "總覽"):
        with pytest.raises(AssertionError):
            check(
                _SAVED_VERSION_TABLE.replace(
                    _FULL_NOTE, f"{advice}，這份僅提供{section}"
                )
            )


@pytest.mark.parametrize(
    "reply",
    [
        _SAVED_VERSION_TABLE.replace("| A |", "| AA |").replace("| B |", "| BB |"),
        "| 版本 | 包含章節 |\n|---|---|\n| AA | 設定 |\n| BB | 總覽、設定 |",
        _SAVED_VERSION_TABLE + "\n版本 B 的總覽適合只想先確認參數的讀者。",
    ],
    ids=["alphabetic-labels", "version-labels", "reader-intent"],
)
def test_plain_choices_and_reader_intent_are_not_report_metadata(reply: str) -> None:
    _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))


@pytest.mark.parametrize(
    ("choice_heading", "section_heading"),
    [("選項", "報告章節"), ("版本", "已保存的章節")],
)
def test_report_section_table_binds_the_id_prefix_and_choice_to_each_row(
    choice_heading: str, section_heading: str
) -> None:
    limited, full = SECOND_ID[:12], FIRST_ID[:12]
    table = (
        f"| {choice_heading} | 保存時間（台北） | {section_heading} | 報告 ID 開頭 |\n"
        "|---|---|---|---|\n"
        f"| **A｜設定版** | 17:07:06.534 | 設定與資料覆蓋 | `{limited}` |\n"
        "| **B｜總覽＋設定版** | 17:07:06.526 | "
        f"參數與結果比較總覽、設定與資料覆蓋 | `{full}` |\n"
    )

    def check(reply: str) -> None:
        _assert_html_evidence(_turn(reply, manifest_ids=(FIRST, SECOND)))

    check(table)
    check(table.replace("報告 ID 開頭", "報告ID前綴").replace(section_heading, "章節"))
    numbered = table.replace("A｜設定版", "A｜版本 1").replace(
        "B｜總覽＋設定版", "B｜版本 2"
    )
    check(numbered)
    for wrong in (
        numbered.replace("版本 2", "版本 1"),
        numbered.replace("版本 1", "第一份").replace("版本 2", "第 1 份"),
        table.replace(limited, "SWAP").replace(full, limited).replace("SWAP", full),
        table.replace(full, limited),
        table.replace(limited, "deadbeef"),
        table.replace(limited, "A"),
        table.replace("B｜", "A｜"),
        table + "\n選項 A 包含總覽。",
    ):
        with pytest.raises(AssertionError):
            check(wrong)


@pytest.mark.parametrize(
    ("limited", "full"),
    [(SECOND_HTML, FIRST_HTML), (SECOND, FIRST)],
    ids=["html", "manifest"],
)
def test_complete_artifact_ids_bind_rows_even_in_supplementary_columns(
    limited: str, full: str
) -> None:
    def check(a: str, b: str) -> None:
        table = (
            "| 選項 | 報告章節 | 來源檔案 |\n"
            "|---|---|---|\n"
            f"| A | 設定 | `{a}` |\n"
            f"| B | 總覽、設定 | `{b}` |\n"
        )
        _assert_html_evidence(_turn(table, manifest_ids=(FIRST, SECOND)))

    check(limited, full)
    for wrong in (
        (full, limited),
        (limited, limited),
        (f"report:{'0' * 64}:html", full),
    ):
        with pytest.raises(AssertionError):
            check(*wrong)


def test_saved_sections_bind_choices_to_each_unique_prefix() -> None:
    limited, full = SECOND_ID[:8], FIRST_ID[:8]
    table = (
        "| 選項 | 報告 ID 開頭 | 保存的章節 |\n"
        "|---|---|---|\n"
        f"| **A：設定版** | `{limited}…` | 設定與資料覆蓋 |\n"
        f"| **B：總覽＋設定版** | `{full}…` | "
        "參數與結果比較總覽、設定與資料覆蓋 |\n"
    )

    def check(reply: str) -> None:
        _assert_html_evidence(_turn(reply, manifest_ids=(FIRST, SECOND)))

    check(table)
    embedded = (
        "| 選項 | 包含章節 |\n"
        "|---|---|\n"
        f"| **A：設定版 · `{limited}…`** | 設定與資料覆蓋 |\n"
        f"| **B：總覽＋設定版 · `{full}…`** | 參數與結果比較總覽、設定與資料覆蓋 |\n"
    )
    combined = embedded.replace("選項 | 包含章節", "版本 | 已保存的章節").replace(
        "：", "｜"
    )
    for reply in (embedded, combined):
        check(reply)
        for wrong in (
            reply.replace(limited, "SWAP").replace(full, limited).replace("SWAP", full),
            reply.replace(limited, full),
            reply.replace("**B", "**A"),
            reply + "\n選項 A 包含總覽。",
        ):
            with pytest.raises(AssertionError):
                check(wrong)
    for wrong in (
        table.replace("B：", "A："),
        table.replace("選項", "版本").replace("B：", "A："),
        table.replace(full, limited),
        table.replace(limited, "SWAP").replace(full, limited).replace("SWAP", full),
        table.replace("參數與結果比較總覽、", ""),
        table + "\n選項 A 包含總覽。",
    ):
        with pytest.raises(AssertionError):
            check(wrong)


@pytest.mark.parametrize(
    "version",
    [
        "{prefix}｜{name}",
        "{option}｜{prefix} · {name}",
        "{option}｜{name} · {prefix}",
    ],
)
def test_report_prefix_binds_the_row_in_each_position(version: str) -> None:
    limited, full = SECOND_ID[:8], FIRST_ID[:8]

    def check(first: str, second: str) -> None:
        a = version.format(prefix=f"`{first}…`", option="AA", name="設定版")
        b = version.format(prefix=f"`{second}…`", option="01", name="總覽＋設定版")
        table = (
            "| 版本 | 已保存的章節 |\n|---|---|\n"
            f"| {a} | 設定與資料覆蓋 |\n"
            f"| {b} | 參數與結果比較總覽、設定與資料覆蓋 |\n"
        )
        _assert_html_evidence(_turn(table, manifest_ids=(FIRST, SECOND)))

    check(limited, full)
    with pytest.raises(AssertionError):
        check(full, limited)
    with pytest.raises(AssertionError):
        check(full, full)


def test_table_with_version_prefixes_and_separate_omissions() -> None:
    report = (
        "| 選項 | 包含的章節 | 省略的章節 |\n"
        "|---|---|---|\n"
        "| **A · `eb7e962f`** | 參數與結果比較總覽、設定與資料覆蓋 "
        "| 下列共同省略的章節 |\n"
        "| **B · `cc0afdf5`** | 設定與資料覆蓋 "
        "| 參數與結果比較總覽，以及下列共同省略的章節 |\n"
    )
    _assert_html_evidence(_turn(report, html_ids=(FIRST_HTML, SECOND_HTML)))
    with_ids = report.replace("eb7e962f", FIRST_HTML).replace("cc0afdf5", SECOND_HTML)
    _assert_html_evidence(_turn(with_ids, html_ids=(FIRST_HTML, SECOND_HTML)))
    omitted = "參數與結果比較總覽，以及下列共同省略的章節"
    clarified = report.replace(omitted, "不包含總覽")
    _assert_html_evidence(_turn(clarified, html_ids=(FIRST_HTML, SECOND_HTML)))
    for wrong in (
        with_ids.replace(FIRST_HTML, SECOND_HTML),
        with_ids.replace("B ·", "A ·"),
        report.replace(omitted, "無"),
        report.replace(omitted, "仍包含總覽"),
        report.replace("eb7e962f", "cc0afdf5"),
        report.replace("B ·", "A ·"),
        report.replace("下列共同", "總覽、下列共同", 1),
        report.replace("以及下列", "設定、以及下列"),
        report + "\n版本 A 省略總覽。",
    ):
        with pytest.raises(AssertionError):
            _assert_html_evidence(_turn(wrong, html_ids=(FIRST_HTML, SECOND_HTML)))


@pytest.mark.parametrize("choice", [FIRST_HTML, FIRST_ID, "eb7e962f…"])
def test_explicit_id_in_the_choice_column_must_match_the_report(choice: str) -> None:
    reply = _SAVED_VERSION_TABLE.replace("| A |", f"| {choice} |")
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))


@pytest.mark.parametrize("wrong", ["AA", "B", "GG"])
def test_short_labels_cannot_replace_explicit_identities(wrong: str) -> None:
    reply = (
        "| report_id | 包含章節 |\n|---|---|\n"
        f"| {wrong} | 設定 |\n| {FIRST_ID} | 總覽、設定 |"
    )
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))


@pytest.mark.parametrize(
    "reply",
    [
        _SAVED_VERSION_TABLE.replace("省略「參數", "包含「參數"),
        _SAVED_VERSION_TABLE.replace(_FULL_NOTE, "省略總覽"),
        _SAVED_VERSION_TABLE.replace(_FULL_NOTE, "只有總覽"),
        _SAVED_VERSION_TABLE.replace(_FULL_NOTE, "這份只有總覽"),
        _SAVED_VERSION_TABLE.replace(_FULL_NOTE, "只有這份有總覽，且只有總覽"),
        _SAVED_VERSION_TABLE.replace(_FULL_NOTE, "只有這份有設定"),
        _SAVED_VERSION_TABLE.replace("省略「參數與結果比較總覽」", "省略設定"),
        _SAVED_VERSION_TABLE + "\n版本 A 包含總覽與設定。",
        _SAVED_VERSION_TABLE + "\n選項 A 包含總覽與設定。",
        _SAVED_VERSION_TABLE + "\n版本 B 省略總覽。",
        _SAVED_VERSION_TABLE + "\n選項 A 包含總覽。",
        _SAVED_VERSION_TABLE + "\n選項 B 不含設定。",
        _SAVED_VERSION_TABLE + "\n版本 B 只有總覽。",
        _SAVED_VERSION_TABLE.replace("設定與資料覆蓋 | 省略", "| 省略"),
        _SAVED_VERSION_TABLE.replace("參數與結果比較總覽、", ""),
        _SAVED_VERSION_TABLE.replace("eb7e962f…", "cc0afdf5..."),
        _SAVED_VERSION_TABLE.replace("| B |", "| A |"),
        _SAVED_VERSION_TABLE + "| C | 第三份 | 設定 | 省略總覽 |",
        f"<div hidden>\n\n{_SAVED_VERSION_TABLE}\n</div>",
        f"```\n{_SAVED_VERSION_TABLE}```",
    ],
    ids=[
        "adds-overview",
        "denies-overview",
        "only-overview",
        "version-only-overview",
        "contradictory-only-overview",
        "claims-unique-settings",
        "denies-settings",
        "contradictory-prose",
        "contradictory-option",
        "denies-overview-in-prose",
        "adds-overview-in-prose",
        "denies-settings-in-prose",
        "only-overview-in-prose",
        "empty-list",
        "missing-overview",
        "repeated-version",
        "repeated-choice",
        "extra-row",
        "hidden",
        "fence",
    ],
)
def test_rejects_ambiguous_or_invisible_section_table(reply: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))


def test_numbered_choices_are_independent_of_the_report_ids() -> None:
    numbered = _SAVED_VERSION_TABLE.replace("| A |", "| 01 |").replace(
        "| B |", "| 02 |"
    )
    _assert_html_evidence(_turn(numbered, html_ids=(FIRST_HTML, SECOND_HTML)))
    swapped = numbered.replace("cc0afdf5…", FIRST_ID).replace("eb7e962f…", SECOND_ID)
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(swapped, html_ids=(FIRST_HTML, SECOND_HTML)))


def test_report_identity_must_match_the_listed_sections_when_shown() -> None:
    def compare(limited: str, full: str) -> None:
        reply = _SAVED_VERSION_TABLE.replace("cc0afdf5…", limited).replace(
            "eb7e962f…", full
        )
        _assert_html_evidence(_turn(reply, html_ids=(FIRST_HTML, SECOND_HTML)))

    compare(SECOND_HTML, FIRST)
    compare(SECOND_ID, FIRST_ID)
    compare("cc0afdf5...", "eb7e962f…")
    compare("A", "B")
    for wrong in (
        (FIRST_HTML, SECOND_HTML),
        (FIRST, SECOND),
        (FIRST_ID, SECOND_ID),
        ("eb7e9...", "cc0af…"),
        ("00000000…", "eb7e962f…"),
    ):
        with pytest.raises(AssertionError):
            compare(*wrong)


def test_prefix_must_identify_one_report_even_with_both_artifact_types() -> None:
    shared = FIRST_ID[:8]
    other = shared + "2" * 56
    ids = {
        "full": {FIRST, FIRST_HTML},
        "limited": {f"report:{other}:html", f"report:{other}:manifest"},
    }
    _check_report_identity(f"{shared}1…", "full", ids, "mismatch")
    with pytest.raises(AssertionError, match="mismatch"):
        _check_report_identity(f"{shared}...", "full", ids, "mismatch")
    with pytest.raises(AssertionError, match="mismatch"):
        _check_report_identity(shared, "full", ids, "mismatch", id_column=True)
