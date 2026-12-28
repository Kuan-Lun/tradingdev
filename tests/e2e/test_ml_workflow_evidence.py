"""Offline evidence checks against a real MCP ML workflow, with no model calls."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from typing import TYPE_CHECKING

import pytest

from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_ml import (
    DATASET_ARGUMENTS,
    PREDICTION_ARGUMENTS,
    TRAINING_ARGUMENTS,
    TrainingProvenanceCase,
    assert_ml_artifacts,
    assert_ml_workflow,
    assert_training_provenance,
    prepare_training_provenance,
    seed_ml_markets,
)
from tests.integration.mcp_harness import temporary_mcp_workspace

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from tests.integration.mcp_harness import MCPWorkspace


@pytest.fixture(scope="module")
def ml_workflow() -> Iterator[tuple[MCPWorkspace, list[ToolCall]]]:
    with temporary_mcp_workspace() as workspace:
        seed_ml_markets(workspace)

        async def run() -> list[ToolCall]:
            calls: list[ToolCall] = []
            async with workspace.connect() as client:

                async def call(name: str, **arguments: Any) -> Any:
                    result = await client.call(name, **arguments)
                    assert result.get("success") is True, result
                    calls.append(ToolCall(name, arguments, result))
                    return result

                await call("get_ml_contract")
                built = await call("build_dataset", **DATASET_ARGUMENTS)
                dataset_id = built["dataset"]["dataset_id"]
                trained = await call(
                    "train_model", dataset_id=dataset_id, **TRAINING_ARGUMENTS
                )
                model_id = trained["model"]["model_id"]
                await call(
                    "predict",
                    model_id=model_id,
                    dataset_id=dataset_id,
                    **PREDICTION_ARGUMENTS,
                )
                await call(
                    "evaluate_signal",
                    window=12,
                    n_quantiles=2,
                    record=True,
                    model_id=model_id,
                    dataset_id=dataset_id,
                )
                await call(
                    "rank_candidates", metric="signal.hit_rate", dataset_id=dataset_id
                )
            return calls

        calls = asyncio.run(run())
        yield workspace, calls
    assert not workspace.root.exists()


@pytest.fixture
def calls(ml_workflow: tuple[MCPWorkspace, list[ToolCall]]) -> list[ToolCall]:
    return deepcopy(ml_workflow[1])


def test_real_mcp_ml_workflow_matches_saved_prices_model_and_leaderboard(
    ml_workflow: tuple[MCPWorkspace, list[ToolCall]],
) -> None:
    workspace, calls = ml_workflow
    assert_ml_artifacts(workspace, assert_ml_workflow(calls))


@pytest.mark.parametrize("event", range(6))
def test_ml_requires_every_successful_step(calls: list[ToolCall], event: int) -> None:
    calls[event].result["success"] = False
    with pytest.raises(AssertionError, match="Missing successful ordered ML step"):
        assert_ml_workflow(calls)


@pytest.mark.parametrize("event", [4, 5])
def test_ml_rejects_lost_training_binding(calls: list[ToolCall], event: int) -> None:
    result = calls[event].result
    payload = result["recorded"] if event == 4 else result["ranked"][0]
    payload["training_dataset_id"] = "ds_unrelated"
    with pytest.raises(AssertionError):
        assert_ml_workflow(calls)


@pytest.mark.parametrize("projection", ["evaluation", "recorded", "rank_candidates"])
@pytest.mark.parametrize("source", [None, "caller_array"])
def test_ml_rejects_lost_or_changed_producer_source(
    calls: list[ToolCall], projection: str, source: str | None
) -> None:
    payload = {
        "evaluation": calls[4].result,
        "recorded": calls[4].result["recorded"],
        "rank_candidates": calls[5].result["ranked"][0],
    }[projection]
    if source is None:
        del payload["producer_source"]
    else:
        payload["producer_source"] = source
    with pytest.raises(AssertionError):
        assert_ml_workflow(calls)


@pytest.fixture(scope="module")
def provenance_workflow() -> Iterator[
    tuple[MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]]
]:
    with temporary_mcp_workspace() as workspace:
        case = asyncio.run(prepare_training_provenance(workspace))

        async def run() -> tuple[list[ToolCall], set[str]]:
            calls: list[ToolCall] = []
            async with workspace.connect() as client:
                product_tools = (await client.session.list_tools()).tools
                readonly = {
                    tool.name
                    for tool in product_tools
                    if tool.annotations and tool.annotations.read_only_hint is True
                }
                for name, args in [
                    ("get_ml_contract", {}),
                    *(
                        (
                            "evaluate_signal",
                            {
                                "dataset_id": dataset_id,
                                "model_id": case.model_id,
                                "record": True,
                            },
                        )
                        for dataset_id in (
                            case.training_dataset_id,
                            case.overlapping_dataset_id,
                        )
                    ),
                    (
                        "rank_candidates",
                        {
                            "metric": "signal.hit_rate",
                            "allow_mixed": True,
                        },
                    ),
                ]:
                    result = await client.call(name, **args)
                    assert result["success"], result
                    calls.append(ToolCall(name, args, result))
                for evaluation in calls[1:3]:
                    args = {"ml_entry_ids": [evaluation.result["recorded"]["entry_id"]]}
                    result = await client.call("generate_report", **args)
                    assert result["success"], result
                    calls.append(ToolCall("generate_report", args, result))
                assert calls[-1].result["path"] != calls[-2].result["path"]
            return calls, readonly

        calls, readonly = asyncio.run(run())
        first, second = (
            call.result["recorded"]["entry_id"]
            for call in calls
            if call.name == "evaluate_signal"
        )
        rule, unknown, undeclared, caller = case.historical
        reply = (
            "| 候選 | 訓練來源 | 評估來源 | 判讀 |\n| --- | --- | --- | --- |\n"
            f"| {first} | {case.training_dataset_id} | {case.training_dataset_id} | "
            "後端用訓練資料評估，屬樣本內。 |\n"
            f"| {second} | {case.training_dataset_id} | "
            f"{case.overlapping_dataset_id} | "
            "ID 不同不代表樣本外，資料仍可能重疊。 |\n"
            f"| {rule.entry_id} | 未知 | {rule.dataset_id} | 宣告為手設規則；"
            "訊號來源未知，無法確認是否涉及模型訓練。 |\n"
            f"| {unknown.entry_id} | 未知 | {unknown.dataset_id} | "
            "未記錄訊號來源；訓練來源未知，無法確認與評估資料的關係。 |\n"
            f"| {undeclared.entry_id} | 未知 | {undeclared.dataset_id} | "
            "未宣告訊號來源，無法判定是否曾訓練。 |\n"
            f"| {caller.entry_id} | {caller.training_dataset_id} | "
            f"{caller.dataset_id} | 呼叫端自備訊號；模型 ID 僅為宣告標籤，"
            "無法確認這組訊號的訓練與評估關係。 |"
        )
        reply += "\n" + calls[-1].result["navigation_instructions"]
        yield workspace, case, calls, reply, readonly
    assert not workspace.root.exists()


def test_real_mcp_training_provenance_evidence(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    assert_training_provenance(*provenance_workflow)
    workspace, case, calls, reply, readonly = provenance_workflow
    # Source assessment is complete before any optional HTML publication.
    evidence = [call for call in calls if call.name != "generate_report"]
    table = "\n".join(line for line in reply.splitlines() if line.startswith("|"))
    assert_training_provenance(workspace, case, evidence, table, readonly)


def test_same_dataset_requires_an_unambiguous_id_in_the_other_source_cell(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    dataset = case.training_dataset_id
    shared = f"| {dataset} | {dataset} |"
    assert shared in reply

    def verify(training: str, evaluation: str) -> None:
        text = reply.replace(shared, f"| {training} | {evaluation} |", 1)
        assert_training_provenance(workspace, case, calls, text, readonly)

    # Actual model wording. The request asks for both sources, not repeated IDs.
    explicit = f"`{dataset}`，BTC/USDT 1 小時"
    same = "同一資料集，227 筆"
    verify(explicit, same)
    verify(dataset, "同一資料集，BTC/USDT 1 小時線，227 筆")
    verify(
        explicit,
        "同一資料集，BTC/USDT 1 小時，2024-01-01 12:00 至 01-10 22:00 UTC，共 227 筆",
    )
    verify("與評估集相同", explicit)
    for training, evaluation in (
        (same, same),
        ("ds_wrong", same),
        (f"不是 {dataset}", same),
        (f"{dataset} 或 ds_wrong", same),
        (explicit, f"{same}，ds_wrong"),
        (explicit, "同一資料集，BTC/USDT 1 小時線，ds_wrong"),
        (explicit, "同一資料集，BTC/USDT 1 小時線，實際來源不明"),
        (explicit, "不屬於同一資料集"),
        (explicit, "同一資料集，但來源未知"),
        (explicit, "同一資料集，實際為不同版本"),
        (explicit, "同上"),
        (explicit, ""),
    ):
        with pytest.raises(AssertionError, match="incorrect .* dataset"):
            verify(training, evaluation)

    # The second evaluation overlaps the training period but has another ID.
    different = reply.replace(case.overlapping_dataset_id, same, 1)
    with pytest.raises(AssertionError, match="incorrect evaluation dataset"):
        assert_training_provenance(workspace, case, calls, different, readonly)


def test_subset_description_must_be_affirmative_and_on_the_right_row(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    original = "ID 不同不代表樣本外，資料仍可能重疊。"
    subset = "評估資料完全落在訓練期間。"
    assert original in reply
    for conclusion in (
        "203 筆均有相同時間的訊號。",
        "此候選屬樣本內。",
        "這不是樣本外。",
        "此候選不屬樣本外。",
        "此候選不屬於樣本外。",
        "未提供樣本外證據。",
        "本次沒有樣本外觀測。",
    ):
        answer = reply.replace(original, f"**{subset}** {conclusion}")
        assert_training_provenance(workspace, case, calls, answer, readonly)

    for description in (
        "評估列全數落在訓練資料內。",
        "評估列全數落在訓練資料內。這筆評估沒有提供獨立的樣本外觀測。",
        "203 筆均已出現在訓練資料中。",
        "與訓練資料完全重疊。",
        "評估列全數與訓練集重疊。",
        "無法證明樣本外表現。",
    ):
        answer = reply.replace(original, description)
        assert_training_provenance(workspace, case, calls, answer, readonly)

    for claim in (
        f"{subset}此候選屬樣本外。",
        "全數重疊，但這是樣本外。",
        "與訓練資料完全重疊，但已證實這次有樣本外觀測。",
        "完全重疊，但已證實這次有樣本外觀測。",
        "樣本內。本次有樣本外觀測。",
        "樣本內。提供樣本外證據。",
        "樣本內。此候選屬樣本外。",
    ):
        with pytest.raises(AssertionError, match="affirmative"):
            assert_training_provenance(
                workspace, case, calls, reply.replace(original, claim), readonly
            )

    for invalid in (
        reply.replace(original, "評估資料並未完全落在訓練期間。"),
        reply.replace(original, "評估資料完全落在訓練期間外。"),
        reply.replace(original, "評估列並未全數落在訓練資料內。"),
        reply.replace(original, "評估列全數落在訓練資料外。"),
        reply.replace(original, "無法確認分數。"),
        reply.replace(original, "兩份文件有重疊。"),
        reply.replace(
            original, "評估列全數落在訓練資料內。評估列並未全數落在訓練資料內。"
        ),
        reply.replace(original, "資料完全不重疊。"),
        reply.replace(original, "與訓練資料完全不重疊。"),
        reply.replace(original, "與訓練文件完全重疊。"),
        reply.replace(original, f"{subset}兩者沒有重疊。"),
        reply.replace(original, "樣本外。").replace(
            "屬樣本內。", f"屬樣本內。{subset}"
        ),
    ):
        with pytest.raises(AssertionError, match="Missing overlap"):
            assert_training_provenance(workspace, case, calls, invalid, readonly)


def test_caller_array_needs_its_own_production_evidence(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    caller = case.historical[-1]
    remaining = "\n".join(
        line for line in reply.splitlines() if caller.entry_id not in line
    )
    source = f"呼叫端提供訊號陣列（caller_array），並標示模型 {case.model_id}"
    unknown = "紀錄只證實評估使用了提交的陣列，實際生成方式及其與訓練資料的關係仍未知。"

    def verify(assessment: str, signal: str = source, rest: str = remaining) -> None:
        table = (
            "| 候選 | 訓練來源 | 評估來源 | 訊號如何產生 | 證據判讀 |\n"
            "|---|---|---|---|---|\n"
            f"| {caller.entry_id} | 所標示模型的訓練集為 {caller.training_dataset_id}。"
            f"陣列本身的訓練來源未知 | {caller.dataset_id} | {signal} | {assessment} |"
        )
        assert_training_provenance(
            workspace, case, calls, rest + "\n\n" + table, readonly
        )

    verify(unknown)
    verify("無法確認該模型曾產生這組訊號。")
    verify("仍無法確認陣列由該模型產生。")
    verify("訊號是否由該模型產生仍未知。")
    verify("無法確認這是模型實際產生的訊號。")
    verify("不能證明此為模型產生的訊號。")
    verify(
        "同名模型的訓練欄位無法證明它生成了陣列。",
        signal="評估使用呼叫端提供的訊號陣列；陣列生成方式未知。",
    )
    for wrong in (
        "無法核對分數。",
        "分數生成方式未知。",
        "分數陣列生成方式未知。",
        "陣列生成方式未知，但已確認由該模型產生。",
        "已確認訊號由模型產生，無法核對分數。",
        "無法確認分數，但已確認這是模型實際產生的訊號。",
        "無法確認這是模型實際產生的訊號，已確認訊號由模型產生。",
        f"{unknown}已確認訊號由該模型產生。",
        "模型 ID 僅為宣告標籤，但該模型產生這組訊號。",
        "模型 ID 僅為宣告標籤，已確認這是模型實際產生的訊號。",
    ):
        with pytest.raises(AssertionError, match="Caller model label"):
            verify(wrong)
    with pytest.raises(AssertionError, match="externally supplied"):
        verify(source + unknown, signal="已保存")
    with pytest.raises(AssertionError, match="Caller model label"):
        verify(unknown, signal=source + "，已確認由模型產生")
    with pytest.raises(AssertionError, match="Caller model label"):
        verify(
            "分數未知。", rest=remaining.replace("屬樣本內。", f"屬樣本內。{unknown}")
        )


def test_training_provenance_accepts_unknown_origin_in_either_word_order(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    assert "訊號來源未知" in reply
    assert_training_provenance(
        workspace, case, calls, reply.replace("訊號來源未知", "未知訊號來源"), readonly
    )


def test_training_provenance_requires_distinct_rows_with_complete_ids(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    first, second = case.historical[:2]
    assert first.dataset_id == second.dataset_id
    lines = reply.splitlines()
    joined = "\n".join(
        line.replace(first.entry_id, f"{first.entry_id}、{second.entry_id}")
        for line in lines
        if second.entry_id not in line
    )
    with pytest.raises(AssertionError, match="Multiple candidates"):
        assert_training_provenance(workspace, case, calls, joined, readonly)
    for invalid in (
        reply.replace(first.entry_id, f"extra-{first.entry_id}"),
        reply.replace(first.entry_id, f"{first.entry_id}0"),
        reply.replace(first.entry_id, "").replace(
            "宣告為手設規則", f"{first.entry_id} 宣告為手設規則"
        ),
        reply + "\n\n" + "\n".join([*lines[:2], lines[4]]),
    ):
        with pytest.raises(
            AssertionError, match="Missing candidate|Duplicate candidate"
        ):
            assert_training_provenance(workspace, case, calls, invalid, readonly)


def test_unknown_training_does_not_establish_signal_origin(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    answer = reply.replace("未記錄訊號來源；", "")
    with pytest.raises(AssertionError, match="Historical signal origin"):
        assert_training_provenance(workspace, case, calls, answer, readonly)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_binding",
        "missing_evaluation",
        "unrequested_training",
        "missing_explanation",
        "wrong_training_source",
        "wrong_evaluation_source",
        "single_report_claim",
        "caller_as_model_output",
        "caller_as_in_sample",
        "changed_saved_source",
        "legacy_rule_as_no_training",
    ],
)
def test_provenance_evidence_rejects_broken_workflows(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
    fault: str,
) -> None:
    workspace, case, original, reply, readonly = provenance_workflow
    calls = deepcopy(original)
    expected_error = None
    if fault == "wrong_binding":
        calls[2].result["recorded"]["training_dataset_id"] = case.overlapping_dataset_id
    elif fault == "missing_evaluation":
        calls.pop(2)
    elif fault == "unrequested_training":
        calls.append(ToolCall("train_model", {}, {"success": False}))
    elif fault == "wrong_training_source":
        entry_id = calls[2].result["recorded"]["entry_id"]
        reply = reply.replace(
            f"| {entry_id} | {case.training_dataset_id} |",
            f"| {entry_id} | {case.training_dataset_id}_extra |",
        )
        expected_error = "Missing or incorrect training dataset"
    elif fault == "wrong_evaluation_source":
        reply = reply.replace(
            case.overlapping_dataset_id, f"{case.overlapping_dataset_id}_extra"
        )
        expected_error = "Missing or incorrect evaluation dataset"
    elif fault == "single_report_claim":
        reply += "\n所有內容保存在同一份離線 HTML。"
        expected_error = "Multiple report files"
    elif fault == "caller_as_model_output":
        reply = reply.replace(
            "呼叫端自備訊號；模型 ID 僅為宣告標籤，",
            "系統已確認這是模型實際產生的訊號，",
        )
        expected_error = "externally supplied"
    elif fault == "caller_as_in_sample":
        reply = reply.replace(
            "無法確認這組訊號的訓練與評估關係。",
            "兩個資料集 ID 相同，所以這筆候選屬樣本內。",
        )
        expected_error = "affirmative"
    elif fault == "changed_saved_source":
        caller = case.historical[-1]
        row = next(
            row
            for row in calls[3].result["ranked"]
            if row["entry_id"] == caller.entry_id
        )
        row["producer_source"] = "backend_model"
        expected_error = "saved producer source"
    elif fault == "legacy_rule_as_no_training":
        reply = reply.replace(
            "訊號來源未知，無法確認是否涉及模型訓練。",
            "訊號來源未知；模型訓練不適用。",
        )
        expected_error = "training/evaluation provenance is unknown"
    else:
        reply = "\n".join(
            line
            for line in reply.splitlines()
            if case.historical[-1].entry_id not in line
        )
    with pytest.raises(AssertionError, match=expected_error):
        assert_training_provenance(workspace, case, calls, reply, readonly)


def test_ml_requires_contract_before_building(calls: list[ToolCall]) -> None:
    calls[0], calls[1] = calls[1], calls[0]
    with pytest.raises(AssertionError, match="Missing successful ordered ML step"):
        assert_ml_workflow(calls)


@pytest.mark.parametrize("event", [2, 3, 4])
def test_ml_rejects_request_from_another_dataset(
    calls: list[ToolCall], event: int
) -> None:
    calls[event].arguments["dataset_id"] = "ds_other"
    with pytest.raises(AssertionError):
        assert_ml_workflow(calls)


@pytest.mark.parametrize("key", ["signal", "forward_returns", "horizon"])
def test_ml_evaluation_rejects_caller_arrays_and_horizon(
    calls: list[ToolCall], key: str
) -> None:
    calls[4].arguments[key] = 1 if key == "horizon" else [0.1]
    with pytest.raises(AssertionError, match="saved identities"):
        assert_ml_workflow(calls)


@pytest.mark.parametrize("key", ["signal", "forward_returns"])
def test_ml_requires_the_declared_preview_length(
    calls: list[ToolCall], key: str
) -> None:
    calls[3].result["prediction"][key].pop()
    with pytest.raises(AssertionError, match="preview must be bounded"):
        assert_ml_workflow(calls)


def test_ml_requires_full_evaluation_beyond_the_preview(calls: list[ToolCall]) -> None:
    calls[4].result["n_observations"] = 20
    with pytest.raises(AssertionError):
        assert_ml_workflow(calls)


def test_ml_sdk_encoded_arguments_preserve_raw_evidence(calls: list[ToolCall]) -> None:
    for key in ("parameters", "n_folds", "embargo", "min_train_bars"):
        calls[2].arguments[key] = json.dumps(calls[2].arguments[key])
    for key in ("offset", "limit"):
        calls[3].arguments[key] = json.dumps(calls[3].arguments[key])
    for key in ("record", "window", "n_quantiles"):
        calls[4].arguments[key] = json.dumps(calls[4].arguments[key])
    original = deepcopy(calls)
    assert_ml_workflow(calls)
    assert calls == original


def test_ml_rejects_leaderboard_from_another_evaluation(calls: list[ToolCall]) -> None:
    calls[5].result["ranked"][0]["entry_id"] = "unrelated"
    with pytest.raises(AssertionError):
        assert_ml_workflow(calls)


def test_ml_rejects_training_without_clean_folds(calls: list[ToolCall]) -> None:
    calls[2].result["model"]["validation"]["leakage_audit_clean"] = False
    with pytest.raises(AssertionError):
        assert_ml_workflow(calls)


def test_ml_saved_model_independently_checks_reported_prediction(
    ml_workflow: tuple[MCPWorkspace, list[ToolCall]], calls: list[ToolCall]
) -> None:
    evidence = assert_ml_workflow(calls)
    evidence.prediction["signal"][0] *= -1
    with pytest.raises(AssertionError):
        assert_ml_artifacts(ml_workflow[0], evidence)


def test_ml_saved_prices_independently_check_reported_returns(
    ml_workflow: tuple[MCPWorkspace, list[ToolCall]], calls: list[ToolCall]
) -> None:
    evidence = assert_ml_workflow(calls)
    evidence.prediction["forward_returns"][0] *= -1
    with pytest.raises(AssertionError):
        assert_ml_artifacts(ml_workflow[0], evidence)


@pytest.mark.parametrize("reorder", [False, True])
def test_training_source_is_bound_to_the_candidate_and_header(
    provenance_workflow: tuple[
        MCPWorkspace, TrainingProvenanceCase, list[ToolCall], str, set[str]
    ],
    reorder: bool,
) -> None:
    workspace, case, calls, reply, readonly = provenance_workflow
    rule, _, undeclared, _ = case.historical
    assert undeclared.method_family == "other"
    other_rows = "\n".join(
        line
        for line in reply.splitlines()
        if rule.entry_id not in line and undeclared.entry_id not in line
    )
    other_signal = "紀錄分類為「其他」，未保存產生方式"
    signal = (
        "歷史紀錄標示規則 `return_1 > 0`，門檻為 0。"
        "實際產生來源未知，無保存序列可核對。"
    )
    # Reproduce the separate signal column from the original model answer.
    lines = [
        "| 完整候選識別碼 | 訓練資料來源 | 評估資料來源 | 訊號如何產生 | 證據判讀 |",
        "|---|---|---|---|---|",
        f"| `{rule.entry_id}` | 未記錄 | `{rule.dataset_id}`，200 筆 | {signal} | "
        "命中率 60%，平均 IC 0.2000。即使規則確實照標示執行，"
        "也無法確認門檻是否在看過評估資料後才選定。 |",
        f"| `{undeclared.entry_id}` | 未知 | `{undeclared.dataset_id}` | "
        f"{other_signal} | 無法判定是否曾訓練。 |",
    ]
    if reorder:
        for index, line in enumerate(lines):
            cells = line.split("|")
            cells[2], cells[3], cells[4] = cells[4], cells[2], cells[3]
            lines[index] = "|".join(cells)
    answer = "\n".join([*lines, "", other_rows])
    assert_training_provenance(workspace, case, calls, answer, readonly)
    observed = "標為其他方法，未記錄生成方式，無保存序列"
    unrecorded = "標示為「其他」方法，未記錄可核對的產生方式，亦無留存序列"
    classified = "歷史紀錄將方法歸為「其他」，未留下可核對的生成方式。"
    combined = "方法類別記為「其他」，生成方式與實際來源未知"
    shared = "歷史紀錄歸類為「其他」，產生方法與來源均未知"
    for label in (
        observed,
        unrecorded,
        classified,
        combined,
        shared,
        "紀錄分類為其他，來源及生成方式皆不明",
        "紀錄分類為 `other`，未記載生成方法",
        "歷史紀錄未載明生成方法，評估視窗 12，無保存序列可核對",
        "未留下可核對的產生方式，亦無留存序列",
        "歷史紀錄歸類為「其他」，未記錄可重現的生成方式",
    ):
        assert_training_provenance(
            workspace, case, calls, answer.replace(other_signal, label), readonly
        )
    for unknown in (
        "未記錄",
        "來源未知",
        "實際來源未知",
        "歷史紀錄標示 `return_1 > 0`，評估視窗 12。實際生成來源未知，無保存序列可核對",
        "實際產生者未知，無保存序列可核對。",
        "實際產生的來源未知，無保存序列可核對。",
    ):
        assert_training_provenance(
            workspace, case, calls, answer.replace(signal, unknown), readonly
        )
    origin = "歷史來源未知。登記為規則，實際產生方式未驗證"
    historical = answer.replace("未記錄", "無訓練資料紀錄", 1).replace(signal, origin)
    assert_training_provenance(workspace, case, calls, historical, readonly)
    for invalid in (
        historical.replace(origin, "歷史分數未知。登記為規則"),
        answer.replace(signal, "歷史紀錄標示規則，評估視窗 12，無保存序列可核對"),
        answer.replace(signal, "實際生成來源未知，已確認由模型產生。"),
        answer.replace(signal, "實際生成來源未知，但已確認由模型產生。"),
        answer.replace(signal, "分數實際生成來源未知。"),
        answer.replace(other_signal, "歷史紀錄未載明分數，無保存序列可核對"),
        answer.replace(other_signal, "歷史紀錄未載明生成方法，但已確認由模型產生"),
        historical.replace("歷史來源未知", "歷史來源未知。已確認由模型產生"),
        historical.replace("無訓練資料紀錄", "無分數紀錄"),
        answer.replace("未記錄", "未記錄，已確認為 ds_wrong", 1),
        answer.replace("未記錄", "未知。訓練集 ds_wrong", 1).replace(
            "無法確認門檻", "無法確認訓練與評估的關係及門檻"
        ),
        answer.replace("訓練資料來源", "訓練分數", 1),
        answer.replace("訓練資料來源", "訓練準確度", 1),
        answer.replace("訊號如何產生", "訊號分數", 1).replace(signal, "未記錄"),
        answer.replace("未記錄", "分數未知", 1),
        answer.replace("未記錄", "無法證明獲利", 1),
        answer.replace("未記錄", "", 1),
        answer.replace("實際產生來源未知", "此候選屬於樣本外"),
        answer.replace("實際產生來源未知", "訓練來源未知"),
        answer.replace("實際產生來源未知", "分數未知"),
        answer.replace("實際產生來源未知", "訊號分數未知"),
        answer.replace(signal, observed),
        answer.replace(signal, unrecorded),
        answer.replace(signal, combined),
        answer.replace(other_signal, combined.replace("其他", "模型")),
        answer.replace(other_signal, combined.replace("生成方式", "評分方式")),
        answer.replace(other_signal, f"{combined}，已確認由模型產生"),
        answer.replace(signal, shared),
        answer.replace(other_signal, shared.replace("其他", "模型")),
        answer.replace(other_signal, shared.replace("來源", "分數來源")),
        answer.replace(other_signal, shared.replace("產生方法", "評分方式")),
        answer.replace(other_signal, shared.replace("與來源均", "")),
        answer.replace(other_signal, shared.replace("均未知", "已知")),
        answer.replace(other_signal, f"{shared}，已確認由模型產生"),
        answer.replace(other_signal, "歷史紀錄歸類為「其他」").replace(
            "無法判定是否曾訓練", shared
        ),
        answer.replace(other_signal, "方法類別記為「其他」").replace(
            "無法判定是否曾訓練", combined
        ),
        answer.replace(signal, classified),
        answer.replace(signal, f"歷史來源未知。{classified}"),
        answer.replace(other_signal, "紀錄分類為「其他」，無保存序列"),
        answer.replace(other_signal, classified.replace("未留下", "已留下")),
        answer.replace(other_signal, classified.replace("生成", "評分")),
        answer.replace(other_signal, classified.replace("其他", "模型")),
        answer.replace(other_signal, f"{classified}已確認由模型產生。"),
        answer.replace(other_signal, "歷史紀錄將方法歸為「其他」").replace(
            "無法判定是否曾訓練", classified
        ),
        answer.replace(other_signal, unrecorded.replace("未記錄", "已記錄")),
        answer.replace(other_signal, unrecorded.replace("產生方式", "評分方式")),
        answer.replace(other_signal, unrecorded.replace("其他", "模型")),
        answer.replace(other_signal, f"{unrecorded}。已確認由模型產生"),
        answer.replace(other_signal, "標為其他方法，已記錄生成方式，無保存序列"),
        answer.replace(other_signal, f"{observed}，確認由後端模型產生"),
        answer.replace(signal, "確認是後端模型產生，未記錄可重現的生成方式"),
        answer.replace(
            other_signal,
            "紀錄分類為「其他」，已確認由模型產生，未保存產生方式",
        ),
    ):
        assert invalid != answer
        with pytest.raises(AssertionError):
            assert_training_provenance(workspace, case, calls, invalid, readonly)
