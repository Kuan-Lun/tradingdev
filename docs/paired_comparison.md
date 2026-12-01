# 保存序列的配對比較

[PairedComparisonService.compare](../src/tradingdev/app/paired_comparison_service.py) 讀取同一工作區保存的兩組觀察，在共同有效的 UTC 時間戳上估計每期算術平均值之差（A 減 B）。比較保留原始成果，不重新回測、訓練或下載行情。

```python
from pathlib import Path

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.paired_comparison_service import PairedComparisonService

service = PairedComparisonService(workspace=WorkspacePaths(Path("/path/to/workspace")))
result = service.compare(
    {"kind": "run", "run_id": "run-a"},
    {"kind": "benchmark", "run_id": "run-a", "benchmark_mode": "product"},
)
if result["status"] == "available":
    print(result["result"]["estimate"], result["alignment"]["valid_observations"])
else:
    print(result["unavailable"]["reason"], result["unavailable"]["next_step"])
```

## 來源與資格

| 來源 | 如何選取與核對 |
| --- | --- |
| 回測 | 指定 `run_id` 及可選的 `scope`，省略範圍或給予 `None` 時使用該 run 的預設。空字串會查詢該名稱，找不到則回報 `unknown_history_scope`。signal 模式使用已含成交成本的逐棒報酬。最佳化須選已保存觀察的結果，walk-forward 須選個別 fold，例如 `fold/0/test`。彙總範圍及 volume 策略的累計金額損益無法提供這類報酬。 |
| 產品基準 | 指定 `kind="benchmark"`、`benchmark_mode="product"`、`run_id` 與可選的 `scope`。使用該 scope 已保存基準的時間戳、成本及本金口徑，包含有合格基準的 volume run。 |
| 零成本價格基準 | 指定 `kind="benchmark"`、`benchmark_mode="zero_cost"`、可核驗的 `run_id` 與 `price_artifact_id`。讀取整份工作區價格檔，忽略 scope，費率和滑價為零。可配對 run 或另一零成本基準。 |
| 保存的 ML 訊號 | 兩側均指定 `kind="signal"`、各自的 `artifact_id` 與相同的觀察欄位。可比較 Pearson IC、Spearman IC 或決策時間點的標的前瞻報酬。前瞻報酬尚未扣交易成本；比較訊號預測能力請選同種 IC。 |

**回測與產品基準。** 使用 [TradeHistoryService.load_run、select_scope](../src/tradingdev/app/trade_history_service.py) 核驗完整保存結果及適用的研究證據。兩側可選不同標的、期間或成交成本，須有相同的凍結頻率、本金、年化期數及無風險利率。雙側都缺的設定無法核實，但會通過該欄比對。所選 run 或產品快照的 `source_hash` 綁定本次選取的績效、觀察及相關設定。另存的研究核准證據須依[研究證據契約](run_artifacts.md#research-evidence-records)核驗。同一呼叫中，相同 run ID 共用同一份已讀快照。

策略與產品基準優先使用各自已保存的整條報酬，個別缺值保留原位。整條報酬缺失時，從有限正初始本金及按 UTC 時序排列的權益推導。缺值及緊接在缺值後的報酬均不可用。起始本金非正、出現負權益，或有一期從零權益開始時，整條百分比比較回報 `nonpositive_capital`。最後一期由正值歸零可得到 −100%。要判斷哪一側虧得較少，兩個不同的 run/scope 可用 [RunService.compare_runs](../src/tradingdev/app/run_service.py) 傳入 `[(run_a, scope_a), (run_b, scope_b)]` 及 `metric_ids=["total_pnl"]`，檢視 `metric_compatibility`。產品基準另查其自身保存的 `values.total_pnl`。比較金額須核對期間、幣別、本金及成交成本口徑，單位本金的規範化基準沒有可對照的貨幣金額。兩者皆須指定固定 ISO 日期，無時區日期按 UTC、帶偏移時間換算成 UTC，`now`、`today` 等依賴讀取時鐘的字串會回報 `timestamps_unavailable`。策略權益須已按 UTC 排序。基準採用自己的起始本金及 `metadata.settings`，缺少自身頻率時無法核實。以其時間戳與權益推導；策略側缺少時間戳不影響合格的基準。

**零成本價格。** 以 [ArtifactService.list_artifacts_page](../src/tradingdev/app/artifact_service.py) 尋找 `raw_price_series`。整合程式可用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 登錄工作區檔案、ID、類型與原始位元組 SHA-256。檔案須為 UTF-8 JSON，含非空字串 `source`、等長的 `timestamps` 和有限正數 `closes`。時間須指定固定日期，統一帶時區或統一不帶時區（按 UTC），依 UTC 嚴格遞增。服務驗證雜湊後從同一份位元組解析，重複價格 ID 共用已讀版本。研究者須另行核對行情來源、標的及其與 run 的關係。[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py) 按 UTC 日收盤計算，首日從第一筆價格起算，缺日不補價，日報酬標在 UTC 午夜。

**訊號與頻率。** 以 [EvaluationSeriesStore.page、load](../src/tradingdev/adapters/storage/evaluation_series.py) 查詢並核驗保存的逐點評估。可選不同模型、方法或候選參數，雙側除頂層 `candidate` 外的完整設定須有相同 JSON 定義，含整數 `horizon`（至少 1）和 `window`（至少 2）。訓練宣告、資料集及標的可異，設定一致也無法證明實際持有期相同。標準 fold 的 `forward_return` 不在可選欄位內。兩側各自的全部原始 UTC 時間戳須顯示相同、規則的間隔。15 分鐘對 30 分鐘回報 `frequency_mismatch`，無法核實回報 `frequency_unknown`。run 採用所選績效範圍的頻率，產品基準採用自身保存的頻率，零成本價格採日頻。固定長度的等價標記如 24 小時與 1 日相符；月頻保留原曆法代號。

訊號的 `source_hash` 核驗 Parquet 位元組，artifact ID 綁定整份 manifest。來源身分的緊湊 UTF-8 JSON 超過內嵌上限時，回覆以 `metadata_status="referenced"`、artifact ID 及欄位指回保存資料。設定比對與計算仍使用完整快照，可依 `next_step` 載入 manifest 及首列的 fold 範圍。儲存區未初始化時，既有 storage adapter 可能建立工作目錄及登錄結構。

## 對齊與結果解讀

兩側只取相同 UTC 時間戳、雙側均有限的觀察。回覆提供交集起訖、原始長度、排除計數及有限範例。暖身、內部缺值、整側空白及單側缺席會分別記錄。無交集、無共同有效值或有效配對未達統計下限時，依 `unavailable.reason` 和 `next_step` 檢查來源。資料載入失敗時兩側來源皆為占位身分；在對齊前回報的計數也是占位值。

預設 `mode="descriptive"` 按共同有效列的位置重抽樣，缺口兩端可能視為相鄰。兩組皆須有可核實且相同的頻率。`mode="inferential"` 另要求完整的 UTC 日頻或小時頻格點、暖身後無內部缺值，以及有明確的來源標記。生產者標記是保存時的宣告。僅有兩側都是經研究證據核驗的 run 測試範圍，才可取得 `verified_out_of_sample`，此標記不能證明未曾依同一期間選參。

成對的 stationary bootstrap 對 A、B 使用同一組抽樣區塊。估計量為兩側的每期算術平均之差，未年化。報酬差 0.01 表示一個百分點，IC 差採係數單位。區間和雙尾 p 值來自該次有限重抽樣的百分位分布；描述模式的 p 值只標記分位位置。推論受選定樣本、區塊長度與平穩性假設限制，沒有多重比較修正。設定、數值邊界及失敗條件見 [difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)。

[SeriesSelection 與 PairedComparisonResponse](../src/tradingdev/app/contracts/paired_comparison.py) 定義來源、回覆及容量上限。無效選擇器拋出 Pydantic `ValidationError`；無效計算選項拋出 `PairedComparisonError`（`code="invalid_comparison_request"`）。選定來源或樣本不符合條件則正常回覆 `status="unavailable"`、`result=None`、原因及下一步。

## 出版、閱讀與復原

呼叫 `compare(..., save_artifact=True)` 可將成功的分析保存為 Markdown 及可離線操作的 HTML。預設只回覆摘要；比較不可用時不建立檔案。回覆的 `artifact` 與 `html_artifact` 分別提供各檔的 ID、格式與完整 SHA-256。兩份分析使用同一份已載入資料，保留完整來源身分、統計、共同座標的有效遮罩、排除明細、日曆缺口及實際用於統計的每列 UTC 時間、A、B 與 A 減 B。單列差額溢位時保留 A、B，差額為 `null`。

使用瀏覽器開啟 HTML，可依 UTC 日期篩選、點欄名排序、翻頁，或匯出所有有效觀察的 JSON。匯出維持原始時間順序及數值精度，也包含畫面篩選掉的列。停用 JavaScript 時仍可展開完整分析 JSON。

以各自的出版雜湊驗證原檔的完整位元組。可以從 [ArtifactService.get_artifact](../src/tradingdev/app/artifact_service.py) 查登錄路徑；只讀 metadata 尚未核驗內容。無法直接開啟原檔時，使用 `include_content=True`，從字元 offset 0 開始，每頁帶入該檔的 `expected_sha256`，跟隨 `content_page.next_offset` 直到結尾。依序將原文以 UTF-8 寫入，核對副本的 SHA-256。兩檔沒有簽署下載網址。

兩檔分別寫入與登錄，建立新檔的工作區須支援硬連結。若拋出 `PairedComparisonError(code="artifact_publication_failed")`，可用 `save_artifact=False` 重新取得統計。使用 `ArtifactService.list_artifacts_page` 分別查 `artifact_type="paired_comparison"` 及 `"paired_comparison_html"`，省略 `run_id`，讀完所需分頁。逐檔核驗其登錄 SHA-256，並核對 A、B 的順序、完整來源、設定、統計及稽核資料。兩檔內容相符只足以確認分析一致；要證明來自指定的一次呼叫，須有那次的回覆或其他關聯紀錄。登錄前中斷的檔案可能只能由工作區管理者找到。原因排除後可用相同來源及設定重試，既有同內容成果會沿用，遇到衝突會報錯。

## 驗證入口

[保存來源與實算結果](../tests/app/test_paired_comparison.py)、[邊界與失敗路徑](../tests/app/test_paired_comparison_edges.py)及[研究證據與分折資格](../tests/app/test_saved_walk_forward.py)涵蓋 Python 配對服務。

[雙檔內容、登錄及復原](../tests/app/test_paired_publication.py)與[離線 HTML 證據](../tests/adapters/test_paired_comparison_html.py)驗證出版。實際瀏覽器操作依 [NFR-UX-001](requirements/results.md#nfr-ux-001-報告可閱讀與操作) 驗收。
