# 保存序列的配對比較

有工作區存取權的 Python 呼叫端可以用 `PairedComparisonService.compare` 比較兩組已保存的逐期觀察。服務在共同有效的 UTC 時間戳上估計每期算術平均之差（A 減 B），以記憶體中的字典回傳結果。原始成果保留，無須重新回測、訓練或下載行情。此配對服務僅提供 Python 入口。MCP 的 `compare_runs` 比較已保存的績效指標，`analyze_run_statistics` 則分析單一 run/scope 並可保存分析檔。[績效指標比較](performance_artifacts.md)、[單一範圍統計](statistics_analysis.md)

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

兩側各傳入一個 `SeriesSelection` 或相同結構的字典。兩組觀察都要有可核實且相同的頻率；例如 24 小時與 1 日等價，月頻按曆法代號比對。已知頻率不同回報 `frequency_mismatch`，任一側無法核實回報 `frequency_unknown`。[來源選擇器與回覆契約](../src/tradingdev/app/contracts/paired_comparison.py)

### 回測與產品基準

兩者都須指定已發布的 `run_id`，且績效與觀察產物可供核驗。省略 `scope` 或傳入 `None` 使用該 run 的預設，空字串會按名稱查詢，查無此名則回報 `unknown_history_scope`。最佳化工作若只有帳冊中的部分指標，即使可用 `get_run_metrics` 查閱，也須等所選結果發布為 run 才能比較。walk-forward 應選個別 fold，例如 `fold/0/test`；彙總範圍沒有逐期觀察。

- 策略側使用 `kind="run"`。signal 模式的逐棒報酬含成交成本；volume 策略的累計金額損益無法當作資本報酬率。
- 產品基準使用 `kind="benchmark", benchmark_mode="product"`。整個 run 通過核驗後，服務採用該 scope 可用基準自己的時間戳、權益、本金、成本及 `metadata.settings`，包括合格的 volume run 基準。缺少基準自身的頻率會回報不可比較。即使基準只覆蓋部分期間，仍可比較雙側共同有效的觀察；績效報告的全期間超額報酬則要求完整覆蓋。[產品基準與覆蓋率](performance_artifacts.md#benchmarks)

run 與產品基準間可任意配對。除頻率外，兩側凍結的本金、年化期數與無風險利率都須相符；同一欄在兩側都缺值也會相符，仍無從核實其實際值。標的、期間及費率可異。若要解讀成相同交易條件下的差異，須另核對原始設定及每筆報酬的起訖。例如兩側都標為週三收盤，若 B 缺了週二，B 的報酬可能跨兩天。

**報酬來源。** 策略與基準各自優先使用已保存的報酬陣列，即使對應權益曾為負，或陣列部分乃至全部為空值，也照原樣使用。只有整條報酬未保存時才由權益推導。此時缺少有限初始本金，策略回報 `not_applicable`，產品基準回報 `benchmark_unavailable`。初始本金非正、權益出現負值或某一期從零開始則回報 `nonpositive_capital`；末期從正值歸零仍得到 −100%。權益缺值的當期與緊接的一期均缺報酬。

若問題是「誰虧得較少」，兩個不同的 run/scope 可將 `[(run_a, scope_a), (run_b, scope_b)]` 和 `metric_ids=["total_pnl"]` 傳給 `RunService.compare_runs`，檢查 `metric_compatibility`。產品基準另查自身的 `values.total_pnl`。比較貨幣金額須核對期間、幣別、本金及成交成本；按單位本金規範化的基準沒有可對照的貨幣金額。[RunService.compare_runs](../src/tradingdev/app/run_service.py)

**快照與時間戳。** `TradeHistoryService.load_run` 先核驗整個 run。同一次呼叫的相同 run ID 共用這份快照。策略時間戳格式錯誤、重複或依 UTC 亂序，可能先得到 `performance_artifact_invalid`；若核准研究的回測或分折缺少必需的時間戳，也可能先得到 `research_evidence_invalid`。通過後，配對服務才解析所選策略或基準的固定 ISO 日期，將無時區日期視為 UTC、有偏移量的時間換算為 UTC。在此步驟遇到 `now`、`today` 等相對日期，回報 `timestamps_unavailable`。[歷史快照核驗與範圍選取](../src/tradingdev/app/trade_history_service.py)

run 或產品基準的 `source_hash` 是所選快照的摘要，涵蓋所選績效、觀察、參數與相關身分，選基準時另含該基準。已登錄的 `performance_json` 檔案有自己的雜湊。要保留樣本外聲明的依據，還須保留另行核驗的研究證據。[研究證據契約](run_artifacts.md#research-evidence-records)

### 零成本價格基準

指定 `kind="benchmark", benchmark_mode="zero_cost"`、可核驗的 `run_id` 及 `price_artifact_id`。可用 `ArtifactService.list_artifacts_page(artifact_type="raw_price_series")` 尋找工作區價格檔；整合程式可用 `SQLiteStore.create_artifact` 登錄檔案、ID、類型與原始位元組 SHA-256。檔案須為 UTF-8 JSON，含非空字串 `source`、等長的 `timestamps` 與有限正數 `closes`。固定日期須依 UTC 嚴格遞增，且全有時區或全無時區（按 UTC）。[產物查詢](../src/tradingdev/app/artifact_service.py)、[產物登錄](../src/tradingdev/adapters/storage/sqlite.py)

服務核驗並解析同一份價格檔位元組，重複的價格 ID 共用同一版本。它使用整檔並忽略 `scope`，按 UTC 每日收盤計算買入持有報酬，費率與滑價皆為零。首日從首筆價格起算，缺日不補價，日報酬標在 UTC 午夜。可配另一零成本價格基準，或配凍結頻率等價於日頻、且時間戳與午夜標籤相交的策略 run。服務不會彙整日內策略，也不接受零成本對產品基準；含零成本價格的一對免比本金、年化期數及無風險利率。[買入持有報酬](../src/tradingdev/domain/statistics/benchmark.py)、[UTC 日界與報酬](../src/tradingdev/domain/statistics/periods.py)

`run_id` 與價格檔分別核驗。回覆中的價格來源身分省略該 run ID，`source_hash` 僅涵蓋價格檔。請保留原選擇器，另核對行情來源、標的、日期及其與該 run 的關係。

### 保存的 ML 訊號

兩側均指定 `kind="signal"`、各自的 `artifact_id` 與相同的 `column`。可用 `EvaluationSeriesStore.page` 尋找逐點評估，用 `load(artifact_id)` 核驗並讀取原始資料。要比較不同模型、方法或候選參數的預測能力，選同種 `pearson_ic` 或 `spearman_ic`。`realized_return` 則是決策時間點起算、尚未扣交易成本的標的前瞻報酬。觀察欄須已保存且為整數或浮點型別，布林或字串欄回報 `series_unavailable`。標準 fold 預測產物沒有任何可配對的觀察欄位，其預測值與 `forward_return` 可從 fold 序列查看。[保存序列查詢](../src/tradingdev/adapters/storage/evaluation_series.py)、[fold 預測序列](ml_research.md#fold-prediction-series)

除頂層 `candidate` 外，兩側完整評估設定的 JSON 定義須相同，包括整數 `horizon`（至少 1）與 `window`（至少 2）。兩側全部原始 UTC 時間戳須各自呈規則、等長的間隔；例如 15 分鐘對 30 分鐘不能比較。即使設定與間隔吻合，資料集、標的、訓練宣告及實際標籤的持有期間仍須分別解讀。

`source_hash` 核驗 Parquet 位元組，artifact ID 綁定整份 manifest。來源身分的緊湊 UTF-8 JSON 超過內嵌上限時，回覆以 `metadata_status="referenced"`、artifact ID 及欄名指回完整資料，計算仍使用完整快照。依 `next_step` 讀取 manifest 可還原設定與 producer 標記；相容產物若含 fold 範圍，另查資料首列。儲存區未初始化時，storage adapter 可能建立工作目錄及登錄結構。[保存的逐點評估](ml_research.md#saved-pointwise-evaluation-series)

## 對齊與結果解讀

兩側以相同的 UTC 時間戳取交集；只有雙側數值皆有限的列才進入估計，不填補缺值。回覆提供原始長度、共同起訖、有效對數與排除原因。排除及缺日期的範例有數量上限，服務仍讀取完整選定序列；日曆格點與缺失時間戳清單可能隨首末共同座標之間的完整跨度成長。[align_masked_pair 與 MaskedPairAlignment](../src/tradingdev/domain/statistics/alignment.py)

- 預設 `mode="descriptive"` 按有效列的位置重抽樣，可能把缺口兩側視為相鄰。已核實且相同的 15 分鐘等頻率也可比較，此時 `alignment.cadence="unsupported"` 表示未做 UTC 日頻或時頻的格點稽核。
- `mode="inferential"` 要求首末**共同時間戳**之間構成完整 UTC 日頻或小時頻格點，且沒有暖身後的缺值。某側首次有限值之後，共同座標上的非有限值都算缺口，包括尾端。共同跨度外的單側日期不影響格點完整性。請檢查 `cadence_complete`；未稽核、或只有額外離格座標時，缺日期範例也可能為空。即使通過，仍須另查每筆報酬的實際持有期間。
- 推論也要求雙側都有可用的 producer 標記。缺少、空字串或 `unknown` 會阻止推論。`caller_array` 可通過標記檢查，僅代表保存時的宣告。參照型訊號身分的 `producer_source` 可能因過長而顯示為空值；請讀 `producer_tag_allows_inference` 判讀標記檢查，或由 manifest 取回原文。[ComparisonColumn 與 SignalSourceReference](../src/tradingdev/app/contracts/paired_comparison.py)

樣本外資格獨立於能否計算推論區間。只有雙側都是有核驗研究證據的 run 測試範圍，才會標記 `verified_out_of_sample`，仍不能證明從未用同一期間選參。訓練範圍、沒有研究證據的舊 run 或保存的 ML 訊號，即使可計算推論區間，仍是 `in_sample_or_unknown`。

**計算選項。** Python 入口接受指定範圍內的整數 `reps`、非負整數 `seed`、介於 0 與 1 之間的浮點數 `confidence`。`block_size=None` 由演算法選擇；明示時須為可轉成有限浮點數的正整數，可大於樣本數。預設值與參數驗證以 `PairedComparisonService.compare` 為準，重抽樣次數與回覆範例上限由應用契約定義。無效選擇器拋出 Pydantic `ValidationError`，無效計算選項拋出 `PairedComparisonError`（`code="invalid_comparison_request"`）。[服務簽名與預設值](../src/tradingdev/app/paired_comparison_service.py)、[應用契約與上限](../src/tradingdev/app/contracts/paired_comparison.py)

**可用結果。** 成對 stationary bootstrap 對 A、B 使用同一組抽樣區塊。估計值是未年化的每期算術平均差。報酬差 0.01 表示一個百分點，IC 差以係數為單位。區間及雙尾 p 值來自這次有限重抽樣的百分位分布。描述模式的 p 值只表示分位位置；條件推論受選定樣本、區塊長度及平穩性假設限制，沒有多重比較修正。[difference_interval_outcome 的重抽樣與區間定義](../src/tradingdev/domain/statistics/comparison.py)

**不可用結果。** `success=True` 也可能得到 `status="unavailable"`、`result=None`。依 `unavailable.reason` 與 `next_step` 區分無共同時間戳、無共同有效值、樣本不足或其他原因。任一來源載入失敗時，兩側身分都用占位值；已載入才發現不相容，則保留來源身分。對齊前的計數是占位值；對齊後失敗則保留實測計數與來源身分。兩種不可用階段的 `qualification.both_snapshots_verified` 一律為 `False`。

## 驗證入口

[保存來源與實算結果](../tests/app/test_paired_comparison.py)、[邊界與失敗路徑](../tests/app/test_paired_comparison_edges.py)及[研究證據與分折資格](../tests/app/test_saved_walk_forward.py)涵蓋 Python 配對服務。
