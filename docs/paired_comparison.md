# 保存序列的配對比較

在工作區用 Python 比較已發布的 signal 回測範圍、保存的產品基準或登錄價格的零成本基準。也可比較用相同方式評估的兩個 ML 訊號。結果是在共同有效時間點上 A 減 B 的平均逐期報酬差或 IC 差與區間。可選擇保存這次比較，原始結果保留。

MCP 可用 `compare_saved_series`，兩側都是訊號時也可用 `compare_signal_series`。已有 ID 可直接使用，需要探索訊號時用 `get_evaluation_series_page`。從 `tools/list` 查詢輸入與回覆契約。自訂主機缺少查詢工具時，可提供已知 ID 和範圍或改用完整主機。

```python
from pathlib import Path

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.paired_comparison_service import PairedComparisonService

service = PairedComparisonService(WorkspacePaths(Path("/path/to/workspace")))
result = service.compare(
    {"kind": "run", "run_id": "run-a"},
    {"kind": "run", "run_id": "run-b", "scope": "fold/0/test"},
)
if result["status"] == "available":
    print(result["result"]["estimate"], result["alignment"]["valid_observations"])
else:
    print(result["unavailable"]["reason"], result["unavailable"]["next_step"])
```

## 來源與資格

用 Python 的 `RunService.get_run` 或 MCP `get_run` 查看 `available_scopes`。兩側可用同一 run；`scope` 省略或為 `None` 時取預設。walk-forward 請選個別分折，預設 `test_summary` 缺逐棒觀察。volume 權益無法作回測側，舊摘要及未發布帳本也無法比較。

回測與基準先核驗指定 run 的完整績效與觀察檔、已宣告的 manifest 及適用的[核准研究證據](run_artifacts.md#research-evidence-records)。未登錄選用研究證據的 run 仍可比較。同一 run 的兩側共用一份核驗快照。任一範圍的[策略觀察日期](performance_artifacts.md#performance-scopes-and-provenance)失驗，整份觀察檔即不可用。`source_hash` 識別 run、範圍績效、觀察與參數。研究證據獨立核驗，須另存 `claim_scope` 才保有樣本外資格紀錄。[run_identity](../src/tradingdev/app/paired_sources.py)

回測與產品基準各用凍結設定，兩側保存頻率須可核實且等價，如 `24h` 與 `1d`。月頻另比對日曆慣例。兩側觀察本金、年化期數及無風險利率須相符。年化設定可同缺，有值時先按 [BacktestConfig.periods_per_year 與 risk_free_rate](../src/tradingdev/domain/backtest/schemas.py) 驗證再比對。觀察檔需有 `init_cash` 欄位，雙側都有保存報酬時可同為 `null`。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py)

回測側有保存的逐期報酬時按原值取用，保留空值。整條未保存才從權益推導，以初始本金及各期前值為分母。缺本金、初始本金非正、出現負權益或從零起算時，整條百分比不可用。權益空值使當期與下一期缺報酬，末期由正值歸零為 −100%。要比較虧損金額，可用 [RunService.compare_runs](../src/tradingdev/app/run_service.py) 傳入兩個不同的 `(run_id, scope)` 與 `metric_ids=["total_pnl"]`，MCP `compare_runs` 則以 `selections` 傳入兩組 `run_id` 與 `scope`。核對回覆中的指標相容性，以及雙側期間、幣別與成本。

## 比較基準

**保存的產品基準。** 傳入 `{"kind": "benchmark", "benchmark_mode": "product", "run_id": "run-a"}`，可加 `scope`。整個 run 通過歷史核驗後，讀取所選範圍已保存的基準。沒有紀錄回報 `benchmark_unavailable`，已記為不可用或未定義則回傳保存的原因。來源雜湊綁定所選 run 快照及該基準，費率、本金、頻率及年化設定使用基準自身的紀錄。volume run 若有單位本金的規範化基準，仍可比較兩個相同本金口徑的基準；若要比較貨幣損失，可在同幣別、期間、成本口徑下，查 `TradeHistoryService.load_run(run_id).performance.benchmarks[scope].values` 的 `total_pnl`。單位本金的規範化基準無法代表貨幣損失。

產品基準的逐期報酬適用上面的保存／回推規則。回推時先按 UTC 時序排列基準權益，首期用基準初始本金；缺本金回報 `benchmark_unavailable`。重複的 UTC 座標無法對齊。部分覆蓋的基準仍可和回測或產品基準比較共同有效的逐期值。績效報告的全期指標差另要求完整覆蓋及該指標雙側數值可用。[績效報告的基準覆蓋](performance_artifacts.md#benchmarks)

**另選零成本價格。** 傳入 `{"kind": "benchmark", "benchmark_mode": "zero_cost", "run_id": "run-a", "price_artifact_id": "prices"}`。服務先核驗指定 run，再讀取獨立的價格登錄；此模式忽略 `scope`。可與另一零成本基準或相同日頻的回測配對，按 UTC 午夜標籤精確對齊，兩側無須有相同本金、年化期數或無風險利率。費率與滑價皆為零，不與產品基準配對。

要查已登錄的價格，請依 [MCP 產物查找指引](run_artifacts.md#mcp-lookup)操作，或用 Python 的 [ArtifactService.list_artifacts_page](../src/tradingdev/app/artifact_service.py) 依 `artifact_type="raw_price_series"` 找價格。整合程式可用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 指定 `run_id=None` 登錄獨立價格檔、ID、類型和檔案 SHA-256。路徑須解析至工作區內可讀的 UTF-8 JSON，含非空字串 `source`、非空且等長的 `timestamps` 與有限正數 `closes`。時間戳須包含固定日期或期間、按 UTC 嚴格遞增，全部帶時區或全部不帶（按 UTC）。無法驗證回報 `zero_cost_prices_unavailable`。[價格檔讀取](../src/tradingdev/adapters/storage/benchmark_prices.py)

每日用最後一筆觀察價格，首日從第一筆價格計算。缺日不補價，下一筆報酬的分母是前一個有觀察日的收盤價。即使兩側日期相同，其持有期間仍可能不同。[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py)

同次比較中相同價格 ID 共用已核驗的版本。登錄日後可更新，重現時請保留原選擇器、回覆的 `source_hash` 及對應價格檔。回覆標籤指出價格 ID；原始行情來源、明細日期、標的及其與 run 的關係須用相符版本的檔案與行情證據查核。

## 比較已保存的 ML 訊號

用 `EvaluationSeriesStore.page` 找出兩份逐點評估，分別傳入 `{"kind": "signal", "artifact_id": artifact_id, "column": "pearson_ic"}`。兩側須同選 Pearson IC、Spearman IC 或 `realized_return`。IC 的平均差以係數為單位；`realized_return` 是從決策時間起算、未扣成本的標的前瞻報酬。觀察欄須已保存為整數或浮點數。標準 fold 預測產物的 `forward_return` 只能從原始序列查看。[保存的逐點評估與查詢](ml_research.md#saved-pointwise-evaluation-series)、[欄位與回覆契約](../src/tradingdev/app/contracts/paired_comparison.py)

可比較不同模型、方法及候選參數，例如同時以隔日報酬評估 10 日與 30 日均線。除頂層 `candidate` 外，兩側保存的整份評估設定須相同，包括整數 `horizon`（至少 1）及 `window`（至少 2）。服務以各側全部原始 UTC 時間戳核實等距取樣。間隔不同回報 `frequency_mismatch`，任一側間隔不規則或無從核實回報 `frequency_unknown`。評估定義與取樣頻率相符後，仍須另查標的及實際標籤涵蓋的期間。

artifact ID 綁定 manifest，`source_hash` 核驗 Parquet 原始位元組。檔案缺失、內容變動或 manifest 缺少有效字串 `producer_source` 時，兩種模式都回報 `series_unavailable`。空字串或 `unknown` 可做描述比較，推論則回報 `source_qualification_unknown`；`caller_array` 可通過來源標記檢查。保存的訓練狀態與資料集關係只供核對，訊號比較成功時仍標記 `in_sample_or_unknown`。

來源身分超過內嵌上限時，回覆以 `metadata_status="referenced"`、artifact ID 和欄名指回完整來源。依 `next_step` 用 `get_evaluation_series_page(artifact_id, offset=manifest_row_count, limit=1)` 取得 manifest；若有 fold 範圍另查首列。客戶端無法容納完整 manifest 時，請工作區管理者以 `EvaluationSeriesStore.load(artifact_id)` 查驗。過長的 producer 字串可能顯示為 `None`；`producer_tag_allows_inference` 反映原始標記是否合格。統計和設定核對仍使用完整來源。[保存序列讀取](../src/tradingdev/adapters/storage/evaluation_series.py)

## 對齊與結果解讀

同一 UTC 時刻兩側皆有有限觀察才配對，缺棒與缺值均不補。報酬差 `estimate=0.01` 表示 A 的平均逐期報酬高一個百分點，沒有年化。IC 差以係數為單位。至少需要 [MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py) 筆有效配對，且須核對標的及持有期間；報酬比較另核對幣別與成本。

- 預設 `descriptive` 對有效配對做區塊重抽樣，可把缺口兩端當作相鄰。區間與 p 值供描述。相同四小時頻率可描述，但 `alignment.cadence="unsupported"` 表示略過格點稽核。
- `inferential` 要求從第一個共同 UTC 時刻到最後一個的日頻或小時格點完整。格點缺棒或有額外共同離格點均失格。暖機逐側判定，該側出現首筆有限值後，共同時刻上再有非有限值即失格。推論依賴區塊與平穩性假設，未校正多重比較。

兩種模式都會為支援頻率建立涵蓋整段的格點，即使只有少量資料，跨距仍會影響記憶體用量。長序列可指定 `block_size` 省去逐筆留一估算。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

兩側都選回測，且皆為核准研究的已驗測試範圍，成功時才標 `verified_out_of_sample`。描述模式也可有此資格，訓練資料也可滿足推論格點。仍須核對持有期間、選樣偏誤、資料洩漏與泛化能力。

[SeriesSelection](../src/tradingdev/app/contracts/paired_comparison.py) 格式錯誤會拋出 `ValidationError`，統計選項錯誤由 [PairedComparisonService.compare 與 _validate_options](../src/tradingdev/app/paired_comparison_service.py) 在讀取前拋出 `PairedComparisonError`（`invalid_comparison_request`）。MCP 的輸入格式錯誤會回報工具錯誤，服務拒絕的選項或出版失敗則回報應用錯誤。有效請求先看 `status`。不可用時 `result` 為空、`claim_scope` 為 `in_sample_or_unknown`、`both_snapshots_verified` 一律為假，即使只是樣本不足。依 `unavailable` 的 `reason`、`detail`、`next_step` 判斷與處理。

雙側序列建成前，來源僅有請求占位。對齊後，`overlap` 包含有缺值的共同時刻，`valid_observations` 為有效配對數。`excluded_counts` 按原因及側別計數，同一時刻可兩側各計一次。明細限量。未稽核格點時，零缺格數不能證明完整。[PairedComparisonResponse 與明細上限](../src/tradingdev/app/contracts/paired_comparison.py)

## 出版、閱讀與復原

只要求比較時用摘要回答；使用者明確要求保存時，在同次比較將 `save_artifact` 設為 true。完整績效報告與研究筆記需各依其請求處理。回覆的 `artifact`（Markdown）與 `html_artifact`（HTML）各有 ID、媒體類型及完整 SHA-256；比較不可用時不出版。兩檔記錄相同的完整來源、統計、共同時間戳的有效遮罩、排除明細、缺日期，以及實際送入統計的每列 UTC、A、B 與差額。單列差額溢位時保留 A、B，差額為空值。分享任一檔都會揭露完整配對紀錄。

離線開啟 HTML，可依 UTC 日期篩選、點欄名排序或翻頁。JSON 匯出包含所有有效觀察，維持原始時間順序與精度；停用 JavaScript 仍可展開完整證據。交付前用各檔的出版雜湊核對原始位元組及讀者可開啟的路徑。兩檔均無簽署下載網址。讀者無法存取原檔時，從第 0 頁起，每頁用該檔出版的 SHA-256 作為 `expected_sha256`，依[產物文字續讀](run_artifacts.md#reading-artifact-text)取得完整副本並核對雜湊。最終回覆提供每份已核驗檔案的可開啟連結；若查找、核驗、保存或分享失敗，說明是哪一檔與哪一步。

新檔需要工作區支援硬連結。若收到 `artifact_publication_failed`，可用 `save_artifact=False` 取得統計。檔案可能已分別寫入或登錄；用 MCP `list_artifacts` 或 Python 的 `ArtifactService.list_artifacts_page` 分別查 `paired_comparison` 與 `paired_comparison_html`，省略 `run_id` 並循分頁找到各檔。核驗登錄雜湊後，對照兩側來源順序、設定、統計與完整稽核。檔案內容相符僅能確認同一分析，要指認特定呼叫須保留當次回覆。未登錄檔案請工作區管理者協助找回。修正原因後以相同來源及設定重試，會沿用既有的相同成果；遇到衝突會回報錯誤。
