# 保存序列的配對比較

要在相同時間點比較兩個回測或基準的平均報酬，或兩個已保存 ML 評估的平均 IC 或前瞻報酬，可使用 MCP 的 `compare_saved_series(a, b, ...)`。兩側都是訊號時，也可用 `compare_signal_series` 傳入兩組已保存的 ID 與欄位。已有訊號 ID 可直接使用；需要查找訊號時用 `get_evaluation_series_page` 探索，仍無法辨識才請求補充。從 `tools/list` 取得參數與回覆契約；自訂主機缺少查詢工具時，可提供已知 ID 和範圍或改用完整主機。工作區 Python 的 `PairedComparisonService.compare` 共用同一計算，下例以 A 減 B 計算差值，從各 run 的已發布範圍讀取，不重跑策略或更改原始成果。預設只傳回記憶體中的摘要。若只想比較累計損益等既有績效指標，可用 `compare_runs`。[已存績效指標](performance_artifacts.md)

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

用 `get_run` 查已發布範圍，可選不同 run、同一 run 的兩個範圍，也可兩次選到同一範圍。省略 `scope` 或傳 `None` 會選保存的預設，空字串則按名稱查詢。walk-forward 的預設 `test_summary` 沒有逐期觀察，請選個別 fold。最佳化須選已發布的逐期結果。

歷史服務核驗 run 的績效、觀察及已宣告的 manifest 與研究證據。未曾登錄這些選用證據的舊 run 仍可比較，宣告後核驗失敗則回報原因。同一 run 共用一次快照。`source_hash` 識別所選範圍的績效、觀察及參數；例如重新發布不同的有效報酬會改變雜湊。原檔位元組與研究核准證據另行核驗。[歷史查詢](run_artifacts.md#mcp-lookup)、[研究證據](run_artifacts.md#research-evidence-records)

比較兩個回測或產品基準時，頻率須能核實且等價。回測來源採用 signal 模式的含成本逐棒報酬，初始本金取自觀察檔，年化期數與無風險利率取自凍結的績效設定。產品基準則取自身設定。各項數值須相符，兩側同缺該項仍可比較，只有一側缺值就無法比較。已記錄的年化期數與利率須符合 [BacktestConfig 的數值限制](../src/tradingdev/domain/backtest/schemas.py)。解讀時另核對期間、標的與費率；相同棒時間戳可能涵蓋不同持有期間。

已有報酬陣列時按原值取用，包括負權益時保存的報酬與陣列內的空值。只有整條報酬未保存時才從權益推導，首期以初始本金、往後以上一期權益為分母。此時缺本金回報 `not_applicable`，初始本金非正、出現負權益或某期從零開始則回報 `nonpositive_capital`。末期從正值歸零仍是 −100%；權益缺值會使當期與下期都缺報酬。要比較誰虧得較少，將兩個**不同**的 run/scope 交給 `RunService.compare_runs`，指定 `metric_ids=["total_pnl"]`，核對期間、幣別、成本及 `metric_compatibility`。MCP 的 `compare_runs` 在 `selections` 傳入兩組 `run_id` 與 `scope`。[已存績效指標](performance_artifacts.md)

## 比較基準

**保存的產品基準。** 傳入 `{"kind": "benchmark", "benchmark_mode": "product", "run_id": "run-a"}`，可加 `scope`。整個 run 通過歷史核驗後，讀取所選範圍已保存的基準。沒有紀錄回報 `benchmark_unavailable`，已記為不可用或未定義則回傳保存的原因。來源雜湊綁定所選 run 快照及該基準，費率、本金、頻率及年化設定使用基準自身的紀錄。volume run 若有單位本金的規範化基準，仍可比較兩個相同本金口徑的基準；若要比較貨幣損失，可在同幣別、期間、成本口徑下，查 `TradeHistoryService.load_run(run_id).performance.benchmarks[scope].values` 的 `total_pnl`。單位本金的規範化基準無法代表貨幣損失。

產品基準的逐期報酬適用上面的保存／回推規則。回推時先按 UTC 時序排列基準權益，首期用基準初始本金；缺本金回報 `benchmark_unavailable`。重複的 UTC 座標無法對齊。部分覆蓋的基準仍可和回測或產品基準比較共同有效的逐期值。績效報告的全期指標差另要求完整覆蓋及該指標雙側數值可用。[績效報告的基準覆蓋](performance_artifacts.md#benchmarks)

**另選零成本價格。** 傳入 `{"kind": "benchmark", "benchmark_mode": "zero_cost", "run_id": "run-a", "price_artifact_id": "prices"}`。服務先核驗指定 run，再讀取獨立的價格登錄；此模式忽略 `scope`。可與另一零成本基準或相同日頻的回測配對，按 UTC 午夜標籤精確對齊，兩側無須有相同本金、年化期數或無風險利率。費率與滑價皆為零，不與產品基準配對。

用 MCP `list_artifacts` 或 Python 的 [ArtifactService.list_artifacts_page](../src/tradingdev/app/artifact_service.py) 依 `artifact_type="raw_price_series"` 找價格。整合程式可用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 指定 `run_id=None` 登錄獨立價格檔、ID、類型和檔案 SHA-256。路徑須解析至工作區內可讀的 UTF-8 JSON，含非空字串 `source`、非空且等長的 `timestamps` 與有限正數 `closes`。時間戳須包含固定日期或期間、按 UTC 嚴格遞增，全部帶時區或全部不帶（按 UTC）。無法驗證回報 `zero_cost_prices_unavailable`。[價格檔讀取](../src/tradingdev/adapters/storage/benchmark_prices.py)

每日用最後一筆觀察價格，首日從第一筆價格計算。缺日不補價，下一筆報酬的分母是前一個有觀察日的收盤價。即使兩側日期相同，其持有期間仍可能不同。[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py)

同次比較中相同價格 ID 共用已核驗的版本。登錄日後可更新，重現時請保留原選擇器、回覆的 `source_hash` 及對應價格檔。回覆標籤指出價格 ID；原始行情來源、明細日期、標的及其與 run 的關係須用相符版本的檔案與行情證據查核。

## 比較已保存的 ML 訊號

用 `EvaluationSeriesStore.page` 找出兩份逐點評估，分別傳入 `{"kind": "signal", "artifact_id": artifact_id, "column": "pearson_ic"}`。兩側須同選 Pearson IC、Spearman IC 或 `realized_return`。IC 的平均差以係數為單位；`realized_return` 是從決策時間起算、未扣成本的標的前瞻報酬。觀察欄須已保存為整數或浮點數。標準 fold 預測產物的 `forward_return` 只能從原始序列查看。[保存的逐點評估與查詢](ml_research.md#saved-pointwise-evaluation-series)、[欄位與回覆契約](../src/tradingdev/app/contracts/paired_comparison.py)

可比較不同模型、方法及候選參數，例如同時以隔日報酬評估 10 日與 30 日均線。除頂層 `candidate` 外，兩側保存的整份評估設定須相同，包括整數 `horizon`（至少 1）及 `window`（至少 2）。服務以各側全部原始 UTC 時間戳核實等距取樣。間隔不同回報 `frequency_mismatch`，任一側間隔不規則或無從核實回報 `frequency_unknown`。評估定義與取樣頻率相符後，仍須另查標的及實際標籤涵蓋的期間。

artifact ID 綁定 manifest，`source_hash` 核驗 Parquet 原始位元組。檔案缺失、內容變動或 manifest 缺少有效字串 `producer_source` 時，兩種模式都回報 `series_unavailable`。空字串或 `unknown` 可做描述比較，推論則回報 `source_qualification_unknown`；`caller_array` 可通過來源標記檢查。保存的訓練狀態與資料集關係只供核對，訊號比較成功時仍標記 `in_sample_or_unknown`。

來源身分超過內嵌上限時，回覆以 `metadata_status="referenced"`、artifact ID 和欄名指回完整來源。依 `next_step` 用 `get_evaluation_series_page(artifact_id, offset=manifest_row_count, limit=1)` 取得 manifest；若有 fold 範圍另查首列。客戶端無法容納完整 manifest 時，請工作區管理者以 `EvaluationSeriesStore.load(artifact_id)` 查驗。過長的 producer 字串可能顯示為 `None`；`producer_tag_allows_inference` 反映原始標記是否合格。統計和設定核對仍使用完整來源。[保存序列讀取](../src/tradingdev/adapters/storage/evaluation_series.py)

## 對齊與結果解讀

回測與產品基準須使用固定 ISO 日期。回測棒時間戳須依 UTC 嚴格遞增，產品基準容許重排。無時區時按 UTC 解讀，帶偏移量時轉為 UTC。`overlap` 與 `common_period` 涵蓋精確交集中的所有座標，包括缺值或暖機期。兩側都有限的 `valid_observations` 須達 `MIN_BOOTSTRAP_OBSERVATIONS` 才進行估計；資料不足或無有效重抽樣皆會說明原因。[對齊稽核](../src/tradingdev/domain/statistics/alignment.py)、[樣本數下限](../src/tradingdev/domain/statistics/sharpe.py)

預設 `descriptive` 對共同有效列做成對區塊重抽樣，可能將缺口兩側視為相鄰。`inferential` 要求首個共同座標至末個座標間為完整 UTC 日頻或小時頻格點，且各側完整序列首次有限值之後，共同座標不得有缺值。`cadence_complete` 只稽核時間格點；即使缺失格點數為零，也可能有離格座標，或因其他頻率跳過稽核。回覆提供排除總數及有上限的範例，完整格點的計算量隨時間跨度增加。

比較報酬時，差 0.01 表示 A 的每期算術平均報酬比 B 高一個百分點，未年化也未扣除無風險利率。比較 IC 時以係數為單位。兩種模式均以相同區塊抽取 A、B 並計算百分位區間，雙尾 p 值由區間在零差值處反演。描述模式只呈現零在重抽樣分布中的位置；條件推論依賴所選樣本、區塊長度與平穩性假設，未校正多重比較。[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

兩側都選 `kind="run"` 且均通過已保存研究證據的測試範圍核驗時，成功結果才標為 `verified_out_of_sample`。這項核驗確定所選分折與已核准紀錄相符；選樣歷史、資料洩漏及泛化能力須分別評估。未曾保存研究證據的有效比較標為 `in_sample_or_unknown`。

無效選擇器與選項在讀取前分別拋出 `ValidationError` 和 `PairedComparisonError`。資料或統計不可用時回覆 `success=True`、`status="unavailable"`、一個原因及下一步。任一側載入失敗時按輸入順序保留兩個請求作為占位；都載入後則保留已解析的身分。完成對齊才有實測計數。所有不可用回覆的 `qualification.both_snapshots_verified` 都是 false，須配合原因解讀。MCP 輸入未通過工具 schema 時回報工具錯誤；由服務拒絕的選項或出版失敗則回傳具名應用錯誤。[選項預設與 _validate_options](../src/tradingdev/app/paired_comparison_service.py)、[SourceIdentity 與回覆契約](../src/tradingdev/app/contracts/paired_comparison.py)

## 出版、閱讀與復原

只要求比較時用摘要回答；使用者明確要求保存時，在同次比較將 `save_artifact` 設為 true。完整績效報告與研究筆記需各依其請求處理。回覆的 `artifact`（Markdown）與 `html_artifact`（HTML）各有 ID、媒體類型及完整 SHA-256；比較不可用時不出版。兩檔記錄相同的完整來源、統計、共同時間戳的有效遮罩、排除明細、缺日期，以及實際送入統計的每列 UTC、A、B 與差額。單列差額溢位時保留 A、B，差額為空值。分享任一檔都會揭露完整配對紀錄。

離線開啟 HTML，可依 UTC 日期篩選、點欄名排序或翻頁。JSON 匯出包含所有有效觀察，維持原始時間順序與精度；停用 JavaScript 仍可展開完整證據。交付前用各檔的出版雜湊核對原始位元組及讀者可開啟的路徑。若讀者無法存取原檔，依[雜湊核驗與分頁讀回](run_artifacts.md#reading-artifact-text)使用 `get_artifact` 儲存完整 UTF-8 副本並重驗其 SHA-256。這兩類檔案沒有簽署下載網址。最終回覆提供每份已核驗檔案的可開啟連結；若查找、核驗、保存或分享失敗，說明是哪一檔與哪一步。

新檔需要工作區支援硬連結。若收到 `artifact_publication_failed`，可用 `save_artifact=False` 取得統計。檔案可能已分別寫入或登錄；用 MCP `list_artifacts` 或 Python 的 `ArtifactService.list_artifacts_page` 分別查 `paired_comparison` 與 `paired_comparison_html`，省略 `run_id` 並循分頁找到各檔。核驗登錄雜湊後，對照兩側來源順序、設定、統計與完整稽核。檔案內容相符僅能確認同一分析，要指認特定呼叫須保留當次回覆。未登錄檔案請工作區管理者協助找回。修正原因後以相同來源及設定重試，會沿用既有的相同成果；遇到衝突會回報錯誤。
