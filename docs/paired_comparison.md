# 保存序列的配對比較

在工作區用 Python 比較已發布的 signal 回測範圍、保存的產品基準或登錄價格的零成本基準。也可比較採相同評估方式的兩個已保存 ML 訊號。結果是共同有效時間點上 A 減 B 的平均逐期報酬差或 IC 差及其區間。服務預設在記憶體計算，也可保存這次比較，原始結果保持不變。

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

用 `RunService.get_run` 或 MCP 的 `get_run` 查看 `available_scopes`。兩側可選相同或不同的 run 與範圍。省略 `scope` 或傳 `None` 會選保存的預設。walk-forward 的預設 `test_summary` 沒有逐棒觀察，請選個別分折。以 volume 策略權益作回測側、單有舊摘要或部分最佳化帳本的結果也無法作此比較。

選定的績效、觀察及已宣告的 manifest 或研究證據均須通過歷史核驗。未曾登錄選用證據的 run 仍可比較。同一 run 的兩側共用一次核驗快照。`source_hash` 識別所選範圍的績效、觀察及參數。[歷史查詢](run_artifacts.md#mcp-lookup)、[研究證據](run_artifacts.md#research-evidence-records)

回測與產品基準須有等價的保存頻率。初始本金、年化期數、無風險利率須逐項相符，兩側可同為空值。回測觀察檔仍須記錄 `init_cash` 欄位。若任一範圍的保存時間標籤失驗，整份觀察檔無法配對。[觀察檔契約](performance_artifacts.md#performance-scopes-and-provenance)

選為回測側且有保存的逐期報酬時按原值取用，包括其中的空值。只有整條報酬未保存時才由權益推導，第一期以初始本金、其後以前一筆權益為分母。此時缺本金無法推導。權益缺值使當期與下一期都缺報酬。推導時初始本金非正、權益為負或某期從零起算，整條百分比序列不可用。末期由正值歸零仍是 −100%。要比較誰虧得較少，可用 `compare_runs` 取兩個範圍的[整段金額損益 `total_pnl`](performance_artifacts.md#performance-scopes-and-provenance)。 MCP 的 `compare_runs` 用 `selections` 傳入兩組 `run_id` 與 `scope`。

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

`overlap` 包含有缺值的共同 UTC 時刻，`valid_observations` 只計兩側皆有限的配對。缺棒與缺值均不補，排除依側計數，同時刻雙側缺值算兩筆。報酬比較得到 `estimate=0.01` 表示 A 每筆平均高一個百分點，沒有年化。IC 差以係數為單位。兩種模式都需要[足夠的共同有限配對](../src/tradingdev/domain/statistics/sharpe.py)，且應核對標的、持有期間、幣別與成本。

- 預設 `descriptive` 對有效配對做區塊重抽樣，可能把缺口兩端當作相鄰。區間及 p 值供描述。
- `inferential` 在首末共同時刻間要求完整 UTC 日頻或小時格點。暖機逐側判定。一側在自己首筆有限值前可有缺值，出現首筆有限值之後，該側在共同座標上的非有限值會使推論失格。額外的共同離格點會失格。單側獨有的時刻記為另一側缺棒，若因此少了預期共同格點，推論也會失格。相同的四小時頻率可做描述比較。推論依賴區塊與平穩性假設，未校正多重比較。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

只有成功比較的兩側都是回測、且測試範圍均與已核准的研究紀錄相符時，`claim_scope` 才是 `verified_out_of_sample`。其他來源及不可用結果均標為 `in_sample_or_unknown`。解讀時仍須核對持有期間、選樣偏誤、資料洩漏及泛化能力。

`status="unavailable"` 提供原因及下一步。來源讀取失敗時以原順序列出兩個請求，讀取成功後才提供解析出的身分，完成對齊後才有實測計數。MCP 對輸入格式錯誤、服務拒絕的選項及出版失敗分別提供工具或應用錯誤。Python 的例外類型與回覆欄位見[服務驗證](../src/tradingdev/app/paired_comparison_service.py)及[回覆契約](../src/tradingdev/app/contracts/paired_comparison.py)。

## 出版、閱讀與復原

只要求比較時用摘要回答；使用者明確要求保存時，在同次比較將 `save_artifact` 設為 true。完整績效報告與研究筆記需各依其請求處理。回覆的 `artifact`（Markdown）與 `html_artifact`（HTML）各有 ID、媒體類型及完整 SHA-256；比較不可用時不出版。兩檔記錄相同的完整來源、統計、共同時間戳的有效遮罩、排除明細、缺日期，以及實際送入統計的每列 UTC、A、B 與差額。單列差額溢位時保留 A、B，差額為空值。分享任一檔都會揭露完整配對紀錄。

離線開啟 HTML，可依 UTC 日期篩選、點欄名排序或翻頁。JSON 匯出包含所有有效觀察，維持原始時間順序與精度；停用 JavaScript 仍可展開完整證據。交付前用各檔的出版雜湊核對原始位元組及讀者可開啟的路徑。兩檔均無簽署下載網址。讀者無法存取原檔時，依[產物文字續讀](run_artifacts.md#reading-artifact-text)取得完整副本，核對其 SHA-256。最終回覆提供每份已核驗檔案的可開啟連結；若查找、核驗、保存或分享失敗，說明是哪一檔與哪一步。

新檔需要工作區支援硬連結。若收到 `artifact_publication_failed`，可用 `save_artifact=False` 取得統計。檔案可能已分別寫入或登錄；用 MCP `list_artifacts` 或 Python 的 `ArtifactService.list_artifacts_page` 分別查 `paired_comparison` 與 `paired_comparison_html`，省略 `run_id` 並循分頁找到各檔。核驗登錄雜湊後，對照兩側來源順序、設定、統計與完整稽核。檔案內容相符僅能確認同一分析，要指認特定呼叫須保留當次回覆。未登錄檔案請工作區管理者協助找回。修正原因後以相同來源及設定重試，會沿用既有的相同成果；遇到衝突會回報錯誤。
