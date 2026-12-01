# 保存序列的配對比較

要比較保存回測、產品基準或登錄價格在相同時間點的每期平均報酬，可在工作區使用 Python 的 `PairedComparisonService.compare`。下例以 A 減 B 計算差值，從各 run 的已發布範圍讀取，不重跑策略或更改原始成果。回覆留在記憶體中。若只想比較累計損益等既有績效指標，可用 `compare_runs`。[已存績效指標](performance_artifacts.md)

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

可選兩個 run 或同一 run 的兩個範圍。省略 `scope` 或傳 `None` 會選已保存的預設，空字串則按名稱查詢。用 `get_run` 找可選範圍；walk-forward 選個別 fold，最佳化選已發布且有逐期觀察的結果。歷史服務先核驗整個 run 的績效、觀察、執行身分及適用的研究證據。任一側載入失敗時，兩側來源皆為占位值。同一次呼叫的相同 run 共用快照。回覆的 `source_hash` 綁定所選範圍、績效、觀察及參數；績效原檔與樣本外研究證據各有自己的核驗依據。[歷史查詢](run_artifacts.md#mcp-lookup)、[核准研究證據](run_artifacts.md#research-evidence-records)

比較策略與策略或產品基準時，選擇 signal 模式的回測範圍，逐棒報酬包含執行成本。兩側凍結的 `metadata.settings.frequency` 須可核實且等價，初始本金、年化期數及無風險利率的保存值也須相符。已記錄的年化期數與利率須為符合回測設定的數字。僅在本金、年化期數或無風險利率的某項兩側均未記錄時，比較可繼續，但無從核實該項設定。標的、期間與成本可以不同，解讀時須查原始設定。相同的收盤時間戳也可能涵蓋不同的持有期間。

優先使用已保存的報酬陣列，保留其中的空值。整條未保存才由權益推導，首期以初始本金、其後以上一期權益為分母。權益缺值時當期與下期都缺報酬。缺少本金回報 `not_applicable`；初始本金非正、權益為負或某期從零開始則回報 `nonpositive_capital`。末期從正值歸零仍是 −100%。若問題是誰虧得較少，可將兩個不同的 run/scope 傳給 `RunService.compare_runs`，指定 `metric_ids=["total_pnl"]`，並核對幣別、期間、成本及 `metric_compatibility`。[RunService.compare_runs](../src/tradingdev/app/run_service.py)

## 比較基準

**保存的產品基準。** 傳入 `{"kind": "benchmark", "benchmark_mode": "product", "run_id": "run-a"}`，可加 `scope`。整個 run 通過歷史核驗後，讀取所選範圍已保存的基準。沒有紀錄回報 `benchmark_unavailable`，已記為不可用或未定義則回傳保存的原因。來源雜湊綁定所選 run 快照及該基準，費率、本金、頻率及年化設定使用基準自身的紀錄。volume run 若有單位本金的規範化基準，仍可比較兩個相同本金口徑的基準；若要比較貨幣損失，可在同幣別、期間、成本口徑下，查 `TradeHistoryService.load_run(run_id).performance.benchmarks[scope].values` 的 `total_pnl`。單位本金的規範化基準無法代表貨幣損失。

產品基準的逐期報酬適用上面的保存／回推規則。回推時先按 UTC 時序排列基準權益，首期用基準初始本金；缺本金回報 `benchmark_unavailable`。重複的 UTC 座標無法對齊。部分覆蓋的基準仍可和回測或產品基準比較共同有效的逐期值。績效報告的全期指標差另要求完整覆蓋及該指標雙側數值可用。[績效報告的基準覆蓋](performance_artifacts.md#benchmarks)

**另選零成本價格。** 傳入 `{"kind": "benchmark", "benchmark_mode": "zero_cost", "run_id": "run-a", "price_artifact_id": "prices"}`。服務先核驗指定 run，再讀取獨立的價格登錄；此模式忽略 `scope`。可與另一零成本基準或相同日頻的回測配對，按 UTC 午夜標籤精確對齊，兩側無須有相同本金、年化期數或無風險利率。費率與滑價皆為零，不與產品基準配對。

用 [ArtifactService.list_artifacts_page](../src/tradingdev/app/artifact_service.py) 依 `artifact_type="raw_price_series"` 找價格。整合程式可用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 指定 `run_id=None` 登錄獨立價格檔、ID、類型和檔案 SHA-256。路徑須解析至工作區內可讀的 UTF-8 JSON，含非空字串 `source`、非空且等長的 `timestamps` 與有限正數 `closes`。時間戳須包含固定日期或期間、按 UTC 嚴格遞增，全部帶時區或全部不帶（按 UTC）。無法驗證回報 `zero_cost_prices_unavailable`。[價格檔讀取](../src/tradingdev/adapters/storage/benchmark_prices.py)

每日用最後一筆觀察價格，首日從第一筆價格計算。缺日不補價，下一筆報酬的分母是前一個有觀察日的收盤價。即使兩側日期相同，其持有期間仍可能不同。[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py)

同次比較中相同價格 ID 共用已核驗的版本。登錄日後可更新，重現時請保留原選擇器、回覆的 `source_hash` 及對應價格檔。回覆標籤指出價格 ID；原始行情來源、明細日期、標的及其與 run 的關係須用相符版本的檔案與行情證據查核。

## 對齊與結果解讀

已存策略與產品基準的時間戳須為固定 ISO 日期，策略觀察須依 UTC 嚴格遞增。無時區的時間按 UTC 解讀，帶偏移量的時間轉為 UTC。精確取交集後，只有雙側皆有限的值進入估計。兩種模式都須達到共同有效對數的統計下限；回覆保留共同起訖、排除計數及有上限的範例。載入後才發現不相容時，回覆保留來源身分；對齊前的計數是占位值。對齊後的計數才是實測值。[對齊與稽核](../src/tradingdev/domain/statistics/alignment.py)、[樣本數下限](../src/tradingdev/domain/statistics/sharpe.py)

預設 `mode="descriptive"` 對共同有效列進行成對區塊重抽樣，可能將缺口兩側視為相鄰。可核實且相同的其他頻率也可比較，`cadence="unsupported"` 表示未進行日／時格點稽核。`mode="inferential"` 要求首末共同時間戳間為完整 UTC 日頻或小時頻格點，且各側完整時間序列首次有限值之後，共同座標上不得有缺值。檢查 `cadence_complete` 和排除原因。兩側都選 `kind="run"` 且皆為有核准研究證據的測試範圍時，成功的描述或推論結果才會標記 `verified_out_of_sample`；無法計算時回報 `in_sample_or_unknown`。

差 0.01 表示 A 每期算術平均報酬比 B 高一個百分點，沒有年化。A、B 使用相同抽樣區塊。描述模式的雙尾 p 值只表示在重抽樣分布中的位置，推論區間則以選定樣本、區塊長度及平穩性假設為條件，未校正多重比較。調整次數、信心水準、種子及平均區塊長度時，以 Python 服務簽名與應用契約為準。選擇器無效會拋出 `ValidationError`，選項無效會拋出 `PairedComparisonError`；資料或樣本不足則正常回覆 `success=True`、`status="unavailable"` 與下一步。[比較入口](../src/tradingdev/app/paired_comparison_service.py)、[SeriesSelection 與 PairedComparisonResponse](../src/tradingdev/app/contracts/paired_comparison.py)、[區間定義](../src/tradingdev/domain/statistics/comparison.py)
