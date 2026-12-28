# 保存序列的配對比較

透過 MCP 或 Python 比較工作區中已發布的 signal 回測範圍、保存的產品基準或使用登錄價格的零成本基準，取得共同有效觀察上 A 減 B 的平均逐期報酬差與區間。預設只回傳統計摘要，可另選[保存分析](#出版閱讀與復原)，保留原始回測產物。要留下當次判定，請由呼叫端保存完整回覆；要重新核驗樣本外資格，請保留原工作區，包含 SQLite 裡的工作與 run 紀錄、manifest、結果及核准研究證據。

同一服務也可[比較兩個已保存的 ML 訊號](#比較已保存的-ml-訊號)，取得平均 IC 差或平均前瞻報酬差與區間。標準評估在標準資料集上保存的是成本前市場報酬。使用自建資料集或自建評估產物時，請先核對保存值的計算方式與成本口徑。比較不重算評估、不重訓模型，也不能將訊號與回測或基準混配。

## 透過 MCP 比較

從 `tools/list` 查詢輸入和回覆契約。用 `compare_saved_series` 的 `a`、`b` 選擇來源。`get_run` 回覆的 `run.available_scopes` 列出可選範圍。登錄價格的查找見[產物索引](run_artifacts.md#mcp-lookup)。只比較已保存的績效指標時用 `compare_runs`。

兩側都是訊號時，也可用 `compare_signal_series`。以 `get_evaluation_series_page` 省略 `artifact_id` 列出序列，指定 ID 查閱內容，依 `next_offset` 續讀到 `null`。核對[評估版本](#比較已保存的-ml-訊號)後，將兩份序列的 ID 傳給 `artifact_id_a`、`artifact_id_b`，以 `column_a` 和 `column_b` 選同一欄。若客戶端未提供查找工具，請取得已知的 ID 和範圍，或改用提供完整工具的主機。

格式不符會收到工具錯誤。兩個工具的[結構化回覆](../ARCHITECTURE.md#mcp-回覆契約)都從 `structuredContent.result` 讀取。若 `success=false`，依 `code` 和 `error` 處理。若 `success=true`，仍須查看 `status`。`unavailable` 表示[無法比較](#處理不可用的結果)。只有明確要求保存才傳 `save_artifact=true`。

## 工作區與服務初始化

比較回測或基準時，請使用原工作區。若只比較兩份訊號，可使用存有這兩份完整評估產物的工作區。依下例建立服務時，即使只比較 ML 訊號，也會透過歷史服務取得工作區的 [SQLiteStore](../src/tradingdev/adapters/storage/sqlite.py)。初始化時需要有權限建立缺少的目錄與資料庫。開啟舊版工作區時，初始化也可能遷移 `jobs` 資料表或補上缺少的欄位，因此需要資料庫寫入權限。若在建立服務時就發生例外，請先核對路徑與權限，此時尚未呼叫 `compare()`。

若建立 `PairedComparisonService` 時傳入 `history`，即使也傳入 `workspace`，服務仍使用 `history.workspace`。請在該工作區復原並核驗兩份訊號產物。若未傳入 `history`，只傳入 SQLite `store` 不會指定工作區，請同時傳入對應的 `workspace`。

`compare()` 載入每個訊號來源時會建立新的 `EvaluationSeriesStore`。即使沒有手動建立，仍需有權建立缺少的評估序列、產物及保護標記目錄。這一步早於儲存層的 ID 格式與檔案核驗，載入失敗後目錄仍可能存在。

```python
from pathlib import Path

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.paired_comparison_service import PairedComparisonService

workspace = WorkspacePaths(Path("/path/to/workspace"))
service = PairedComparisonService(workspace)
result = service.compare(
    {"kind": "run", "run_id": "run-a"},
    {"kind": "run", "run_id": "run-b", "scope": "fold/0/test"},
)
if result["status"] == "available":
    interval = result["result"]
    print(interval["estimate"], interval["lower"], interval["upper"])
else:
    print(result["unavailable"])
```

回測及基準都須提供非空的 `run_id`。訊號須提供非空的 `artifact_id` 與 `column`，回測和基準專用的欄位請省略或傳 `None`。送出前可[核對選擇器](#python-選擇器與回覆驗證)。

欄位驗證不會查閱產物。非空的訊號產物 ID 即使格式不符也可通過這一步。載入該側時，若儲存層無法接受或找不到該 ID，比較會回覆 `status="unavailable"` 和 `series_unavailable`。

## 選擇可比較的範圍

訊號請直接[選擇兩份已保存的評估](#比較已保存的-ml-訊號)。比較回測或基準時，用原工作區的 `WorkspacePaths` 建立 [RunService(workspace=workspace)](../src/tradingdev/app/run_service.py)。`list_runs_page()` 從最新的 run 開始。從 `page.items` 讀取 `item.run_id`；若要續查，沿用篩選條件，將 `page.next_offset` 傳給下一頁的 `offset`，直到找到目標或 `next_offset` 為 `None`。[分頁契約](run_artifacts.md#discovery-pages)

呼叫 `get_run(run_id)` 後先檢查 `response["success"]`。若為假，讀取 `code` 與 `error`；遇到 `run_not_found`，請確認工作區並重新查找 ID。成功時從 `response["run"]["available_scopes"]` 選取範圍，若清單為空，查看該 run 的 `detail_error`。

每個回測或基準來源都須核驗該側指定的 run。同一次比較中，同一 run 共用一次讀取的快照。不同 run 各自載入，兩側沒有共同的快照時點保證。僅有舊摘要的 run 與未發布帳本無法配對。

回測與產品基準省略 `scope` 或傳 `None` 時，會選該 run 的預設範圍。walk-forward 預設的 `test_summary` 缺逐棒觀察，會先回報 `scope_has_no_observations`，請改選個別分折。volume 權益不能作為回測側。零成本基準忽略 `scope`，使用[獨立登錄的價格](#比較基準)。

先核驗績效檔與觀察檔。任一範圍違反[觀察檔的日期契約](performance_artifacts.md#performance-scopes-and-provenance)都會使整份檔案失驗。若舊觀察檔的 `timestamps=null`，選用該範圍的回測報酬且其餘條件成立時會回報 `timestamps_unavailable`。產品基準與零成本基準各用自身的時間戳。歷史 run 從未宣告 manifest 時，只要可核驗的產物與保存設定足以完成比較，仍可使用。已宣告的 manifest 若在核驗時遺失或失驗，會回報 `execution_manifest_invalid`。

成功比較時，只有兩側都選回測且都是經[核准研究證據](run_artifacts.md#research-evidence-records)核驗的測試範圍，`claim_scope` 才是 `verified_out_of_sample`，與所選統計模式無關。同一範圍與自身比較也可取得此標記，差值為零，樣本獨立性與資料洩漏仍須另行判斷。選用任一基準、直接執行或歷史 run 從未提供核准研究證據時，可在其餘條件成立時比較，資格為 `in_sample_or_unknown`。已宣告的研究證據若缺少 run 副本或登錄，或未通過核驗，會回報 `research_evidence_invalid`。[run_identity](../src/tradingdev/app/paired_sources.py) 計算回測與產品基準的 `source_hash`。回測側的雜湊識別所選範圍的快照，研究證據另行核驗。

比較回測或基準時，兩種統計模式都在載入時核對各來源。兩側載入成功後，若一側為產品基準、另一側為零成本基準，會先回報 `incompatible_definitions`。請改用同類基準，或將一側換成相容的回測。其餘回測與基準組合比對頻率，兩側均非零成本基準時另比對本金數值、年化期數及無風險利率。頻率缺少或無法辨識時回報 `frequency_unknown`。若回報 `frequency_mismatch`，請先檢查同一範圍內的頻率宣告是否衝突，再確認兩側頻率是否一致。兩種情況都在對齊前停止。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py) 按時長比對固定頻率（如 `24h` 與 `1d`），月頻按月份數及宣告後綴比對。解讀差值前，請另核對兩側的標的、持有期間、費用、滑價及期末處置。

歷史設定不套用現行預設。同側省略年化期數時可採該來源的其他保存紀錄，明示 `null` 卻與已知值並存時會失敗；比較兩側的年化期數時，省略與 `null` 同為未設定。比對利率時可兩側同缺；若只有一側缺少已知利率，即使另一側為零也不相容。明示 `null` 無效。回測以觀察檔、產品基準以自身的 `init_cash` 決定本金；其他已知的保存本金必須一致，不能用來補值。比對本金時僅一側缺值不相容，兩側有保存報酬時可同缺。保存的年化期數與利率須各自符合 [BacktestConfig](../src/tradingdev/domain/backtest/schemas.py) 的數值限制，即使兩側的值相同或另一側是零成本基準。[回測 source_settings 與產品基準 benchmark_settings](../src/tradingdev/app/paired_sources.py)

有保存報酬時直接採用並保留空值。整條報酬未保存時，才以初始本金與前一筆權益回推。回推在對齊前涵蓋整個所選範圍，須有正本金。末筆權益從正值降至零，可計入 −100% 的報酬。若零權益後還有下一筆，或範圍內任何一筆權益為負，即使在共同期間之外也會拒絕該來源。明示的權益空值會使當期與下一期缺報酬。若整根棒缺失，下一筆可能跨越多期，因此兩側 UTC 終點相同，報酬起點仍可能不同。

若無法回推報酬，可另選範圍。若要比較兩個不同回測範圍的策略淨損益，請用 [RunService.compare_runs](performance_artifacts.md#performance-scopes-and-provenance)。若要查產品基準的貨幣損益，請先確認它採實際本金，再查[基準保存的金額](#比較基準)。

## 比較基準

回測側請省略 `benchmark_mode`，只有零成本基準才指定 `price_artifact_id`。回測與基準都不指定訊號的 `artifact_id` 或 `column`。這些未使用欄位可傳 `None`。

**保存的產品基準。** 傳入 `{"kind": "benchmark", "benchmark_mode": "product", "run_id": "run-a"}`，可加 `scope`。通過歷史核驗並選到有逐棒觀察的範圍後，該範圍若沒有基準紀錄會回報 `benchmark_unavailable`。若基準已記為不可用或未定義，`unavailable.reason` 會沿用保存的原因代碼，`unavailable.detail` 只說明基準不可用。

[run_identity](../src/tradingdev/app/paired_sources.py) 以 run 身分、所選範圍的績效、觀察、參數與該基準等資料計算來源雜湊。其他範圍與整份檔案的完整性須另行核驗。`run_id`、`scope` 與 `mode` 指向所屬回測，`dataset_id` 只取自基準，可能為 `None`。費率、本金、頻率及年化設定也取自基準自身的紀錄，不從回測補值。

解讀金額前，請另核對兩側的 `capital_basis`、幣別、期間和成本。服務比對本金數值，相同的 `1.0` 可能分別代表規範化單位本金與帳戶本金。volume run 的規範化基準可用來比較逐期報酬，無法代表貨幣損失。

要查基準診斷或淨損益，請用同一工作區的 [TradeHistoryService(workspace=workspace)](../src/tradingdev/app/trade_history_service.py) 實例呼叫 `load_run(run_id)`，將核驗成功的結果記為 `loaded`。以選擇器指定的範圍作為 `scope_id`，省略或傳 `None` 時改用 `loaded.performance.default_scope`。從 `loaded.performance.benchmarks` 查找該鍵。

服務依 A、B 順序載入，遇到第一個錯誤就停止。若回覆未指出哪一側失敗，請按上述方式逐一查核各產品基準的 run 與實際選取的範圍，查看基準的 `status`、`reason` 及可能保存的 `detail`。

只有基準可用且 `capital_basis` 為 `run_init_cash` 時，才將其 `values` 中保存的 `total_pnl` 解讀為貨幣損益。缺項或空值都不能當作零。

產品基準的逐期報酬適用上面的保存／回推規則。回推時先按 UTC 時序排列基準權益，首期用基準初始本金；缺本金回報 `benchmark_unavailable`。部分覆蓋的基準仍可和回測或產品基準比較共同有效的逐期值。若要查全期差值，請另核對[保存的基準覆蓋與本金口徑](performance_artifacts.md#benchmarks)，以及[績效報告中 `benchmark` 對照表的金額與差值顯示條件](reports.md#composable-offline-reports)。

核驗整份 `observations.json` 後，載入產品基準時另查 `performance.json` 中所選基準自己的時間戳。這些時間戳須為[固定 ISO 日期或時間](../src/tradingdev/domain/performance/artifacts.py)（`observation_time_index`），不能使用 `today` 等相對日期。無法依此規則解析時回報 `timestamps_unavailable`。若兩側都已載入且通過相容性檢查，重複的 UTC 時刻會在對齊時導致 `comparison_error`。請檢查所選基準的時間戳，或改選其他基準。零成本基準另依[登錄價格的日期規則](run_artifacts.md#performance-scopes-and-provenance)處理。

配對成功表示已核驗保存資料，並按 UTC 時刻的交集計算。配對服務不會重算基準的覆蓋率，也不會逐筆核對基準時間戳是否屬於該回測範圍或落在核准日期內。要確認涵蓋期間，請另比對基準、該範圍的觀察與核准的日期。

**另選零成本價格。** 傳入 `{"kind": "benchmark", "benchmark_mode": "zero_cost", "run_id": "run-a", "price_artifact_id": "prices"}`。服務核驗指定 run 後，用整份價格檔計算日報酬，費率與滑價皆為零。run 或分折的起訖日不會裁切價格，首筆配對報酬可能用到配對期間之前的價格。

用 [ArtifactService.list_artifacts_page](../src/tradingdev/app/artifact_service.py) 依 `artifact_type="raw_price_series"` 找價格。若回報 `zero_cost_prices_unavailable`，請核對[登錄、檔案格式與版本](run_artifacts.md#performance-scopes-and-provenance)。

[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py) 以每個 UTC 日的最後一筆價格計算報酬，首日從第一筆價格起算。缺日不補價，下一筆報酬的分母是前一個有觀察日的收盤價。即使兩側日期相同，持有期間仍可能不同。

零成本基準以當日 UTC 午夜標記報酬，可與另一零成本基準或日頻回測配對。回測保留原時間戳，若日頻回測每天只在 UTC 09:30 有觀察，配對會回報 `no_common_timestamps`。即使兩側都標為午夜，基準採用的當日最後一筆價格也可能在數小時後才出現。配對成功無法證明兩側同時估值，或回測當時已能取得該價格。

同次比較中相同價格 ID 共用已核驗的版本。兩側載入成功後，即使後續無法配對，零成本來源仍以 `artifact_id` 和原檔位元組的 SHA-256（`source_hash`）識別。原始回覆省略這一側的 `run_id` 與 `scope`，用回覆模型解析時兩者預設為 `None`。請保留選擇器以追查核驗過的 run。價格雜湊只識別檔案，行情來源、標的、日期及其與 run 的關係須另查行情證據。

產品基準的 `benchmark_costs` 是含費率與滑價的 JSON 字串。欄位值為 `null` 表示該成本未記錄，即使配對成功，仍須另查成本口徑。零成本基準使用純文字 `fees=0,slippage=0`。兩者的身分與成本編碼見 [load_benchmark_source 與 _zero_cost_source](../src/tradingdev/app/paired_benchmarks.py)。

## 比較已保存的 ML 訊號

請讓 [MCP 主機](#透過-mcp-比較)或下列 Python 範例存取兩份完整產物。執行範例前先確認[工作區與服務初始化](#工作區與服務初始化)的路徑與權限。選擇兩份除頂層 `candidate` 之外評估設定相同的產物。下例輸入存放兩份產物的工作區絕對路徑與各自的 ID，比較共同有效觀察上的平均 Pearson IC（A 減 B）。

```python
from pathlib import Path

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.paired_comparison_service import PairedComparisonService

workspace = WorkspacePaths(Path(input("工作區路徑：").strip()))
artifact_a = input("評估 A 的 series_artifact_id：").strip()
artifact_b = input("評估 B 的 series_artifact_id：").strip()
service = PairedComparisonService(workspace)
result = service.compare(
    {"kind": "signal", "artifact_id": artifact_a, "column": "pearson_ic"},
    {"kind": "signal", "artifact_id": artifact_b, "column": "pearson_ic"},
    mode="descriptive",
)
if result["status"] == "available":
    interval = result["result"]
    print(interval["estimate"], interval["lower"], interval["upper"])
else:
    problem = result["unavailable"]
    print(problem["reason"], problem["detail"], problem["next_step"])
```

訊號不選 run 或 scope。請保留當次以 `record=True` 成功保存評估時回傳的 `series_artifact_id`，直接用作上述 Python 選擇器的 `artifact_id`。這個 ID 來自當時 [`MLService`](../src/tradingdev/app/ml_service.py) 的 `evaluate_prediction`、`evaluate_rule` 或 `evaluate_signal` 回覆。若當時透過 MCP 錄製，也可用該次 `evaluate_signal` 回覆的非空 `series_artifact_id`。請用下述 `store.load(artifact_id)` 核驗原件。再次呼叫評估方法會重新計算，要求錄製還可能更新排名引用。

同一候選重新評估後，排名可能已指向新版本。只有 `entry_id` 時，請先區分要查目前排名還是當次評估。標準分折預測無法用於本例，另見[查閱標準分折預測](#查閱標準分折預測)。

要查找或核驗版本，請從 [`tradingdev.adapters.storage.evaluation_series`](../src/tradingdev/adapters/storage/evaluation_series.py) 匯入 `EvaluationSeriesStore`，沿用上例的 `workspace` 建立 `store = EvaluationSeriesStore(workspace.ml_evaluation_series)`。

- 已知 ID 時，直接呼叫 `store.load(artifact_id)` 核驗該版本。找不到產物目錄時會引發 `FileNotFoundError`，副本不完整或雜湊不符時會引發 `ValueError`。若由 `service.compare()` 載入訊號，這些錯誤會轉成 `series_unavailable`。請按 `detail` 和 `next_step` [核驗訊號來源與所選欄位](#核驗與復原訊號來源)。
- 要從 `entry_id` 查目前版本，請使用存有該排名的工作區。若只還原兩份序列，請直接用原評估的 `series_artifact_id` 呼叫 `store.load(artifact_id)`，或用下述 `store.page()` 查找副本。若篩選後沒有任何評估紀錄，`rank_signal_candidates` 會引發 `ValueError`。此方法不能按 `entry_id` 篩選。
- 在存有排名的工作區，從 `tradingdev.app.ml_service` 匯入 `MLService`，建立 `ml = MLService(workspace=workspace)`。此查詢入口初始化時須能建立缺少的工作區和特徵快取目錄。例如用 `ml.rank_signal_candidates("ic_mean", offset=0)` 查第一頁。這個 Python 方法直接使用訊號指標名稱。遇到評估條件不一致時，請縮小範圍，或僅為查找 ID 設 `allow_mixed=True`，不可將混合排名解讀為受控比較。在 `ranked` 與 `skipped` 比對 `entry_id`，取該列非空的 `series_artifact_id`。將共用的 `next_offset` 傳給下次呼叫的 `offset`，直到 `next_offset` 為 `None`。若無法從排名取得目標的非空 ID，可用 `store.page(kind="signal_evaluation", entry_id=entry_id)` 找可能的版本，依下述方式續讀和核驗。排名會變動，查詢期間若有更新請從頭查起。若排名因[原資料集核驗](ml_research.md#method-families)失敗而無法讀取，放寬排名條件也無法略過必要核驗，請改查當次紀錄。
- 要查回先前配對的兩份訊號，請用當次比較回覆中 `sources` 兩側的 `artifact_id` 分別呼叫 `store.load(artifact_id)`。要指定某次錄製，請用原評估回覆的 `series_artifact_id`，或能獨立連結該次錄製與產物 ID 的紀錄。同一 `entry_id` 可重複錄製。配對只核驗所選產物，沒有核對排名列。若要查報告引用的版本，可用已核驗報告中的非空序列 ID 載入仍保存的產物。若另指定某次錄製，僅憑目前排名或報告引用無法[確認該次錄製與產物的關係](ml_research.md#saved-pointwise-evaluation-series)。
- 要找可能的版本，請依[逐點序列的探索與讀取契約](ml_research.md#saved-pointwise-evaluation-series)呼叫 `store.page()`。從 `offset=0` 開始，將每頁非空的 `next_offset` 用作下一頁的 `offset`。每次查詢都會重建清單，錄製或清理可能讓項目重複或漏列。清單變動時請從頭核對，無法確認完整時請註明。其他產物的 manifest 損壞也可能使清單讀取失敗。此時若有原評估回覆的 ID，請直接用 `store.load(artifact_id)` 核驗該版本。若沒有獨立證據可定位，請將歷史版本標為未確認。可從 `items` 逐一比對 `entry_id`、`dataset_id` 或 `evaluation_id`。評估回覆與排名列都不含序列的 `created_at`，只有另行保留過建立時間才可比對。
- 清單只供查找。請用 `store.load(artifact_id)` 逐一核驗，再對照當次紀錄。即使候選、資料集、評估 ID、設定與訊號指紋相同，重複錄製仍可能產生不同版本。若無當次產物 ID 或其他足以辨識該次錄製的證據，請將歷史版本標為未確認。即使只剩一筆，也可能是舊版或[序列已發布但排名更新失敗](ml_research.md#saved-pointwise-evaluation-series)的新版本。這類未登錄的合格產物仍可明確選用。

服務先載入 A，再獨立載入 B，即使 ID 相同也會讀取兩次。若兩次讀取之間清除了 B 所需的產物，第二次載入就會失敗。若 ID 不同且只清除了 A，服務可繼續使用已載入的 A。配對成功無法保證日後仍可查回兩份產物。比較不會加上清理保護，需要保留時請在清理前依[保護方式](#核驗與復原訊號來源)分別處理。

探索或查閱列時的分頁大小、回覆中內嵌來源身分的上限，都不會限制比較的讀取量。即使共同期間很短，也請為完整來源預留記憶體。

將兩個 `{"kind": "signal", "artifact_id": artifact_id, "column": "pearson_ic"}` 選擇器傳給 `service.compare`。兩側須同選 `pearson_ic`、`spearman_ic` 或 `realized_return`，且該欄已保存為整數或浮點數。標準錄製保存的是 [signal_metrics_with_series](../src/tradingdev/domain/ml/evaluation/metrics.py) 彙總計分所用的滾動 IC。滾動 IC 以視窗末列的 UTC `timestamp` 配對。IC 暖機期間，兩側同時刻的有限 `realized_return` 仍可配對。逐點產物沒有記錄實際做出預測或決策的時刻。

在標準資料集上的標準訊號評估中，`window` 計算保留下來的評估列數，`horizon` 則按[篩選特徵與標籤前的來源 K 棒](ml_research.md#immutable-datasets)計數。即使保存列等距，也不能推定視窗涵蓋同樣數量的連續原始 K 棒。計算 IC 至少要等到視窗末列的 `label_end` 所指 K 棒有收盤價。若行情以開盤時間標記 K 棒，該時間戳會早於收盤價可得的時間。

請查看 `store.load(artifact_id).frame.dtypes` 中所選欄位的原始型別。即使布林值可轉成數字，選取布林欄位仍會回報 `series_unavailable`。若自建浮點欄位含正負無窮值，且產物通過核驗並能對齊，配對會排除所選欄位的非有限值。其餘有效配對達到[樣本門檻](#選擇模式與解讀結果)時，仍可作描述比較。

`realized_return` 在混配診斷中標為 `saved_forward_market_return`。標準資料集上的[標準訊號評估](ml_research.md#recorded-signal-evaluations)保存的成本前市場報酬從起點列收盤價算至前瞻終點列收盤價。配對直接採用保存值，不按訊號篩選交易、套用部位或另扣交易成本。`cost_basis` 表示預期口徑，核驗產物無法確認原值是否已扣成本。

解讀報酬或 IC 前，請核對標的、報酬的起訖時間與成本口徑。標準資料集上的標準訊號錄製用起點 K 棒的 UTC 時間戳標示該列，未必是收盤時刻。逐點產物不另存這類[標籤區間](ml_research.md#immutable-datasets)。原始終點在刪除不完整資料列前決定，請勿從保存序列往後數列推算。

若有該標準評估的原資料集，請用 `bundle = store.load(artifact_id)` 取得評估，再從 [`tradingdev.adapters.storage.ml_datasets`](../src/tradingdev/adapters/storage/ml_datasets.py) 匯入 `MLDatasetStore`。在資料集所在的工作區建立 `data_workspace = WorkspacePaths(Path(input("原資料集工作區路徑：").strip()))`，可與存放序列副本的 `workspace` 不同。呼叫 `frame, info = MLDatasetStore(data_workspace.ml_datasets).load(bundle.manifest.dataset_id)`，確認 `info["content_hash"]` 與 `bundle.manifest.dataset_hash` 相同。按逐點產物的 `source_row` 取 `frame.iloc[source_row]`，先確認兩列的 `timestamp` 對應同一 UTC 時刻，並比對逐點列的 `realized_return` 和資料集該列的 `forward_return`。一致後再用 `label_start`、`label_end` 與行情標時方式核對報酬期間。前瞻終點的收盤時間只是計算標準滾動 IC 的時間下限。要判斷當時能否算出 IC，還須另行查證視窗內每筆預測及計算報酬所用版本的行情何時可得。行情指紋只能用來比對版本，無法證明該版本當時已可取得。自行提供的陣列沒有這項時間證據，最終模型也可能使用了後來的資料。舊資料集可能缺少起點。缺證或比對不符時，即使能配對，也請將列的對應或無法確認的區間標為未核驗。

配對使用保存的 `timestamp`，不核驗資料列與原資料集的對應。若使用自建資料集或自建產物（含分折），請先依產生端的紀錄核對列號對應、時間戳含義與標籤區間，再判讀報酬或 IC 的可取得時點。缺少原資料集或必要紀錄時，無法確認的時間與列號對應應註明未核驗。

若某一種 IC 全部缺值，儲存後可能讀成非數值欄。即使整份產物核驗成功，選擇該欄也會在對齊前回報 `series_unavailable`，重新載入相同產物無法補回數值。請改選兩側都有的另一個合格欄位，或改用其他評估。若兩欄皆為數值型別且已對齊，雖有共同時刻卻沒有任何一對有限值，才會回報 `no_valid_observations`。

在共同時刻遇到缺值時，配對回覆依各側所選欄位在完整序列中的位置分類。首筆有限值之前的缺值列為暖機，之後的缺值列為缺口。整側沒有有限值時列為 `empty_series`。

上述分類只反映所選欄位的有限值及位置。載入成功後，可查閱 `store.load(artifact_id).frame` 中各項 IC 的缺值原因。`signal_evaluation` 須通過[整份逐點序列的核驗](ml_research.md#saved-pointwise-evaluation-series)。若缺少任一項 IC 的原因欄，即使只選 `realized_return`，也會回報 `series_unavailable`。若原件就缺欄，請改選另一份已核驗的評估。

### 核對訊號設定與時間

自建產物的來源身分必須能編碼成 UTF-8，包含 `settings.candidate` 內的文字。若產物通過核驗，但配對在編碼來源身分時回報 `comparison_error`，請向產生端取得修正後的完整產物，改用新的 ID。

兩側載入成功後，比對評估設定時會排除整個 `settings.candidate`，這個頂層鍵是否存在、內容與結構都不影響設定比對。其餘保存的評估設定都須相同，包含整數 `horizon`（至少 1）及 `window`（至少 2）。若模型種類或參數也存於 `candidate` 外，仍須比對。

遇到 `incompatible_definitions` 時，請核對所選欄位及兩份 manifest 的 `settings`。[incompatible_signal_settings](../src/tradingdev/app/paired_signal_sources.py) 將解碼後的其餘設定按鍵名排序，再編碼成 JSON 比對。型別、值與浮點零的正負號都須相同。浮點捨入可能掩蓋原始小數的差異。若差異會影響解讀，請另核對兩份原始 `manifest.json` 的設定，證據不足時保留此限制。

標準訊號評估保存含完整日期的 ISO UTC 時間戳。自行建立產物時，請先按實際來源時區解讀時間，再轉為 UTC，並保留原始精度。`signal_evaluation` 的保存序列核驗與兩類產物的配對都以 UTC 解讀時間，同一欄可混用整秒與含小數秒的 ISO 時間戳。自建分折序列在儲存核驗時檢查來源列座標是否重複，時間戳仍可能在配對載入或核對頻率時才被拒絕。未標示時區的時間會視為 UTC，直接填入本地時間可能配到錯誤時刻。請保存固定的絕對時間戳。即使檔案雜湊相同，`now` 等相對時間在同一天重讀也可能得到不同時刻。

核驗不強制使用上述格式。配對會逐列推斷格式。若舊版自建序列含有日、月順序不明的日期，即使產物 ID 未變，解析結果也可能與先前按整欄推斷時不同，改變交集或導致頻率核驗失敗。符合 MCP 列格式時，`get_evaluation_series_page` 分頁回傳保存的時間戳，無法直接取得配對解析後的完整 UTC 時間軸。整數時間戳即使能配對，也可能因列格式要求字串而無法分頁讀取。

遇到日期歧義、`frequency_unknown` 或無法讀取時間戳時，請工作區管理者先用 `bundle = store.load(artifact_id)` 核驗該側原件。以 pandas 匯入名 `pd`，依 [`load_signal_source`](../src/tradingdev/app/paired_signal_sources.py) 使用 `pd.to_datetime(bundle.frame["timestamp"], utc=True, format="mixed")`，按原列序逐列核對 UTC 時刻、相鄰間距與產生端原意。若載入失敗，先依下文查核來源。整數時間戳會按奈秒解讀，誤填秒數仍可能呈現等距。所選觀察值會轉成 `float64`，超出可精確表示範圍的整數可能變成同值，影響平均差與相關性。

`store.load` 核驗 `signal_evaluation` 時，若時間戳缺失（含轉換後為 `NaT`）、無法解析、重複或逆序，配對會先回報 `series_unavailable`。此時兩側身分都是占位值，請[核驗或復原原始訊號產物](#核驗與復原訊號來源)。

兩種模式都按各檔的原始列序檢查整條時間軸。解析後的 UTC 時刻必須唯一、嚴格遞增且等距。即使排序後會等距，對齊前也不會替來源重排。兩側都通過載入與同欄檢查後，任一側時間戳含缺值、重複、逆序或間距無從核實時回報 `frequency_unknown`。若能核實兩側間隔但兩者不相同，則回報 `frequency_mismatch`。間隔相同只代表觀察到的間距一致。若固定每隔一棒缺一棒，仍可能呈現等距。解讀差異前，請核對預期的 K 棒頻率、標的、標籤期間、[資料集版本與原始行情](ml_research.md#immutable-datasets)。不同資料集或行情來源仍可能配對。

`result.correlation` 是兩側配對值之間的 Pearson 相關係數。即使選擇 `spearman_ic`，這裡計算的仍是兩條滾動 IC 序列之間的 Pearson 相關。任一側為常數時，此值為 `None`。

配對採用所有共同有效列，沒有按模擬交易的 `horizon` 間隔抽取起點列。即使 UTC 格點完整，相鄰的多棒前瞻報酬仍可能涵蓋重疊期間，滾動 IC 也可能共用輸入觀察。解讀區間與 p 值時要考慮這些相依性。

### 核驗與復原訊號來源

artifact ID 綁定 manifest，`source_hash` 是經核驗的 Parquet 原始位元組雜湊。比較只核驗這份逐點產物，沿用其中記錄的資料集、候選及訓練關係。`training_status` 和 `holdout_relationship` 是 manifest 記載的聲明。配對不會核對它們與 `producer_source`、訓練及評估資料集 ID 是否一致。自建產物請另查產生端的紀錄。即使模型、資料集或排名紀錄已移除，只要產物仍可核驗且其餘條件成立，仍可比較。成功不代表已獨立查證原始行情或訓練來源。

遇到缺檔、雜湊不符或 `producer_source` 缺失、型別不是字串等預期讀取錯誤，兩種模式都回報 `series_unavailable`。[load_signal_source](../src/tradingdev/app/paired_signal_sources.py) 建立儲存介面或載入時遇到 `OSError` 或 `RecursionError` 時也會回報同一原因。請依 `detail` 核對路徑、權限或原始 manifest。已知有效的 ID 時，可用 `store.path_for(artifact_id)` 找到預期目錄，再用 `store.load(artifact_id)` 分別核驗兩份產物並檢查所選欄位。路徑本身無法證明檔案存在。若 ID 格式有誤，`path_for` 會引發 `ValueError`，請核對原評估回覆。副本受損或原件缺欄時，請按[逐點序列復原說明](ml_research.md#saved-pointwise-evaluation-series)處理。

若要在另一個工作區復原訊號比較，請在能初始化服務的工作區依[相同目錄結構](ml_research.md#saved-pointwise-evaluation-series)放入兩份完整的產物目錄，保留各自的 ID，實際複製原始 `manifest.json` 與 `series.parquet`。請確認產物目錄和兩個檔案解析後的路徑都在目的工作區內。連結到原工作區的檔案可能通過 ID 與雜湊核驗，原件移除後卻無法再讀。匯出的 JSON 資料無法替代原始檔案。即使列值相同，重新編碼的 Parquet 位元組也可能不同，導致雜湊核驗失敗。復原後請在目的工作區重新建立 `EvaluationSeriesStore`，再用新實例的 `load` 分別核驗，避免檔案簽章未變時沿用[先前的快照](ml_research.md#saved-pointwise-evaluation-series)。這項比較不查詢原工作區的排名或 run 登錄。

單獨複製產物目錄不會帶入原工作區的排名引用與保護標記，復原的副本仍可能被清理。若要長期保留，請先確認[永久保護的限制](ml_research.md#saved-pointwise-evaluation-series)，再於目的工作區對兩個 ID 分別呼叫 `store.protect(artifact_id)`。

若其他條件均符合，任一側的 `producer_source` 為空字串或 `unknown` 時仍可描述比較，推論則回報 `source_qualification_unknown`。請改選有明確來源標記的訊號。這項檢查只比對已保存的字串，其他字串（含 `caller_array`）都可通過。通過不代表來源已獨立查證，訓練狀態和資料集關係也無法證明樣本外資格。成功的訊號比較一律為 `in_sample_or_unknown`。

兩側載入成功後，若某側已核驗的完整訊號來源身分超過 `MAX_INLINE_SIGNAL_SOURCE_BYTES`，回覆以 [SignalSourceReference](../src/tradingdev/app/contracts/paired_comparison.py) 代替，標示 `metadata_status="referenced"`、artifact ID 與欄名。若原始 producer 標記超過同份契約的 `MAX_INLINE_PRODUCER_TAG_BYTES`，引用中的標記會顯示為 `None`。`producer_tag_allows_inference` 只反映原始標記能否通過上述檢查。比較仍使用完整來源。

已[出版](#出版閱讀與復原)時，可從任一核驗過的檔案查閱當次完整來源身分。要重新核驗來源或查閱配對以外的資料，請保留原始產物。比較不會替產物加上清理保護，單存回覆無法復原已刪除的來源。

MCP 取得大型來源引用時，可呼叫 `get_evaluation_series_page`，指定該側 `artifact_id`，用 `manifest_row_count` 作為 `offset` 並設 `limit=1`，在空資料頁讀取完整 `manifest`。分頁不會縮小 `manifest`。若內容太大或無法取得，請工作區管理者直接查閱 `bundle.manifest`。自建分折的額外欄位可能使 MCP 逐列查詢回報 `series_unavailable`，核對分折界線仍須查閱原始資料列。

在此次比較所用的工作區，依該側 `next_step` 取得 `bundle = store.load(artifact_id)`，從 `bundle.manifest` 查完整設定與 producer 標記。自建分折的 `fold_range` 取自資料列，精簡引用和 `manifest` 都不提供這組界線。要核對[分折界線](#分折產物的配對契約)，請查看 `bundle.frame`。各欄都能轉成 JSON 資料列時，可用 `store.rows_page(artifact_id, offset=...)` 沿 `next_offset` 續讀。若自建欄位無法轉換，請直接查閱 `bundle.frame`。

### 查閱標準分折預測

標準分折預測的 [build_bundle](../src/tradingdev/domain/ml/evaluation/series.py) 只接受 `FOLD_COLUMNS`，其中的 `forward_return` 不能代替 `realized_return`，也沒有可選的 IC 欄。請用 `store.rows_page(artifact_id, offset=0)` 沿 `next_offset` 續讀，或在[匯出上限](ml_research.md#saved-pointwise-evaluation-series)內用 `store.export(artifact_id)` 查看[原始分折預測](ml_research.md#fold-prediction-series)。

自建產物請先核對[分折產物的配對契約](#分折產物的配對契約)。

## 選擇模式與解讀結果

兩側在同一 UTC 時刻都有有限觀察值才配對，缺棒與缺值均不補。兩種模式都用相同的區塊索引重抽兩側的有效配對。當 `status="available"` 時，`result.estimate_a` 與 `result.estimate_b` 是兩側在同一批有效配對上的平均值，`result.estimate` 是 A 減 B。若 `result.estimate=0.01`，以小數表示的簡單報酬代表 A 的平均報酬高一個百分點，IC 則代表平均係數高 0.01。配對不換算單位，自建產物請先核對兩側的單位與定義，再以原單位解讀差值。`lower` 與 `upper` 為該差值的區間，均未年化。最低有效配對數見 [MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py)。

有效配對數只反映輸入。即使樣本足夠，極端值仍可能使平均數或平均差溢位，回報 `undefined_statistic`。若點估計有限，但沒有任何有限的重抽差值，則回報 `no_valid_resample`。只用有限的重抽差值計算區間與 p 值。確認 `status="available"` 後，請比較 `result.valid_reps` 與 `result.reps`。僅一次有效時區間會縮成單點。尾端插值與重抽次數的限制見 [difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)。

- 預設 `descriptive` 的區間與 p 值供描述，抽樣可將缺口兩端視為相鄰。推論只支援 UTC 日頻或小時格點。兩側保存的頻率都為四小時的回測或產品基準，以及兩條等距的四小時訊號，在各自符合其餘條件且共同有效樣本足夠時，都可作描述比較。此時 `alignment.cadence="unsupported"` 表示略過格點稽核，推論回報 `cadence_gap_unsupported`。
- 要求推論時，在上述 `service.compare` 呼叫傳入 `mode="inferential"`。格點從兩側第一個共同的 UTC 時刻起，每日或每小時一個，直到最後一個共同時刻。少了格點或多了離格的共同時刻都會失格。例如兩條每小時都在第 30 分鐘取樣的訊號可以符合格點要求。零成本基準另有 UTC 午夜的標時規則。只出現在單側的時刻列入排除明細。暖機按各側完整序列判定；該側首次出現有限值後，共同時刻再出現該側缺值就無法推論。p 值從百分位區間反推，解讀依賴區塊與平穩性假設，未校正多重比較。

日頻或小時序列至少有兩個共同時刻才會稽核格點；格點涵蓋整段，記憶體用量隨跨距增加。長序列可指定 `block_size` 省去逐筆留一估算。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

## 處理不可用的結果

讀取前，[SeriesSelection](../src/tradingdev/app/contracts/paired_comparison.py) 會以 `ValidationError` 拒絕缺少必要欄位、無法解析的欄位值或欄位組合不合法的選擇器。重抽參數的預設值與限制見 [PairedComparisonService.compare 與 _validate_options](../src/tradingdev/app/paired_comparison_service.py)，無效選項會引發 `PairedComparisonError`。回測與產品基準的範圍名稱則在載入 run 後查詢，找不到時回報 `unknown_history_scope`。預期的資料問題仍回傳 `success=true`。以 `status` 判斷是否有估計值；若為 `unavailable`，`qualification.both_snapshots_verified` 一律為假，來源也可能已通過核驗。請依 `unavailable.reason`、`detail` 與 `next_step` 判斷原因。

服務先按 A、B 順序載入，兩側成功後才檢查能否配對。因此訊號與基準混配時，可能先看到保存的基準失敗原因。即使代碼為 `series_unavailable` 或 `source_qualification_unknown`，也請先查看 `detail` 與 `next_step`。若指出產品基準不可用，請[核對該基準的保存紀錄](#比較基準)。兩側都載入成功後，若訊號搭配回測或基準，或兩份訊號選了不同欄位，會在比對頻率與設定前回報 `incompatible_definitions`。請改選兩份訊號的相同欄位。

若發生未預期的例外，例如解碼器拋出一般的 `RuntimeError`，例外可能直接傳給 Python 呼叫端，沒有結果字典可讀。訊號讀取及回覆的例外處理見 [load_signal_source](../src/tradingdev/app/paired_signal_sources.py) 與 [PairedComparisonService.compare](../src/tradingdev/app/paired_comparison_service.py)。

若一側載入失敗，`compare()` 的原始回覆中兩側 `source_hash` 都是 `unavailable`。請依 [`_placeholder`](../src/tradingdev/app/paired_comparison_service.py) 保留的請求值重新查證。訊號用 `artifact_id` 和 `column` 定位，沒有 `run_id` 或 `scope`。回測和基準保留 `run_id`、`scope`，`artifact_id` 在零成本側為請求的價格 ID，其餘為 `None`。這些占位值無法證明已核驗來源，長 ID 也可能使回覆超過已核驗訊號身分的內嵌上限。

若觀察檔失驗且 `detail` 提供 artifact ID 與 SHA-256，可用同一工作區的 [ArtifactService.get_artifact](../src/tradingdev/app/artifact_service.py) 查閱原文以診斷問題。從第一頁起，每頁都傳入該 ID、`include_content=True`，並以診斷中的雜湊作為 `expected_sha256`。將 `content_page.next_offset` 傳給下一頁的 `offset`，直到它為 `None`。[讀取產物文字](run_artifacts.md#reading-artifact-text)

對齊前停止時，`alignment.original_lengths`、`overlap`、`valid_observations`、`valid_mask_count`、`missing_timestamps_count` 和 `excluded_counts` 均為 `null`，明細為空。舊版曾以零和空集合占位，讀取舊結果時須一併查看 `detail`。對齊後，`overlap` 與 `common_period` 涵蓋所有共同時刻，包括缺值；`valid_observations` 是雙側皆有有限值的配對數；即使大於零，也要 `status` 為 `available` 才有估計值。`excluded_counts` 按原因及側別計數，同一時刻可能在兩側各計一次。明細限量，略過格點稽核時，零缺格數也不能證明格點完整。[PairedComparisonResponse、AlignmentRecord 與明細上限](../src/tradingdev/app/contracts/paired_comparison.py)

## Python 選擇器與回覆驗證

交換選擇器時，請先確認接收端支援所選來源與欄位，再用 `SeriesSelection` 實例的 `model_dump(exclude_none=True)` 省略空值。請保留已指定的 `scope` 等選項，以免選到預設範圍。預設 `model_dump()` 會保留空值鍵，尚未宣告訊號欄位的嚴格讀取端會拒收。

送出前可用 [SeriesSelection.model_validate](../src/tradingdev/app/contracts/paired_comparison.py) 驗證選擇器。要保留原始欄位，請直接保存 `compare()` 回傳的字典。讀取訊號比較時，請使用支援訊號的 `PairedComparisonResponse.model_validate`。若來源只含引用，請用 `artifact_id` [核驗完整訊號產物](#核驗與復原訊號來源)。

與其他程式交換結果時，請先核對[配對契約的驗證與版本說明](../src/tradingdev/app/contracts/paired_comparison.py)。
`schema_version` 仍為 1。若讀取端要求對齊計數非空或預期以零占位，請更新 `AlignmentRecord` 的讀取邏輯。
MCP 用戶端可從 `compare_saved_series` 或 `compare_signal_series` 的 `outputSchema` 核對欄位。比較對齊計數前先判斷是否為
`null`，避免將尚未計算的交集當成零。原始回覆即使未出版也含 `artifact` 與 `html_artifact`，
值均為 `None`。未宣告這兩欄的嚴格讀取端會拒收。兩側皆選回測而載入失敗時，舊讀取端也可能
拒收來源占位中的 `artifact_id=None`。重新匯出還可能增加其他欄位，版本號相同也不保證能讀取。

## 分折產物的配對契約

MCP 與 Python 使用相同的配對條件。若已有自建的 `fold_validation` 產物，請先核對是否保存了兩側選用的數值欄，並確認符合[訊號設定比對條件](#核對訊號設定與時間)。標準 [train_model 分折設定](../src/tradingdev/app/ml_training.py) 中的 `label_horizon` 無法代替 `horizon`，也沒有 `window`。若保留頂層 `model_kind` 及 `parameters`，這些值也須相同。

兩側都用 `kind="signal"` 選取時，只要符合配對條件，自建的分折產物也能與一般訊號評估配對。內嵌身分的 `kind` 只代表選擇器種類。解讀差值前，請從兩側的 `store.load(artifact_id).manifest.kind` 確認產物種類，另核對所選欄位的計算口徑。

對自建的 `fold_validation`，即使產物通過核驗且有可選的數值欄，仍須確認 `timestamp` 存在且整欄可解析為固定的 UTC 時刻。缺欄或解析拋出 `ValueError` 時回報 `comparison_error`。若缺值轉成 `NaT` 而兩側其餘載入及同欄檢查均成功，頻率檢查會回報 `frequency_unknown`。

請用 `store.load(artifact_id)` 核驗原件及復原的副本，從回傳的 `frame` 查閱資料列。請確認自建分折在所選欄位以缺值表示不可用的觀察。配對不檢查分折的額外可用性標記，有限的占位數仍會被當作有效值。

內嵌身分中的 [`fold_range`](../src/tradingdev/app/paired_signal_sources.py) 只取首列的訓練與評估界線。若 `train_start`、`train_end`、`eval_start`、`eval_end` 四欄齊全，請確認首列各欄都是單一值或空值。即使選擇 IC，含多個值的陣列也可能在對齊前導致 `comparison_error`。缺少任一界線欄時，`fold_range` 為 `None`。請查閱完整資料列來確認各折期間。

## 出版、閱讀與復原

在同次 `compare(..., save_artifact=True)` 呼叫中可要求保存成功的比較。回覆的 `artifact`（Markdown）與 `html_artifact`（HTML）各有 ID、媒體類型及完整 SHA-256；比較不可用時不出版。兩檔記錄相同的完整來源、統計、共同時間戳的有效遮罩、排除明細、缺日期，以及實際送入統計的每列 UTC、A、B 與差額。單列差額溢位時保留 A、B，差額為空值。檔內的 `sources` 與 `audit` 是完整明細，兩個檔案引用仍為 `null`。請保留成功回覆中的 ID 與雜湊。

啟用 JavaScript 後，離線 HTML 可依 UTC 日期篩選、排序、翻頁及下載 JSON。匯出一律保留 `audit.paired_observations` 的全部列、順序與數值。停用腳本仍可展開完整證據。分頁只限制顯示或單次回傳量，出版需在記憶體建立雙檔，互動表格也會載入全部有效觀察。交付前用各檔的出版雜湊核對原始位元組及讀者可開啟的路徑。若原檔無法直接存取，用 MCP `get_artifact` 或 Python `ArtifactService.get_artifact` 從字元 offset 0 開始，每頁設 `include_content=true`（Python 用 `True`）並傳該檔 `expected_sha256`，依 `content_page.next_offset` 讀完，照原文寫入 UTF-8 後核對副本雜湊。只讀 metadata 無法核驗檔案。這兩類檔案沒有簽署下載網址。最終回覆須提供各份已核驗檔案可開啟的連結，並說明未能交付的檔案和失敗步驟。[產物讀取契約](run_artifacts.md#reading-artifact-text)

出版需要目錄與資料庫寫入權限，新檔還需要硬連結。若捕捉到 `compare()` 拋出的 `PairedComparisonError`，且例外的 `code` 為 `artifact_publication_failed`，可用 `save_artifact=False` 取得統計。MCP 回報相同錯誤碼時，可將 `save_artifact` 設為 `false` 只取統計。檔案可能已分別寫入或登錄；用 MCP `list_artifacts` 或 Python `ArtifactService.list_artifacts_page` 分別查 `paired_comparison` 與 `paired_comparison_html`，省略 `run_id` 並循分頁找到各檔。核驗登錄雜湊後，對照兩側來源順序、設定、統計與完整稽核。檔案內容相符僅能確認同一分析，要指認特定呼叫須保留當次回覆。未登錄檔案請工作區管理者協助找回。重試會重新載入並計算。兩檔分別按[內容與登錄身分](../src/tradingdev/adapters/reporting/paired_publication.py)核對，相符可沿用，內容改變可能產生新 ID，衝突則失敗。
