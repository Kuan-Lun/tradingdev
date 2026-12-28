# 單一 run/scope 統計分析契約

[`StatisticsService.analyze`](../src/tradingdev/app/statistics_service.py) 用已核驗的原始觀察值分析單一保存結果。
MCP `analyze_run_statistics` 與 CLI `tradingdev-statistics` 共用這項服務。分析無須重跑策略或下載行情；
原始報告、引擎指標、排名及最佳化目標均保持原樣。要比較兩份已保存的逐期報酬，見[配對比較](paired_comparison.md)。
MCP 用戶端可從工具清單的 `analyze_run_statistics.outputSchema` 查到各結果區塊的欄位、可為 `null` 的值
及重要計算口徑；這些定義直接取自[回覆契約](../src/tradingdev/app/contracts/statistics.py)的型別，
開發者查同一份契約，不另維護欄位清單。
本文的分析欄位路徑從分析物件起算。先排除協定或工具錯誤，確認取得結構化回覆。
鎖定的 MCP SDK 將分析與應用層查詢錯誤包在 `structuredContent.result`。
從 `outputSchema.properties.result.anyOf` 依同一份 schema 的本機 `$ref` 解析各分支，
`success: true` 才讀取分析結果，失敗時依查詢錯誤分支處理。
方法選擇與證據邊界見[Sharpe 推論方法](statistics_bootstrap_methods.md)；
排名與報告結果的接線邊界，以及 `RankingService.rank_candidates`、`RunService.compare_runs` 的適用範圍見[整合開發者導覽](statistics_leaderboard_integration.md)。
兩份導覽不重複本契約的欄位與錯誤碼。

成功回覆與新存 Markdown 內的 JSON 沿用 `schema_version` 3。讀取舊檔時，依檔內版本解析欄位。
`algorithm_version` 從 `statistics-analysis-v3` 起，DSR 要求所選 trial 的觀察時刻落在執行 manifest
固定的訓練期內，且各 trial 的原始 UTC 時刻逐筆對齊。`statistics-analysis-v2` 的結果無法證明兩項都已核對。
同一 `source_hash` 標識相同的分析輸入，解讀結果時還須比對演算法版本。
指紋不含研究快照或其登錄雜湊，無法據此判定載入時是否核驗了
[已提交研究證據](run_artifacts.md#research-evidence-records)。
要確認目前的 DSR 資格，請對同一保存 run 與 scope 再執行 `analyze_run_statistics`，
保持 `save_artifact=false`。CLI 使用 `tradingdev-statistics --workspace <原工作區> --run-id <原 run ID> --scope <原勝出訓練 scope>`，
省略 `--save-artifact`。兩者都明示原勝出訓練範圍，避免使用預設的 `test`。既有分析檔保留原結論。
若讀取端仍依賴舊欄位 `n_trials` 或 `trial_scope_count`，請重新取得 MCP `outputSchema`。
版本 3 從 `inference.dsr.population` 查核搜尋母體與 `raw_attempted`，從 `inference.dsr.result`
查詢算入門檻的 `effective_trials`。

## 輸入與來源綁定

- [`TradeHistoryService.load_run` 與 `select_scope`](../src/tradingdev/app/trade_history_service.py)
  先依[績效產物契約](performance_artifacts.md#performance-scopes-and-provenance)驗證整份觀察檔，再選取分析範圍。
  任一範圍含相對日期時，統計分析無法載入該 run。省略 `scope` 時使用 run 的預設範圍，空字串按具名範圍查詢。
  彙總的 `test_summary` 缺少原始觀察值，會回報 `fold_summary_unsupported` 並列出可重試的範圍。
- 若同一範圍內混用帶時區與無時區的固定時間，研究期間仍可按 UTC 核驗。
  下列解析限制也適用於 DSR 逐一重算的訓練 trial，格點核驗通過仍可能無法計算摘要。
  Sharpe 推論先檢查計算設定與 K 棒間隔。若在這些步驟已判定不可用，會回報該步的原因，
  例如缺少年化係數的 `missing_annualization` 或 K 棒有缺口的 `observation_gap_unsupported`。
  描述摘要或 Sharpe 推論只有在該項計算進入 [`equity_series` 的時間解析器 `to_utc_index`](../src/tradingdev/domain/statistics/periods.py)，
  且解析器拒絕混用格式時，才會因時間格式回報 `invalid_equity`。
- `source_hash` 綁定 run、績效定義與選擇紀錄、所有保存的績效範圍（含彙總）與觀察值（含非選中的 trial），
  以及所選範圍的參數與執行設定。摘要、推論與分析檔共用此指紋。讀取時會核對檔案雜湊與
  run、manifest、scope 的關聯；從備份還原時，請先完成檔案與資料庫的還原再查詢。
- 分析沿用該次觀察值的本金、績效模式與凍結設定。缺少頻率或無風險利率時，相依結果不可用；
  若其他日報酬條件齊全，只缺年化設定，描述摘要仍可用，Sharpe 類結果回報 `missing_annualization`。
- signal 模式需要正且有限的本金。具備本金與年化設定時，`return_std_ddof` 須為整數 1，
  否則 `sharpe_ratio`、`return_information_ratio` 與相依推論回報 `unsupported_return_std_ddof`。
  volume 的累積損益沒有本金基準，報酬型統計回報 `not_applicable`。

## 計算語意

- 整段淨損益從原始本金起算（volume 為 0）；「首筆觀察後變化」是另一個欄位，
  兩者不可互換。初始成本或第一筆觀察前的虧損不得被丟棄。
- `closed_trades` 僅統計已平倉交易；`marked_trades` 包含留在期末的未平倉部位，
  並使用已保存的市值。分析不補造出場成交、手續費或滑價。
- 日／月損益以 UTC 分桶。第一個有觀測值的期間，以收盤權益減原始本金（volume 模式減 0）；
  後續期間減上一個有觀測值的收盤權益，缺期不填零。損益標準差使用 `ddof=0`。
  K 棒頻率粗於日頻或無法辨識時，日／月損益平均與標準差會附原因回傳 `null`。
- 通用的 `period_pnl` 與 `period_returns` 都從首筆觀測權益起算。保存結果的 Sharpe 從原始本金起算，
  採用日超額報酬、`ddof=1` 與執行時固定的年化及無風險利率。推論的序列入口是
  [`daily_excess_returns`](../src/tradingdev/domain/statistics/performance.py)。
  `return_information_ratio` 使用同一組日報酬但不扣無風險利率，因此無風險利率非零時與
  `sharpe_ratio` 不同；兩者的差異由回覆契約的欄位說明公開，用戶端不必讀取原始碼。
- 損益兩平分析可獨立於報酬推論使用。成本取自已保存的成交費，未平倉交易只計進場金額。
  周轉率與成本拖累使用原始本金及觀察起訖的實際經過時間（每年 365.25 天），volume 模式
  缺少本金時不提供這兩項比率。交易損益、名目金額與成本的計算見
  [`summarize_breakeven`](../src/tradingdev/domain/statistics/breakeven.py)。

## 推論與不可用語意

若觀測時刻或所需的 UTC 日界超出奈秒範圍，描述摘要或日報酬推論會在各自的 `unavailable.reason` 回報
`unsupported_timestamp_range`，並在同一區塊的 `unavailable.next_step` 說明如何改選範圍。損益兩平分析獨立檢查起訖與經過時間，若其計算越界亦回報此原因。先遇到其他限制的區塊會回報該限制。
來源核驗成功時，即使部分結果不可用，查詢也可回傳 `success: true`，CLI 輸出 JSON 並以 0 結束。

每個推論各自回報方法、有效觀察數、頻率、執行設定、來源與演算法版本。bootstrap
另記錄抽樣設定。確切參數以回覆的 `config` 與 `result` 為準。區間、PSR 和 DSR 的公式、
樣本下限與不可用條件分別見 [sharpe.py](../src/tradingdev/domain/statistics/sharpe.py) 中的
`sharpe_interval_outcome`、`probabilistic_sharpe_ratio` 與
`deflated_sharpe_ratio_with_effective_trials`；有效獨立試驗數的估計與邊界見
[trials.py](../src/tradingdev/domain/statistics/trials.py)。

| 推論 | 解讀限制 |
| --- | --- |
| Sharpe 區間 | 使用 stationary bootstrap。區間描述重抽樣結果，不能保證名目覆蓋率。平方根年化無法消除序列相依或複利影響。 |
| PSR | 以每期 Sharpe 為零作為門檻。機率估計採獨立同分布假設，序列相關會影響判讀。 |
| DSR | 僅適用於單一完整固定網格以 Sharpe 最大化選出的訓練範圍。平均相關只反映試驗間的線性相依，群組相關可能使修正偏保守。報酬仍假設為 iid。見[有效獨立試驗數與 DSR 母體](#有效獨立試驗數與-dsr-母體)。 |

每日推論要求能形成日觀察值的固定 K 棒頻率，且相鄰時間戳必須相差一根 K 棒。
交易日曆上的休市也會形成缺口；不填補缺期，也不把缺口前後壓縮為相鄰樣本。
這項核對適用於選定範圍及 DSR 使用的每個 trial。頻率判定見
[`daily_observation_unavailable_reason` 與 `bar_duration_ns`](../src/tradingdev/domain/performance/sampling.py)。

## 有效獨立試驗數與 DSR 母體

DSR 的 `N` 是獨立試驗數，不是嘗試次數。服務對已核驗的單一完整固定網格，使用每個
trial 的對齊日超額報酬序列估計平均相關，再依 Bailey 與 López de Prado (2014)
附錄 A.3 的式 (8)、(9) 取得 implied independent trials：

- 平均相關 `rho` 是相關矩陣非對角線元素的等權平均：
  `rho = (sum_ij rho_ij - M) / (M(M-1))`。
- 有效獨立試驗數 `N = rho + (1 - rho) M`。`rho = 1`（完全相同）給 `N = 1`，
  `rho = 0` 給 `N = M`。這是兩個端點之間的插值，不是報酬共同因子數。
  `rho < 0` 時公式會超過 `M`；實作把結果限制在 `[1, M]`，因此
  `effective_trials` 永遠落在 `[1, M]`，不會超過原始嘗試數。

母體固定自執行 manifest 的網格與已核驗的選定訓練範圍：參數軸、選擇目標、方向、
選定範圍與計畫／嘗試／完成數進入 `population.grid_digest`；`source_hash` 與
manifest hash 另存於同一母體紀錄。排名頁、`top_k` 與事後挑選不參與。回覆同時保留：

- `raw_attempted`：實際嘗試的網格位置數。
- `available_trials` 只計成功讀取且保存 Sharpe 可用的 trial。進入逐筆檢查後，
  保存值為 `null` 或整數大到無法轉為有限浮點數時，即使權益可重算出 Sharpe，
  也以 `saved_sharpe_missing` 排除。布林值會在載入績效檔時被拒絕，
  整項查詢回報 `performance_artifact_invalid`，沒有 DSR 母體或排除數。
- `comparable_trials` 計算通過逐筆檢查的 trial 數。即使全數通過，整體仍可能不符合相關估計的條件。
- `effective_trials` 是 DSR 結果中用於計算門檻的實數 `N`。
- `excluded_trials` 按原因彙總排除數。只要有 trial 被排除，就不以剩餘子集估計。

選擇核驗會比對網格、勝出結果、`test` scope 的保存設定、執行脈絡及勝出 trial 的參數。
`objective_available` 在這一步按有限的保存目標值計數。保存的選擇摘要與重建計數不符時，
在逐筆掃描前即拒絕，若進入 DSR 則 `population` 為 `null`。若通過選擇核驗而在後續掃描
無法讀取某筆有有限目標值的 trial，仍算入 `objective_available`，只列入 `unreadable_trial` 排除數，
不計入 `available_trials` 或 `comparable_trials`。
這一步不檢查測試觀察值的日期。附有已提交研究證據時，載入階段先核對選擇，
再核對所有訓練與測試觀察值的期間。這項研究證據核驗失敗時，整項查詢回報
`research_evidence_invalid`，沒有 DSR 區塊。例如，已有選擇紀錄且其他設定與勝出結果
均相符時，若非勝出 trial 缺少目標鍵，頂層 `error` 會指出第一個缺鍵的 trial。

以下 DSR 拒絕原因以載入成功且所選訓練範圍可形成日超額報酬為前提。
若訓練 trial 的參數不符網格位置，或保存的頻率、年化係數、無風險利率等設定與 manifest
衝突，DSR 會回報 `search_evidence_incomplete` 並在 `unavailable.detail` 指出該 trial。
此時尚未逐筆計算排除數，`population` 為 `null`。

若網格設定、勝出結果與 `test` 設定均相符，但訓練 trial 缺少目標鍵，
有保存選擇紀錄時，`unavailable.detail` 會指出第一個缺鍵的 trial。
無選擇紀錄且因此無法重建時，明細為 `no selection record`。兩者都在逐筆評估前
以 `search_evidence_incomplete` 拒絕，`population` 為 `null`。
只有鍵存在且網格核驗通過後，才會依保存值判定是否以 `saved_sharpe_missing` 排除。

網格核驗通過後，選擇目標不是 `sharpe_ratio` 時回報 `objective_not_sharpe`，方向不是最大化時回報
`selection_not_max_sharpe`，超過 1000 個 trial 時回報 `search_population_too_large`。
服務依序檢查，遇到首項不符就停止。此時 `population` 保留網格計數，`excluded_trials` 為
`{"not_evaluated": M}`，`available_trials` 與 `comparable_trials` 皆為 `null`。
這表示尚未評估各 trial，不能解讀為實測零筆。

相關估計要求所有 trial 與選定範圍使用同一凍結基礎：模式、本金、成本（由執行
manifest 的 execution context 固定）、頻率、年化、無風險利率、`return_std_ddof`
與觀察格點。通過載入與上述前置檢查後，服務才會確認所選 trial 的觀察時刻落在
manifest 的訓練期內（含起訖兩個 UTC 日）。此時若越界，即使全網格的時刻一致，仍回報
`search_evidence_incomplete`，在 `unavailable.detail` 指出所選 trial，且 `population` 為 `null`。

逐筆檢查時，服務依網格編號的數值順序讀取各 trial。若有多項問題，`unavailable.reason` 與
`unavailable.detail` 保留首項原因及細節，`detail` 另列後續每筆讀取失敗的 trial ID 與錯誤代碼。

- 通過完整網格核驗後，若 `select_scope` 無法讀取訓練 trial，排除原因為 `unreadable_trial`。
  若這是首項問題，DSR 回報 `search_evidence_incomplete`，並指出 trial 與讀取錯因。
- 保存 Sharpe 通過檢查後才比對凍結設定，再檢查時刻與間隔。設定不符時回報
  `trial_basis_differs`，時刻超出奈秒範圍時回報 `unsupported_timestamp_range`。
  缺期時回報 `observation_gap_unsupported`。間隔符合後，每個原始 UTC 時刻和重算的日報酬日期
  都須與所選 trial 逐一相符，否則回報 `unaligned_trial_returns`。時區偏移或時間戳精度不同，
  只要代表同一時刻就符合時刻核對要求。無觀察值或無法重算 Sharpe 也會排除。
- 保存的目標值用於核驗選擇與 trial 資格，重算的 Sharpe 用於估計離散度與門檻。
  服務不檢查兩值是否相等，也不依重算結果改選。

相關估計至少需要 20 個共同日觀察，trial 數不得多於共同觀察數，否則分別回報
`insufficient_observations` 或 `search_exceeds_observations`。多個 trial 的序列須各自有變異。
單一符合資格的 trial，其 `average_correlation` 為 `null`、`effective_trials` 為 1，DSR 等於 PSR。
獨立估計函式可對符合長度要求的單一常數序列給出 1，但統計服務仍須能重算每筆 Sharpe，
因此常數報酬無法取得 DSR。
多個 trial 若近乎重複，即使有效試驗數略大於 1，門檻下限為零也可能使 DSR 等於 PSR。
計算規則見 [`deflated_sharpe_ratio_with_effective_trials`](../src/tradingdev/domain/statistics/sharpe.py)。

其他拒絕條件與涵蓋範圍如下。

- 選定範圍本身無法形成日超額報酬時（例如缺期或 volume 模式），三項推論都沿用該原因，
  `population` 為 `null`。
- `test` 與其他 `train` 範圍回報 `not_selected_training_scope`。沒有可核驗的執行 manifest
  或完整網格時回報 `search_population_unverifiable` 或 `search_evidence_incomplete`。
  這些情況下 `population` 為 `null`。
- `coverage` 固定為 `single_complete_grid_only`，不涵蓋部分搜尋、跨 run 手動搜尋或其他
  未記錄的嘗試。反覆查看保留區間並據以選策略是另一個尚未記錄的選擇程序。

有效試驗數的模擬設計與可解讀範圍見[推論方法的實測範圍](statistics_bootstrap_methods.md#實測範圍)。

## 查詢與指標的失敗處理

查詢失敗時，回覆保留請求的 `run_id`、`scope`，並以 `unavailable.next_step` 指出復原方式。找不到 run 時，先核對工作區。MCP 使用者可呼叫 `list_runs` 查找已保存的 run ID；CLI 使用者可向工作區管理者取得 ID，再以 `--run-id` 重試。選到彙總或未知 scope 時，可從 `available_scopes` 改選有觀察值的範圍。若所選 scope 的參數無法與已核驗的執行 manifest 合併，整項查詢回報 `parameters_unavailable`，即使同一 run 另有範圍，清單也可能為空。未宣告 manifest 的舊 run 使用保存的 scope 參數。若已宣告的研究證據未通過核驗，整項查詢回報 `research_evidence_invalid`。出版中斷或證據損壞時，請工作區管理者核對原始紀錄，或改選已核驗的 run。

DSR 回報 `search_evidence_incomplete` 或其他主因時，請讀完整的 `unavailable.detail`。
主因保留先發現的問題，後續無法讀取的 trial 仍可能列在明細。若整項查詢回報
`research_evidence_invalid`，請先查 `error` 是否指名 trial。此時 `get_run_equity` 也可能失敗，
可先查仍可讀取的 `get_run_metrics` 或依下列步驟核對登錄原件。
MCP 使用者可用 `list_artifacts(run_id=..., artifact_type="execution_manifest")` 找出執行設定，
以登錄的 `artifact_id` 和檔案 `sha256` 呼叫
`get_artifact(artifact_id=..., include_content=true, expected_sha256=...)`，
依[文字產物讀取方式](run_artifacts.md#reading-artifact-text)逐頁核驗後，核對網格、目標及 UTC 訓練起訖。
查完所有頁仍無登錄時，舊 run 可能只在 run 記錄中保存 manifest hash。請工作區管理者依該 hash
核驗原件並提供設定，或改選可核驗的 run。

- 明細為 `no selection record` 時，未指出哪個 trial。逐一對訓練 scope 呼叫
  `get_run_metrics(run_id=..., scope=...)`，省略 `metric_ids`，或讀取核驗過的
  `performance.json`。對照目標鍵是否缺失，或存在但值為 `null`。另需核對網格是否完整。
- 凍結設定或執行範圍有異時，以同一 `run_id` 和明細指出的 `scope` 呼叫 `get_run_metrics`。
  未指名時，逐一查核 `scope="test"` 與各訓練範圍。分別以 manifest 對該範圍的要求比對
  `metadata.settings` 和 `metadata.execution_context`。核對 `test` 不會將其納入訓練搜尋母體。
- 範圍可讀且明細指出所選 trial 越界時，核對實際觀察的首末時刻與訓練期。遇到 `unaligned_trial_returns`，
  逐筆比對所選 trial 與明細指出的 trial，保留完整 UTC 精度及日報酬日期。
  使用[歷史觀察查詢](run_artifacts.md#historical-observation-queries)，以同一 `run_id`
  和各自的訓練 `scope` 呼叫 `get_run_equity`，不設時間篩選，從 `offset=0` 依
  `next_offset` 讀至 `null`，核對各頁的 `points[].timestamp`。若格點確實不同或越界，
  請改用另一個符合資格的完整網格，不截去異常 trial 重算。
- 缺少範圍、無法選取或無法查詢觀察值時，對同一 run 分別以 `performance_json` 和 `observations_json`
  篩選 `list_artifacts`。按上述方式從 `offset=0` 起讀完各檔，將各頁文字依序串接並編碼為 UTF-8，
  與登錄的檔案 SHA-256 相符後才檢視對應範圍。缺件、失驗或無法確認時請管理者核驗原件。

只有 CLI 時，請工作區管理者提供已核驗的執行設定與績效檔。需要核對時刻時，請一併取得
`runs/<run_id>/observations.json` 及該 run 登錄的檔案 SHA-256，核驗後檢視相關訓練範圍，
或請管理者代為核驗並提供這些範圍。分析的 `source_hash` 無法用來核對單一檔案。

觀察檔失驗時，請保留 JSON 回覆的 `error`。若其中附有 artifact ID 與 SHA-256，MCP 使用者可依[績效產物契約](performance_artifacts.md#performance-scopes-and-provenance)讀取該版本。只使用 CLI 且有工作區讀取權限時，可在該次查詢的工作區找到 `runs/<run_id>/observations.json`，核對檔案內容的 SHA-256 與錯誤中的值相符後，再檢視同一份內容。無法讀取或雜湊不符時，請工作區管理者協助核對。

個別指標為 `null` 時，從所在結果或交易群組的
`unavailable[指標名]` 取得原因碼，再查同一回覆的 `metric_guidance[原因碼]`。
`init_cash` 與 `periods_per_year` 是凍結輸入而非計算指標，可能為 `null` 而沒有原因碼
（volume 模式沒有本金基準；未宣告年化時年化為 `null`）。
例如零交易時，損益兩平勝率是 `null`（`no_trades`），交易成本仍可為零。
成交金額或其衍生比率溢位時，只有損益兩平區塊回報 `non_finite_result`。DSR 的年化門檻溢位時，
僅 `hurdle_annualised` 為 `null`，以每期門檻算出的機率仍可用。

## 衍生 artifact

比較任務已發布且可核驗的子 run 可先做唯讀分析。寫檔前，MCP 與 CLI 呼叫端須以先前取得的父任務候選紀錄，
核對同一 `run_id` 的候選已為 `succeeded`。若無此紀錄，請工作區管理者從父任務的保存紀錄取得 `job_id` 和
`manifest_hash`，以 [`ComparisonStore(workspace).load_ledger(job_id, expected_hash=manifest_hash)`](../src/tradingdev/adapters/storage/comparisons.py)
唯讀核驗 `candidates` 中的 `run_id` 與 `status`。`list_jobs` 的父任務摘要無法證明個別候選成功。
無法確認時維持唯讀。提前登錄分析檔可能使中斷復原將候選標為失敗。
只有追蹤父任務進度時才使用 `get_job_status`，該工具可能調和並改寫任務狀態。
MCP 的 `save_artifact=true` 或 CLI 的 `--save-artifact` 會另存 UTF-8 Markdown，記錄演算法版本、固定設定、結果、限制、不可用原因與來源指紋。
內容相同時重用原檔，內容改變會產生新 ID；既有檔案的完整 SHA-256 不符，或登錄的路徑或 SHA-256 不符時，整次保存回報 `statistics_artifact_failed`。可改做唯讀查詢。
分析檔獨立保留，保留期限由工作區使用者決定。檔案位置見[已完成 run 的檔案清單](run_artifacts.md#completed-run-files)。

首次保存若已寫檔但登錄失敗，回覆 `statistics_artifact_failed`。檔案留在原處，完成登錄後才能由
artifact 工具查到。排除錯誤後以相同 run、scope 與設定再次保存。只有重新產生的位元組完全相同，
且原檔通過完整 SHA-256 核對，才能重用。演算法版本改變會產生新內容，無法藉此補登舊檔。
首次登錄失敗的檔案沒有登錄摘要。請保留原檔，交由管理者核查，必要時嘗試以原版本和相同
環境重現內容。

若舊版曾成功登錄，可依原產物 ID 與可信的登錄摘要核驗。只有 run 與 scope 時，
以 `list_artifacts(run_id=..., artifact_type="statistics_analysis")` 從 `offset=0` 沿 `next_offset` 查到 `null`。
逐一用 `get_artifact` 查 `artifact.metadata` 的 `scope` 和 `algorithm_version`，依符合者的登錄 SHA-256
讀取原件。同一版本仍可有多份結果，必要時再核對 `source_hash`。原件缺失時請管理者核對可信備份。

MCP 回傳的 `path` 是 server 本機路徑。讀取內容時，以回傳的 `artifact_id` 和 SHA-256 呼叫
`get_artifact(include_content=true, expected_sha256=...)`，依[文字分頁契約](run_artifacts.md#reading-artifact-text)
取回後續頁面。HTTP 下載目前未提供統計分析檔。

## 驗證入口

需求與驗收測試入口見 [FR-RES-009](requirements/results.md#fr-res-009-單一-runscope-統計分析)。
自然語言情境以保存結果核對模型交付的統計值與不可用原因，並檢查觀察者實際取得的呼叫紀錄。
執行方式與各測試轉接器的紀錄限制見
[開發指南](development.md#選擇性-llm-測試)。
