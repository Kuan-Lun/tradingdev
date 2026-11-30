# 單一 run/scope 統計分析契約

[`StatisticsService.analyze`](../src/tradingdev/app/statistics_service.py) 用已核驗的原始觀察值分析單一保存結果。
MCP `analyze_run_statistics` 與 CLI `tradingdev-statistics` 共用這項服務。分析無須重跑策略或下載行情；
原始報告、引擎指標、排名及最佳化目標均保持原樣。
MCP 用戶端可從工具清單的 `analyze_run_statistics.outputSchema` 查詢回覆結構與區塊用途。區塊可用時，`summary.result` 與 `breakeven.result` 是 JSON 物件，schema 只解釋部分指標。不可用的區塊回傳 `result=null`；
開發者可查[回覆契約](../src/tradingdev/app/contracts/statistics.py)的 `StatisticsAnalysisResponse`、`StatisticsQueryError`，以及兩個結果型別 `PerformanceSummaryRecord`、`BreakevenSummaryRecord`。
已知 run ID 時可用 `tradingdev-statistics --workspace 路徑 --run-id ID`，按需加 `--scope` 或 `--save-artifact`。下文的欄位以服務回覆為準。CLI 直接將該 JSON 寫到標準輸出，查詢失敗時結束碼為 1。正式 MCP 的結構化回覆位於 `structuredContent.result`。

## 輸入與來源綁定

- [`TradeHistoryService.load_run` 與 `select_scope`](../src/tradingdev/app/trade_history_service.py)
  提供同一份已核驗快照的績效與完整觀察值。省略 `scope` 時使用 run 的預設範圍，空字串會按具名範圍查找。只有部分試驗帳本時可查已保存的指標；本分析需要完整 run。
  彙總的 `test_summary` 缺少原始觀察值，會回報 `fold_summary_unsupported` 並列出可重試的範圍。
- `source_hash` 綁定 run、績效定義與選擇紀錄、所有保存的績效範圍（含彙總）與觀察值（含非選中的 trial），
  以及所選範圍的參數與執行設定。摘要、推論與分析檔共用此指紋。另存的研究證據與產品基準不在這個雜湊的範圍內。歷史載入在計算前核驗 run 已宣告的執行 manifest 及已記錄的研究證據；前者失敗回報 `execution_manifest_invalid`，研究證據或其核准範圍失敗則為 `research_evidence_invalid`。核對方式見[研究證據紀錄](run_artifacts.md#research-evidence-records)。讀取時會核對檔案雜湊與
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
  採用日超額報酬、`ddof=1` 與執行時固定的年化及無風險利率。`return_information_ratio` 則以未扣無風險利率的日報酬平均除以樣本標準差，再乘以凍結年化期數的平方根。單一 run 的推論從日收盤權益計算；描述摘要的相對報酬另要求逐棒期初權益為正、期末權益非負。兩者皆從權益取值，[配對比較](paired_comparison.md#來源與資格)則優先讀已保存的逐棒報酬。歷史快照通過核驗且摘要所需的設定與時間戳齊備時，含空值或混用有、無時區時間的權益序列會使描述摘要回報 `invalid_equity`。Sharpe 推論先檢查模式、本金、年化、`return_std_ddof` 與 K 棒間隔，才按日收盤權益計算。請依各區塊實際回報的原因判讀。損益兩平另以成交、起訖時間及提供的本金判定資格。推論的序列入口是
  [`daily_excess_returns`](../src/tradingdev/domain/statistics/performance.py)。
- 損益兩平分析可獨立於報酬推論使用。成本取自已保存的成交費，未平倉交易只計進場金額。
  周轉率與成本拖累使用原始本金及觀察起訖的實際經過時間（每年 365.25 天），volume 模式
  缺少本金時不提供這兩項比率。交易損益、名目金額與成本的計算見
  [`summarize_breakeven`](../src/tradingdev/domain/statistics/breakeven.py)。

## 推論與不可用語意

每個推論各自回報方法、有效觀察數、頻率、執行設定、來源與演算法版本。bootstrap
另記錄抽樣設定。確切參數以回覆的 `config` 與 `result` 為準。區間、PSR 和 DSR 的公式、
樣本下限與不可用條件分別見 [sharpe.py](../src/tradingdev/domain/statistics/sharpe.py) 中的
`sharpe_interval_outcome`、`probabilistic_sharpe_ratio` 與 `deflated_sharpe_ratio`。

| 推論 | 解讀限制 |
| --- | --- |
| Sharpe 區間 | 使用 stationary bootstrap。區間描述重抽樣結果，不能保證名目覆蓋率。平方根年化無法消除序列相依或複利影響。 |
| PSR | 以每期 Sharpe 為零作為門檻。機率估計採獨立同分布假設，序列相關會影響判讀。 |
| DSR | 僅適用於有已保存選擇紀錄的選定訓練範圍。使用原始嘗試數，依描述摘要的 Sharpe 資格從各試驗的觀察與凍結設定重建母體。若 run 已通過載入，但其他 trial 的保存參數無法與已宣告的執行 manifest 合併，僅 DSR 回報 `search_evidence_incomplete`，原因中會指出該 trial。缺觀察或無法算出有限 Sharpe 時，即使有已保存的指標也無法重建母體。模式、本金、頻率、年化、無風險利率與 `return_std_ddof` 須一致。有提交研究證據時，歷史服務另核對已核准的範圍。可重建試驗母體本身不能證明曾獨立核准，試驗相關也會影響修正。 |

每日推論要求能形成日觀察值的固定 K 棒頻率，且相鄰時間戳必須相差一根 K 棒。
交易日曆上的休市也會形成缺口；不填補缺期，也不把缺口前後壓縮為相鄰樣本。
這項核對適用於選定範圍及 DSR 使用的每個 trial。頻率判定見
[`daily_observation_unavailable_reason` 與 `bar_duration_ns`](../src/tradingdev/domain/performance/sampling.py)。

無法載入 run 或選取 scope 時，`success=false` 回傳所請求的身分、`unavailable.next_step` 及可能為空的 `available_scopes`。精確的查詢身分見頂層 `run_id` 與 `scope`。`unavailable.source` 供錯誤診斷，省略 scope 與選擇名稱 `default` 會顯示同一個標籤。成功分析的 `source.source_hash` 才識別已核驗的快照。找不到 run 時，在相同工作區用 MCP 的 `list_runs` 查出正確 ID。只有 CLI 時請確認 `--workspace`，並向工作區管理者取得保存的 run ID。省略或傳 `null` 才使用預設 scope，空字串是具名查詢。未知或彙總 scope 回傳的清單只列有觀察值的範圍，每個選擇仍須核驗參數。已宣告且通過核驗的 manifest 若與所選 scope 的參數無法合併，整項查詢回傳 `parameters_unavailable`，即使同一 run 還有其他範圍，清單也可能為空。舊 run 未宣告 manifest 時，分析沿用 scope 快照中的參數，可核對的內容限於該快照。核對原始證據，或改選同一 run 已知且可核驗的範圍或其他 run。出版尚在進行時等候完成，出版中斷或證據損壞時改選其他已核驗結果，或請管理者核對原始紀錄。成功載入後，個別分析區塊不可用時以自己的 `unavailable` 說明原因與下一步。個別指標為 `null` 時，從所在結果或交易群組的
`unavailable[指標名]` 取得原因碼，再查同一回覆的 `metric_guidance[原因碼]`。
例如零交易時，損益兩平勝率是 `null`（`no_trades`），交易成本仍可為零。
成交金額或其衍生比率溢位時，只有損益兩平區塊回報 `non_finite_result`。DSR 的年化門檻溢位時，
僅 `hurdle_annualised` 為 `null`，以每期門檻算出的機率仍可用。

## 衍生 artifact

`save_artifact=true` 會另存 UTF-8 Markdown，記錄演算法版本、固定設定、結果、限制、不可用原因與來源指紋。
內容相同時重用原檔，內容改變會產生新 ID；已登錄的路徑或完整 SHA-256 不符時，保存失敗。
分析檔獨立保留，保留期限由工作區使用者決定。檔案位置見[已完成 run 的檔案清單](run_artifacts.md#completed-run-files)。

首次保存若已寫檔但登錄失敗，回覆 `statistics_artifact_failed`。檔案留在原處，完成登錄後才能由
artifact 工具查到。排除錯誤後以相同 run、scope 與設定再次保存，服務會核對完整 SHA-256 後重用檔案。

MCP 回傳的 `path` 是 server 本機路徑。讀取內容時，以回傳的 `artifact_id` 和 SHA-256 呼叫
`get_artifact(include_content=true, expected_sha256=...)`，依[文字分頁契約](run_artifacts.md#reading-artifact-text)
取回後續頁面。HTTP 下載目前未提供統計分析檔。

## 驗證入口

需求與驗收測試入口見 [FR-RES-009](requirements/results.md#fr-res-009-單一-runscope-統計分析)。
自然語言情境以保存結果核對模型交付的統計值、不可用原因與全部工具嘗試，執行方式見
[開發指南](development.md#選擇性-llm-測試)。
