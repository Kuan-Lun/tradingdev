# 執行需求

本冊對應 UC-01、UC-02；整體範圍見 [SRS](../requirements.md)。

## FR-EXEC-001 準備與明確確認

- **需求**：MCP 正式回測、固定比較、walk-forward 及最佳化須先固定設定、研究說明與離線檢查證據，由客戶端先核驗、交付可讀的完整確認文件，再逐字呈現白話摘要並等待後續明確同意。
- **驗收**：準備不取得真實行情、不訓練、不執行正式或歷史回測，也不建立正式 job。適用的生成程式檢查使用固定合成資料，固定比較的每個候選（包含 bundled）均須通過兩組合成 fixture 檢查。最初請求、提問與沉默不是同意。拒絕不啟動，修改須重新準備及確認。直接回測 CLI 命令不採用對話確認，Codex 對話入口仍遵循 MCP 確認流程。獨立 ML 研究不適用此計畫流程。摘要及完整確認單須在核准前顯示解析後的 UTC 行情起訖，兩端均含，實際首末 K 棒在載入後才可確認。HTTP 提供綁定產物身分與雜湊的短效閱讀連結。交付時須說明連結期限，與計畫核准期限分開。短效連結不可用時，若共用路徑可讀，須核對原檔再提供連結。路徑私有時須交付完整副本，不附無法存取的伺服器路徑。原檔或副本的位元組均須符合確認單登錄的 SHA-256。準備或重新查詢 `ready` 計畫時均須先交付再呈現核准摘要。其他狀態則回報既有狀態與可得的工作識別，不請求核准。無法取得完整檔案或檔案內容已變更等情況致交付或核驗失敗時，須說明障礙並停止，即使使用者索取也不得呈現核准摘要、宣稱可讀或請其核准。若計畫及確認單原檔完整，待確認計畫仍可依後續明確拒絕或修改要求取消。修改後的新計畫須另行交付及核准。任一確認單原檔遺失或雜湊不符時，查詢與取消都會失敗，不得聲稱已取消。讀取、傳輸與重試均不視為核准、不啟動工作。重試交付維持原計畫狀態與期限。
- **契約**：[執行計畫與確認](../execution_plans.md#execution-plans-and-confirmation-documents)、[研究說明保存與綁定](../run_artifacts.md#research-evidence-records)。
- **驗證**：[回測、walk-forward 與最佳化確認單](../../tests/domain/test_confirmation_presentation.py)及[固定比較確認單](../../tests/domain/test_comparison_confirmation.py)逐值核對摘要與完整文件的 UTC 起訖；[preflight service](../../tests/app/test_preflight_service.py) 檢查離線邊界；[共用原檔核對](../../tests/mcp/test_execution_plans.py) 檢查短效連結不可用時逐頁核對原檔；[HTTP 確認單傳輸](../../tests/mcp/test_http_execution_confirmation.py) 檢查分頁、完整性及重試時計畫狀態與期限不變；[短效閱讀連結](../../tests/mcp/test_artifact_downloads.py) 檢查實際 HTTP、失效與不啟動工作；[交付證據](../../tests/e2e/test_conversation_user.py) 拒絕不完整副本與失效原始連結；[真實模型確認流程](../../tests/e2e/test_llm_execution_plans.py)在模擬使用者回覆前，依記錄的讀取結果核對共用原檔的完整分頁及內容雜湊。[回合檢查](../../tests/e2e/conversation_user.py)分別核對連結與摘要。
  - [遠端 stdio 情境](../../tests/e2e/test_llm_research_delivery.py)檢查首回合有指定計畫的成功查詢紀錄，未記錄決策或取消工具，成功交付時連到預置且已核驗的副本。未斷言查詢時仍為 `ready`。[HTTP 情境](../../tests/e2e/test_llm_http_delivery.py)成功時核對該回合為同一產物最後成功簽發的網址、可達性與下載雜湊，未強制查回計畫。日期式到期說明比對簽發結果，分鐘數只核對名目效期。兩者均以準備時的摘要核對成功交付，查驗整段紀錄中同一計畫的一次拒絕決策與拒絕碼，並確認無工作。HTTP 未限定拒絕所在回合。兩者都未直接核對保存的取消狀態。失敗分支只排查部分交付及核准樣式。查詢或簽發紀錄若未解碼為物件，驗證可能在同回合後續成功回覆前失敗。
  - 依[選擇性 LLM 測試](../development.md#選擇性-llm-測試)選擇支援情境並核對事件涵蓋範圍。逐回合比對工具起訖、交付、摘要及後續決定，確認轉交模擬使用者回覆前沒有未完成或重複完成的呼叫。回覆清單無法證明完整時序，缺少必要事件時須標明未驗證。
  - 人工驗收實際傳輸與讀者端檔案，核對可開啟性、完整雜湊與連結先於逐字摘要。新計畫可依準備成功的 `ready` 回覆交付。重新取得既有計畫時須先查回同一 ID，依該次回覆的確認單描述子核驗交付，再逐字比對該次 `confirmation_summary`。HTTP 到期說明與任何剩餘時間宣稱須按實際交付網址的 `download_expires_at` 及交付時刻核對。
  - 在 stdio 與 HTTP 拒絕情境查核同一計畫，後續明確拒絕前仍為 `ready`，之後才轉為 `cancelled`，全程未建立工作。另分別查回已取消、已提交的計畫，核對回覆傳達狀態與可得的工作 ID，未呈現核准摘要或要求再次核准。
  - 分別在準備及查回計畫時模擬交付失敗。確認原檔完整、回覆說明障礙，無可讀宣稱、裸網址、核准摘要片段或核准請求，也未建立工作。再分別拒絕及要求修改，核對原計畫取消且未啟動工作，修改後重新交付並等候核准。另逐一移除或變更測試用確認單原檔，核對查詢與取消失敗，無誤報已取消。

## FR-EXEC-002 提交完整性與重複請求

- **需求**：同意只能提交原計畫的固定內容。後端須核對期限、來源與執行政策，以唯一提交身分防止重複啟動。
- **驗收**：首次提交時若已過期、規格已停用或內容變動，須重新準備；重複成功提交會核驗並回傳原工作。啟動成功但狀態寫入失敗時保留可查詢身分，核對相同 manifest 與完整 worker 身分後恢復，不另啟工作。此機制不證明人已閱讀或同意。
- **契約**：[執行計畫提交與恢復](../execution_plans.md#execution-plans-and-confirmation-documents)、[提交快照與歷史完整性](../run_artifacts.md#research-evidence-records)。
- **驗證**：[計畫 service](../../tests/app/test_execution_plan_service.py)、[提交 service](../../tests/app/test_execution_submission.py) 驗證並發、變更、逾期及啟動後寫入失敗。

## FR-EXEC-003 執行模式與回測

- **需求**：以所選策略版本、行情、有效參數與成本執行歷史回測，依策略能力拒絕不支援的模式。Signal 與 volume 模式按各自交易及績效語意處理。
- **驗收**：必須訓練的策略不能以一般回測或不支援的最佳化繞過訓練；可離線判定的設定錯誤於正式資料載入前拒絕，資料相依檢查仍可能在正式執行時失敗。每段回測結束須將剩餘部位完整平倉並計入出場成本，無法完成時不得發布仍有部位的成功結果。結果保存實際設定，不把模擬帳戶宣稱為交易所保證金或資金費率帳本。
- **契約**：[訓練前置條件](../strategy_contract.md#training-before-scoring)、[訊號與成交語意](../strategy_contract.md#signal-and-execution-semantics)。
- **驗證**：[策略能力](../../tests/domain/strategies/test_strategy_capabilities.py)、[回測 service](../../tests/app/test_backtest_service.py) 驗證模式與執行邊界；[期末平倉](../../tests/domain/backtest/test_terminal_liquidation.py) 核對多空成交、成本、期末現金與失敗路徑。

## FR-EXEC-004 固定參數比較

- **需求**：明示固定候選的比較使用同一份不可變行情快照及共同研究假設，各候選獨立策略、資金與亂數串流；不得自動擴大搜尋。
- **驗收**：候選變更須重新確認。保存所有候選帳本與成功結果，失敗、取消及未執行候選不省略；沒有父工作的合併資金績效。此流程限普通回測；生成策略實例各自使用隔離程序，內建策略與可信主程式的任意全域狀態不在隔離保證內。
- **契約**：[固定比較證據](../run_artifacts.md#fixed-comparison-evidence)、[比較執行與隔離](../../ARCHITECTURE.md#準備確認與執行回測)。
- **驗證**：[比較生命週期](../../tests/app/test_comparison_lifecycle.py)、[真實 MCP 比較](../../tests/integration/test_comparison_workflow.py) 核對資料共用、獨立執行及失敗帳本。

## FR-EXEC-005 分段訓練與樣本外評估

- **需求**：Walk-forward 須固定訓練／測試切分設定，MCP 須在核准前呈現這些設定，依策略能力訓練或分段回測，並依宣告的標籤 horizon 與淨化模式檢查時間重疊。
- **驗收**：首次或重新擷取執行設定時，研究期間須涵蓋每個明確分段的完整 UTC 日，否則準備失敗；已保存的確認單依[首次提交規則](../execution_plans.md)核對。互斥選項依契約檢查，不能為通過切分而擴大使用者期間。Automatic／explicit 模式的零 horizon 停用重疊稽核，不代表標籤安全；purged 模式要求正值。MCP 確認單列出明確指定的 UTC 分段。每種切分都須待載入行情才能確認分折可用，包含明確區間有無 K 棒及淨化後的資料是否足夠。自動分段的末折測試涵蓋最後一根已載入的 K 棒。逐折結果與聚合摘要分開，不將分折分布當成單一路徑績效。
- **契約**：[Walk-forward 設定](../strategy_contract.md#strategy-walk-forward-settings)。
- **驗證**：[確認單](../../tests/domain/test_confirmation_presentation.py)、[已保存的分段日期](../../tests/domain/test_research_walk_forward.py)、[準備時拒絕不完整分段](../../tests/app/test_backtest_service.py)、[標籤重疊檢查](../../tests/domain/validation/test_leakage_gate.py)、[正式 MCP 工作流程](../../tests/integration/test_mcp_protocol.py)與[整月自然需求](../../tests/e2e/test_llm_automatic_walk_forward.py)。

## FR-EXEC-006 參數最佳化

- **需求**：最佳化先固定候選、目標方向、互不重疊的訓練／測試期間及單次執行時限。MCP 經使用者核准後才啟動搜尋，Python 呼叫端可直接啟動。按固定索引保存可核驗的個別試驗及測試期狀態。
- **驗收**：行情範圍由訓練首日至測試末日決定，本次執行另填的起訖須與對應界線相符。各段納入末日已有的 UTC K 棒，排除該段末日的次日零時。固定的單次執行時限分別適用於每一組訓練候選及保留測試。分別說明已觀察試驗、有限目標、候選例外／逾時、基礎設施故障及未嘗試組合。首組候選失敗時明示估時不可用；基礎設施故障停止搜尋並保留已提交證據。完整訓練網格須包含可排名的候選，才執行保留測試；僅在測試完成後發布成功 run。部分結果可明確選取已記錄 scope 查閱，並保留獨立的搜尋完整度及測試狀態。歷史資料保留原時限與截止設定，讀取觀察並核驗其研究證據時，須按 UTC 分段驗證。重跑舊規格須重新準備，透過 MCP 啟動時須重新核准。
- **契約**：[研究期間](../strategy_contract.md#research-inputs-and-simulation-policy)、[最佳化執行規格](../run_artifacts.md#execution-manifest)、[最佳化試驗產物](../run_artifacts.md#optimization-trial-results)。
- **驗證**：[研究準備](../../tests/app/test_research_preparation.py)驗證拒絕不符的起訖，[最佳化 service](../../tests/app/test_optimization_service.py)、[試驗及故障保存](../../tests/mcp/test_optimization_manifest.py)、[真實 MCP 最佳化](../../tests/integration/test_mcp_optimization.py)、[省略外層日期](../../tests/mcp/test_execution_input_validation.py)、[歷史截止核驗](../../tests/domain/test_approved_research.py)及[舊時限規格](../../tests/domain/test_execution_manifest.py)。

## FR-EXEC-007 工作狀態與取消

- **需求**：正式背景工作提供穩定身分、可查狀態、失敗原因與取消能力；程序控制須核對啟動身分，不只相信數字 PID。
- **驗收**：結果保存成功後才回報完成；執行中工作確認所屬程序清理後才能標為已取消，尚未啟動工作可直接取消。異常與取消不得悄悄變成成功或刪除已保存成果；無法證實停止時明示限制。
- **契約**：[工作狀態與程序身分](../run_artifacts.md#job-state-and-worker-identity)、[程序控制與清理限制](../../ARCHITECTURE.md#程序控制與清理)。
- **驗證**：[工作 service](../../tests/app/test_job_service.py)、[真實受監督 worker](../../tests/integration/test_managed_workers.py) 檢查狀態、控制與清理。

## FR-EXEC-008 可選合成案例

- **需求**：確認頁可選擇觀看固定合成 K 棒案例，理解訊號、目標持倉與成交時機；未觀看仍可確認。案例不得取得歷史行情、重跑歷史策略、訓練模型或啟動正式回測，也不得改變計畫的批准狀態。
- **驗收**：合成案例重用通過訊號契約檢查的 240 根測資與同一套回測引擎。須依策略實際訊號與模擬成交，逐一列出各視窗已觸發與未觸發的行為，包含同棒反轉再平倉。UTC、目標持倉、滑價、未成交與訊號／成交時機須正確，不得把示意當成績效。依賴已保存的案例前，須先以 `get_execution_plan_cases` 核驗原計畫與案例的綁定、適用的測資身分及過時狀態。可用案例必須有測資身分，缺失時即使是舊檔也須拒絕案例查詢，保留原檔與主計畫狀態。案例過時時須另行提醒成交分類、時機與成本說明可能不同，保留原檔及核准狀態。案例不可用或查詢失敗時須明示原因。主計畫仍待確認且已交付核驗過的完整確認單時，仍可略過案例正常確認。選用模擬中斷或 worker 逾時時，須已有可核驗的成功回覆並確認清理完成，才可依已保存的案例或不可用說明繼續。選用案例證據失驗時，worker 須保留已核驗的必要收據並標明案例不可用。必要程式與訊號檢查失敗、主程序收到的 worker 回覆失驗、清理失敗、案例檔案寫入／登錄失敗或不可用說明也無法渲染，均須拒絕準備。revision、有效參數或測資變更後，不得將舊案例當成新計畫的有效證據。並發修改或過期結果不得覆蓋原檔。HTML 的 K 棒圖須標示訊號與實際成交，連同文字表可離線閱讀、有容量限制，且不隨自動化暫存清理刪除。自然需求驗證須能選擇預覽、正確解讀限制並正常確認。
- **契約**：[可選合成案例與逾時處理](../execution_plans.md#optional-synthetic-cases)、[原計畫讀取、測資核驗與版本差異](../execution_plans.md#binding-and-reading-the-saved-files)、[閱讀產物交付](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[固定合成情境與末棒反轉平倉](../../tests/domain/test_confirmation_cases.py)、[確認頁、計畫狀態與舊版案例](../../tests/app/test_execution_plan_service.py)、[準備時限與收據保存](../../tests/app/test_preflight_service.py)、[案例檔案核驗](../../tests/app/test_execution_plan_case_storage.py)、[MCP 可選入口](../../tests/mcp/test_execution_plans.py)及[交付位元組](../../tests/app/test_artifact_delivery.py)。收據測試 `test_worker_preserves_the_required_receipt_when_optional_work_fails` 以錯誤或缺少的測資身分核對 worker 保留必要收據並改回不可用說明，以及父程序拒絕未修復的回覆。案例檔案測試另核對綁定與檔案摘要有效但測資身分缺失的情境。逾時情境另依下列步驟核對。
  - [腳本式 MCP 預覽與後續核准](../../tests/e2e/test_llm_execution_plans.py)核對結構化預覽、案例與確認單兩份 HTML 的內容與連結，確認原計畫可提交，未等待該工作完成。一般核准情境另讀回正式結果。[共用流程驗證](../../tests/e2e/workflow_execution.py)檢查同段紀錄中已準備計畫的預期狀態轉移，允許略過預覽。清單無法證明準備成功先於預覽發出，也無法涵蓋既有計畫或所有復原狀態。查詢失敗即使後續復原仍會被判為不通過。檢查器將成功提交回覆視為 `submitted`，若工作已啟動但寫入狀態失敗，後續預覽如實回傳 `submitting` 也會被判為不通過。案例不可用的原因說明須另驗。
  - [真實模型自然需求](../../tests/e2e/test_llm_trade_cases.py)的 `test_natural_trade_cases_before_decision` 使用既有計畫，核對離線圖表、純文字、可選性與績效限制說明，接著拒絕且未啟動。測試端核對完整本機檔案，但各檔的內容讀取紀錄可只有一頁，不強制查詢結構化案例。須[另啟模型測試](../development.md#選擇性-llm-測試)。
  - 人工從自然需求開始，核對新計畫準備成功後才發出預覽呼叫，既有計畫另查回狀態。先查驗同一計畫的結構化案例、檔案、測資與過時狀態再解讀，依 FR-EXEC-001 交付完整確認單、逐字呈現摘要。僅在後續明確同意後送出原計畫，核對工作身分與結果。比對事件確認無提早提交、未完或重複完成呼叫。若提交後仍為 `submitting`，依計畫查詢及工作紀錄核對復原，確認沒有重複啟動。
  - 計畫 service 的 `test_v1_preview_remains_readable_and_stale_without_invalidating_approval` 使用現行程式生成且標為 v1 的案例，人工另以真實舊檔核對可讀性與過時提醒。首次核准須使用確認單完整、未過期且符合現行提交條件的待確認計畫。已過期者應拒絕首次提交。另以缺少測資身分但綁定與登錄雜湊相符的舊案例，核對案例查詢失敗而主計畫仍可讀取。
  - 核對略過預覽、不可用時告知原因，以及結構化拒絕或 MCP 錯誤後說明障礙並重新查驗主計畫。仍待確認且完整 HTML 可核驗並交付時可繼續，主確認單失驗則須停止並說明原因。
  - 人工在隔離工作區模擬 worker 逾時，程序清理已核驗且暫存清理成功時，分別留下完整有效的案例成功回覆與格式有效的 `success: false`。前者應保留案例，後者應回報 `preflight_timeout`。再以有效成功回覆分別模擬無法核實程序停止及暫存刪除失敗，兩者均須阻止準備，前者保留目錄。確認程序停止後再清理測試資料。
