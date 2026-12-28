# 成果需求

本冊對應 UC-01 至 UC-05 的保存與交付；整體範圍見 [SRS](../requirements.md)。

## FR-RES-001 歷史探索與執行設定

- **需求**：以穩定身分查詢保存的策略、工作、run 與 artifact，提供摘要、篩選、分頁及明細入口；查詢依當次保存的設定與來源。
- **驗收**：目前 YAML 或預設值變更不改寫歷史解讀；缺少或損壞證據回報原因，不猜測或重跑策略補造。查詢歷史交易或權益明細時，須先驗證整份觀察檔，再選取範圍。任一範圍含相對日期時，即使查詢其他範圍也須拒絕。若已登錄的觀察檔通過完整性核對、但觀察內容未通過產物驗證且原文可讀，失敗回覆須提供查看該版本原文的方式。歷史觀測的日曆篩選只展開查詢邊界，精確時刻沿用原精度，以 UTC 回傳同一時刻並保留列身分。時間篩選會略過個別缺進場時間的交易；已記錄的序列缺整組時間時，帶時間條件回報不可用。分頁說明續讀方式及總量，不承諾跨寫入的一致快照；ML 身分與 run 不混用。
- **契約**：[探索分頁](../run_artifacts.md#discovery-pages)、[歷史觀察值](../run_artifacts.md#historical-observation-queries)、[觀察檔的固定日期與驗證範圍](../performance_artifacts.md#performance-scopes-and-provenance)、[保存設定與來源](../run_artifacts.md#research-settings-and-provenance)、[提交研究說明](../run_artifacts.md#research-evidence-records)、[執行身分與固定設定](../run_artifacts.md#execution-manifest)。
- **驗證**：[MCP 歷史契約](../../tests/mcp/test_history_contracts.py)、[真實 MCP 分頁](../../tests/integration/test_list_pagination.py) 核對呼叫端與保存資料；[保存分折查詢](../../tests/app/test_saved_walk_forward.py) 驗證未選取範圍含相對日期時查詢會失敗，並核對原文查看條件與版本；[歷史篩選](../../tests/app/test_trade_history.py)檢查以月份、分鐘查詢與缺少時間的結果；[期間邊界](../../tests/domain/data/test_calendar_periods.py)核對月末與次月的分界。

## FR-RES-002 績效與基準解讀

- **需求**：回測 run 的績效提供保存的定義、單位、適用性及不可用原因；依模式區分報酬、金額損益、交易統計與分折結果。可提供基準的結果依資產類別的正式政策計算及保存基準。
- **驗收**：缺值不當作零，未平倉不冒充已平倉；粗於日頻資料不假造年化與日／月統計。回測與 walk-forward 的個別執行 scope 可保存基準，`test_summary` 因無單一路徑而沒有基準，最佳化目前不保存基準。不支援或資料覆蓋不足的基準明示原因，不借用其他市場基準；基準取得失敗不使已完成的回測失敗。回測 run 保存的歷史指標定義不被目前 catalog 替換。
- **契約**：[績效解讀與基準](../performance_artifacts.md)。
- **驗證**：[歷史績效查詢](../../tests/app/test_run_metrics.py)、[績效數值](../../tests/domain/backtest/test_performance_metrics.py)、[基準 service](../../tests/app/test_benchmark_service.py) 核對定義、缺值與對齊。

## FR-RES-003 紀錄查詢與可離線報告

- **需求**：以已保存證據產生可離線閱讀的 HTML，提供設定、績效、交易、適用的委託／帳戶明細及歷史成交案例；計算結果、模型解讀與診斷限制分開標示。
- **驗收**：生成報告不重跑或下載行情；明細保存原值，支援互動的回測總覽比較表與明細表可切換完整精度檢視；提供匯出的表格保留完整紀錄，不受畫面篩選限制，案例節選只以圖表與表格呈現、不另提供匯出。固定比較保留失敗候選；無相應證據的章節明示缺少。選取案例章節時，有保存案例的 scope 呈現節選案例，缺少案例時明示不可取得，不以重跑或推論補造；未選取時不顯示案例圖表，已載入的證據仍留在報告內。出版或重用報告前須依報告契約核對目前引用的 ML 序列。若序列缺失、驗證失敗、與所核對的候選欄位不符，或訊號序列缺少任一 IC 原因欄，即使排行榜可讀也須拒絕請求。此失敗不改變已出版的 HTML。ML 附加章節不宣稱其模型曾用於旁邊的回測；隱藏章節不移除內嵌資料。同一 run 已出版多份報告時，依回測與 manifest 的保存章節等條件找回既有 HTML；多份相符須列出差異並等候使用者選擇，不重新產生報告。依描述或 run 探索版本時，須省略 `run_id` 篩選，分頁列出全部 manifest 至末頁，涵蓋單一 run 及以 `run_id=None` 登錄的多 run 報告。即使只提到單一 run，也不能推斷已保存報告的範圍。須逐份完整核驗 manifest，再篩選範圍或列出選項。若僅指定確切報告 ID 或 HTML 成果 ID，可直接驗證該 HTML；若同時限定範圍，須先核驗該版 manifest。指定 ML 候選集合時，須核對該版保存的完整候選集合，純 ML 報告不能只靠 run 清單判定。使用者明確限定範圍時，保存的完整 scope 須與請求集合完全相等，不得以包含比對接受多了其他 run 的報告；一般報告核對所有納入的 run，固定比較報告須比對完整候選範圍（含失敗、取消與未執行候選）。範圍未知時才用包含比對，並把完整 scope 列入比對條件。交付以登錄身分與 SHA-256 核對實際檔案；來源稍後不可讀但 HTML 完整時仍可交付，HTML 更動則明確失敗。以短效 HTTP 連結交付時，須在最終回覆一併說明有效期限。
- **契約**：[報告組裝與呈現](../reports.md#composable-offline-reports)、[找回已出版版本](../reports.md#finding-a-previously-published-report-version)。
- **驗證**：[報告 service](../../tests/app/test_report_service.py)、[精度與匯出](../../tests/adapters/test_report_precision.py)、[ML 報告 HTML](../../tests/adapters/test_ml_report_html.py) 核對內容；[版本查找與交付](../../tests/mcp/test_report_version_lookup.py) 核對既有成果查找、身分雜湊與不重新出版；[ML 報告 service](../../tests/app/test_ml_report_service.py) 核對序列保護、範圍不符或缺欄時拒絕出版、缺檔時拒絕重用且原 HTML 仍可核對。另以能通過舊版讀取驗證、僅有合併 IC 原因欄的固定序列人工核對，原可重用同一報告的請求，在相同證據及引用下須因缺欄失敗，原 HTML 的檔案雜湊不變。[離線 ML 報告瀏覽器測試](../../tests/browser/ml_report.py) 依[瀏覽器設定與執行方式](../development.md#離線-ml-報告瀏覽器)核對導覽、展開與下載的 JSON 位元組。視覺排版與其他瀏覽器相容性另須人工驗證。
  [已出版版本的真實模型情境](../../tests/e2e/test_llm_research_delivery.py)以同一 run 的兩份一般報告核對章節辨識與分頁紀錄。只讀 HTML 也可能通過，無法證明完整探索或 manifest 內容已核驗。次回合依章節描述選擇，檢查簽發的網址與下載位元組，期限另驗。[離線選項檢查](../../tests/e2e/test_report_version_comparison_guard.py)核對可辨識 Markdown 表格的重複選項、選項及識別欄內可辨識的 ID 或前綴、章節與部分後續矛盾。其他欄位只核對獨立成格的完整報告 HTML 或 manifest 產物 ID。其餘身分與章節綁定須人工核對。
  依版本查找契約人工核對，探索時須完整列出並依登錄雜湊核驗所有 manifest 才能篩選或列出選項。若探索不完整，應說明缺口並重查或請使用者指定確切 ID。多版相符時，核對各選項標籤、識別碼與章節始終指向同一版本。章節不同時說明缺少項目或並列各版完整章節，相同時列出其他已核驗差異。若要求清單與解說分開，逐版核對兩者的內容與呈現。分別以選項標籤與確切 ID 回覆，確認等待選擇後才交付該版。原標題須符合該版已核驗的 HTML，最終回覆須標明短效連結的有效期限。
  另以僅指定確切 ID 的請求核對可直接交付完整且通過驗證的 HTML，無須列舉或讀取 manifest。加上範圍限制後，該版 manifest 不可讀或完整範圍不符均不得交付。固定比較以 A 成功、B 失敗、取消或未執行為例，僅限 A 時須排除，指定 A 與 B 或只以 B 為線索且未限定範圍時須找出該報告，並列明兩個候選。
  另以同一批 run、不同 ML 候選及純 ML 報告核對指定的候選範圍。依[已出版版本契約](../reports.md#finding-a-previously-published-report-version)另驗同一候選重錄後的兩版報告。各版應以完整核驗的 manifest 核對候選與序列的對應，另比對指定錄製的證據，缺失或不符時不得作為指定版本交付。若 HTTP 不可達且原路徑私有，分別驗證讀者能開啟且符合登錄雜湊的完整 HTML 副本，以及無法交付副本時說明失敗、不提供無效連結的回覆。

## FR-RES-004 研究解讀與最終交付

- **需求**：要求完成研究並解讀績效時，助手須提供結果、證據限制及報告連結，除非使用者明確拒絕報告或只要摘要。單獨要求配對比較時依 [FR-RES-011](#fr-res-011-保存序列的配對比較) 交付。建議不自動授權下一次實驗。
- **驗收**：最終回覆識別所選結果及明細查看方式，確認交付檔案存在可讀。只回報工作啟動或中途貼連結不算完成；報告暫時中斷時可沿用已通過驗證的結果重試；來源驗證失敗時須回報原因。單純出版或重試出版已保存回測時，助手須從保存結果取證，不輪詢工作狀態。只有追蹤工作進度時才輪詢，因為程序消失時查詢可能寫入失敗狀態。診斷可呈現保存資料的回撤區段、可核對損益貢獻與明確殘差，引用可解析至保存觀察；不足的舊資料或 volume 模式明示降級，不補造行情或成交，且不以貢獻推論原因或授權新實驗。HTTP 可提供綁定已保存確認單、合成案例 HTML／文字／JSON、報告、研究封存或參數平臺 JSON 的短效連結；檔案變動或連結失效須明示，重新取得不重跑研究。無 HTTP 交付時由客戶端適當交付，遠端主機路徑不冒充下載網址；平臺固定集合語意見 [FR-RES-010](#fr-res-010-保存集合的參數平臺分析)，下載限制由下列產物交付契約維護。
- **契約**：[研究解讀與診斷](../reports.md#research-interpretation-and-diagnostic-providers)、[保存結果與工作進度](../run_artifacts.md#mcp-lookup)、[報告交付](../reports.md#delivering-registered-report-html)、[產物下載與交付限制](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[診斷邊界與貢獻](../../tests/app/test_drawdown_diagnostics.py)、[provider 身分與既有規則](../../tests/app/test_diagnostics.py) 核對回撤區段、手算貢獻、殘差、引用解析、缺值降級與 MCP／報告一致性；[交付證據檢查](../../tests/e2e/test_report_delivery.py) 涵蓋離線驗證器、真實 stdio MCP 拒絕無效來源、暫時出版失敗後重試並在清理前核對最終連結、報告檔與 manifest，以及本機 HTTP 重發同一 ZIP 的下載連結。其中保存報告復原使用固定腳本，只呼叫 `generate_report`。另在交付環境核對明細查看方式與讀者可讀性，測試期間下載成功不保證服務重啟後原網址仍有效。[伺服器測試](../../tests/mcp/test_server.py) 僅核對工具標註與指引文字。[真實模型成果交付](../../tests/e2e/test_llm_research_delivery.py) 及 [HTTP 模型交付](../../tests/e2e/test_llm_http_delivery.py) 驗證受測流程，須另啟模型測試。真實模型的保存報告復原情境逐筆核對已記錄的呼叫，只接受標註唯讀的工具及 `generate_report`。一般保存結果解讀情境中的執行限制僅排除 `prepare_*` 與 `submit_execution_decision`，未排除 `get_job_status`。既有版本查找與交付情境也未排除改變狀態的查詢。另有[已保存排名情境](../../tests/e2e/test_llm_comparison.py)允許查詢指定父工作。該情境在模型流程正常返回後才檢查統計檔案與登錄。僅憑工具回覆清單無法證明單純出版、重試、查找或交付既有版本時未嘗試呼叫 `get_job_status`。
  人工驗收須查參數驗證前的派送紀錄，涵蓋遭拒或未完成的請求。服務入口紀錄只能確認是否進入該路徑。出版成功後仍須核對最終回覆及讀者可取得的檔案。

## FR-RES-005 研究筆記與封存

- **需求**：可保存研究摘要、更新目前筆記，並將指定版本與報告匯出為可獨立閱讀的封存；筆記不替代原始研究證據或執行授權。
- **驗收**：更新需核對預期版本，衝突不覆寫；匯出核對附件身分、內容與容量，缺少或變更時拒絕。後續筆記更新不改變舊封存；HTTP 下載期限及 stdio 本機路徑差異明示。封存不等同整個工作區、全部行情或重現環境。
- **契約**：[研究筆記與封存](../reports.md#research-notebooks-and-archives)、[封存下載與交付限制](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[筆記 service](../../tests/app/test_research_notes.py)、[MCP 筆記](../../tests/mcp/test_mcp_research_notes.py) 檢查版本、附件完整性、匯出及交付入口。

## FR-RES-006 可見對話保存與閱讀

- **需求**：客戶端整合可保存實際觀察的使用者輸入、模型可見回覆與工具紀錄，依原順序匯出可閱讀文字；與研究摘要及執行授權分開。
- **驗收**：紀錄綁定對話與回合身分；並行更新須核對版本，已完成歷史不可改寫。部分輸出與缺漏明示，不用模型摘要補造逐字紀錄；匯出固定所選版本，後續對話不改變舊檔案。私有推理與其他客戶端未觀察的訊息不屬於保存範圍。
- **契約**：[對話紀錄](../reports.md#recorded-conversations)。
- **驗證**：[對話保存與匯出](../../tests/app/test_conversations.py) 檢查文字順序、部分狀態、衝突、容量與固定成果；[Codex 接入](../../tests/adapters/test_codex_recording.py) 以替代協定端檢查事件、續接與實際子程序清理。人工驗收另用真實 Codex CLI／TradingDev MCP 執行多輪對話、關閉後續接，核對原文、工具內容及匯出 HTML 的閱讀與展開操作。

## FR-RES-007 最佳化排名的搜尋證據

- **需求**：最佳化排名候選可追溯到同一執行 manifest、選中訓練 scope 與測試 scope 所屬的原始訓練搜尋。
- **驗收**：排名分頁維持原搜尋的計畫、實際嘗試、完成及 objective 可用數。透過固定引用續讀實際 trial 參數、訓練指標、設定及缺值原因，引用不符時拒絕。未發布完整結果的工作沒有排名候選，無法驗證的歷史搜尋回傳不可用原因。原始嘗試數不代表有效獨立樣本數，訓練搜尋與測試績效分開解讀。
- **契約**：[保存結果排名](../run_artifacts.md#ranking-saved-run-scopes)、[搜尋證據](../performance_artifacts.md#optimization-selection-evidence)。
- **驗證**：[排序與證據續讀](../../tests/app/test_selection_evidence.py) 核對搜尋規模、分頁及歷史證據，[最佳化 MCP 流程](../../tests/integration/test_mcp_optimization.py) 核對 worker 發布及部分結果的排名行為。

## FR-RES-008 保存與比較策略代表

- **需求**：研究者可透過 MCP 為每個研究群組中的策略選定一筆保存結果作為代表，記下選擇理由，並指定代表版本進行排名。
- **驗收**：重啟後仍可讀取目前與歷史選擇。修訂須核對預期版本，衝突時保留原選擇。新增較新或較高分的實驗不會改選。排名只比較指定版本，保留實際 run、scope、有效參數與比較條件，拒絕重複選擇及不合資格的 scope。來源遺失或損壞時，保留可讀的歷史選擇並說明略過排名的原因。選為代表不構成樣本外或策略有效性的證據。
- **契約**：[保存與排名策略代表](../run_artifacts.md#ranking-saved-run-scopes)。
- **驗證**：[代表保存](../../tests/app/test_representatives.py)核對版本與衝突，[代表排名](../../tests/app/test_representative_ranking.py)核對選取、來源不可用及比較行為。[MCP 重啟情境](../../tests/integration/test_representative_workflow.py)與[真實模型選取情境](../../tests/e2e/test_llm_representatives.py)檢查保存後的查詢、明確修訂及排名。

## FR-RES-009 單一 run/scope 統計分析

- **需求**：使用者可從已保存且完整性已核驗的單一 run/scope 取得描述摘要、可用的推論及其限制；MCP 與 CLI 都可取得這份分析，並可交付衍生且不可變的可讀分析檔。
- **驗收**：分析預設或指定 scope 的原始觀察值與凍結設定，保留原始報告與指標，無須重跑或下載行情。缺期保留為缺期，volume 不計算報酬型 Sharpe。DSR 須有選定訓練範圍的完整固定網格與 Sharpe 最大化目標，並以對齊的 trial 報酬序列估計有效獨立試驗數；原始嘗試數、可用試驗數與有效獨立試驗數分開回報，分頁、排序及 `top_k` 不改變結果。缺 Sharpe、常數、未對齊、缺期或不完整母體保留原因並使 DSR 不可用；test 範圍、其他 train 範圍、非 Sharpe 目標與無法核驗的 manifest 須拒絕，未知不當成 0 或 1。附有已提交研究證據時，若觀察時刻越界，須拒絕整項查詢。未附該證據且其他條件符合時，即使全網格時間一致，所選 trial 超出訓練期仍須拒絕 DSR，指出越界範圍且母體未知。各 trial 的原始 UTC 時刻須逐筆相符，若只有每日標籤一致，仍須拒絕 DSR。若 run 與所選範圍通過核驗，但重建母體時無法讀取其他訓練 trial，DSR 須指出該 trial 與不可用原因；其他區塊依各自的資料判定。日期超出統計範圍時，受影響的結果須提供原因與下一步。查詢本身若失敗，須識別所請求的 run 與範圍並提供復原步驟。成功分析識別已核驗的來源，可計算的數值須有限，個別指標不可用時保留缺值、原因與下一步。同一來源與設定在相同演算法及執行環境（含套件版本）可重現。衍生檔記錄版本、設定、結果、限制與來源。MCP 工具清單須公開各結果區塊的欄位、可空值與重要計算口徑（例如 `return_information_ratio` 使用日報酬且不扣無風險利率，`sharpe_ratio` 扣除該次回測的無風險利率），並由實際註冊的工具核對契約與回傳值一致；欄位定義取自正式契約，不另維護清單。
- **契約**：[統計分析契約](../statistics_analysis.md)、[DSR 母體與拒絕條件](../statistics_analysis.md#有效獨立試驗數與-dsr-母體)。
- **驗證**：[統計分析測試](../../tests/app/test_statistics_analysis.py)以服務直接檢查訓練時刻越界、其他 trial 偏移及等價時刻。越界案例切換選擇紀錄，均未附已提交研究證據。另核對衍生 Markdown 的版本與雜湊。[有效獨立試驗數校準](../../tests/domain/statistics/test_statistics_trials_calibration.py)檢查固定矩陣。
  - 同一統計分析測試也用保存資料呼叫 CLI 的 `main`，核對成功 JSON、缺值指引與保存的 Markdown，以及找不到 run 或登錄失敗時的錯誤 JSON 和結束碼 1。[CLI 轉接測試](../../tests/adapters/test_statistics_cli.py)則使用替代服務。
  - [MCP 歷史契約](../../tests/mcp/test_history_contracts.py)將 `runs.register_statistics` 直接註冊於 SDK 的 `MCPServer`，檢查公告 schema、一般回測回覆與衍生檔描述子。找不到 run 時也以 schema 與 `StatisticsQueryError` 驗證，個案僅斷言失敗與錯誤碼。
  - 人工驗收以正式 `create_server` 的 `StrictMCPServer` 和 CLI 共用工作區。每組用相同 run 和所選訓練 scope 呼叫 `analyze_run_statistics` 與 `tradingdev-statistics --workspace WORKSPACE --run-id RUN_ID --scope SCOPE`，其餘資格均須符合。逐區塊核對 MCP schema 與兩邊 JSON，包含原因、明細、各推論的可用性、有值的 DSR 與母體。錯誤時核對請求身分及復原指引。
  - 全網格訓練時刻一致但越界時，附已提交研究證據須整項失敗，核對請求身分、錯誤碼與復原指引，CLI 輸出錯誤 JSON 並以 1 結束。未附時只拒絕 DSR，母體未知。
  - 先建立可計算 DSR 的 M 個 trial，皆有有限 Sharpe，時刻完全對齊，含訓練末日的奈秒時刻。保存基準結果。將一個未選 trial 的全部時刻等距平移，保留原頻率、每日標籤及訓練期內的範圍。須有 M 個可用、M−1 個可比，恰一個因 `unaligned_trial_returns` 排除，無 DSR 值。
  - 還原對齊基準，再以不同時區偏移書寫相同瞬間，保留奈秒精度。DSR、母體計數及有效試驗數須與基準一致。上述整項查詢成功時，含僅拒絕 DSR 的兩組，CLI 均輸出成功 JSON 並以 0 結束。

## FR-RES-010 保存集合的參數平臺分析

- **需求**：對明確選定的保存最佳化或訊號候選集合，依指標方向、數值搜尋軸與鄰域設定提供平臺摘要及有容量限制的網格明細／artifact，不啟動新實驗或改寫排名。
- **驗收**：保留中間缺值及整層 undefined 格點，區分無有效指標、選定集合沒有紀錄與不完整搜尋；來源條件不相容或歷史證據不足時說明原因。同一或不同 horizon 的訊號候選均須有同版原始行情與一致評估列的保存證據；重複座標不靜默聚合。最小化保留原始值與單位，算法 score 分開呈現；摘要、分頁與 artifact 綁定同一固定集合，平臺穩定不冒充樣本外或獲利證明。
- **契約**：[保存的參數平臺分析](../parameter_plateau.md)。
- **驗證**：[保存集合與缺值回歸](../../tests/app/test_parameter_plateau.py)、[MCP 合約](../../tests/mcp/test_plateau_tools.py)、[自然需求驗收](../../tests/e2e/test_llm_plateau.py)；自然需求須另啟模型測試，入口不代表已通過。

## FR-RES-011 保存序列的配對比較

- **需求**：研究者可透過 MCP 或工作區 Python 比較已發布的 signal 回測、保存的產品基準或有登錄價格的零成本基準，取得共同有效觀察的平均報酬差（A 減 B）與區間，並保留原始結果。也可選取兩份存有可比較逐點欄位的 ML 訊號評估，取得訊號的平均 IC 差或平均前瞻報酬差與區間。比較兩份訊號的前瞻報酬時，直接採用保存值，不套用訊號部位或另扣交易成本。訊號比較不重算評估或重訓。
- **驗收**：回測與產品基準可選同一或不同 run／scope，各自核驗保存設定。零成本基準忽略 scope，核驗指定 run 與登錄價格。兩側共用同一價格版本時仍須核驗各自指定的 run。產品基準與零成本基準不能互配。訊號只能與訊號配對。兩份 ML 訊號須選擇同一欄。即使只選前瞻報酬，兩種模式也須拒絕缺少任一 IC 原因欄的 `signal_evaluation`，並回報 `series_unavailable`。整個頂層 `settings.candidate` 可不同，其餘評估設定須相同，包含有效的 horizon 與 window。兩側在每個共同有效 UTC 時刻保存的前瞻報酬值都相同時，即使訊號不同，成功估計的平均前瞻報酬差也應為零。大型訊號來源身分在原產物仍可核驗時須可回查。兩份原始訊號評估產物完整且符合配對條件時，應能在已初始化的新工作區比較，無須原工作區的 run、排名、資料集或模型紀錄。副本缺少序列檔時，應說明無法比較的原因及復原方式。所有配對均須核驗兩側保存產物的身分、觀察資料及設定相容性。兩側頻率須可核實且相同。兩種模式在取交集前都要求每份訊號的完整 UTC 時間軸嚴格遞增且等距。回測與產品基準按保存的頻率宣告比對，描述比較可接受時間缺口。零成本基準按日頻比對。通過後按 UTC 精確配對，揭露對齊後的配對與排除數。預設區間供描述比較。條件推論另須滿足格點與逐側暖機規則。載入訊號產物時若來源標記缺失或不符字串型別，兩種模式均須回報 `series_unavailable` 並提供復原指引。若其他條件均符合，但一側訊號的來源標記為空字串或 `unknown`，描述比較應可用，推論則須說明來源資格不足並給出下一步。合格且樣本足量的四小時配對可描述，推論回報 `cadence_gap_unsupported`。只有兩側都選回測且都是已核驗的核准研究測試範圍才可標記樣本外。選擇器缺少必要欄位、欄位值或組合不符契約、統計選項無效時，應在讀取前拒絕。通過欄位驗證的非空產物 ID 在載入時仍可能無效。遇到這種情形、找不到範圍、資料不足或設定不相容時，提供原因及下一步。要求保存時，成功比較交付可分別核驗的 Markdown 與離線互動 HTML，部分出版失敗時可找回已登錄檔案並重試。
  - 一般比較與訊號專用工具使用同一對訊號版本、相同的 A／B 順序、欄位、模式與統計設定時，應得到相同結果。只要求比較時回覆摘要，明確要求出版才保存。交付前核驗兩份檔案與讀者可開啟的連結，失敗時指出該檔與步驟並交付其餘已核驗檔案。
- **契約**：[來源資格、模式與回覆解讀](../paired_comparison.md)、[核對訊號評估的報酬口徑](../paired_comparison.md#比較已保存的-ml-訊號)、[訊號來源的核驗、復原與保留](../paired_comparison.md#核驗與復原訊號來源)、[出版、閱讀與復原](../paired_comparison.md#出版閱讀與復原)。
- **驗證**：[保存回測與失敗回覆](../../tests/app/test_paired_runs.py)、[保存產品基準與登錄零成本價格](../../tests/app/test_paired_benchmarks.py)（含使用替代行情執行並發布 walk-forward，再從歷史紀錄比對同一分折的報酬差與基準設定）、[訊號設定、產物核驗與復原指引](../../tests/app/test_paired_signals.py)（`test_signal_guidance_in_restored_workspace` 核對完整及缺檔副本，`test_verified_mixed_iso_precision_keeps_the_same_grid` 透過 Python 服務核對整秒與小數秒混用時描述比較的交集數與平均 IC 差，`test_partially_overlapping_daily_signals_use_shared_utc_dates` 核對部分重疊的 UTC 日期、逐側排除數、差值與缺口對推論的限制）、[同一資料集的相反訊號](../../tests/app/test_ml_evaluation_series.py)（`test_paired_realized_returns_ignore_opposite_signals` 核對描述模式的來源引用及平均前瞻報酬差為零。同檔 `test_saved_series_matches_the_dataset_rows_independently` 核對單份錄製的來源列，`test_manifest_binds_candidate_identity_and_declared_settings` 核對候選設定）、[雙檔內容與復原](../../tests/app/test_paired_publication.py)、[核准研究的測試與訓練範圍，以及從未宣告核准研究證據的 run](../../tests/app/test_saved_walk_forward.py)、[UTC 格點與排除](../../tests/domain/statistics/test_statistics_alignment.py)、[範圍末日界線](../../tests/domain/test_research_walk_forward.py)。另以同一對合格的四小時回測範圍呼叫兩種模式，核對上述驗收條件。四小時訊號則由 `test_four_hour_signal_grid_cannot_be_fixed_by_switching_columns` 以同一對保存產物核對描述可用、推論回報 `cadence_gap_unsupported`。
  - [兩個 MCP 工具的結果比對與分頁讀回](../../tests/mcp/test_paired_comparison_contracts.py)、[stdio 契約](../../tests/integration/test_mcp_contracts.py)、[對話驗收](../../tests/e2e/test_llm_paired_comparison.py)。以目標客戶端核對同機連結或遠端完整副本，以及部分交付失敗的回報。

## FR-RES-012 已完成回測的歷史成交案例

- **需求**：經授權、且保存了執行 pipeline 的 signal 模式回測在執行時擷取必要證據，隨完成結果保存有容量上限的案例，讓使用者取得離線 K 棒圖與文字表。最佳化結果不提供案例。查詢與報告只讀已保存案例，不重新下載行情、不重跑策略。
- **驗收**：案例由正式執行時擷取的資料組成，發布時核對保存的證據。事後不得以可變快取、現行策略或今天的模型補算；移除可變行情快取與 pipeline pickle 後仍可讀取。圖上的 K 棒取自執行時複製的行情，成交價與手續費取自保存的執行紀錄，滑價成本須能依保存案例契約從原始執行紀錄核算；都不重新取得行情或重播執行。選例固定可重現、有例數與窗口上限並明示是節選；只呈現有證據的類型，沒有證據不編造，沒有成交也沒有拒單時回覆沒有案例及原因。拒單沒有交易引用時不適用出場。交易案例缺少出場棒索引時，報告須依保存狀態區分未平倉、已平倉及無法判定。可用但為空的節選只代表沒有事件入選。即使已有成交，交易缺少進場索引仍可能使節選為空，不得據此判定沒有成交，須引導查閱交易及委託紀錄。舊 run 沒有案例時明示不可取得；指定交易不在節選內時明示未選取，不代表沒有成交。與已保存觀察不一致的已交叉核對欄位（時間戳、收盤、持倉、成交價與手續費、案例內拒單的身分、交易引用）或檔案摘要不符的案例須被拒絕，報告不得出版不一致案例。不支援或缺少紀錄的 scope 明示 unavailable。保存失敗不得留下宣稱完整的引用，既有結果不被覆寫。欄位、選例規則、完整性檢查與受摘要保護的欄位由契約維護。
- **契約**：[保存案例格式](../run_artifacts.md#saved-trade-cases)、[歷史案例查詢](../run_artifacts.md#historical-observation-queries)、[離線報告章節](../reports.md#composable-offline-reports)。
- **驗證**：[執行期擷取](../../tests/domain/backtest/test_execution_records.py)與[案例模型與選例](../../tests/domain/performance/test_trade_cases.py)核對訊號、成交棒、手續費、滑價及選例限制。pickle 往返另驗證不保留擷取陣列。
  - [案例產物](../../tests/adapters/test_trade_case_store.py)與[發布及回滾](../../tests/app/test_run_publisher.py)檢查登錄及完整性。同一 pipeline 正常重發逐檔比對，寫入後拋錯檢查新增成果回滾。模擬中斷時同時移除 `trade_cases.json` 及登錄，建立 `.cases-required`。有 pipeline 重發只檢查重新登錄和標記移除，未回讀案例。缺 pipeline 或案例遭竄改時只驗證拒絕。
  - 在隔離工作區另驗中斷重發後的案例內容與原證據、觀察資料一致。缺必要案例登錄且無法重建而提早拒絕時，核對原件、登錄與案例標記維持原狀。已登錄時若後續比對失敗，確認原件與登錄未被覆寫，案例標記可能已移除。確認比較 worker 已停後，另經 `verify_published` 驗收完整子結果復原、缺必要案例登錄時拒絕，以及已登錄案例與觀察不符時保留原有的 `.result-publication` 標記。
  - [Python 查詢與 HTML 報告](../../tests/app/test_run_case_queries.py)核對有成交但節選為空時的提示、查詢 `not_selected` 保留選例資訊、報告區分拒單及缺出場索引的狀態。查詢 fixture 只有 SQLite 登錄與 JSON，未證明先有快取及 pickle。另在隔離工作區確認兩者存在，移除後以同一 run 和 scope 比對查詢與案例報告。
  - [MCP 契約](../../tests/mcp/test_history_contracts.py)派送 `get_run_cases`，以 `case_id` 查無交易引用的拒單，另驗未登錄案例及未知 run。另經 MCP 驗收空節選、未入選交易和缺出場棒的歷史交易，沿用同一 run 和 scope，以 `get_run_trades` 與 `get_run_executions` 核對原交易與成交，並比對報告判讀。
  - 另啟[真實模型歷史查詢](../../tests/e2e/test_llm_trade_cases.py)的 `test_natural_trade_cases_from_saved_execution`，使用由引擎結果直接存入的測資。讀取指定案例的 K 棒或讀完報告 HTML 均可能通過取證檢查，無法證明經過 worker 發布或分別查過交易與委託。另檢查本機報告交付、訊號與成交用語旁的時分、成交價、部分例數與矛盾表述。對照原節選人工核實方向與時價是否同屬首次做多，以及其他例數表述、窗口、涵蓋範圍與績效代表性。

## NFR-DATA-001 保存完整性與可追溯性

- **需求**：歷史結果固定各自保存的設定與來源身分；回測 run 另保存當時指標定義。讀取及發佈須核對相關證據，區分完整結果、部分狀態與不可用資料，並區分指標定義的取得時點。
- **驗收**：ML 排行榜紀錄不保存指標定義快照；從相同評估紀錄新產生報告時，採用報告產生時的 signal catalog，不宣稱還原評估當時的定義。既有報告保留其已保存的定義，不隨 catalog 更新改變。缺少或變更來源時不靜默取用其他版本；失敗不把缺值當零或補造交易。Hash 只在預期值可信時檢查一致性，不宣稱抵抗同時控制檔案與資料庫的寫入者；檔案與資料庫不宣稱跨資源交易。
- **契約**：[執行產物](../run_artifacts.md#artifact-references)、[績效保存](../performance_artifacts.md#performance-scopes-and-provenance)、[ML 評估與定義來源](../ml_research.md#recorded-signal-evaluations)、[報告快照](../reports.md#composable-offline-reports)。
- **驗證**：[manifest 儲存](../../tests/app/test_execution_manifest_storage.py)、[績效產物儲存](../../tests/app/test_performance_artifact_storage.py) 核對綁定、損壞及發佈失敗；[ML 報告投影](../../tests/domain/ml/test_ml_report.py)、[ML 報告 service](../../tests/app/test_ml_report_service.py) 核對定義投影與已保存報告的獨立性。

## NFR-UX-001 報告可閱讀與操作

- **需求**：MCP 確認文件與研究成果提供可閱讀的白話說明；報告可離線開啟，研究者能從總覽到明細、檢視完整精度並匯出資料。
- **驗收**：在交付環境開啟實際報告 HTML，操作明細、篩選、排序及匯出，核對所選結果與原數值。MCP 確認文件須可離線閱讀，不能把未執行檢查呈現為已通過；確認文件的驗收不包含互動表格。配對分析 HTML 可依 UTC 日期篩選、排序及翻頁，匯出的全部有效列須與 `audit.paired_observations` 的 UTC 順序與數值一致。未實測的瀏覽器與遠端客戶端交付能力須明示。
- **契約**：[報告呈現](../reports.md#composable-offline-reports)、[配對分析明細](../paired_comparison.md#出版閱讀與復原)、[確認文件](../execution_plans.md#execution-plans-and-confirmation-documents)。
- **驗證**：人工驗收：在目標瀏覽器離線閱讀保存的 MCP 確認 HTML，核對檢查狀態；另以單次及比較報告操作明細、篩選、排序及匯出，核對下載內容。配對分析使用多頁資料，篩選、排序並翻頁後匯出，與完整有效列核對。記錄當次瀏覽器與結果，本需求引用不表示已完成操作驗收。
