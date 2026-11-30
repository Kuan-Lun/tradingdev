# 成果需求

本冊對應 UC-01 至 UC-05 的保存與交付；整體範圍見 [SRS](../requirements.md)。

## FR-RES-001 歷史探索與執行設定

- **需求**：以穩定身分查詢保存的策略、工作、run 與 artifact，提供摘要、篩選、分頁及明細入口；查詢依當次保存的設定與來源。
- **驗收**：目前 YAML 或預設值變更不改寫歷史解讀；缺少或損壞證據回報原因，不猜測或重跑策略補造。分頁說明續讀方式及總量，不承諾跨寫入的一致快照；ML 身分與 run 不混用。
- **契約**：[探索分頁](../run_artifacts.md#discovery-pages)、[歷史觀察值](../run_artifacts.md#historical-observation-queries)、[保存設定與來源](../run_artifacts.md#research-settings-and-provenance)、[提交研究說明](../run_artifacts.md#research-evidence-records)、[執行身分與固定設定](../run_artifacts.md#execution-manifest)。
- **驗證**：[MCP 歷史契約](../../tests/mcp/test_history_contracts.py)、[真實 MCP 分頁](../../tests/integration/test_list_pagination.py) 核對呼叫端與保存資料。

## FR-RES-002 績效與基準解讀

- **需求**：回測 run 的績效提供保存的定義、單位、適用性及不可用原因；依模式區分報酬、金額損益、交易統計與分折結果。可提供基準的結果依資產類別的正式政策計算及保存基準。
- **驗收**：缺值不當作零，未平倉不冒充已平倉；粗於日頻資料不假造年化與日／月統計。回測與 walk-forward 的個別執行 scope 可保存基準，`test_summary` 因無單一路徑而沒有基準，最佳化目前不保存基準。基準只有部分重疊但可計算時保留實際覆蓋數；不支援、沒有共同觀察或計算失敗時明示原因，不借用其他市場基準；基準取得失敗不使已完成的回測失敗。回測 run 保存的歷史指標定義不被目前 catalog 替換。
- **契約**：[績效解讀與基準](../performance_artifacts.md)。
- **驗證**：[歷史績效查詢](../../tests/app/test_run_metrics.py)、[績效數值](../../tests/domain/backtest/test_performance_metrics.py)、[基準 service](../../tests/app/test_benchmark_service.py) 核對定義、缺值與對齊。

## FR-RES-003 紀錄查詢與可離線報告

- **需求**：以已保存證據產生可離線閱讀的 HTML，提供設定、績效、交易及適用的委託／帳戶明細；計算結果、模型解讀與診斷限制分開標示。只要求保存序列的配對分析時，依 [FR-RES-011](#fr-res-011-保存序列的配對比較) 交付該次比較成果；另行要求完整績效報告時適用本節。
- **驗收**：生成報告不重跑或下載行情；明細保存原值，回測表格可切換完整精度檢視，匯出保留完整紀錄，不受畫面篩選限制。固定比較保留失敗候選；無相應證據的章節明示缺少。報告生成前須驗證引用的 ML series artifact；若引用 artifact 缺失、損毀或與引用 scope 不符，報告生成失敗且不出版，即使 leaderboard 證據仍可用。ML 附加章節不宣稱其模型曾用於旁邊的回測；隱藏章節不移除內嵌資料。
- **契約**：[報告組裝與呈現](../reports.md#composable-offline-reports)。
- **驗證**：[報告 service](../../tests/app/test_report_service.py)、[精度與匯出](../../tests/adapters/test_report_precision.py)、[ML 報告 HTML](../../tests/adapters/test_ml_report_html.py) 核對內容；[ML 報告 service](../../tests/app/test_ml_report_service.py) 是報告保護與引用 series scope 不符時拒絕出版的檢查入口，引用缺失或可偵測的內容損壞時，另以各一個案例驗收拒絕出版。瀏覽器互動另需人工操作，離線測試不代表所有瀏覽器相容。

## FR-RES-004 研究解讀與最終交付

- **需求**：解讀新完成或已保存結果的績效或風險時，助手須提供結果、證據限制及報告連結，除非使用者明確拒絕報告或只要指標、摘要。若只要求保存序列的配對比較，依 [FR-RES-011](#fr-res-011-保存序列的配對比較) 回覆結果，只有另外要求才出版分析檔、完整績效報告或筆記。建議不自動授權下一次實驗。
- **驗收**：最終回覆識別所選結果，交付讀者可開啟且內容符合該次出版的 HTML。新報告轉交產生回覆的導航，需要列出實際章節與範圍時查該份 manifest。找回既存報告時，從已核驗的 manifest 取得導航及 HTML 的 SHA-256，核對交付檔案。只回報工作啟動或中途貼連結不算完成；報告失敗可沿用已保存結果重試。HTTP 可為已登錄的確認單 HTML、研究報告 HTML（含自選章節）、研究封存 ZIP 或參數平臺 JSON 提供短效連結；檔案變動或連結失效須明示，重新取得不重跑研究。無 HTTP 交付時由客戶端適當交付，遠端主機路徑不冒充下載網址；平臺固定集合語意見 [FR-RES-010](#fr-res-010-保存集合的參數平臺分析)，下載限制由下列產物交付契約維護。
- **契約**：[研究解讀與診斷](../reports.md#research-interpretation-and-diagnostic-providers)、[報告交付](../reports.md#composable-offline-reports)、[產物下載與交付限制](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[交付證據檢查](../../tests/e2e/test_report_delivery.py) 驗證檔案與連結。[固定比較交付](../../tests/integration/test_comparison_workflow.py) 的 `verify_comparison_delivery` 核對全數成功案例的導航文字；普通報告、自選章節、零成功結果及從既有 manifest 找回的導航，在目標客戶端依該份報告驗收。[真實模型成果交付](../../tests/e2e/test_llm_research_delivery.py) 及 [HTTP 模型交付](../../tests/e2e/test_llm_http_delivery.py) 驗證受測流程，須另啟模型測試。

## FR-RES-005 研究筆記與封存

- **需求**：可保存研究摘要、更新目前筆記，並將指定版本與支援的報告附件匯出為可獨立閱讀的封存；筆記不替代原始研究證據或執行授權。
- **驗收**：更新需核對預期版本，衝突不覆寫；匯出核對附件身分、內容與容量，缺少、變更或類型不支援時拒絕。筆記可在內文引用配對分析 ID，配對檔案另行交付。後續筆記更新不改變舊封存；HTTP 下載期限及 stdio 本機路徑差異明示。封存不等同整個工作區、全部行情或重現環境。
- **契約**：[研究筆記與封存](../reports.md#research-notebooks-and-archives)、[封存下載與交付限制](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[筆記 service](../../tests/app/test_research_notes.py)、[MCP 筆記](../../tests/mcp/test_mcp_research_notes.py) 檢查版本、附件完整性、匯出及交付入口。另以手動案例驗收：正文引用兩個配對檔 ID 時應可匯出。把任一 ID 改列附件後，筆記應能保存，匯出該版本時應拒絕且不建立新封存；核對筆記仍是匯出前的版本，既有封存仍可讀。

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
- **驗收**：分析預設或指定 scope 的原始觀察值與凍結設定，保留原始報告與指標，無須重跑或下載行情。缺期保留為缺期，volume 不計算報酬型 Sharpe，DSR 須有選定訓練範圍的完整試驗母體。整項查詢若因 run 不存在、核驗失敗或 scope 不適用而失敗，須回報所請求的身分、原因、下一步與可提供的重試範圍；即使沒有可選範圍，也須指明下一步。舊 run 未宣告執行 manifest 時沿用保存的範圍參數。有已核驗的 manifest 時，若所選範圍的參數與其不相容，整項查詢失敗；若只有重建試驗母體所需的其他 trial 參數與其不相容，僅 DSR 不可用，保留其餘可計算的結果。成功分析須識別來源，計算值須有限；個別統計不可用時保留缺值、原因及下一步。同一來源與設定在相同演算法及執行環境（含套件版本）可重現。衍生檔記錄版本、設定、結果、限制與來源。
- **契約**：[統計分析契約](../statistics_analysis.md)。
- **驗證**：[服務](../../tests/app/test_statistics_analysis.py)核對不可用原因與改選範圍，[MCP](../../tests/mcp/test_history_contracts.py) 與 [CLI](../../tests/adapters/test_statistics_cli.py) 核對各自的錯誤與輸出。若測試出版中或損壞後的復原，須在同一工作區重試並核對實際結果。

## FR-RES-010 保存集合的參數平臺分析

- **需求**：對明確選定的保存最佳化或訊號候選集合，依指標方向、數值搜尋軸與鄰域設定提供平臺摘要及有容量限制的網格明細／artifact，不啟動新實驗或改寫排名。
- **驗收**：保留中間缺值及整層 undefined 格點，區分無有效指標、選定集合沒有紀錄與不完整搜尋；來源條件不相容或歷史證據不足時說明原因。同一或不同 horizon 的訊號候選均須有同版原始行情與一致評估列的保存證據；重複座標不靜默聚合。最小化保留原始值與單位，算法 score 分開呈現；摘要、分頁與 artifact 綁定同一固定集合，平臺穩定不冒充樣本外或獲利證明。
- **契約**：[保存的參數平臺分析](../parameter_plateau.md)。
- **驗證**：[保存集合與缺值回歸](../../tests/app/test_parameter_plateau.py)、[MCP 合約](../../tests/mcp/test_plateau_tools.py)、[自然需求驗收](../../tests/e2e/test_llm_plateau.py)；自然需求須另啟模型測試，入口不代表已通過。

## FR-RES-011 保存序列的配對比較

- **需求**：使用者可比較兩側已保存且經核驗的序列，取得同時間觀察的平均差額與不確定性。結果可用且明確要求時，交付可離線閱讀的 Markdown 與可檢視逐筆明細的自含 HTML。比較請求不啟動回測、訓練、下載或重新 predict。完整績效報告及研究筆記須另有要求。
- **驗收**：同一組來源應能從配對資格追查至統計結果及所要求的交付檔案。
  - MCP 的 `compare_saved_series` 接受兩個巢狀來源選擇器，可比較 run、基準或訊號；同一個訊號比較也可透過 `compare_signal_series` 指定平面的兩側 artifact 與欄位。兩側須為相容來源且有可核實的相同頻率，依受查類型核對保存的設定或時間戳。策略報酬須來自已出版的個別 signal 模式回測；分折摘要、volume 累計損益及部分最佳化帳本不提供這項序列。volume 的已保存產品基準可依基準條件選取；產品基準不能與零成本基準直接互比。
  - 以共同 UTC 時間戳上兩側都有限的觀察，計算 A 平均值減 B 平均值及其不確定性。兩側成功載入並對齊後，回報各側原長度、共同樣本及排除數量，分辨沒有時間交集、沒有共同有效值及有效配對不足。
  - 頻率可核實且相同、來源合格且共同有效配對足夠時，15 分鐘觀察或共同格點有缺口仍可做描述比較。run 與產品基準依保存設定核對頻率；訊號須能從其時間戳核實規則間隔。頻率無法核實或不相同時，兩種模式都須回報不可比較的原因。描述模式的 p 值不承載顯著性結論。推論另要求共同期間內兩側共有的 UTC 日頻或小時頻格點完整，且兩側具可用的來源標記。每側依自己的第一筆有限值結束暖身；暖身長度可以不同，其後若在共同時間戳上缺值，即使另一側仍在暖身也拒絕推論。推論區間不保證名目涵蓋率，也未校正多次比較。只有比較可用且兩側均為具已核驗研究證據的 run 測試範圍，才標示 `verified_out_of_sample`；研究者是否重用該期間選參仍未知。
  - 評估方式相同時可比較不同候選訊號的同類資訊係數或保存的前瞻報酬。資訊係數不與報酬混檢；前瞻報酬不冒充成交績效。一般分折預測可另查逐筆資料；直接選其 `forward_return` 屬無效工具引數，選合法欄位而保存的分折無該欄位時，回報資料不可用。零成本基準須有可載入的 run 與可核驗的原始價格；成果以價格檔身分和雜湊追溯，原請求的 run 須查呼叫紀錄。
  - 兩份分析須保存納入統計的全部逐筆值。有限的 A 與 B 相減若超出數值範圍，兩份均保留該列與兩側值，差額記為 null，HTML 明細顯示原因。使用者可在 HTML 依 UTC 日期查兩側數值、按差額排序並匯出完整精度的全部有效配對。篩選、排序或翻頁不影響匯出範圍；排除原因另可查閱。
  - 交付本機原檔或遠端副本時，均須逐份以出版 SHA-256 核對 Markdown 與 HTML 的完整位元組，並在最終回覆提供讀者能開啟的兩個連結。兩檔均無簽署下載網址；不能直接開啟的檔案，由具備能力的客戶端取得完整副本，其中一份無法核驗、保存或分享時，須指出該檔與失敗步驟，仍交付另一份已核驗且可開啟的檔案。不符配對資格、沒有有限估計或所有重抽樣均無效時，均回報不可用及其原因，且不出版。無效工具引數產生工具錯誤；未通過服務檢查的選項與出版失敗依契約回報不同操作錯誤。部分出版後可查已登錄檔案，先寫入但登錄失敗的檔案可能只留在工作區。
- **契約**：[保存序列配對比較](../paired_comparison.md) 說明 `compare_saved_series`、`compare_signal_series` 的選擇器、來源核驗、推論資格、操作錯誤、回覆界線與成果。[逐點評估序列](../ml_research.md#saved-pointwise-evaluation-series)與[產物註冊](../run_artifacts.md#artifact-references)維護兩側序列及登錄的保存契約。樣本外標記記錄該次讀取的核驗結果；日後獨立重驗須保留當時的[歷史觀察](../run_artifacts.md#historical-observation-queries)及其與[核准研究證據](../run_artifacts.md#research-evidence-records)的綁定。
- **驗證**：[純對齊](../../tests/domain/statistics/test_statistics_alignment.py)、[配對區間與 p 值](../../tests/domain/statistics/test_statistics_comparison.py)、[服務](../../tests/app/test_paired_comparison.py)、[出版失敗邊界](../../tests/app/test_paired_comparison_edges.py)、[MCP 直接註冊與雙檔分頁重組](../../tests/mcp/test_paired_comparison_contracts.py)。[正式 stdio 呼叫](../../tests/integration/test_mcp_contracts.py)以代表案例區分無效引數的工具錯誤、服務回覆的 `invalid_comparison_request` 或 `artifact_publication_failed`，以及成功回覆中的不可用狀態。[真實模型情境](../../tests/e2e/test_llm_paired_comparison.py)分開驗證同機雙檔交付與保存訊號比較。訊號案例使用指定的保存 ID，核對工具回傳的配對、差額及未知頻率原因。最終文字的自動斷言只比對 `0.1` 與頻率關鍵字；另須核對說明是否歸屬正確的訊號組合。同機案例從最終回覆前的 MCP 呼叫核對兩檔各自以出版雜湊成功讀取內容，並由測試程式另行讀檔核驗及比對最終連結。部分出版的服務驗證從 HTML 登錄失敗開始，查出並核驗已登錄的 Markdown，再以相同內容重新出版並核對兩檔。分頁測試在測試客戶端重組及核驗雙檔。瀏覽器操作見 [NFR-UX-001](#nfr-ux-001-報告可閱讀與操作)。[保存的 walk-forward 範圍](../../tests/app/test_saved_walk_forward.py)核對兩個具研究證據的 test scope 才取得樣本外標記，並涵蓋單側缺少證據與 train scope。
  - 另用目標客戶端實測交付。記錄 Markdown 與 HTML 各自的出版 ID、SHA-256 與最終回覆前的核驗操作。同機情境逐檔比對本機位元組或以該檔出版雜湊呼叫 `get_artifact(include_content=true, expected_sha256=...)` 核驗整檔，從讀者端開啟最終兩個連結。
  - 在無法讀取伺服器路徑、但能保存與分享副本的客戶端，記錄兩檔各自從第零頁讀到結尾、以出版雜湊核驗保存後完整位元組的結果，再從讀者端開啟最終兩份副本。另使其中一份無法核驗、保存或分享，核對最終回覆指出該檔及失敗步驟，並能開啟另一份已核驗檔案。若客戶端兩檔皆無法保存或分享，核對最終回覆明示兩檔各自的交付限制。

## NFR-DATA-001 保存完整性與可追溯性

- **需求**：歷史結果固定各自保存的設定與來源身分；回測 run 另保存當時指標定義。讀取及發佈須核對相關證據，區分完整結果、部分狀態與不可用資料，並區分指標定義的取得時點。
- **驗收**：ML 排行榜紀錄不保存指標定義快照；從相同評估紀錄新產生報告時，採用報告產生時的 signal catalog，不宣稱還原評估當時的定義。既有報告保留其已保存的定義，不隨 catalog 更新改變。缺少或變更來源時不靜默取用其他版本；失敗不把缺值當零或補造交易。Hash 只在預期值可信時檢查一致性，不宣稱抵抗同時控制檔案與資料庫的寫入者；檔案與資料庫不宣稱跨資源交易。
- **契約**：[執行產物](../run_artifacts.md#artifact-references)、[績效保存](../performance_artifacts.md#performance-scopes-and-provenance)、[ML 評估與定義來源](../ml_research.md#recorded-signal-evaluations)、[報告快照](../reports.md#composable-offline-reports)。
- **驗證**：[manifest 儲存](../../tests/app/test_execution_manifest_storage.py)、[績效產物儲存](../../tests/app/test_performance_artifact_storage.py) 核對綁定、損壞及發佈失敗；[ML 報告投影](../../tests/domain/ml/test_ml_report.py)、[ML 報告 service](../../tests/app/test_ml_report_service.py) 核對定義投影與已保存報告的獨立性。

## NFR-UX-001 報告可閱讀與操作

- **需求**：MCP 確認文件與研究成果提供可閱讀的白話說明；績效報告可離線從總覽前往明細；配對分析可在同頁閱讀摘要及逐筆值，兩者均可檢視計算精度並匯出資料。
- **驗收**：在交付環境開啟實際報告 HTML，操作明細、篩選、排序及匯出，核對所選結果與原數值。MCP 確認文件須可離線閱讀，不能把未執行檢查呈現為已通過；確認文件的驗收不包含互動表格。未實測的瀏覽器與遠端客戶端交付能力須明示。
- **契約**：[報告呈現](../reports.md#composable-offline-reports)、[配對逐筆明細](../paired_comparison.md#可離線的成果)、[確認文件](../execution_plans.md#execution-plans-and-confirmation-documents)。
- **驗證**：人工驗收：在目標瀏覽器離線操作並記錄結果。
  - 開啟 MCP 確認 HTML，核對檢查狀態。開啟單次及固定比較績效報告，依實際回傳的導航核對結果清單與可用明細；空章節、無成功結果時也應能辨識目前範圍。依章節檢查有無明細導航。對含互動表格的報告啟用 JavaScript 操作篩選、排序與匯出，核對所有紀錄與原始精度；停用後檢查文字版。
  - 選用跨頁、含不同差額的配對分析。翻頁、選有配對及無配對的 UTC 日期，再清除篩選；將所見 UTC 與 A、B 對照 Markdown。選有正負及不同位數的值，分別依 A、B 與差額升降序排列，核對各欄最小／最大有限值；僅在差額排序時，溢位列兩個方向都置底，仍顯示兩側值及原因。
  - 以含負零、同一毫秒內不同 UTC 時間及非預設信心水準的資料，核對表格的 `-0.0`、雙向時間排序與實際區間標籤（例如 99.9%）。在篩選、排序後匯出，核對全部日期與頁面的原始順序、數值精度及溢位列。停用 JavaScript 後展開完整分析 JSON，核對相同資料。
