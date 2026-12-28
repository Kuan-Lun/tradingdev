# 資料需求

本冊支援 UC-01 至 UC-04；整體範圍見 [SRS](../requirements.md)。

## FR-DATA-001 來源探索與資料可用性

- **需求**：研究者須能探索來源與需求，依所選市場、原始代號、頻率及期間取得或檢查行情；資料可用性檢查、快取清單與明示 cached-only 讀取不隱式下載資料。
- **驗收**：日曆起訖依 K 棒時間涵蓋整個指定單位，排除下一單位的起點。正式載入與取樣拒絕未來的截止時刻，從來源取得新資料時排除只有年或月、無法定位日期的報價。不同來源及市場不混用價格；成功查詢、可重用證據與實際取得的 K 棒分別呈現。缺少列數時保留未知，成功空查詢可有零筆，不保證 K 棒完整或來源永不修正。
- **契約**：[來源能力探索](../strategy_contract.md#research-inputs-and-simulation-policy)、[行情快取](../run_artifacts.md#market-data-cache)。
- **驗證**：[日期邊界](../../tests/domain/data/test_calendar_periods.py)、[行情載入與重讀](../../tests/app/test_data_manager.py)、[資料盤點](../../tests/app/test_data_service.py)與[來源管線](../../tests/integration/test_data_source_pipeline.py)。

## FR-DATA-002 查詢證據與快取保存

- **需求**：OHLCV 以來源、有效市場、原始代號及頻率識別；受管 DVOL 依幣別、頻率及 UTC 查詢期間核對。兩者依取得時間、覆蓋範圍與內容指紋判斷重用，有效收據對應的行情不變時不重寫檔案。
- **驗收**：OHLCV 正式與僅讀載入按 UTC 年檢查覆蓋範圍，[有界取樣](../run_artifacts.md#bounded-historical-sampling)逐一檢查搜尋窗口內的年度區間。受管 DVOL 以解析後的 UTC 起訖選取收據。只有在所需區間結束滿七天後取得的涵蓋證據可重用。Binance Vision 的正式載入或明確下載若截止於 UTC 當日，可能先保存較早年度，再停止並提示換日後重試，當日不列入成功收據。截止日更晚則在年度查詢前拒絕。其餘近期正式載入會重新查詢。收據或處理後的行情檔遺失或有可辨識的損壞時，正式載入可重新取得受影響的 OHLCV 年度或受管 DVOL 區間，明確下載可修復 OHLCV。權限錯誤回報失敗。僅讀載入缺少證據或年度行情驗證失敗時回報錯誤，不下載。未記錄來源的舊快取不參與新研究，發布新收據前若更新失敗，保留既有檔案與收據。發布完成後原本可讀的版本仍可讀，後續重新讀取失敗不回復舊收據。
  - 正式載入、僅讀載入及設定檔檢查須核對已發布行情的內容指紋。內容不符時正式取得可重查，僅讀載入與檢查回報原因，均不把當下的檔案補簽為原始證據。舊版無指紋紀錄不可驗證，不參與重用或列入快取清單。清單、可用性查詢及有界取樣不核對完整行情的內容指紋。
  - 成功重查時，若原收據有效且原始與處理後行情都與現行版本相符，則只更新收據中的查詢範圍或取得時間，保留版本與兩份檔案。原收據失效或任一內容不同，即使只有原始行情改變，也須發布新版本。
- **契約**：[行情快取](../run_artifacts.md#market-data-cache)、[DVOL 查詢](../run_artifacts.md#automatic-dvol-queries)。
- **驗證**：[年度重用與修復](../../tests/app/test_data_manager.py)、[取樣界線](../../tests/app/test_sample_data_boundaries.py)、[快取身分](../../tests/app/test_data_cache_identity.py)、[已發布內容核驗](../../tests/app/test_data_cache_content.py)、[DVOL 快取](../../tests/app/test_dvol_cache.py)、[封存日換日重試](../../tests/domain/data/crawlers/test_binance_vision.py)、[MCP 日期診斷](../../tests/mcp/test_data_contracts.py) 核對重用、區間及失敗保存。

## FR-DATA-003 有界取樣與特徵對齊

- **需求**：獨立行情取樣須限制資料處理量，與正式執行準備分開；特徵依時間對齊，只使用當時或較早的有效觀察，不以未來值補開頭缺口。
- **驗收**：取樣不能先完整載入行情再截斷；依來源實作檢查串流回覆、壓縮檔下載及解壓容量，超限失敗，輸出受明示列數上限限制。ZIP 在容量預算內完整下載再分批解析，列數上限不使網路流量同比下降；少量特徵取樣不發布為完整研究查詢證據。後續缺口可沿用較早的有效特徵值，開頭缺口及沒有較早有效觀察值時保持缺值，不用未來觀察回填。
- **契約**：[有界歷史取樣](../run_artifacts.md#bounded-historical-sampling)。
- **驗證**：[取樣邊界](../../tests/app/test_sample_data_boundaries.py)、[取樣特徵](../../tests/app/test_sample_features.py) 檢查容量與對齊；外部來源使用替代回覆。
