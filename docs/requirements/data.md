# 資料需求

本冊支援 UC-01 至 UC-04；整體範圍見 [SRS](../requirements.md)。

## FR-DATA-001 來源探索與資料可用性

- **需求**：研究者須能探索來源與需求，依所選市場、原始代號、頻率及期間取得或檢查行情；資料可用性檢查、快取清單與明示 cached-only 讀取不隱式下載資料。
- **驗收**：不同來源及市場不混用價格。分別呈現成功查詢紀錄與可讀觀測，無法取得筆數時保持未知。可用性查詢在無法確認覆蓋時回報不可用；資料清查可能先回報讀取失敗。實際載入另驗證行情。受管 OHLCV 載入與應用層行情取樣會拒絕未來的請求終點；Vision 當日的載入提示依 FR-DATA-002。成功查詢不保證 K 棒齊全或來源永不修正。
- **契約**：[來源能力探索](../strategy_contract.md#research-inputs-and-simulation-policy)、[行情快取](../run_artifacts.md#market-data-cache)。
- **驗證**：[資料 service](../../tests/app/test_data_service.py)、[來源管線](../../tests/integration/test_data_source_pipeline.py) 以替代外部來源檢查查詢與讀取邊界，不證明即時來源可用。

## FR-DATA-002 查詢證據與快取保存

- **需求**：OHLCV 以來源、市場、原始代號及頻率識別，受管 DVOL 按幣別、頻率及精確期間識別。重查的原始與處理後行情都與現行有效版本相符時只更新收據；其餘成功重查則發布新版本。
- **驗收**：OHLCV 正式與僅讀載入按請求的各 UTC 年度區間判定重用，[有界取樣](../run_artifacts.md#bounded-historical-sampling)則逐一判定搜尋窗口內的年度區間。收據須覆蓋該區間且在其結束至少七天後取得。Binance Vision 當日尚未發布時，正式載入或明確下載會停止並提示 UTC 換日後再試，當日不列入成功收據。其餘近期區間的正式載入或明確下載均重新查詢，舊下載不因等待七天而變成可重用。正式載入遇到缺檔或可辨識的損壞可重取 OHLCV 年度或受管 DVOL 區間；明確下載可修復 OHLCV。權限錯誤回報失敗。僅讀快取遇到損壞或證據不足即失敗。來源不明的舊快取不參與新研究。各年度或區間獨立發布；替換收據前失敗會保留原收據及既存檔案。
- **契約**：[行情快取](../run_artifacts.md#market-data-cache)、[DVOL 查詢](../run_artifacts.md#automatic-dvol-queries)。
- **驗證**：[快取身分](../../tests/app/test_data_cache_identity.py)、[年度行情重用與修復](../../tests/app/test_data_manager.py)、[封存日換日重試](../../tests/domain/data/crawlers/test_binance_vision.py)、[MCP 日期診斷](../../tests/mcp/test_data_contracts.py)、[DVOL 快取](../../tests/app/test_dvol_cache.py) 核對重用、區間及失敗保存。

## FR-DATA-003 有界取樣與特徵對齊

- **需求**：獨立行情取樣須限制資料處理量，與正式執行準備分開；特徵依時間對齊，只使用當時或較早的有效觀察，不以未來值補開頭缺口。
- **驗收**：取樣不能先完整載入行情再截斷；依來源實作檢查串流回覆、壓縮檔下載及解壓容量，超限失敗，輸出受明示列數上限限制。ZIP 在容量預算內完整下載再分批解析，列數上限不使網路流量同比下降；少量特徵取樣不發布為完整研究查詢證據。後續缺口可沿用較早的有效特徵值，開頭缺口及沒有較早有效觀察值時保持缺值，不用未來觀察回填。
- **契約**：[有界歷史取樣](../run_artifacts.md#bounded-historical-sampling)。
- **驗證**：[取樣邊界](../../tests/app/test_sample_data_boundaries.py)、[取樣特徵](../../tests/app/test_sample_features.py) 檢查容量與對齊；外部來源使用替代回覆。
