# 資料需求

本冊支援 UC-01 至 UC-04；整體範圍見 [SRS](../requirements.md)。

## FR-DATA-001 來源探索與資料可用性

- **需求**：研究者須能探索來源與需求，依所選市場、原始代號、頻率及期間取得或檢查行情；資料可用性檢查、快取清單與明示 cached-only 讀取不隱式下載資料。
- **驗收**：一般研究與行情起訖若指定日曆單位，依 K 棒時間選取整個單位，排除下一單位的起點；相同日曆標籤涵蓋整個單位。直接行情請求可指定同一時刻，僅選取命中的 K 棒。`data_available` 在收據可重用且成功下載零根時回報可用，缺少引用檔案時回報不可用。依設定執行的 `inspect_dataset` 先盤點快取，遇損壞收據或缺檔可直接失敗。僅讀載入遇缺檔或空結果均失敗。研究、回測及依設定盤點或取樣須終點晚於起點；依設定取樣找不到 K 棒時回報失敗。最佳化另依[訓練與測試期間契約](../strategy_contract.md#research-inputs-and-simulation-policy)準備。不同來源及市場不混用價格；成功查詢紀錄與實際讀取的觀測分開呈現，未取得列數時保持未知，不當作零或成功空查詢。存在查詢紀錄不證明實體檔案仍可讀。正式行情快取載入與取樣拒絕未來的請求終點；可用性查詢只回報是否有可重用證據，無可重用證據時回報不可用。成功查詢或可重用快取不等於 K 棒完整，不承諾辨識所有缺 K 棒，也不保證外部來源永不修正。
- **契約**：[來源能力探索](../strategy_contract.md#research-inputs-and-simulation-policy)、[行情快取](../run_artifacts.md#market-data-cache)。
- **驗證**：[期間邊界](../../tests/domain/data/test_calendar_periods.py)檢查解析與序列化；[直接行情請求](../../tests/domain/data/test_schemas.py)與[取樣用回測設定](../../tests/domain/backtest/test_backtest_schemas.py)驗證相同精確時刻的接受與拒絕。[行情載入與重讀](../../tests/app/test_data_manager.py)以替代來源驗證年界、已結算空查詢與缺少 Parquet 時可用性與僅讀載入的差異。[依設定取樣](../../tests/app/test_sample_data_boundaries.py)驗證空結果；[資料 service](../../tests/app/test_data_service.py)核對依設定盤點時引用檔案缺失的結果。[來源管線](../../tests/integration/test_data_source_pipeline.py) 以替代外部來源檢查查詢與讀取邊界，不證明即時來源可用。

## FR-DATA-002 查詢證據與快取保存

- **需求**：OHLCV 以來源、有效市場、原始代號及頻率識別；受管 DVOL 依幣別、頻率及 UTC 查詢期間核對。兩者依取得時間與覆蓋範圍判斷重用；更新發布新版本，失敗保留既有資料。
- **驗收**：OHLCV 逐 UTC 年核對，已結算的較廣收據可涵蓋較窄請求。受管 DVOL 要求解析後的 UTC 起訖完全相同。兩者都須在所核對區間結束至少七天後取得；受管正式載入會重查近期區間，OHLCV [有界取樣](../run_artifacts.md#bounded-historical-sampling)只核對實際搜尋的窗口，舊下載不因等待七天而變成可重用。明示 cached-only 缺少可重用證據時失敗，不隱式下載；未記錄來源的舊快取不參與新研究。更新失敗不破壞已發布版本，先前取得的版本路徑仍可讀；不宣稱行情版本會自動淘汰。
- **契約**：[行情快取](../run_artifacts.md#market-data-cache)、[DVOL 查詢](../run_artifacts.md#automatic-dvol-queries)。
- **驗證**：[年度重用](../../tests/app/test_data_manager.py)、[快取身分](../../tests/app/test_data_cache_identity.py)、[DVOL 快取](../../tests/app/test_dvol_cache.py) 核對重用、區間及失敗保存。

## FR-DATA-003 有界取樣與特徵對齊

- **需求**：獨立行情取樣須限制資料處理量，與正式執行準備分開；特徵依時間對齊，只使用當時或較早的有效觀察，不以未來值補開頭缺口。
- **驗收**：取樣不能先完整載入行情再截斷；依來源實作檢查串流回覆、壓縮檔下載及解壓容量，超限失敗，輸出受明示列數上限限制。ZIP 在容量預算內完整下載再分批解析，列數上限不使網路流量同比下降；少量特徵取樣不發布為完整研究查詢證據。後續缺口可沿用較早的有效特徵值，開頭缺口及沒有較早有效觀察值時保持缺值，不用未來觀察回填。
- **契約**：[有界歷史取樣](../run_artifacts.md#bounded-historical-sampling)。
- **驗證**：[取樣邊界](../../tests/app/test_sample_data_boundaries.py)、[取樣特徵](../../tests/app/test_sample_features.py) 檢查容量與對齊；外部來源使用替代回覆。
