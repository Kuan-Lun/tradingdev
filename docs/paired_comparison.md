# 保存序列的配對比較

配對比較估計兩側在共同有效 UTC 時間戳的**每期算術平均值之差（A 減 B）**。它使用已保存的資料，保留原始成果，不重新回測、訓練、預測或抓取行情。比較一次選一對來源，兩側也可選同一來源。

## 呼叫與結果

MCP 客戶端從 `tools/list` 取得可用工具及其輸入、輸出 schema。完整產品的 `compare_saved_series(a, b, ...)` 說明 run、基準與訊號選擇器、推論資格及重抽樣選項。`compare_signal_series` 接受兩側各自的 `artifact_id` 與 `column`，使用相同比較服務。只註冊 ML 時，訊號工具自行提供完整操作規則。自訂主機只可使用已列出的探索工具，否則須提供已知來源 ID 與範圍，或改用完整主機。[工具組裝](../ARCHITECTURE.md#mcp-回覆契約)

Python 可呼叫 [PairedComparisonService.compare](../src/tradingdev/app/paired_comparison_service.py)。選擇器與回覆欄位見 [SeriesSelection 與 PairedComparisonResponse](../src/tradingdev/app/contracts/paired_comparison.py)。比較可用時會傳回來源、資格、對齊摘要、區間及限制。只要求比較時直接回覆統計，要交付配對檔須另要求保存。完整績效報告與研究筆記依各自請求處理。

## 來源與資格

| 選擇 | 使用哪些觀察 |
| --- | --- |
| `kind="run"`、`run_id`、可選 `scope` | signal 模式的個別回測使用已含成交成本的逐棒報酬。volume 策略的累計損益不適用。有出版的最佳化可選個別結果，walk-forward 選個別 fold（如 `fold/0/test`）。`test_summary` 或只有指標的試驗沒有逐筆觀察可配對。 |
| `kind="benchmark"`、`benchmark_mode="product"`、`run_id`、可選 `scope` | 使用所選 scope 已保存且可用的產品基準，保留其時間戳、成本、權益及本金口徑，包括符合條件的 volume 基準。 |
| `kind="benchmark"`、`benchmark_mode="zero_cost"`、`run_id`、`price_artifact_id` | 需有可核驗的 run，但計算忽略 scope，使用整個價格檔，手續費與滑價均為零。兩側都選零成本基準時，各自都須指定 run 與價格檔。 |
| `kind="signal"`、`artifact_id`、`column` | 使用保存的逐點 ML 評估。以 `get_evaluation_series_page` 找出 ID，選 `pearson_ic`、`spearman_ic` 或 `realized_return`。兩側須選相同欄位。 |

**回測與產品基準。** 各側未指定 scope、傳 `null` 或空字串都會選用自己的預設 scope。先用 `get_run` 找到 run 與已保存的範圍。有歷史工具時，可從 `find_runs` 的結果與 `issues` 辨認可讀範圍，再用 `get_run_equity` 查看個別 scope 的原始策略觀察。產品基準則以 `list_artifacts(run_id=…, artifact_type="performance_json")` 找到績效檔，用 `get_artifact` 帶該檔登錄雜湊讀取 `benchmarks[scope]`。這些操作查到的是目前資料；權益查詢不接受配對的 `source_hash`，績效檔雜湊也只識別那一份檔案。

配對須能載入整份歷史績效與觀察，以及該 run 宣告的證據。僅有可讀摘要不足以進行比較。其他 scope 的檔案失效也可能阻止所選 run 載入。缺 scope 或該 scope 沒有觀察時，請選已保存的個別結果；有證據但核驗失敗時，須修復原始證據或改選可讀來源。研究證據何時必須存在、如何核驗及歷史觀察可查哪些資料，分別見[研究證據契約](run_artifacts.md#research-evidence-records)與[歷史觀察查詢](run_artifacts.md#historical-observation-queries)。

回測與產品基準均優先採用已保存的報酬，個別空值保留給對齊階段排除。策略觀察必須有 `returns` 欄位，整條為 `null` 才能由權益與有限正本金推導；省略欄位會使歷史檔驗證失敗。產品基準容許省略整條報酬，會先按 UTC 排列該基準的權益，再用基準自己的正本金逐期推導。從相鄰權益推導時，前一期為零或缺值則當期無法計算。策略無法取得或推導報酬回報 `not_applicable`；已取得任一形式的報酬、卻無對應時間戳時回報 `timestamps_unavailable`。來源核驗可能更早因時間資料損壞而失敗。策略與產品基準按原本 K 棒時間配對，接受 ISO 日期與時間，無時區按 UTC，帶偏移者轉為 UTC。相同 UTC 座標不得重複。保存欄位與整份核驗條件見[績效與觀察](performance_artifacts.md#performance-scopes-and-provenance)及[基準](performance_artifacts.md#benchmarks)。

run 可與 run 或產品基準比較，產品基準也可互比。這些組合核對所屬策略 scope 的本金 `init_cash`、年化 `periods_per_year` 與無風險利率 `risk_free_rate`。兩側同時缺少一項設定也可能通過，無法藉此核實當時採用的值。基準推導報酬時使用的本金另存於 `benchmarks[scope]`，可能是 volume 基準的單位本金。標的、涵蓋期間、成本及期末平倉政策可不同，解讀差額前須查看各側資料。回覆中的 run／產品 `source_hash` 識別所選績效、觀察與相關設定的快照，不能用來核對整份績效檔。指紋內容見 [PairedComparisonService 使用的 _run_identity](../src/tradingdev/app/paired_comparison_service.py)。

**零成本價格。** 零成本基準可與 run 或另一零成本基準比較，頻率均須相符。此組合不要求兩個 run 的上述三項設定一致。用 `list_artifacts(artifact_type="raw_price_series")` 查找已登錄檔案。MCP 沒有從行情快取建立該檔的工具；整合程式可用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 登錄工作區內檔案的路徑與 SHA-256。價格檔須含非空來源字串 `source`、等長且非空的 `timestamps` 與 `closes`。時間須為日期或時間字串，全部帶時區或全部不帶（按 UTC），轉成 UTC 後唯一並嚴格遞增；收盤價須為可表示的正有限數字。服務核對整檔位元組與登錄雜湊。檔案沒有必填的標的欄位，來源標籤也無法證明行情出處或與 run 的關聯。

[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py) 按各 UTC 日最後價格計算，報酬標在 UTC 午夜。首日從第一筆價格起算，之後用前一個有價格的日收盤。缺一天時，兩側同一時間戳的報酬可能涵蓋不同期間；日頻策略若在 UTC 16:00 記錄也沒有午夜交集。
同一呼叫重用相同價格 ID 的核驗結果。日後同一 ID 可重新登錄，需保留可區別的價格版本時，應保存各自的檔案與 ID。核對比較當時使用的價格，須有該次已載入來源的價格 ID 與 `source_hash`，再依[文字成果分頁契約](run_artifacts.md#reading-artifact-text)讀取相符的完整價格檔。當前登錄、原請求的 ID 或另一次比較都不能單獨證明原呼叫讀到哪一版。

**訊號定義。** 兩側可比較不同候選模型、方法或參數。除頂層 `candidate` 外，完整保存的評估設定須相同；包括至少為 1 的整數預測期 `horizon`、至少為 2 的整數視窗 `window`。設定有無保存及 JSON 值的表示也影響比對。相同評估設定並不核實標的、資料集與標籤報酬實際起訖相同。要比較訊號預測能力，應選同一種 IC。`realized_return` 是按決策時間配對的標的前瞻報酬，不含訊號交易成本。公開評估中，同資料集相同觀察列的候選會使用相同標的報酬。預測期較長時，相鄰列的持有期間也可能重疊。

配對會逐側載入並核驗整份逐點資料，分頁與匯出上限不限制這次讀取。未初始化的序列儲存區可能需要建立目錄。能列出或閱讀某份序列仍須核對所選欄位：一般 fold 預測的 `forward_return` 不在可選欄位內，缺欄或未存為整數／浮點欄（含整欄為空而無數值型別）回報 `series_unavailable`。可讀的數值欄若沒有共同有限配對，則由對齊回報。合格 fold 資料如果附 `fold_range`，該資訊只取自第一列，整對實際交集另見 `alignment.common_period`。配對保留原設定與來源身分，但不重驗現時的模型、資料集、排行榜或行情。逐點列未含實際標籤報酬的起訖，若要核對持有區間須查原始評估設計。序列探索、核驗及保留方式見[逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)。

**頻率。** 兩種模式都要求已核實且相同的頻率。run 與產品基準以保存的 scope 設定為準，固定長度的等價表示（如 `1d` 與 `24h`）可相符。零成本價格使用日頻，訊號則依保存的 UTC 時間戳推斷規則間隔。兩個規則序列分別是 15 與 30 分鐘時回報 `frequency_mismatch`；不足兩點或間隔不規則使頻率無法核實時回報 `frequency_unknown`。須改選頻率可核實的資料，切換描述模式也無法比較。頻率別名見[固定與月曆頻率解析](../src/tradingdev/domain/performance/sampling.py)。

## 對齊、推論與統計量

服務以完全相同的 UTC 時間戳取交集，不補值。`original_lengths` 是送入對齊的序列長度，零成本基準計的是日報酬而非價格原始列數。`common_period` 是依時間排序的整個交集期間，包含後來排除的共同座標。`valid_observations` 與 `valid_mask_count` 在對齊後均為兩側皆有限的筆數。

單邊獨有座標只記另一側缺席。共同座標上則分側記錄值為何無效：第一筆有限值之前為暖身，之後（含尾端）為缺值，整側都無有限值時另行標示。同一座標可有兩筆排除原因。日／小時格點從首個到末個共同座標稽核；雙方都未記錄某格點也會留下缺少時間的紀錄。格點缺少數、交集筆數與排除原因數各有不同用途，不能相加當作觀察總數。回覆只列少量排除及格點範例；需要完整稽核時請保存可用的分析。服務仍須記憶體容納完整交集、排除紀錄與適用格點。UTC 對齊、計數及遮罩的正式定義見 [align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)。

- **描述比較（預設）**按共同有限觀察的位置重抽樣，會將缺口兩旁的有效觀察視為相鄰。容許已核實且相同的其他頻率。p 值只作描述。
- **推論比較**要求完整共同 UTC 日頻或小時頻格點，自各側第一筆有限值起，該側在共同座標都須有效，即使另一側仍在暖身。缺口回報 `cadence_gap_unsupported`。可讀訊號的來源標記若為空或 `unknown`，推論回報 `source_qualification_unknown`。這兩種情況在頻率相符、有效筆數足夠時仍可描述比較。訊號 manifest 缺少必填來源字串或型別錯誤則兩種模式都無法載入。run 與基準由服務標記來源；低階訊號寫入者可自填，含 `caller_array` 在內的有效標記不保證生產者身分。
- **樣本外資格**只有兩側都選已核驗研究證據的 run 測試 scope，且比較可用時，才會標為 `verified_out_of_sample`。訊號、基準或不可用結果都標為 `in_sample_or_unknown`。相同 test scope 可與自己比較；標記無法證明兩次試驗獨立，也不能排除研究者反覆用同一期間選參。

無時間交集、交集沒有共同有限值、只有 1 至 19 筆共同有效觀察，分別回報 `no_common_timestamps`、`no_valid_observations`、`insufficient_observations`。20 筆是可計算區間的下限，不保證足以作可靠推論。比較不檢驗平穩性或校正多重搜尋。滾動 IC、重疊的前瞻報酬及持續的市場狀態都會影響區間涵蓋率。

結果列出未年化的兩側每期平均、平均差、區間、p 值、有效重抽樣次數與兩側 Pearson 相關（任一側為常數時為 `null`）。報酬差 0.01 為一個百分點，IC 差是係數單位。paired stationary bootstrap 以同一組區塊索引抽取 A 與 B。描述與推論的樣本和設定（含種子）相同時，數值相同，推論資格與解讀不同。明訂的 `block_size` 須為可轉成有限浮點數的正整數，可以大於有效樣本數。省略時以資料估計；長序列的自動估計會增加運算量。有限次重抽樣可能得到零 p 值或零寬區間。平均或平均差無法表示時回報 `undefined_statistic`，無有限的重抽樣差額時為 `no_valid_resample`。區塊選擇、常數資料的回退與 p 值的解讀界線見 [difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)，共用[最低樣本數](../src/tradingdev/domain/statistics/sharpe.py)在統計模組定義。

## 不可用與操作錯誤

- **來源或資格不符**：`success=true`、`status="unavailable"`、`result=null`，依 `unavailable.reason`、`detail` 與 `next_step` 處理。服務依序嘗試載入 A、B。在正常取得兩側的載入結果後，若 A 載入失敗就回報 A 的原因，否則回報 B 的失敗。任一側載入失敗時兩側身分都成為選擇器占位資料，可能含未參與選取的欄位，`source_hash="unavailable"` 無法核驗檔案。兩側載入成功、之後才不合格時則保留已載入身分。對齊前的筆數皆為占位，所有不可用結果都不出版。
- **資料讀取或計算失敗**：優先保留各來源的原因，例如 `run_not_found`、`research_evidence_invalid`、`zero_cost_prices_unavailable` 或 `series_unavailable`。其餘已處理的資料錯誤、或統計函式拒絕已通過服務參數檢查的計算，可回報 `comparison_error`。只查到 run 摘要或最新價格登錄無法證明原呼叫的資料可用；依前述來源核驗方式查對。未處理的基礎設施或計算例外會中止呼叫，即使另一側已有可回報原因，也可能只收到 MCP 工具錯誤。
- **請求不合法**：完整產品拒絕未知頂層參數；巢狀選擇器拒絕未知欄位，其他來源的合法欄位不參與選取。必要 ID 為空字串、未知模式或輸入型別錯誤會成為 MCP 工具錯誤。超出服務值域則傳回 `success=false`、`invalid_comparison_request`。例如 MCP 的 `confidence` 接受 JSON 數字，但須在 0 與 1 之間，數字 1 會被服務拒絕，字串或布林無法通過工具驗證。Python 服務要求 `float`。兩工具因可選擇出版而標示 `readOnlyHint=false`，只開放唯讀工具的客戶端可能無法呼叫。

## 可離線的成果

比較可用且要求 `save_artifact=true` 時才會出版 Markdown 與自含 HTML。成功回覆含各檔獨立的 ID 與 SHA-256（`artifact`、`html_artifact`）。兩檔都保留方法、來源、設定、資格、統計與限制，及完整有效遮罩、排除座標與原因、格點稽核。新檔的 `audit.paired_observations` 按 UTC 時序保留所有有效配對的 `timestamp`、`a`、`b`、`difference`，數值採計算用精度。有限的 A、B 相減若超出表示範圍，仍保留該列與兩側數值，差額記為 `null`。完整原始序列或遭排除的原值須回查來源。出版不會替原始訊號增加清理保護；舊檔仍可讀，但可能未內嵌逐筆值。

HTML 啟用 JavaScript 時可依 UTC 日期篩選，按時間或 A、B、差額欄切換升降序，並分頁查看。差額溢位時顯示原因，在兩種排序方向都置底。匯出的 JSON 含原時間順序與原精度的全部有效列，不受畫面篩選、排序或分頁影響。停用 JavaScript 時仍能展開完整分析 JSON 或閱讀 Markdown。分享任一完整檔都會分享所有列，顯示分頁不會縮小檔案或限制收件者能讀到的資料。

**出版與復原。** 配對檔依內容雜湊保存在 `paired_comparisons/`，首次建立須支援硬連結。只有位元組和登錄身分均相符才重用既有成果，不覆寫衝突的檔案。出版前及重用時檢查目的地與工作區邊界。檢查當下會拒絕目的檔為符號連結或解析至工作區外的路徑；出版期間目的檔及其祖先路徑必須保持穩定。兩檔依序出版，檔案與資料庫沒有跨資源交易。任一步驟失敗都會回報 `artifact_publication_failed`，沒有統計與檔案引用。磁碟上可能已有未登錄的檔案，或只有 Markdown 完成登錄。若只需統計，可用 `save_artifact=false` 重新計算；需要雙檔則排除故障後重新要求保存。每次重試都會重讀來源。

找回已登錄的檔案時，優先使用原回覆的兩個引用。沒有引用時，用 `list_artifacts` 依 `paired_comparison` 與 `paired_comparison_html` 類型分別查詢並續頁，省略 `run_id`。以各檔登錄的 `sha256` 核驗內容，再檢查 A、B 的順序、來源身分、有效設定及 run／產品基準解析後的 scope。零成本側的成果只保留價格 ID 與當時雜湊；原選擇器的 run 不在該側身分中，scope 也不參與比較。要把兩檔一同交付，還須核對兩份完整分析與稽核（含資格、結果、逐筆觀察）一致。檔案沒有呼叫 ID 或另一檔的引用。若價格已重新登錄，而失敗回覆沒有當時的來源雜湊，即使兩檔相符、引數相同也不足以歸屬到原呼叫。缺少可比對的當次紀錄應明說無法確認。沒有登錄或缺少查找工具時，須由工作區管理者協助。

**逐檔交付。** 配對檔沒有[簽署下載網址](run_artifacts.md#reading-artifact-delivery)。逐份取得該檔出版的 SHA-256（復原時用已辨識登錄的雜湊）。`get_artifact` 預設只查 metadata，沒有核驗原檔。

- 讀者可開啟原檔時，同機客戶端可直接計算該檔的位元組 SHA-256 並與出版雜湊比對，或呼叫 `get_artifact(include_content=true, offset=0, limit=1, expected_sha256=該檔雜湊)` 核驗整檔。兩種方式均須確認讀者能開啟最後提供的路徑。
- 讀者需要副本時，客戶端須能從第一頁起逐頁帶入同一可信雜湊，重組完整 UTF-8 文字，保存後核驗位元組，並分享可開啟的檔案。從第 0 個字元起到最後一頁的讀取與核驗見[文字成果分頁契約](run_artifacts.md#reading-artifact-text)。只取得路徑或一頁文字都無法交付遠端副本。
- 最終回覆提供每份可開啟且已核驗檔案的連結。若只能交付其中一檔，仍提供該檔並說明另一檔失敗的步驟。兩份皆無法交付時，分別說明限制。

完整績效報告與研究筆記另依使用者請求處理。配對檔 ID 不能當作[產生績效報告](reports.md#composable-offline-reports)的來源。可把 ID 記在筆記正文，配對檔須另行分享。把任一配對 ID 列為附件會使整份[筆記 ZIP](reports.md#research-notebooks-and-archives)匯出失敗。

## 驗證入口

- [時間對齊與缺值](../tests/domain/statistics/test_statistics_alignment.py)
- [來源、統計及出版](../tests/app/test_paired_comparison.py)與[邊界及部分復原](../tests/app/test_paired_comparison_edges.py)
- [離線 HTML 呈現](../tests/adapters/test_paired_comparison_html.py)
- [MCP 契約與雙檔重組](../tests/mcp/test_paired_comparison_contracts.py)及[stdio 工具錯誤](../tests/integration/test_mcp_contracts.py)
- [自然需求測試](../tests/e2e/test_llm_paired_comparison.py)（`live_llm`）
