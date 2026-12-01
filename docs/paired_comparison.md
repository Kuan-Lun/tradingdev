# 保存序列的配對比較

配對比較估計兩側在共同有效 UTC 時間戳的**每期算術平均值之差（A 減 B）**。它使用已保存的資料，保留原始成果，不重新回測、訓練、預測或抓取行情。比較一次選一對來源，兩側也可選同一來源。

## 呼叫與結果

MCP 客戶端從 `tools/list` 取得可用工具及其輸入、輸出 schema。`compare_saved_series(a, b, ...)` 接受 run、基準與訊號選擇器。`compare_signal_series(artifact_id_a, column_a, artifact_id_b, column_b, ...)` 專供兩組訊號，使用相同的配對服務。自訂主機只可使用已列出的探索工具，否則須提供已知來源 ID 與範圍，或改用完整主機。[工具組裝](../ARCHITECTURE.md#mcp-回覆契約)

Python 使用 [PairedComparisonService.compare](../src/tradingdev/app/paired_comparison_service.py)。來源或資格不足時，Python 與 MCP 都正常回傳不可用結果。Python 選擇器字典不合法會拋出 Pydantic `ValidationError`；選項無效或出版失敗則拋出 `PairedComparisonError`，以 `exc.code` 辨別原因。MCP 會把後者轉為結構化錯誤。選擇器與回覆欄位見 [SeriesSelection 與 PairedComparisonResponse](../src/tradingdev/app/contracts/paired_comparison.py)。

Python 與 MCP 回覆來源、資格、統計、對齊計數與有限範例；即使要求保存，完整稽核與逐筆配對也只在兩個檔案內。請求交付配對檔時，MCP 設定 JSON 欄位 `"save_artifact": true`，Python 傳入 `save_artifact=True`。完整績效報告與研究筆記另依請求處理。

## 來源與資格

| 選擇 | 使用哪些觀察 |
| --- | --- |
| `kind="run"`、`run_id`、可選 `scope` | signal 模式的個別回測使用已含成交成本的逐棒報酬。volume 策略的累計損益不適用。有出版的最佳化可選個別結果，walk-forward 選個別 fold（如 `fold/0/test`）。`test_summary` 或只有指標的試驗沒有逐筆觀察可配對。 |
| `kind="benchmark"`、`benchmark_mode="product"`、`run_id`、可選 `scope` | 使用所選 scope 已保存且可用的產品基準，保留其時間戳、成本、權益及本金口徑，包括符合條件的 volume 基準。 |
| `kind="benchmark"`、`benchmark_mode="zero_cost"`、`run_id`、`price_artifact_id` | 需有可核驗的 run，但計算忽略 scope，使用整個價格檔，手續費與滑價均為零。兩側都選零成本基準時，各自都須指定 run 與價格檔。 |
| `kind="signal"`、`artifact_id`、`column` | 使用保存的逐點 ML 評估。以 `get_evaluation_series_page` 找出 ID，選 `pearson_ic`、`spearman_ic` 或 `realized_return`。兩側須選相同欄位。 |

**回測與產品基準。** 各側以省略、`null` 或空字串選用該側預設 scope。用 `get_run` 找 run 與保存範圍，有歷史工具時也可查 `find_runs` 的結果及 `issues`。要查看策略的原始權益與報酬，呼叫 `get_run_equity` 並傳解析後的 scope，或省略 scope 以查預設結果。該查詢把空字串當作具名 scope，僅回傳已存的報酬，不會顯示配對推導值。要查看產品基準，先用 `list_artifacts(run_id=…, artifact_type="performance_json")` 找績效檔，再以 `get_artifact(include_content=true, expected_sha256=該檔登錄雜湊)` 從第 0 個字元讀取，依[文字分頁契約](run_artifacts.md#reading-artifact-text)讀完 JSON 後查 `benchmarks[scope]`。這些查詢讀取目前保存的資料。

配對須能核驗完整 run、所選範圍與頻率。策略側使用該 scope 的觀察時間；產品基準側使用基準自己的時間戳，即使策略側缺少時間戳也可比較合格的基準。分折摘要請改選個別 fold。未出版的最佳化只能用 job ID 查已記錄的試驗與指標，沒有可用的歷史觀察序列。歷史讀取會核驗整份績效、觀察與適用的研究證據，未選 scope 損壞也可能使整個 run 無法載入。請修復原始證據或改選可讀來源。歷史查詢及研究證據的登錄與核驗條件見[歷史觀察查詢](run_artifacts.md#historical-observation-queries)與[研究證據契約](run_artifacts.md#research-evidence-records)。

兩種來源均依原本 K 棒時間配對，不按日重算。ISO 日期、無時區時間（按 UTC）及帶偏移的時間可以混用，同側 UTC 座標須唯一。兩者取得報酬的方式稍有不同。

- **策略**的時間戳須已按 UTC 嚴格遞增。時間亂序，或已存的時間戳、報酬陣列與權益長度不符時，即使檔案雜湊相符，整份 run 仍在歷史核驗時回報 `performance_artifact_invalid`。策略觀察的 `returns` 欄位必須存在。已有報酬即按原值使用，個別空值留給對齊排除；整條為 `null` 才由權益與有限正初始本金推導。無法取得或推導整條報酬時回報 `not_applicable`，已讀到或已推導出報酬，而整條時間戳為 `null` 時，回報 `timestamps_unavailable`。
- **產品基準**須有可用的基準項目、相符的時間戳與權益曲線，才可使用已保存的報酬；使用已存報酬不要求基準本金。整條報酬省略或為 `null` 時，先按 UTC 時序排列基準權益，再用基準自己的正本金推導。缺基準或必要資料時回報 `benchmark_unavailable`，記錄為不可用的基準沿用其原原因。結構損壞（如可用基準缺少時間陣列）也可能先使整份績效檔核驗失敗。保存條件見[績效與觀察](performance_artifacts.md#performance-scopes-and-provenance)及[基準](performance_artifacts.md#benchmarks)。

從權益回推時，第一筆以初始本金作分母，之後使用相鄰保存列的權益。任一端缺值或分母為零，該期就缺值；有限負權益仍可得到報酬比率。這讓配對能比較部分標準回測未產生整條報酬的路徑。若整個時間點缺席，推導的報酬可能跨越數期。即使成功推導一條序列，缺值或溢位也可能使它沒有共同有限觀察。

run 可與 run 或產品基準比較，產品基準也可互比。這些組合須比對所屬策略 scope 的 `init_cash`、`periods_per_year` 與 `risk_free_rate`。每項設定若兩側都缺少或為 `null`，會通過該項比對，但無法核實當時採用的值；只有一側有值則不相容。推導基準報酬的本金另取自該基準，volume 基準可使用單位本金。標的、成本、涵蓋期間與期末平倉政策可不同。配對只計共同有效觀察的未年化平均差，因此即使產品基準涵蓋不完整也可能可用；[完整報告](reports.md#composable-offline-reports)的全期總報酬差另須基準完整涵蓋，Python 的 [compare_to_benchmark](../src/tradingdev/domain/statistics/benchmark.py) 另提供年化主動報酬。

run／產品側的 `sources[].settings` 列出本金、頻率等配對用設定。要核對策略成交的手續費率與滑價率，請讀取該次執行 manifest 的 `config.backtest.fees` 與 `config.backtest.slippage`。已登錄的 manifest 可用 `get_artifact` 和登錄的檔案 SHA-256 核驗。缺少登錄時，請工作區管理者依 run 的 `manifest_hash` 核對原始 manifest；缺少可核驗的快照時，須說明無法確認這兩項費率。產品基準的成本另見該側 `benchmark_costs`。[執行設定快照](run_artifacts.md#execution-manifest)

同一次比較內，重複的 run ID 共用第一次成功載入的快照。run／產品的 `source_hash` 識別所選績效、觀察與相關設定，不能當作績效檔的 SHA-256，也未涵蓋另存的核准研究證據。要在日後獨立核對當次樣本外標記，請保留該次 `claim_scope`、兩側的[歷史觀察](run_artifacts.md#historical-observation-queries)，以及能把它們連回原執行與核准作業的[研究證據](run_artifacts.md#research-evidence-records)。指紋定義見 [_run_identity](../src/tradingdev/app/paired_comparison_service.py)。

**零成本價格。** 零成本基準可與 run 或另一零成本基準比較，頻率須相同，不比對上述三項策略設定。用 `list_artifacts(artifact_type="raw_price_series")` 尋找價格檔。若尚未登錄，整合程式可在同一工作區用 `SQLiteStore.create_artifact` 指定 `artifact_id`、`run_id=None`、`artifact_type="raw_price_series"`、指向工作區內可讀檔案的絕對 `path` 與原始位元組的 `sha256`。配對時以該 ID 作為 `price_artifact_id`，選擇器另須提供可載入的 `run_id`。服務核驗整份檔案後才解析，MCP 沒有從行情快取建立此登錄的工具。[SQLite 登錄介面](../src/tradingdev/adapters/storage/sqlite.py)

價格檔須為 UTF-8 JSON，含非空來源字串 `source`、非空且等長的 `timestamps` 與 `closes`。時間字串須指定含四位年份的固定日期，可含日內時刻與奈秒。相對時間（如 `today`、`now`）或只有時刻的字串會讓該來源不可用。時間須全部帶時區或全部不帶（按 UTC），轉成 UTC 後唯一且嚴格遞增。收盤價須為能轉成有限正浮點數的 JSON 數字，布林或數字字串無效。價格無法表示時該來源不可用；兩個有限價格相除若溢位，排除該期報酬。檔案沒有必填的標的欄位，來源標籤也無法核實行情出處或與 run 的關聯。

[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py) 按各 UTC 日最後價格計算，報酬標在 UTC 午夜。首日從第一筆價格起算，之後用前一個有價格的日收盤。一筆價格只得到一個零報酬，不能滿足最低筆數。缺一天時，同一時間戳的兩筆報酬可能涵蓋不同期間；日頻策略若在 UTC 16:00 記錄也沒有午夜交集。

同一呼叫重用相同價格 ID 的核驗結果。價格 ID 可以重新登錄，需保留多個版本時應保存各自的檔案與 ID。要查當時的來源標籤與完整價格期間，以該側 `artifact_id` 呼叫 `get_artifact(include_content=true, expected_sha256=該側 source_hash)`，依[文字分頁契約](run_artifacts.md#reading-artifact-text)從第 0 個字元讀完並查看 `source`、`timestamps`。`alignment.common_period` 只涵蓋兩側交集。若目前登錄的檔案已變更，須向管理者取得雜湊相符的原始副本；取不到時應說明無法核驗。

**訊號定義。** 兩側可選不同候選模型、方法或參數，必須選同一欄位，且除頂層 `candidate` 外的完整保存評估設定相同。比較明確要求整數 `horizon`（至少 1）與 `window`（至少 2）。其他設定如 `ic_methods` 的有無及鍵排序後的 JSON 表示也須相同（數字 `1` 與 `1.0` 可造成不相容）；雙方未保存的內容無法藉此核實。比較不重算 IC，也不以現時的模型、資料集或排行榜驗證宣告。要比較訊號預測能力，請選同一種 IC。`realized_return` 是按決策時間配對的標的前瞻報酬，不含訊號交易成本。公開評估中，同資料集相同觀察列的候選使用相同標的報酬。設定相符也可能跨標的、資料集或實際持有區間；要核對逐點列未保存的標籤起訖，須查原始評估設計。

每側獨立載入並核驗整份逐點資料；分頁及匯出上限不限制比較讀取，未初始化的儲存區可能需要建立目錄。請保留訊號 artifact ID 與選定欄位。其 `source_hash` 是保存的 Parquet 位元組雜湊，artifact ID 另外綁定 manifest（含資料集、候選與訓練宣告）。只有內容雜湊無法驗證生產者或訓練宣告。缺欄或未存為整數／浮點型別回報 `series_unavailable`，可載入的數值欄若沒有共同有限值則由對齊階段回報。

配對服務以每側原始來源身分的緊湊 UTF-8 JSON 大小決定是否內嵌。MCP 序列化的預設欄位與回覆包裝另計。原始身分超過 4 KiB 時，`metadata_status="referenced"` 表示完整設定改由保存的 `artifact_id` 查閱。統計及資格仍用原始完整設定。來源標記過長時，回覆以 `producer_tag_allows_inference` 表示該標記是否通過推論條件。依 `next_step` 可讀取含完整標記與設定的 manifest。manifest 本身未分頁，若客戶端容量不足、無法讀取該列或未提供讀取工具，請工作區管理者依 ID 核驗原始 bundle。有要求出版時，兩分析檔仍保留完整來源身分。

標準 fold 預測可分頁或匯出，保存的 `forward_return` 不是可選欄位，分折設定也沒有配對所需的 `horizon`、`window`。自訂 fold bundle 若有合格欄位及設定，`fold_range` 取首列保存的訓練及評估起訖，缺少任一必要欄位時整項為 `null`。要核對未保存的邊界，請查原始分折設計。`alignment.common_period` 只給出交集首末時間。核對期間內實際納入的座標須查配對分析檔的逐筆明細。配對核驗與 MCP 逐列讀取的型別條件各有用途，通過其中一項不保證另一項成功。序列探索、核驗及保留方式見[逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)。

**頻率。** 兩種模式都要求已核實且相同的頻率。run 與產品基準只看所選 scope 的保存設定，缺少時不從 manifest 或時間戳推測。固定長度的等價表示如 `1d` 與 `24h` 相符；月頻須有相同倍數與單位代號。`MS` 與 `01MS` 相符，`M` 與 `ME` 不符。解析入口為 [bar_duration_ns 與 calendar_month_frequency](../src/tradingdev/domain/performance/sampling.py)。

零成本價格使用日頻。訊號則從各自保存列的 UTC 時間戳推斷間隔。例如原始 15 分鐘資料若固定隔一列保存，服務只看得到 30 分鐘的間隔。須回查原始資料才能判斷是否漏列。兩側間隔分別為 15 與 30 分鐘時回報 `frequency_mismatch`；間隔不規則或不足兩個時間戳時回報 `frequency_unknown`。已知頻率的 run 或基準即使只有一筆，仍依交集及有效筆數判定。

## 對齊、推論與統計量

先載入兩側資料並核對定義、頻率與設定，再以相同 UTC 時間戳取交集，不補值。直接呼叫純函式 [align_masked_pair](../src/tradingdev/domain/statistics/alignment.py) 時，兩側索引須為有時區、唯一且無缺漏的時間戳。回覆的 `original_lengths` 計送入對齊的序列長度，對零成本基準是日報酬筆數。`common_period` 涵蓋整個交集，包括無效列。保存的有效遮罩每一位對應排序後的一個共同時間戳；只有雙方都有限才納入，`valid_mask_count` 等於 `valid_observations`。

單邊獨有座標只記另一側缺席；共同座標上則分側記錄排除原因。暖身界線是**該側完整時間序列**的第一筆有限值。該筆即使不在交集內，也能結束暖身；第一個共同座標已可能是暖身後的缺值。整側沒有有限值時另行標示。一個時間戳可有兩筆排除原因。日曆缺少的格點另計，不能與排除原因數相加當作觀察總數。回覆只列有限的排除及格點範例；即使只取統計，仍會讀取完整來源並建立完整對齊稽核。

對齊成功後，沒有共同座標為 `no_common_timestamps`，沒有共同有限值為 `no_valid_observations`，只有 1 至 19 筆有效配對為 `insufficient_observations`。20 筆是計算下限，不保證足以作可靠推論。符合下限後，再按模式判斷資格。

- **描述比較（預設）**按有效觀察的位置重抽樣，把缺口兩旁的有效值視為相鄰。相同且已核實的非日／小時頻率也可用，此時 `alignment.cadence="unsupported"` 表示未做日曆稽核，與對齊前即拒絕的 `frequency_unknown` 不同。p 值只作描述。
- **推論比較**要求共同 UTC 日頻或小時頻格點完整，並且兩側在共同座標自各自暖身結束後都持續有效。日曆稽核從首個共同座標起算（不必是午夜），每個相鄰共同座標須正好相隔一個週期。即使沒有缺少預期格點，加進格點以外的共同觀察也會使推論回報 `cadence_gap_unsupported`。格點未檢查或交集不足兩點時，缺少格點清單同樣可為空。
- **推論來源**由服務標記 run 與基準；訊號 manifest 的來源標記必須為字串，缺欄或型別錯誤會使兩種模式都無法載入。可讀的空字串或字面值 `unknown` 令推論回報 `source_qualification_unknown`。其餘字串均通過這項檢查，包含 `caller_array`；低階寫入者可自行宣告，故不能用它核實生產者。若只是格點、暖身後缺值或可讀的來源標記不支持推論，仍可在頻率相符且樣本足夠時改做描述比較。
- **樣本外資格**只有兩側都選已核驗研究證據的 run 測試 scope，且比較可用時，才標為 `verified_out_of_sample`。訊號、基準及不可用結果均為 `in_sample_or_unknown`。同一個 test scope 可與自己比較，標記無法證明試驗獨立或未曾用同一期間選參。

結果列出兩側每期平均、平均差、區間、p 值、有效重抽樣次數及兩側 Pearson 相關（任一側為常數時為 `null`）。報酬差未年化，0.01 是一個百分點；IC 差使用係數單位。paired stationary bootstrap 為 A 與 B 抽取同一組區塊索引，同樣本及設定（含種子）的描述與推論數值相同，但解讀不同。即使符合推論資格，區間也不保證達到名目信心水準的涵蓋率。解讀時須考慮滾動 IC、重疊持有期及市場狀態；比較不檢驗平穩性或校正多次比較。

可指定能轉成有限浮點數的正整數 `block_size`，可大於樣本數。手動指定會略過自動選擇中逐對留一、重算兩側統計的步驟。若自動估計沒有可用變異或有限估計，區塊取 1；定義見 [_block_length 與 MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py)。[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py) 說明自動選擇、百分位區間及 p 值的有限抽樣精度。常數可得零寬區間，有限次抽樣的 p 值也可能為零。

只有計算出的兩側平均及差額均有限，才會產生區間。即使每筆與數學上的平均都有限，加總仍可能溢位，回報 `undefined_statistic`。若點估計有效，只排除非有限的重抽樣差額，全數被排除才回報 `no_valid_resample`。這與可用結果中個別兩數相減溢位、僅在該列留下空差額不同。

## 不可用與操作錯誤

- **來源或資格不符**時，兩個入口都正常回傳 `success=true`、`status="unavailable"`、`result=null`。依 `unavailable.reason`、`detail` 與 `next_step` 處理。A、B 依序嘗試載入；兩側都正常返回時優先回報 A 的失敗原因。任一側載入失敗時兩側身分皆為選擇器的占位資料，可能含未參與選取的欄位，`source_hash="unavailable"` 無法核驗內容。後續資格或計算失敗則保留已載入的兩側身分。所有不可用回覆的 `qualification.both_snapshots_verified` 均為 `false`，須合看原因與身分；對齊前的筆數是占位，完成對齊後才是實際計數。所有不可用結果都不出版。
- **資料或計算失敗**時保留來源原因，如 `run_not_found`、`research_evidence_invalid`、`zero_cost_prices_unavailable` 或 `series_unavailable`。其餘已處理的資料錯誤，或統計函式在服務參數驗證後仍以 `ValueError` 拒絕計算，會回報 `comparison_error`。未處理的例外會中止 Python 呼叫，或成為 MCP 工具錯誤。
- **MCP 請求不合法**時，完整產品拒絕未知頂層參數，巢狀選擇器拒絕未知欄位，適用於其他來源的合法欄位不參與選取。必要 ID 為空字串、模式未知或型別錯誤會成為工具錯誤。超出服務值域會傳回 `success=false`、`invalid_comparison_request`。例如 JSON 數字 1 不符合 `0 < confidence < 1`，字串或布林則無法通過工具型別驗證。直接呼叫 Python 時 `confidence` 需為 `float`，例外種類見[呼叫與結果](#呼叫與結果)。兩項 MCP 工具因可出版而標示 `readOnlyHint=false`，限定唯讀工具的客戶端可能無法呼叫。

## 可離線的成果

比較可用且要求保存時才會出版 Markdown 與自含 HTML。成功回覆含各檔獨立的 ID 與 SHA-256（`artifact`、`html_artifact`）。兩檔都保留方法、來源、設定、資格、統計與限制，及完整有效遮罩、排除座標與原因、格點稽核。新檔的 `audit.paired_observations` 按 UTC 時序保留所有有效配對的 `timestamp`、`a`、`b`、`difference`，數值採計算用精度。有限的 A、B 相減若超出表示範圍，仍保留該列與兩側數值，差額記為 `null`。完整原始序列或遭排除的原值須回查來源。出版不會替原始訊號增加清理保護；舊檔若未內嵌逐筆資料，仍可閱讀當時保存的分析，但沒有逐筆表格或逐筆 JSON 可匯出，啟用 JavaScript 也無法補回。

有逐筆資料的 HTML 啟用 JavaScript 時可依 UTC 日期篩選，按時間或 A、B、差額欄切換升降序，並分頁查看。差額溢位時顯示原因。按差額排序時該列在兩個方向都置底；按 A 或 B 排序時仍依該側數值排列。匯出的 JSON 含原時間順序與原精度的全部有效列，不受畫面篩選、排序或分頁影響。停用 JavaScript 時仍能展開完整分析 JSON 或閱讀 Markdown。分享任一完整檔都會分享所有列，顯示分頁不會縮小檔案或限制收件者能讀到的資料。

**出版與復原。** 配對檔存於 `paired_comparisons/`，每個檔名取該格式內容 SHA-256 的前 16 碼，核驗用完整雜湊。每次需要建立缺少的檔案時，該工作區的檔案系統都須支援硬連結。服務在寫任一檔前先檢查兩個目的檔及其登錄，任一已知衝突即停止本次寫入。會拒絕檢查當下為符號連結的目的檔或解析至工作區外的路徑；出版期間目的檔及祖先路徑須保持穩定。

通過預檢後依序出版 Markdown、HTML。檔案與資料庫沒有跨資源交易，後續失敗可能留下未登錄的檔案，或只有 Markdown 完成登錄。整次失敗的代碼為 `artifact_publication_failed`，沒有統計或雙檔引用。只需統計時可省略保存選項重算；需要兩份檔案時，排除故障後重新要求保存。重試會重讀來源。若重新產生相同內容，可為位元組相同的未登錄檔補登錄，亦可為身分相符的既有登錄補建遺失檔案。若檔案雜湊相符仍報登錄衝突，請管理者核對登錄的類型、路徑、metadata 與 run 關聯（配對檔不屬於單一 run）。

以原回覆的兩個引用找回檔案。若無引用，分別用 `list_artifacts(artifact_type="paired_comparison")` 與 `"paired_comparison_html"` 查當前登錄，省略 `run_id`，有續頁才往後讀。逐檔以該登錄的 `sha256` 核驗內容，再查 A、B 的順序、來源身分、有效設定及 run／產品基準的解析後 scope。零成本側只保留價格 ID 與當時雜湊，選擇器的 run 不在該側身分中，scope 也不參與比較。

要將兩檔一起交付，另須核對完整分析與稽核，包括資格、統計及每一筆觀察。這能辨認內容相符的成果。檔案沒有呼叫 ID 或另一檔的引用，不同呼叫也可得到相同內容，例如自動與指定相同區塊長度。要確認來自某一次呼叫，須有該次出版回覆或其他可建立關聯的紀錄。價格 ID 曾重新登錄、當次沒有來源雜湊時，僅知道引數也無法核對當時的價格版本。無法辨認應明說；沒有登錄或缺乏查找工具時，請工作區管理者定位原檔。若已知該次出版雜湊且有原檔存取權，可直接核驗。

**逐檔交付。** 配對檔沒有[簽署下載網址](run_artifacts.md#reading-artifact-delivery)。逐份取得該檔出版的 SHA-256（復原時用已辨識登錄的雜湊）。出版引用沒有檔案路徑，可用 `get_artifact(artifact_id)` 找到登錄路徑；這一步只查 metadata，沒有核驗原檔。

- 讀者可開啟原檔時，同機客戶端可直接計算該檔的位元組 SHA-256 並與出版雜湊比對，或用該檔 ID 呼叫 `get_artifact(include_content=true, offset=0, limit=1, expected_sha256=該檔雜湊)` 核驗整檔。兩種方式均須確認讀者能開啟最後提供的路徑。
- 讀者需要副本時，從第 0 個字元起，每次帶入該檔的可信雜湊，依 `content_page.next_offset` 續讀直到為 `null`。首個回覆即可是最後一頁。客戶端須能依序重組全文、保存 UTF-8 位元組、核對保存後的雜湊，並分享讀者可開啟的檔案。參數及續讀方式見[文字成果分頁契約](run_artifacts.md#reading-artifact-text)。
- 最終回覆提供每份可開啟且已核驗檔案的連結。若只能交付其中一檔，仍提供該檔並說明另一檔失敗的步驟。兩份皆無法交付時，分別說明限制。

完整績效報告與研究筆記另依使用者請求處理。配對檔 ID 不能當作[產生績效報告](reports.md#composable-offline-reports)的來源。可把 ID 記在筆記正文，配對檔須另行分享。把任一配對 ID 列為附件會使整份[筆記 ZIP](reports.md#research-notebooks-and-archives)匯出失敗。

## 驗證入口

- [時間對齊與缺值](../tests/domain/statistics/test_statistics_alignment.py)
- [來源、統計及出版](../tests/app/test_paired_comparison.py)與[邊界及部分出版失敗](../tests/app/test_paired_comparison_edges.py)
- [離線 HTML 呈現](../tests/adapters/test_paired_comparison_html.py)
- [MCP 契約與雙檔重組](../tests/mcp/test_paired_comparison_contracts.py)及[stdio 工具錯誤](../tests/integration/test_mcp_contracts.py)
- [自然需求測試](../tests/e2e/test_llm_paired_comparison.py)（`live_llm`）
