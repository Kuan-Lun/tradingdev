# 保存序列的配對比較

配對比較以兩側共同有效的 UTC 時間戳估計 **A 的每期平均值減去 B 的每期平均值**。
它只讀保存資料，不執行回測、訓練、下載或重新 predict。選擇一次只涵蓋一對來源。

## 呼叫與結果

MCP 客戶端從 `tools/list` 取得輸入與輸出 schema。`compare_saved_series(a, b, ...)` 接受兩個
來源選擇器，可選 run、基準或訊號。在該工具的說明可查各類選擇器的必要欄位及重抽樣選項界線。`compare_signal_series` 接受具名的
`artifact_id_a`、`column_a`、`artifact_id_b`、`column_b`，共用相同的比較與出版服務。
Python 可呼叫 [PairedComparisonService.compare](../src/tradingdev/app/paired_comparison_service.py)；
可用參數、預設值及選項驗證以該方法為準。選擇器、回覆形狀與數量界線見
[SeriesSelection、PairedComparisonResponse 及常數](../src/tradingdev/app/contracts/paired_comparison.py)。
run 與基準都須指定已登錄的 run（查無紀錄為 `run_not_found`）。[歷史載入](../src/tradingdev/app/trade_history_service.py)讀取績效與觀察檔。run 宣告執行 manifest 時會核對該 manifest；有[提交研究證據](run_artifacts.md#research-evidence-records)時，另驗證它與 parent job 及 scope 的綁定。宣告的證據遺失或無效會阻止比較。從未宣告亦未留下研究證據的歷史或直接執行仍可依其保存觀察與設定配對，但沒有取得樣本外標記所需的證據。
`get_run` 可查 run 與 scope，`get_run_equity` 查看策略權益。要檢查產品基準的觀察與涵蓋期間，用 `list_artifacts(run_id=…, artifact_type="performance_json")` 找該 run 的績效檔，再用 `get_artifact(include_content=true)` 續讀績效檔，查所選 scope 的基準。
run 與產品基準省略 `scope` 或傳入空字串時使用該 run 的預設值。walk-forward 的預設 `test_summary` 沒有逐筆觀察，須選個別 fold，例如 `fold/0/test`。
只有部分最佳化紀錄時，`get_optimization_trials(job_id)` 可列出已保存的 scope，將該 job ID 當作 `get_run_metrics` 的 `run_id` 並指定 scope 可查指標。這些紀錄不能當作配對所需的已出版 run。

## 來源與資格

| 選擇 | 保存內容、成本與限制 |
| --- | --- |
| `kind="run"`、`run_id`、可選 `scope` | 使用指定或預設的 signal 模式 scalar backtest scope。volume 的累計損益回報 `not_applicable`，fold summary 沒有原始 observations。優先使用已保存的 `returns`，它須與權益曲線等長並有對應時間戳。只有缺少 `returns` 時，才用保存的權益及有限正數 `init_cash` 推導每期報酬。成交成本已反映在保存績效。 |
| `kind="benchmark"`、`benchmark_mode="product"`、`run_id`、可選 `scope` | 指定或預設的 run scope 須有 observations 及可用的產品基準。即使已有 `returns` 也須有基準時間戳與權益曲線。優先使用保存的報酬；缺席時才用基準自己的正本金和權益曲線推導。採用的報酬與基準時間戳須等長。回覆列出基準定義 ID、手續費、滑價及實際本金口徑。完整定義保存在該 scope 的 [BenchmarkScope](performance_artifacts.md#benchmarks)。 |
| `kind="benchmark"`、`benchmark_mode="zero_cost"`、`run_id`、`price_artifact_id` | 須能載入該 run。忽略 `scope`，使用整份已登錄且通過核驗的原始價格。來源標示價格 artifact，不含 run/scope；使用零手續費及零滑價。 |
| `kind="signal"`、`artifact_id`、`column` | 用 `get_evaluation_series_page` 尋找已保存的逐點評估。每側可選 `pearson_ic`、`spearman_ic` 或 `realized_return`。前兩者是各自的資訊係數，後者是未扣成交成本的標的前瞻報酬。一般 fold-validation 序列的 `forward_return`、預測與 target 沒有這三種可選欄位；缺少指定欄位、或欄位沒有實數型別時回報 `series_unavailable`。 |

**從權益推導報酬。** 第一期以本金為期初值，後續以相鄰保存列計算。某列權益為空或非有限時，
該期與下一期均缺值；淨值從正數降為零時該期為 −100%，下一期無法以零為分母。如果某時間戳
根本沒有保存列，相鄰列推導的報酬可能跨過缺少的時間。缺少整條報酬序列時，推導會使用有限且非零的前期權益作分母，包含負權益。[標準回測績效](../src/tradingdev/domain/backtest/metrics.py)要求整條路徑的期初權益皆為正且期末權益非負才產生該報酬序列；逐列推導值不能視為當時已保存的績效指標。有 `returns` 的來源直接採用其保存值。
run 與產品基準使用保存的每根 K 棒時間戳與報酬，不重新按日取樣。通過歷史證據核驗後，配對解析器才將 ISO 日期、無時區時間（按 UTC）及帶時區偏移的時間轉成 UTC；同一陣列可混用這些表示。
同一次比較對同一 run 的選擇共用一次歷史載入。[服務的 _run_identity](../src/tradingdev/app/paired_comparison_service.py)
綁定所選 scope 的績效、觀察、參數及 run 識別資訊，該雜湊不涵蓋同一績效檔內的指標定義目錄，也不涵蓋另行保存、用於樣本外標記的研究證據。

**零成本原始價格。** `list_artifacts(artifact_type="raw_price_series")` 可查已登錄的價格檔。
檔案解析後的路徑須在 workspace 內。服務核對同一份檔案位元組的 SHA-256 後解析 JSON；
`timestamps` 與 `closes` 必須非空、等長，時間嚴格遞增，價格須為可表示成有限正數的 float64 範圍內的 JSON 數字，`source` 是非空字串。
這驗證檔案內容與登錄的一致性，來源標籤不能證明行情出處或其與所選 run 的關聯。
[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py) 使用
[period_returns](../src/tradingdev/domain/statistics/periods.py) 按 UTC 日取最後價格，標記在 UTC 午夜。
第一天從檔案第一筆價格算到該日最後一筆；整份只有一筆價格時得到一個零報酬，
若來源相容且得到一筆共同有效觀察，回報 `insufficient_observations`。後續相對上一個有觀察的日收盤，報酬可能跨日曆缺口。即使價格可表示，兩個價格相除仍可能溢位；該筆非有限報酬會被排除。
服務先載入 run，該步失敗會保留歷史來源錯誤。價格登錄不存在、類型不符、檔案或價格內容未通過核驗時回報 `zero_cost_prices_unavailable`；讀取登錄本身發生解析錯誤可回報 `comparison_error`。
整合程式可使用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 登錄工作區內的價格檔與其 SHA-256。同一 ID 可更新登錄；要讓不同價格版本日後均可重選，須各自保留檔案與 ID。來源雜湊代表此次實際核驗的位元組。
價格檔的時間戳必須全部是日期或時間字串。服務先驗證 JSON 元素型別，單一數字（例如 `2024`）也會令該檔不可用。
[時間解析](../src/tradingdev/domain/statistics/periods.py)接受全部附時區或全部無時區（按 UTC），拒絕混用。
失敗回覆保留每側所選的 `artifact_id`。若兩側都選原始價格，回覆未指明失敗側，應分別查核，或用 `list_artifacts(artifact_type="raw_price_series")` 改選價格檔。目前 MCP 沒有從行情快取建立或登錄這種檔案的工具。

**可配對的定義。** run 可與 run、產品基準或零成本基準配對。兩個產品基準可互比，
兩個零成本基準也可互比；產品基準與零成本基準不能直接配對。run 與產品基準的組合
（包含同類互比）按各自所屬 run scope 比對 `init_cash`、`periods_per_year` 與 `risk_free_rate`。
兩側都缺少同一設定也會相等；要核實原本採用的值，須查各自保存的結果。
產品基準的 `capital_basis` 沿用基準自己的設定。有初始本金時為 `run_init_cash`，
沒有本金的 volume scope 則使用單位本金 1（`normalized_unit`）；仍可在相容的基準間比較報酬。
含零成本價格的組合不比對上述三項設定。配對不要求標的、成交成本、完整涵蓋期間相同，
計算的共同樣本平均差，與標準報告要求完整基準涵蓋的超額報酬有不同用途。
對齊只核對報酬的時間戳。例如基準缺少週二價格，週三的報酬可能從週一收盤算起，而同一列策略報酬只涵蓋週二到週三。解讀差額時，應一併查看原始價格涵蓋期間。
兩側可選同一來源與欄位。若採用相同觀察且比較可用，差額為零。
比較兩個零成本基準時，每側都須先載入各自指定的 run。若兩側選定相同的價格 ID，便共用首次核驗的價格資料與來源雜湊；下次比較會重新讀取當時的登錄。

訊號只能配對同一欄位。雙方預測期 `horizon` 須為至少 1 的整數，評估視窗 `window` 須為至少
2 的整數。除 `candidate` 外，保存的所有評估設定均須一致，包括已保存的分位數量及 IC 方法。
`realized_return` 依每個有效評估列的決策時間戳配對；預測期超過一根 K 棒時，相鄰列的前瞻期間可能重疊。
同資料集同一批列的候選可能得到完全相同的標的報酬，零差額不能判定訊號效果相同。
候選模型、方法或參數可以不同；兩側回覆保留完整設定、entry、指紋及訓練／評估關係。配對不核對兩側是否使用相同標的、資料集或標籤報酬的實際起訖。解讀候選差異前須另查原始評估設計。
每個訊號選擇器獨立載入保存的 bundle，兩次讀取不共用 store 快取。`source_hash` 識別序列內容，
artifact ID 綁定 manifest 與序列。這條路徑不重驗目前的排行榜、模型、資料集或行情；
資料保存、清理與核驗範圍見[逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)。
產品基準的來源雜湊涵蓋選取的整份基準及其成本。

**頻率。** 載入兩側並確認類型可配對後，服務才核對頻率。run 與產品基準使用所屬 scope 的保存設定，
來源身分保留原值。[頻率解析](../src/tradingdev/domain/performance/sampling.py)以 `bar_duration_ns` 比對固定長度（如 `1d` 與 `24h`）；`calendar_month_frequency` 正規化正整數倍數，保留區分大小寫的月頻慣例。例如 `MS` 與 `01MS` 相容，`M` 與 `ME` 不互換。零成本價格一律為日頻。訊號用保存 UTC 時間戳推斷規則間隔，
15 與 30 分鐘回報 `frequency_mismatch`。任一側頻率無法核實（例如訊號不規則或不足兩點），
描述與推論皆回報 `frequency_unknown`。相同的保存頻率不代表實際時間格點完整。日頻回測如標在 UTC 16:00，也不會與標在午夜的零成本日報酬配對。

## 對齊、推論與統計量

服務以雙方**完全相同的 UTC 時間戳**互配，不補值。直接呼叫純函式
[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py) 時須提供兩個 `pandas.Series`，索引皆為有時區的 `DatetimeIndex`。函式將索引轉為 UTC，按時間排序再判斷暖身期；無時區、缺失時間戳或同側座標重複均拒絕。值可缺失，數字字串、布林及複數等不會當成實數。
`common_period` 與有效遮罩對應依時間排序的交集，含後來被排除的共同座標。
每側依自己第一筆有限觀察區分前段 `warmup` 與後續 `interior_gap`（包括尾端缺值）；
若整側都無有限觀察，該側在共同座標上記為 `empty_series`。同一時間戳可各有一筆排除原因。
單邊才有的時間另記。回覆列出原始長度、交集筆數、共同有效筆數與分原因計數。
`excluded_sample` 最多列出 20 筆排除座標及原因。`missing_timestamps_count` 是日曆稽核找到的
缺少座標總數，`missing_timestamps_sample` 最多列出其中 20 筆。範例上限只影響回覆大小；日／小時日曆稽核仍建立整段共同期間的格點，即使未要求出版，耗用的記憶體仍隨期間長度增加。

日曆稽核只在至少兩個共同時間戳時，從第一個共同時間戳到最後一個建立日頻或小時頻格點。
例如每日 16:00 UTC 也可符合日頻；兩端單邊的觀察仍計為排除，不延長稽核範圍。`cadence_complete`
同時檢查缺少格點與實際步長。缺少座標計數為零，仍可能是未檢查或存在偏離格點的觀察。
格點只稽核雙方共同的時間軸，兩側各自額外的座標（包括共同期間內的單邊座標）不參與步長檢查。直接呼叫純函式的日曆參數只辨識 `1d`、`1h`；服務會先正規化頻率。其他**已核實且相同**的間隔可做描述比較，對齊的 `cadence` 標為 `unsupported`。
無交集回報 `no_common_timestamps`，交集無任何有效配對回報 `no_valid_observations`，
有共同有效觀察但不足 20 筆回報 `insufficient_observations`。對齊與資格通過後，非有限估計回報 `undefined_statistic`，沒有可用重抽樣回報 `no_valid_resample`，計算因無效輸入失敗則回報 `comparison_error`。若已通過來源核驗、
但對齊時發現重複時間戳等輸入問題，則回報 `comparison_error`；原始價格或訊號
在來源核驗階段遭拒時使用各自的來源錯誤。

可用結果回覆平均值、A 減 B 的估計與區間、p 值解讀、實際重抽樣設定與有效次數，
以及對齊後兩側資料的 Pearson 相關（任一側為常數時為 `null`）。
比較使用未年化的每期算術平均，不扣除無風險利率。報酬採原始比例，報酬差 0.01 表示一個百分點。IC 差額使用係數本身的單位。
[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py) 使用
paired stationary bootstrap。省略 `block_size` 時逐筆留一估計差額的影響；若留一統計量無法估計，改用逐筆差額決定區塊長度。長序列中，每省略一筆配對都須重算兩側統計量，這筆額外工作不受 `reps` 限制；可依研究設計指定正整數 `block_size` 跳過這一步。樣本下限由
[MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py) 定義。
常數樣本仍可得到零寬的平均差區間。

- **描述比較**預設按共同有效觀察的位置重抽樣，會將缺口兩側的有效值視為相鄰。
  p 值標為 `descriptive_only`，不能作為顯著性結論。
- **推論比較**在筆數足夠後要求完整 UTC 日／小時格點。以各側自己的第一筆有限值為準，其後在共同座標上有缺值即不合格，即使另一側仍在暖身。格點或有效性不符時回報 `cadence_gap_unsupported`。服務為成功載入的 run、產品基準及原始價格指定來源標記，訊號沿用 manifest 的 producer 標記。公開評估服務依來源設定標記，例如 Python 提供外部訊號值時記為 `caller_array`。直接寫入 artifact 的整合程式可提供其標記，比較時無法補填。缺乏可用標記（空值、空字串或 `unknown`）會回報
  `source_qualification_unknown`。p 值由線性插值的百分位區間邊界反解。
  來源標記不會驗證生產者身分。格點完整也不能驗證序列平穩性；重疊的前瞻報酬或滾動 IC 可能高度相關，市場狀態改變也會影響區間的涵蓋率。比較不做多重搜尋或選擇偏誤校正。
- **樣本外資格**由整對來源的 `claim_scope` 表示。只有兩側選取的 run scope 都是 test
  且具保存研究證據，才標示 `verified_out_of_sample`。此標記核對的是已保存的測試範圍與證據，無法確認研究者曾否用同一期間選參或進行其他研究。訊號、基準及不可用結果皆為
  `in_sample_or_unknown`。通過推論的來源檢查不會自行取得樣本外資格。不同 dataset 或
  model ID、未訓練模型都不能證明未調參。

## 不可用與操作錯誤

正常完成資格判定但不可比較時，回覆 `success=true`、`status="unavailable"`、`result=null`，
並以 `unavailable.reason`、`next_step` 與 `detail` 指引後續。因來源載入而回報 `unavailable` 時，
兩側身分均為選擇器的占位資訊；若皆失敗則先回報 A 的原因。`unavailable.source` 不指明失敗側。若在來源載入、資格比對或對齊成功前遭拒，原始長度、交集及排除等數量是尚未量測的占位值。完成對齊後才有實際的計數。
不可用回覆的 `qualification.both_snapshots_verified=false`，不能單憑此值診斷來源毀損。若已完成對齊，不可用回覆僅含有數量限制的稽核範例，不會另存完整明細。

MCP 的 `compare_saved_series` 會在解析巢狀選擇器時拒絕缺少必要值的輸入。兩個入口都會拒絕 schema 不接受的選項（例如未列入的 `mode`，或將布林值當成整數 `seed`）；通過 schema 而超出服務界線的值（例如 `reps` 太小）則產生操作錯誤。兩工具因可選擇出版而標為 `readOnlyHint=false`，僅允許唯讀工具的客戶端可能也無法呼叫不出版的比較。
`compare_signal_series` 用平面參數在工具內建構選擇器，空 ID 也會成為工具錯誤。Python 直接傳入無效選擇器
字典會在 `SeriesSelection.model_validate` 拋出 Pydantic `ValidationError`。
服務拒絕比較選項或出現出版失敗會拋出 `PairedComparisonError`，MCP 回傳結構化的
`success=false`，分別帶 `invalid_comparison_request` 或 `artifact_publication_failed`。

## 可離線的成果

比較可用且明確要求 `save_artifact=true` 才會出版 Markdown 與自含 HTML。不可用時兩個引用
都是 `null`。兩份成果以各自內容的 SHA-256 登錄，存於 `paired_comparisons/`，
檔名使用雜湊前 16 碼。相同內容可重用，舊報告不被覆寫。兩份都保留方法版本、來源、統計設定、
資格與限制，以及完整有效遮罩、全部排除座標與有進行日曆稽核時的缺少座標。

新出版的兩份成果另在 `audit.paired_observations` 保存每一筆納入計算的觀察，按 UTC 時序列出
`timestamp`、`a`、`b` 與 `difference`（A 減 B）。兩側值採計算使用的精度。若有限的 A 與 B 相減超出浮點數可表示範圍，
保留該列與兩側值，將差額記為 `null` 並在 HTML 說明原因。MCP 比較回覆提供統計摘要與有數量限制的稽核範例。

HTML 在啟用 JavaScript 時可離線依 UTC 日期篩選逐筆明細，按數值排序並分頁查看。停用 JavaScript 時仍可展開完整分析 JSON 或閱讀 Markdown。匯出的 JSON 保留全部有效配對與計算使用的 float64 精度，不受目前畫面篩選、排序或分頁影響。分頁只限制表格顯示，兩份檔案及瀏覽器讀取的完整資料仍隨觀察與排除座標數量增加。
遭排除的觀察另列於稽核。舊檔保留當時內容，若未內嵌逐筆資料，仍須回查兩側原始資料。出版衍生比較不會替原始訊號資料增加清理保護。

首次建立檔案需要工作區檔案系統支援硬連結。服務先檢查兩份目標，已知檔案或登錄衝突時會在寫入前拒絕。檢查通過後依序出版 Markdown、HTML。目標檔本身為符號連結、路徑解析至工作區外或既有內容有別時會拒絕出版。指向工作區內的父目錄連結可以通過。每份配對檔只重用內容相同且登錄身分相符的既有成果，若 run 關聯、類型、路徑、雜湊或中繼資料衝突則拒絕登錄。
任一步驟失敗會記錄伺服器日誌，整次操作回報 `artifact_publication_failed`，沒有統計或成果引用。可用 `save_artifact=false` 重取統計。先寫好但未成功登錄的檔案可能留在磁碟；若 Markdown 已登錄，HTML 仍可能未完成。
要找回已登錄部分，可用 `list_artifacts` 按 `artifact_type="paired_comparison"` 或 `"paired_comparison_html"` 查詢並續讀，不傳來源 `run_id`。使用該清單中每個檔案的登錄 `sha256` 作為預期值，從第一頁核對完整檔案。清單可能含其他比較，還須比對檔案內的雙側來源、scope 與設定是否屬於原請求。

成功時，`artifact` 與 `html_artifact` 各含 ID 與該檔的 SHA-256。`get_artifact(artifact_id)` 預設只查登錄資訊。若讀者可直接存取該路徑，客戶端須實際開啟並核對檔案位元組與預期雜湊。
若讀者無法直接開啟，兩份檔案分別呼叫 `get_artifact(include_content=true, expected_sha256=該檔預期雜湊)`，從第 0 個字元起取得所有文字頁，核對完整 UTF-8 副本後再交付。MCP 客戶端可從 `tools/list` 查詢完整參數與續讀方式，核驗流程見[文字成果分頁契約](run_artifacts.md#reading-artifact-text)。客戶端無法保存、核驗或分享副本時須明示。
兩種配對檔案均不在[簽署 HTTP 下載](run_artifacts.md#reading-artifact-delivery)的允許類型內。
完整績效報告與研究筆記需另有要求。筆記可在摘要文字記下配對成果 ID，兩份檔案另行交付。將任一 ID 填進筆記附件清單會使整份[筆記封存](reports.md#research-notebooks-and-archives)匯出失敗。

## 驗證入口

- [純對齊測試](../tests/domain/statistics/test_statistics_alignment.py)
- [服務測試](../tests/app/test_paired_comparison.py)
- [離線 HTML 呈現](../tests/adapters/test_paired_comparison_html.py)
- [MCP 契約](../tests/mcp/test_paired_comparison_contracts.py)
- [自然需求測試](../tests/e2e/test_llm_paired_comparison.py)（`live_llm`）
