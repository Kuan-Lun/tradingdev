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
run 與基準都須指定已登錄的 run（查無紀錄為 `run_not_found`）。[TradeHistoryService.load_run](../src/tradingdev/app/trade_history_service.py) 核對績效、觀察檔及 run 宣告的執行 manifest。若父 job 未宣告研究證據雜湊、run 無證據登錄，且父 job 與 run 均無證據檔，歷史結果仍可配對。只要有任一項，[提交研究證據](run_artifacts.md#research-evidence-records)就須能核對。已獨立保存的 run 證據須符合登錄、父 job 的雜湊與成員關係、run manifest 及保存範圍，無須重讀父 job 的提交檔。證據核驗失敗回報 `research_evidence_invalid`。

| 要核對的資料 | 查詢方式 |
| --- | --- |
| 原始策略觀察 | `get_run` 查 run 與 scope，`get_run_equity` 查策略權益、本金與原存的逐棒報酬。查詢不會補算報酬。配對的 run 與產品基準各自以省略、`null`（Python 的 `None`）或空字串選該側預設 scope。歷史觀察查詢與單一結果分析也接受省略或 `null`，但把空字串當作具名 scope。walk-forward 的預設 `test_summary` 沒有觀察，請選個別 fold，例如 `fold/0/test`。 |
| 產品基準的值、成本、涵蓋期間 | 用 `list_artifacts(run_id=…, artifact_type="performance_json")` 找出績效檔，再用 `get_artifact(include_content=true)` 續讀 `benchmarks` 下所選 scope。從第一頁起帶入清單的 `sha256` 作為 `expected_sha256`，可核對目前績效檔的位元組。這個檔案雜湊與配對回覆中綜合多份證據的 `source_hash` 不同，單憑它無法確認檔案仍是比較當時的版本。 |
| 僅有指標的結果 | `get_run_metrics` 可讀績效檔中的 `test_summary`。若最佳化已有部分試驗但尚無 run 紀錄，先以 `get_optimization_trials(job_id)` 找出具名 scope，再把 job ID 當作 `get_run_metrics` 的 `run_id` 查該 scope 的指標。舊 run 沒有 `performance_json` 登錄時，`get_run` 可查摘要，`compare_runs` 省略 scope 可取得 `legacy_summary`。已登錄但檔案遺失或損壞時，`get_run` 保留身分、清空指標並傳回 `detail_error`，`compare_runs` 回報錯誤。這些[指標與摘要](performance_artifacts.md#performance-scopes-and-provenance)都不能替代配對所需的原始觀察。 |

## 來源與資格

| 選擇 | 保存內容、成本與限制 |
| --- | --- |
| `kind="run"`、`run_id`、可選 `scope` | 使用指定或預設的 signal 模式 scalar backtest scope。volume 的累計損益回報 `not_applicable`，fold summary 沒有原始 observations。優先使用已保存的 `returns`，它須與權益曲線等長並有對應時間戳。只有缺少 `returns` 時，才用保存的權益及有限正數 `init_cash` 推導每期報酬。成交成本已反映在保存績效。 |
| `kind="benchmark"`、`benchmark_mode="product"`、`run_id`、可選 `scope` | 指定或預設的 run scope 須有 observations 及可用的產品基準。即使已有 `returns` 也須有基準時間戳與權益曲線。優先使用保存的報酬；缺席時才用基準自己的正本金和權益曲線推導。採用的報酬與基準時間戳須等長。回覆列出基準定義 ID、手續費、滑價及實際本金口徑。完整定義保存在該 scope 的 [BenchmarkScope](performance_artifacts.md#benchmarks)。 |
| `kind="benchmark"`、`benchmark_mode="zero_cost"`、`run_id`、`price_artifact_id` | 須能載入該 run。忽略 `scope`，使用整份已登錄且通過核驗的原始價格。來源標示價格 artifact，不含 run/scope；使用零手續費及零滑價。 |
| `kind="signal"`、`artifact_id`、`column` | 用 `get_evaluation_series_page` 尋找已保存的逐點評估。每側可選 `pearson_ic`、`spearman_ic` 或 `realized_return`。前兩者是各自的資訊係數，後者是未扣成交成本的標的前瞻報酬。一般 fold-validation 序列的 `forward_return`、預測與 target 沒有這三種可選欄位；欄位須有整數或浮點 dtype。缺欄或 object dtype（即使含有實數）均在載入時回報 `series_unavailable`。 |

**從權益推導報酬。** 只有整條 `returns` 缺席才推導。已保存的報酬若有個別空值，該列會被排除。推導從有限正本金起算，之後以相鄰列的有限且非零前期權益（可為負）作分母。權益由正轉負可得到低於 −100% 的報酬，降到零時為 −100% 且下期無分母。空值或非有限權益會使當期和下期缺值，除法溢位則排除當期。整列未保存時，相鄰列的報酬可能跨過缺少的時間。[標準回測績效](../src/tradingdev/domain/backtest/metrics.py)要求每一期的期初權益為正、期末非負才產生整條報酬序列，中途歸零後回升也不合格。推導溢位會使標準績效計算失敗。

**歷史快照。** 選取 scope 前，歷史服務會核驗整份績效與觀察 bundle。其他 scope 的觀察失效或任何已存基準的陣列長度不合，都可能讓整個 run 回報 `performance_artifact_invalid`，連只用它作為零成本選擇器前提也會受影響。run 與產品基準保留每根 K 棒的時間戳與報酬，不按日重算。兩者都接受混用 ISO 日期、無時區時間（按 UTC）及帶偏移的時間。[ScopeObservations](../src/tradingdev/domain/performance/artifacts.py) 在歷史載入時按 UTC 核對策略觀察的長度、順序與唯一性。數列長度不合或兩種寫法指向同一時刻，均回報 `performance_artifact_invalid`。有提交研究證據的 run 若缺少核驗研究範圍所需的時間戳，會在快照載入時回報 `research_evidence_invalid`。取得快照後，策略觀察有報酬卻無對應時間座標才回報 `timestamps_unavailable`。若由自訂載入器提供報酬與權益長度不合的策略快照，配對端回報 `not_applicable`，不改由權益推導。
run 與產品基準都先確認所選 scope 存在且有觀察。`unknown_history_scope` 或 `scope_has_no_observations` 不會隨配對回覆列出替代範圍，請用 `find_runs` 查出個別結果並指定 scope 重試。其後才查產品基準，缺少項目回報 `benchmark_unavailable`，項目已記錄不可用或未定義時沿用原原因，例如 `no_baseline`。基準保存模型會核對陣列長度，允許列順序不同。配對用 UTC 時間戳對應已存報酬；整條報酬缺席時，先按 UTC 時序排列權益再逐期推導。無法解析的時間戳、缺失時間或重複座標均使比較回報 `comparison_error`。

一次比較可重用同一 run **成功載入**的快照；失敗不會快取，也不保證跨檔案原子讀取。[服務的 _run_identity](../src/tradingdev/app/paired_comparison_service.py) 綁定 run 識別資訊、整份結果的預設及選定訓練 scope，以及所選 scope 的績效、觀察與參數。省略、傳 `null`、空字串或明寫同一預設 scope，指紋相同。即使仍指定同一 scope，修改 bundle 所保存的預設或選定訓練 scope 就會改變指紋。指標定義目錄與另存的樣本外研究證據不在雜湊內。

**零成本原始價格。** `list_artifacts(artifact_type="raw_price_series")` 可查已登錄的價格檔。
檔案的解析路徑須在工作區內，連到工作區內檔案的符號連結可以通過。查核路徑與開檔分開進行，讀取期間目錄結構須保持穩定。配對服務整檔讀入、核對 SHA-256 後才解析 JSON，無讀取位元組上限。
`timestamps` 與 `closes` 必須非空、等長，時間轉為奈秒精度的 UTC 後須唯一且嚴格遞增。價格須為能轉成有限正 float64 的 JSON 數字，布林、數字字串及過大的整數都會遭拒。`source` 是非空字串。
這驗證檔案內容與登錄的一致性，來源標籤不能證明行情出處或其與所選 run 的關聯。
[buy_and_hold_returns](../src/tradingdev/domain/statistics/benchmark.py) 使用
[period_returns](../src/tradingdev/domain/statistics/periods.py) 按 UTC 日取最後價格，標記在 UTC 午夜。重取樣先建立首末日期涵蓋的日曆再捨棄空日，跨度很長的稀疏價格也會耗用記憶體。
第一天從檔案第一筆價格算到該日最後一筆；整份只有一筆價格時得到一個零報酬，
若來源相容且得到一筆共同有效觀察，回報 `insufficient_observations`。後續相對上一個有觀察的日收盤，報酬可能跨日曆缺口。即使價格可表示，兩個價格相除仍可能溢位；該筆非有限報酬會被排除。
服務先載入 run，該步失敗會保留歷史來源錯誤。價格登錄不存在、類型不符、檔案或價格內容未通過核驗時回報 `zero_cost_prices_unavailable`；讀取登錄本身發生解析錯誤可回報 `comparison_error`。
整合程式可用 [SQLiteStore.create_artifact](../src/tradingdev/adapters/storage/sqlite.py) 以 `raw_price_series` 登錄工作區內價格檔的路徑與位元組 SHA-256，登錄可獨立於 run。同一 ID 可更新登錄；要讓不同價格版本日後均可重選，須各自保留檔案與 ID。來源雜湊代表此次核驗的位元組。
價格檔的時間戳必須全部是日期或時間字串。服務先驗證 JSON 元素型別，單一數字（例如 `2024`）也會令該檔不可用。
[時間解析](../src/tradingdev/domain/statistics/periods.py)接受全部附時區或全部無時區（按 UTC），拒絕混用。
任一來源載入失敗時，兩側身分都改用所選 ID 與 `source_hash="unavailable"`，即使另一側已載入也沒有可供核對的價格雜湊。先用 `get_run` 查所選 run，再以 `list_artifacts(artifact_type="raw_price_series")` 查當前價格登錄或改選檔案。當前登錄只能協助診斷，不能證明先前比較讀到哪些位元組。目前 MCP 沒有從行情快取建立或登錄這種檔案的工具。

**可配對的定義。** run 可與 run、產品基準或零成本基準配對。兩個產品基準可互比，
兩個零成本基準也可互比；產品基準與零成本基準不能直接配對。run 與產品基準的組合
（包含同類互比）按各自所屬 run scope 比對 `init_cash`、`periods_per_year` 與 `risk_free_rate`。
兩側都缺少同一設定也會相等；要核實原本採用的值，須查各自保存的結果。期末平倉政策可不同，未平倉部位沿用保存的期末市值，不補造出場成交或成本。
產品基準回覆中的 `settings.init_cash` 是比對相容性用的策略 scope 本金。要查推導基準報酬用的本金與口徑，請讀 `performance.json` 的 `benchmarks[scope].init_cash`、`capital_basis`。有本金時採 `run_init_cash`，沒有本金的 volume scope 仍可有以單位本金 1（`normalized_unit`）計算的基準報酬。
含零成本價格的組合不比對上述三項設定。配對不要求標的、成交成本、完整涵蓋期間相同，
計算的共同樣本平均差，與標準報告要求完整基準涵蓋的超額報酬有不同用途。
對齊只核對報酬的時間戳。例如基準缺少週二價格，週三的報酬可能從週一收盤算起，而同一列策略報酬只涵蓋週二到週三。解讀差額時，應一併查看原始價格涵蓋期間。
兩側可選同一來源與欄位。若採用相同觀察且比較可用，差額為零。
比較兩個零成本基準時，每側都須先載入各自指定的 run。同一呼叫內，相同價格 ID 共用首次核驗的結果，包括已取得的價格及其雜湊，或已回報的 `zero_cost_prices_unavailable`。讀取登錄時拋出的例外不會快取。修正檔案或登錄後須重新呼叫才會再核驗。

訊號只能配對同一欄位。雙方預測期 `horizon` 須為至少 1 的整數，評估視窗 `window` 須為至少
2 的整數。移除頂層 `candidate` 後以完整保存 JSON 比對，物件鍵順序不影響結果，數值表示如整數 `3` 與浮點數 `3.0` 仍有別。若僅一側保存分位數量或 IC 方法，或兩側保存的值不同，便不相容；若兩側都未保存該設定，就無法由此核實其值。
`realized_return` 依每個有效評估列的決策時間戳配對；預測期超過一根 K 棒時，相鄰列的前瞻期間可能重疊。
同資料集同一批列的候選可能得到完全相同的標的報酬，零差額不能判定訊號效果相同。
候選模型、方法或參數可以不同；兩側回覆保留完整設定、entry、指紋及訓練／評估關係。配對不核對兩側是否使用相同標的、資料集或標籤報酬的實際起訖。`get_evaluation_series_page` 與 `export_evaluation_series` 的逐點列未含原始標籤起訖，核對持有區間須查原始評估設計。
每個訊號選擇器獨立載入保存的 bundle，兩次讀取不共用 store 快取。`source_hash` 識別序列內容，
artifact ID 綁定 manifest 與序列。公開 ML 評估會核對保存資料集的前瞻報酬並記錄來源。低階寫入者可自行提供數值、來源與訓練關係，檔案核驗只能確認保存內容一致，不能證明它由指定模型產生或該欄確為標的前瞻報酬。比較不重驗目前的排行榜、模型、資料集或行情；
資料保存、清理與核驗範圍見[逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)。
產品基準的來源雜湊涵蓋選取的整份基準及其成本。

**頻率。** 載入兩側並確認類型可配對後，服務才核對頻率。run 與產品基準使用所屬 scope 的保存設定，
來源身分保留原值。[頻率解析](../src/tradingdev/domain/performance/sampling.py)以 `bar_duration_ns` 比對固定長度（如 `1d` 與 `24h`）；`calendar_month_frequency` 正規化正整數倍數，保留區分大小寫的月頻慣例。例如 `MS` 與 `01MS` 相容，`M` 與 `ME` 不互換。零成本價格一律為日頻。訊號用保存 UTC 時間戳推斷規則間隔，
15 與 30 分鐘回報 `frequency_mismatch`。任一側頻率無法核實（例如訊號不規則或不足兩點），
描述與推論皆回報 `frequency_unknown`。相同的保存頻率不代表實際時間格點完整。日頻回測如標在 UTC 16:00，也不會與標在午夜的零成本日報酬配對。

## 對齊、推論與統計量

服務以雙方**完全相同的 UTC 時間戳**互配，不補值。直接呼叫純函式
[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py) 時須提供兩個 `pandas.Series`，索引皆為有時區的 `DatetimeIndex`。函式將索引轉為 UTC、實數轉為 float64，按時間排序並稽核缺失或非有限值。無時區、缺失時間戳、同側座標重複或非實數（如布林或數字字串）均拒絕。若手上已有完整報酬，[align_returns](../src/tradingdev/domain/statistics/comparison.py) 可按一般索引標籤取交集，但在取交集前即拒絕任何非有限報酬。`alignment.py` 的 `finite_series` 只檢查轉成 float64 後是否全數有限，無法驗證原始型別或索引。超出 float64 範圍的數字可能轉換失敗。
`common_period` 與有效遮罩對應依時間排序的交集，含後來被排除的共同座標。
每側依自己第一筆有限觀察區分前段 `warmup` 與後續 `interior_gap`（包括尾端缺值）；
若整側都無有限觀察，該側在共同座標上記為 `empty_series`。同一時間戳可各有一筆排除原因。
單邊才有的時間另記。回覆列出原始長度、交集筆數、共同有效筆數與分原因計數。
`excluded_sample` 先列僅 A 有、僅 B 有的座標，再列共同座標上的無效值，僅取前 20 筆。若單側座標很多，應查看 `excluded_counts` 或已出版成果的完整稽核才能掌握缺值。`missing_timestamps_count` 是日曆稽核找到的
缺少座標總數，`missing_timestamps_sample` 最多列出其中 20 筆。即使未要求出版，服務仍建立完整交集、有效遮罩、排除紀錄及適用的整段日／小時格點。回覆範例上限無法限制這些計算的記憶體用量。

日曆稽核只在至少兩個共同時間戳時，從第一個共同時間戳到最後一個建立日頻或小時頻格點。
例如每日 16:00 UTC 也可符合日頻；兩端單邊的觀察仍計為排除，不延長稽核範圍。`cadence_complete`
同時檢查缺少格點與實際步長。缺少座標計數為零，仍可能是未檢查或存在偏離格點的觀察。
格點只稽核雙方共同的時間軸，兩側各自額外的座標（包括共同期間內的單邊座標）不參與步長檢查。直接呼叫純函式的日曆參數只辨識 `1d`、`1h`；服務會先正規化頻率。其他**已核實且相同**的間隔可做描述比較，對齊的 `cadence` 標為 `unsupported`。
無交集回報 `no_common_timestamps`，交集無任何有效配對回報 `no_valid_observations`，
有共同有效觀察但不足 20 筆回報 `insufficient_observations`。對齊與資格通過後，即使每筆輸入有限，任一側平均（例如加總溢位）或平均差非有限，整次比較仍回報 `undefined_statistic`。重抽樣只剔除個別非有限差額，全數無效才回報 `no_valid_resample`。兩者與可用結果中個別列差額溢位而記作 `null` 不同。計算因無效輸入失敗時回報 `comparison_error`。若已通過來源核驗、
但對齊時發現重複時間戳等輸入問題，則回報 `comparison_error`；原始價格或訊號
在來源核驗階段遭拒時使用各自的來源錯誤。

可用結果回覆平均值、A 減 B 的估計與區間、p 值解讀、實際重抽樣設定與有效次數，
以及對齊後兩側資料的 Pearson 相關（任一側為常數時為 `null`）。
比較使用未年化的每期算術平均，不扣除無風險利率。報酬採原始比例，報酬差 0.01 表示一個百分點。IC 差額使用係數本身的單位。
[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py) 使用
paired stationary bootstrap，每次為 A 與 B 抽取同一組區塊索引。在有效配對與設定（含種子）相同時，描述與推論模式算出的區間及 p 值相同；推論另有資格限制，並改變 p 值的解讀。省略 `block_size` 時逐筆留一估計差額的影響，任一留一差額無法估計或溢位，即改用逐筆差額決定區塊長度。長序列中，每省略一筆配對都須重算兩側統計量，這筆額外工作不受 `reps` 限制；可依研究設計指定 `block_size` 跳過這一步。明訂的區塊長度須為可轉成有限浮點數的正整數，可以大於有效樣本數。區間與 p 值只用有限的重抽樣差額；解讀其精度要看 `valid_reps`。有限次抽樣的差額若全落在零的同一側，反解的 p 值可為零。該函式說明列有依有效次數判讀極小 p 值的界線。樣本下限由
[MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py) 定義。
常數樣本仍可得到零寬的平均差區間。

- **描述比較**預設按共同有效觀察的位置重抽樣，會將缺口兩側的有效值視為相鄰。
  p 值標為 `descriptive_only`，不能作為顯著性結論。
- **推論比較**在筆數足夠後要求完整 UTC 日／小時格點。以各側自己的第一筆有限值為準，其後在共同座標上有缺值即不合格，即使另一側仍在暖身。格點或有效性不符時回報 `cadence_gap_unsupported`。服務為成功載入的 run、產品基準及原始價格指定來源標記。訊號 manifest 的 `producer_source` 必須是字串，缺欄或 `null` 在任一模式都會於載入時回報 `series_unavailable`。空字串或原值 `unknown` 則可載入，但推論回報 `source_qualification_unknown`。公開評估服務對 Python 外部訊號標為 `caller_array`；直接寫入 artifact 的整合程式也可提供其他字串通過標記檢查。p 值由線性插值的百分位區間邊界反解。
  來源標記不會驗證生產者身分。格點完整也不能驗證序列平穩性；重疊的前瞻報酬或滾動 IC 可能高度相關，市場狀態改變也會影響區間的涵蓋率。比較不做多重搜尋或選擇偏誤校正。
- **樣本外資格**由整對來源的 `claim_scope` 表示。描述、推論任一模式取得可用結果時，只有兩側選取的 run scope 都是 test
  且具保存研究證據，才標示 `verified_out_of_sample`。歷史載入先核對整個 run，任一 walk-forward 分折缺失、錯置或測試折重疊均可導致 `research_evidence_invalid`。服務核對完整折集合、訓練測試順序與整體觀察期間，明示日期模式另核對逐折日期。它不從行情重建自動分折或驗證淨化間隔與標籤洩漏。兩側也可重選同一個合格 test scope，這項標記不能證明測試獨立，或研究者未重用同一期間選參。訊號、基準及不可用結果皆為
  `in_sample_or_unknown`。通過推論的來源檢查不會自行取得樣本外資格。不同 dataset 或
  model ID、未訓練模型都不能證明未調參。

## 不可用與操作錯誤

正常完成資格判定但不可比較時，回覆 `success=true`、`status="unavailable"`、`result=null`，
並以 `unavailable.reason`、`next_step` 與 `detail` 指引後續。因來源載入而回報 `unavailable` 時，
兩側身分均為選擇器的占位資訊。服務的 [_load](../src/tradingdev/app/paired_comparison_service.py) 保留歷史讀取的原因碼，已處理的其他來源解析、型別或檔案錯誤則回報 `comparison_error` 並附 `detail`。已處理的 A 側失敗仍會接著載入 B；只有兩側都回傳已處理的失敗時，才先回報 A 的原因。`unavailable.source` 不指明失敗側。任一側未捕捉的例外（如 SQLite 讀取失敗）會中止呼叫，由 Python 拋出或在 MCP 層成為工具錯誤。對齊前遭拒的長度、交集及排除數量尚未量測。對齊完成後才有實際計數，不可用回覆僅附稽核範例，不會另存完整明細。
所有不可用回覆均為 `qualification.both_snapshots_verified=false`，即使已核驗兩份來源，也可能是後續資格不符。

產品的 [StrictMCPServer](../src/tradingdev/mcp/strict_server.py) 拒絕未知頂層參數；只用原生 SDK 註冊工具沒有這層防護。`compare_saved_series` 的巢狀選擇器也由 `ContractModel` 拒絕未知鍵。已知且本身合法、但不適用於所選 `kind` 的欄位不參與選取。公開 JSON Schema 可查型別及列舉，依來源種類必填與非空 ID 的條件則由 `SeriesSelection.selection_is_complete` 在呼叫時驗證。平面入口 `compare_signal_series` 的字串 ID 即使通過 schema，空字串仍會在工具建構選擇器時被拒絕。
兩個 MCP 入口在比較前驗證選擇器、模式及選項型別，未知 `mode` 或整數參數收到布林等輸入問題會成為工具錯誤。型別正確但超出服務界線（如 `reps` 太小）則回傳結構化的 `success=false` 與 `invalid_comparison_request`，出版失敗使用 `artifact_publication_failed`。直接呼叫 Python 服務時，無效選擇器字典拋出 Pydantic `ValidationError`。服務拒絕選項型別（如 `confidence` 非 float）或值域、或在出版失敗時，拋出對應操作碼的 `PairedComparisonError`。兩工具因可選擇出版而標為 `readOnlyHint=false`，僅允許唯讀工具的客戶端可能連不出版的比較都無法呼叫。

## 可離線的成果

比較可用且要求 `save_artifact=true` 時才會出版 Markdown 與自含 HTML。只有兩份均出版成功，回覆的 `artifact` 與 `html_artifact` 才各含該檔的 ID 與 SHA-256。未要求保存的可用結果與不可用結果皆為 `success=true`，兩個引用均為 `null`。兩份成果以各自內容的 SHA-256 登錄，存於 `paired_comparisons/`，
檔名使用雜湊前 16 碼。相同內容可重用，舊報告不被覆寫。兩份都保留方法版本、來源、統計設定、
資格與限制，以及完整有效遮罩、全部排除座標與有進行日曆稽核時的缺少座標。

新出版的兩份成果另在 `audit.paired_observations` 保存每一筆納入計算的觀察，按 UTC 時序列出
`timestamp`、`a`、`b` 與 `difference`（A 減 B）。兩側值採計算使用的精度。若有限的 A 與 B 相減超出浮點數可表示範圍，
保留該列與兩側值，將差額記為 `null` 並在 HTML 說明原因。MCP 比較回覆提供統計摘要與有數量限制的稽核範例。

HTML 在啟用 JavaScript 時可離線依 UTC 日期篩選逐筆明細，按數值排序並分頁查看。停用 JavaScript 時仍可展開完整分析 JSON 或閱讀 Markdown。表格匯出的 JSON 只含全部有效配對陣列，保留計算使用的 float64 精度，不受畫面篩選、排序或分頁影響。來源資訊、統計結果與排除座標及原因可在任一檔案的完整分析中查閱；原始序列與遭排除的值須另查來源。分頁只限制表格顯示，兩份檔案及瀏覽器讀取的完整資料仍隨觀察與排除座標數量增加。
遭排除的觀察另列於稽核。舊檔保留當時內容，若未內嵌逐筆資料，仍須回查兩側原始資料。出版衍生比較不會替原始訊號資料增加清理保護。

首次建立檔案需要工作區檔案系統支援硬連結。服務先檢查兩份目標，已知檔案或登錄衝突時會在寫入前拒絕，再依序出版 Markdown、HTML。路徑檢查以檢查當下為準，出版期間須保持工作區目錄結構穩定。目標檔本身是符號連結、路徑解析至工作區外或既有內容有別時會被拒絕，指向工作區內的父目錄連結可以通過。每份配對檔只重用內容相同且登錄身分相符的既有成果，若 run 關聯、類型、路徑、雜湊或中繼資料衝突則拒絕登錄。

任一步驟失敗，整次操作回報 `artifact_publication_failed`，沒有統計或成果引用，細節留在伺服器日誌。已寫入的檔案可能尚未登錄，或只有 Markdown 已登錄。若只需要統計，以 `save_artifact=false` 重新計算；若需要兩份檔案，排除故障後重新要求保存。重試會重新載入來源，價格登錄等資料若已變動，結果可能有別。只有內容與既有登錄均相符時才會沿用該檔並補齊缺少的登錄或檔案。

找回成果時，優先使用原回覆的兩個引用。若只有登錄，用 `list_artifacts` 分別按 `artifact_type="paired_comparison"` 與 `"paired_comparison_html"` 查詢並續讀，省略 `run_id`。逐檔用其登錄的 `sha256` 核對內容，再比對原請求的 A／B 順序、來源、解析後的 scope 與有效比較設定。要一起交付兩檔，還須確認檔內的完整分析與稽核一致，包括資格、結果及逐筆觀察。各檔沒有呼叫 ID 或同組另一檔的引用；即使分析吻合，要識別特定一次呼叫或原始引數仍須核對原呼叫紀錄。無法辨認時應明示。未登錄的檔案或缺乏查找工具時，須由工作區管理者協助查核。

核對成功載入的零成本來源時，用價格檔 ID 與 `source_hash` 識別價格版本；該側的 run 或 scope 需由原呼叫紀錄核對。遠端查原始價格的 `source` 標籤與完整期間時，對該價格 ID 從第一頁呼叫 `get_artifact(include_content=true, expected_sha256=source_hash)` 並續讀。若同一 ID 已改指其他內容，須有另行保留的相符原始檔才能查看當時版本。

對 Markdown 與 HTML 分別完成交付。`get_artifact(artifact_id)` 預設只查登錄資訊，未驗證原檔。

- **讀者可開啟原檔時**，直接核對該檔位元組的 SHA-256，或以 `get_artifact(include_content=true, offset=0, limit=1, expected_sha256=該檔出版雜湊)` 核驗伺服器原檔。即使只回傳一個字元，工具也會核驗整檔。兩種方式都須確認讀者能開啟最後提供的路徑。
- **讀者需要副本時**，從第 0 個字元起，逐頁帶入該檔的 `expected_sha256` 取得所有文字，保存完整 UTF-8 副本並核對其位元組雜湊，再提供讀者可開啟的連結。MCP 參數及續讀方式見[文字成果分頁契約](run_artifacts.md#reading-artifact-text)。

最終回覆附上每份已核驗檔案的可開啟連結。若只能交付其中一檔，仍提供該檔，並指出另一檔在哪個查找、核驗、保存或分享步驟失敗。兩份都無法交付時，分別說明原因。
兩種配對檔案均不在[簽署 HTTP 下載](run_artifacts.md#reading-artifact-delivery)的允許類型內。
助手依請求選擇比較、保存或其他交付。配對服務只依 `save_artifact` 出版雙檔。若另需完整績效報告，`generate_report` 接受 run、固定比較父工作或保存的 ML 候選，配對檔 ID 不能當作報告來源，詳見[報告選擇契約](reports.md#composable-offline-reports)。研究筆記保存與版本匯出也是獨立操作。筆記內文可記下配對成果 ID，兩份檔案另行交付。將任一 ID 填進筆記附件清單會使整份[筆記封存](reports.md#research-notebooks-and-archives)匯出失敗。

## 驗證入口

- [純對齊測試](../tests/domain/statistics/test_statistics_alignment.py)
- [服務測試](../tests/app/test_paired_comparison.py)
- [離線 HTML 呈現](../tests/adapters/test_paired_comparison_html.py)
- [MCP 契約](../tests/mcp/test_paired_comparison_contracts.py)
- [自然需求測試](../tests/e2e/test_llm_paired_comparison.py)（`live_llm`）
