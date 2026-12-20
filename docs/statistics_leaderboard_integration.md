# 排名結果接到統計分析：整合開發者導覽

讀者是要把已保存候選接到排名與統計分析的整合開發者。本文只描述最新主線可查的接線與其適用限制；正式欄位與錯誤碼由實作與契約維護，檔案格式留在[績效產物契約](performance_artifacts.md)，方法選擇與證據分界見[Sharpe 推論方法](statistics_bootstrap_methods.md)，單一保存 run/scope 的產品語意見[統計分析契約](statistics_analysis.md)。

## 已實作於最新主線

- 共用排序核心是 [`domain/ranking.py`](../src/tradingdev/domain/ranking.py) 的 `rank_candidates`：統計整合端只消費排名結果，不重建排序規則。`signal:` 與 `run:` 是候選 id 的來源前綴，不是兩種不同的排序規則；完整規則見[保存結果排名](run_artifacts.md#ranking-saved-run-scopes)。
- [`RankingService.rank_candidates`](../src/tradingdev/app/ranking_service.py) 依指標前綴選來源。`signal.<metric>` 用篩選條件讀取已記錄的訊號評估。Python 呼叫端建立 `RankingService` 時，須用 `ml_service=` 傳入指向該批評估所在工作區的 [`MLService`](../src/tradingdev/app/ml_service.py)。`run.<metric>` 讀取已保存回測 scope。兩種來源不能同表，混用參數會被拒絕。
- 回測排名可直接指定 run/scope；Python 服務以 `representatives` 傳入代表 ref（每筆為 `{representative_id, version}`），MCP 的 `rank_candidates` 工具也接受代表物件的串列，呼叫契約見[mcp/tools/ml.py](../src/tradingdev/mcp/tools/ml.py)。代表解析與重複選擇由[保存結果排名](run_artifacts.md#ranking-saved-run-scopes)維護；代表納入評比不代表已證明樣本外表現。
- [`RunService.compare_runs`](../src/tradingdev/app/run_service.py) 以 `(run_id, scope)` 為比較鍵，可比較同一 run 的不同 scope；它讀取保存值，不重跑，並回報每個指標的相容性與環境差異。
- 固定候選的 ML 報告由 [`load_ml_report`](../src/tradingdev/app/report_ml.py) 呼叫 `RankingService.rank_signal_entries`，取得所選候選的完整排名，再交給 [`ml_report_block`](../src/tradingdev/domain/ml/report.py) 組裝；報告與排名共用同一次讀取，不另行推算。
- 逐點評估序列有獨立的保存與分頁／匯出入口（`get_evaluation_series_page`、`export_evaluation_series`）；scalar 排名列只攜帶序列的參考，不是序列本身。需要讀取或解讀列語意時，契約見[已保存逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)。
- [`StatisticsService`](../src/tradingdev/app/statistics_service.py) 提供單一已保存 run/scope 的摘要與推論；MCP `analyze_run_statistics` 與 [`statistics` CLI](../src/tradingdev/adapters/cli/statistics.py) 都呼叫它，不讀取 caches，也不重建歷史結果。
- 參數平臺分析已接入：[`PlateauService`](../src/tradingdev/app/plateau_service.py) 從完整保存集合建立固定分析與 artifact；MCP `analyze_parameter_plateau` 建立分析，`get_parameter_plateau` 分頁續讀，來源、網格與交付見[參數平臺契約](parameter_plateau.md)。它不重新搜尋或回測。

## 候選身分與數值來源

| 項目 | 已保存的事實 | 不能替代的事 |
| --- | --- | --- |
| 訊號候選 | `signal:<entry_id>`、評估 dataset 身分與保存的 scalar 值；指標定義取自目前 signal catalog，不是歷史快照。 | 逐點訊號／IC 序列、holdout 資格。 |
| 回測候選 | `run:<run_id>#<scope>`、策略版本、參數、交易條件與保存的績效值。 | 另一 scope 的觀測、未保存的原始序列。 |
| fingerprint 與 `training_dataset_id` | 來源或訓練資料的紀錄身分；不足時明確為未知。 | 證明評估資料未被使用、證明跨 horizon 使用同一來源行情。 |
| 逐點序列 | 由原評估保存的序列 artifact；`signal_evaluation` 帶 dataset、`training_status` 與 `holdout_relationship`，`fold_validation` 的列才帶 fold 與 train/eval 範圍。 | 由 scalar 值或名稱重算、補齊缺失歷史。 |

訊號排名預設拒絕不可比較的候選。`allow_mixed=True` 只放寬排名脈絡的限制。
候選涵蓋至少兩種 horizon 或指定 `require_verified_baseline=True` 時，
服務會透過 [`market_comparison`](ml_research.md#recorded-signal-evaluations) 分開檢查原始行情與評估資料列。
`market_comparison` 為 `null` 表示未執行比較。
只要指定 `dataset_id`，即使只有一種 horizon，服務也會先核驗資料集及候選的評估脈絡與列數。
比較行情時還會核驗有原始行情綁定的候選所引用的資料集。若資料集失驗或候選紀錄與它不符，
查詢就會失敗，`allow_mixed=True` 也無法放行。請依[訊號評估契約](ml_research.md#recorded-signal-evaluations)核對原始資料集版本。
允許跨 horizon 排名且未要求核驗基準時，舊紀錄缺少原始行情綁定可使
`raw_baseline.status` 為 `unknown`。此時仍可排名，但不能宣稱行情已核驗。
指定 `require_verified_baseline=True` 時，即使允許混合排名，原始行情不明或不一致仍會拒絕排名。
原始行情核驗通過時，評估資料列仍可能不同。不同 dataset id 可能重疊，相同名稱也不能證明來源一致。

篩選後至少有兩個候選得分可用時，[`rank_entries`](../src/tradingdev/domain/ml/leaderboard.py) 才會提示選擇偏誤。
計數早於分頁或套用 `top_k`，不含略過的評估或未列入排名的研究嘗試。
只有排序指標有對應的 IC t 統計量，且勝者保存了可用值時，提示才會判斷該值是否達到
[`required_t_stat`](../src/tradingdev/domain/ml/leaderboard.py) 的門檻。
有效期數少時，這項常態近似偏樂觀。即使達到門檻，也無法據此判斷前兩名的差異是否顯著。

## 比較兩個已保存候選的資料流與適用條件

下表列出呼叫端必須核對的保存證據、對齊入口實際檢查的項目，以及不足時的回報；它是適用範圍，不是操作順序：

| 證據／條件 | 呼叫端核對的事實／入口實際檢查 |
| --- | --- |
| 來源 | 候選 id 的前綴、指標前綴、數值是保存的 scalar 還是逐點序列；序列必須來自原評估。 |
| 時間交集 | [保存序列配對](paired_comparison.md)先載入兩側並核對相容性，再按共同 UTC 時刻對齊。直接呼叫 `align_returns` 只取共同 index 標籤，回報 `overlap` 與 `sufficient`。 |
| 頻率 | 保存序列配對由服務查核來源與頻率，沒有年化或無風險利率覆寫選項。直接呼叫 `align_returns` 時，呼叫端須自行核對頻率、日觀察完整性與適用的年化及無風險設定。 |
| 成本 | 由呼叫端核對：`simulated_returns` 明確排除成本，回測指標含當時的手續費與滑價；研究用價格基準不收成本，產品基準收進場與期末出場成本。`align_returns` 不檢查成本。 |
| 缺失證據 | 缺值保留 `null` 與原因；沒有序列時不重新 predict、不從 fingerprint 推定 holdout。 |
| 統計問題 | 排名只回答給定定義下的先後，不是顯著性檢定；何時能用配對 bootstrap 見[方法導覽](statistics_bootstrap_methods.md#方法選擇)。 |

下列例子只用公開 Python 入口與合成資料，示範共用排序核心如何保存缺值原因：

```python
from tradingdev.domain.ranking import Candidate, MetricDefinition, rank_candidates

metric = "run.sharpe_ratio"
definition = MetricDefinition(metric, "maximize", "ratio")
conditions = "1d|365|fees-and-slippage-included"
candidates = [
    Candidate("run:demo#train", {metric: 1.20}, conditions, None),
    Candidate("run:demo#test", {metric: None}, conditions, None),
]
result = rank_candidates(candidates, definition)
assert result.ranked_total == 1
assert result.skipped[0].reason
```

若服務回報來源載入失敗，尚未計算時間交集。`alignment.overlap` 為 `null`，請依 `unavailable.next_step` 查證原件。
以下範例直接以兩條已取得的合成序列呼叫 `align_returns`，示範共同觀察數不足的情況。

```python
import pandas as pd
from tradingdev.domain.statistics.comparison import align_returns

idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
aligned = align_returns(
    {
        "a": pd.Series([0.01, -0.02, 0.03], index=idx),
        "b": pd.Series([0.00, -0.01], index=idx[:2]),
    }
)
assert aligned.overlap == 2
assert not aligned.sufficient
```

本例按預設下限判定交集不足。需要保留 `insufficient_observations` 原因時請呼叫
`difference_interval_outcome`，`difference_interval` 只回傳 `None`。
不要把兩筆 scalar 指標湊成一條序列，也不要以最後一次重新訓練的模型預測替代原評估的 fold 預測。

## 適用範圍

比較已保存序列可透過 MCP 或 Python 使用[配對比較](paired_comparison.md)，
由服務核對可比性並對齊共同時間戳。`comparison.interval_table` 的多序列個別區間
尚未接入 MCP／CLI。`benchmark.compare_to_benchmark` 用於研究價格基準，
產品保存的買入持有結果另有成本口徑。

## 失敗路徑與讀者歸屬

- `signal.` 指標搭配 run/scope 參數，或 `run.` 指標搭配訊號篩選，服務會拒絕；不要靠忽略參數讓它「看起來可以」。
- 代表解析、重複選擇、scope 資格、skip reason 與最佳化試驗證據的正式定義見[保存結果排名](run_artifacts.md#ranking-saved-run-scopes)；整合端只要求原樣保留回傳理由，不補零、不以 fold 摘要冒充整段回測。
- volume 模式的 not-applicable 由產品分析層回報，不屬於排名核心的 skip reason。
- 直接呼叫 `align_returns` 時，混用帶時區與無時區的日期索引、索引標籤重複或報酬非有限值都會觸發 `ValueError`。已保存序列的失敗處理見[配對比較契約](paired_comparison.md#處理不可用的結果)。
- 需要欄位定義時查實作與其契約；需要使用者操作限制時查 README；需要方法與覆蓋率邊界時查方法導覽。本文不承擔這些文件的責任。
