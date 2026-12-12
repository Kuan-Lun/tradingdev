# 保存序列的配對比較

在工作區用 Python 比較兩個已發布的 signal 回測範圍。結果是共同有效時間點上 A 減 B 的平均逐期報酬差與區間。比較只讀取原始結果。若要日後核對來源、區間、對齊明細及樣本外資格，請由呼叫端保存完整的 `result` 回覆。

```python
from pathlib import Path

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.paired_comparison_service import PairedComparisonService

service = PairedComparisonService(WorkspacePaths(Path("/path/to/workspace")))
result = service.compare(
    {"kind": "run", "run_id": "run-a"},
    {"kind": "run", "run_id": "run-b", "scope": "fold/0/test"},
)
if result["status"] == "available":
    print(result["result"]["estimate"], result["alignment"]["valid_observations"])
else:
    print(result["unavailable"]["reason"], result["unavailable"]["next_step"])
```

## 來源與資格

先為兩側選擇範圍。在 Python 將同一工作區的 `WorkspacePaths` 傳給 [RunService](../src/tradingdev/app/run_service.py) 的 `workspace` 參數，呼叫 `get_run(run_id)`；MCP 可呼叫 [get_run](../src/tradingdev/mcp/tools/runs.py)。成功後均從 `response["run"]["available_scopes"]` 取得範圍名稱。兩側可用同一 run；`scope` 省略或為 `None` 時取預設。walk-forward 請選個別分折，預設 `test_summary` 缺逐棒觀察。volume、舊摘要及未發布帳本也無法比較。

比較核驗完整績效與觀察檔及已宣告的 manifest。有登錄[核准研究證據](run_artifacts.md#research-evidence-records)時，另核驗研究與分割日期；最佳化也會核驗搜尋網格及勝出 trial。已宣告的紀錄若失驗，比較即停止。沒有登錄 manifest 或研究證據的舊 run 仍可在其他條件成立時比較，樣本外資格為 `in_sample_or_unknown`。

任一範圍的[保存日期](performance_artifacts.md#performance-scopes-and-provenance)違反觀察檔契約時，整份檔案失驗。舊格式允許 `timestamps=null`；若所選範圍其餘來源條件成立，比較回覆 `timestamps_unavailable`。空觀察搭配 `timestamps=[]` 則有零個時間點。回覆中的 `source_hash` 識別 run、範圍績效、觀察與參數；研究資格另見 `claim_scope`。[run_identity](../src/tradingdev/app/paired_sources.py)

比較核對四項設定：頻率、觀察本金、年化期數與無風險利率。依所選範圍的績效設定、執行情境及 manifest 的回測設定逐側核對，再比較兩側。最佳化的訓練與測試共用回測設定，各自核對所選分割的紀錄。頻率採用保存的宣告；固定時距以長度比較，因此 `24h` 與 `1d` 等價。月頻以月份數及原宣告的後綴比較。即使回覆可用，仍請核對兩側的標的、持有期間、費用、滑價及期末處置，再解讀差值。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py)

歷史紀錄缺欄不套用現行預設。同側省略年化期數時，可從另一份保存設定取得；明示 `null` 則與同側已知期數衝突。跨側比較時，省略與 `null` 都代表沒有已知期數，可以相符；一側有已知期數時，另一側須有相同期數。零利率是有效值。[BacktestConfig](../src/tradingdev/domain/backtest/schemas.py) 定義數值限制。本金取自觀察檔，設定中的本金只供核對。觀察本金一側缺、一側已知時不相容；雙側都有保存報酬時，觀察本金可同為 `null`。

有保存的逐期報酬時直接採用，包含空值。只有整條報酬未保存時才從權益推導。第一筆以初始本金為分母，之後以上一筆實際保存的權益為分母。此時若缺本金、初始本金非正、出現負權益或某一期從零起算，整條百分比無法推導。末期由正值歸零為 −100%。明示的權益空值使當期與下一期缺報酬；若整列缺棒，下一筆可能涵蓋多個期間。即使 UTC 終點相同，兩側報酬的起點也可能不同。需改看虧損金額時，請依[保存績效的金額比較](performance_artifacts.md#comparing-saved-monetary-losses)查詢 `total_pnl`。

## 對齊與結果解讀

同一 UTC 時刻兩側皆有有限報酬才配對，缺棒與缺值均不補。`estimate=0.01` 表示 A 的平均逐期報酬高一個百分點，沒有年化。至少需要 [MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py) 筆有效配對。兩種模式在每次區塊重抽樣中以同一組索引抽取兩側，再計算 A 減 B。

- 預設 `descriptive` 對有效配對做區塊重抽樣，可把缺口兩端當作相鄰。區間與 p 值供描述。相同四小時頻率可描述，但 `alignment.cadence="unsupported"` 表示略過格點稽核。
- `inferential` 要求從第一個共同 UTC 時刻到最後一個的日頻或小時格點完整。格點缺棒或有額外共同離格點均失格。暖機逐側判定，該側出現首筆有限值後，共同時刻上再有非有限值即失格。p 值以百分位區間反推，推論依賴區塊與平穩性假設，未校正多重比較。

兩種模式皆在宣告為一日或一小時且至少有兩個共同時刻時，建立涵蓋整段的格點。即使只有少量資料，跨距仍會影響記憶體用量。長序列可指定 `block_size` 省去逐筆留一估算。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

兩側皆為核准研究的已驗測試範圍，成功時才標 `verified_out_of_sample`。描述模式也可有此資格，訓練資料也可滿足推論格點。仍須排除資料洩漏。

[SeriesSelection](../src/tradingdev/app/contracts/paired_comparison.py) 格式錯誤會拋出 `ValidationError`，統計選項錯誤由 [PairedComparisonService.compare 與 _validate_options](../src/tradingdev/app/paired_comparison_service.py) 在讀取前拋出 `PairedComparisonError`（`invalid_comparison_request`）。字串範圍名稱在載入後查詢，查無該範圍時回報 `unknown_history_scope`。取得回覆後先看 `status`。不可用時 `result` 為空、`claim_scope` 為 `in_sample_or_unknown`、`both_snapshots_verified` 一律為假，即使只是樣本不足。依 `unavailable` 的 `reason`、`detail`、`next_step` 判斷與處理。

雙側序列建成前，來源欄只含請求占位。若兩側已讀取卻因設定不相容而停止，仍可取得來源雜湊。凡是對齊前停止，`unavailable.detail` 均會說明計數為占位；此時零計數與空明細不能解讀成實際沒有重疊。對齊後，`overlap` 包含有缺值的共同時刻，`valid_observations` 為有效配對數。`excluded_counts` 按原因及側別計數，同一時刻可兩側各計一次。明細限量。未稽核格點時，零缺格數不能證明完整。[PairedComparisonResponse 與明細上限](../src/tradingdev/app/contracts/paired_comparison.py)
