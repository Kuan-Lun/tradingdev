# 保存序列的配對比較

在工作區用 Python 比較兩個已發布的 signal 回測範圍。結果是共同有效時間點上 A 減 B 的平均逐期報酬差與區間。原始結果保留。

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

用 Python 或 MCP 的 `get_run` 查看 `available_scopes`。兩側可用同一 run；`scope` 省略或為 `None` 時取預設。walk-forward 請選個別分折，預設 `test_summary` 缺逐棒觀察。volume、舊摘要及未發布帳本也無法比較。

比較核驗完整績效與觀察檔、已宣告的 manifest 及適用的[核准研究證據](run_artifacts.md#research-evidence-records)。任一範圍的[保存日期](performance_artifacts.md#performance-scopes-and-provenance)失驗，整份觀察檔即不可用。`source_hash` 識別 run、範圍績效、觀察與參數。研究證據獨立核驗，須另存 `claim_scope` 才保有樣本外資格紀錄。[run_identity](../src/tradingdev/app/paired_sources.py)

比較只核對所選範圍的績效設定、執行情境與 manifest 已保存的回測設定；最佳化的訓練與測試沿用共同回測設定，各自核對該分割的紀錄。策略參數不是回測設定。任一側內部有矛盾，或兩側的頻率、觀察本金、年化期數或無風險利率不相容，就不計算。頻率須可核實且等價，如 `24h` 與 `1d`；月頻另比對日曆慣例。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py)

歷史紀錄缺欄不套用現行預設。兩側年化設定可同缺；明示的年化期數 `null` 表示未設定期數，不能與已知期數相符，零利率則是有效值。[BacktestConfig](../src/tradingdev/domain/backtest/schemas.py) 定義數值限制。本金取自觀察檔，已知本金須與適用的保存值一致，不用設定本金補值；雙側都有保存報酬時，觀察本金可同為 `null`。

有保存的逐期報酬時按原值取用，保留空值。整條未保存才從權益推導，以初始本金及各期前值為分母。缺本金、初始本金非正、出現負權益或從零起算時，整條百分比不可用。權益空值使當期與下一期缺報酬，末期由正值歸零為 −100%。要比較虧損金額，可用 [RunService.compare_runs](../src/tradingdev/app/run_service.py) 傳入兩個不同的 `(run_id, scope)` 與 `metric_ids=["total_pnl"]`，核對回覆中的指標相容性，以及雙側期間、幣別與成本。

## 對齊與結果解讀

同一 UTC 時刻兩側皆有有限報酬才配對，缺棒與缺值均不補。`estimate=0.01` 表示 A 的平均逐期報酬高一個百分點，沒有年化。至少需要 [MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py) 筆有效配對，且須核對標的及持有期間。

- 預設 `descriptive` 對有效配對做區塊重抽樣，可把缺口兩端當作相鄰。區間與 p 值供描述。相同四小時頻率可描述，但 `alignment.cadence="unsupported"` 表示略過格點稽核。
- `inferential` 要求從第一個共同 UTC 時刻到最後一個的日頻或小時格點完整。格點缺棒或有額外共同離格點均失格。暖機逐側判定，該側出現首筆有限值後，共同時刻上再有非有限值即失格。推論依賴區塊與平穩性假設，未校正多重比較。

兩種模式都會為支援頻率建立涵蓋整段的格點，即使只有少量資料，跨距仍會影響記憶體用量。長序列可指定 `block_size` 省去逐筆留一估算。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

兩側皆為核准研究的已驗測試範圍，成功時才標 `verified_out_of_sample`。描述模式也可有此資格，訓練資料也可滿足推論格點。仍須排除資料洩漏。

[SeriesSelection](../src/tradingdev/app/contracts/paired_comparison.py) 格式錯誤會拋出 `ValidationError`，統計選項錯誤由 [PairedComparisonService.compare 與 _validate_options](../src/tradingdev/app/paired_comparison_service.py) 在讀取前拋出 `PairedComparisonError`（`invalid_comparison_request`）。有效請求先看 `status`。不可用時 `result` 為空、`claim_scope` 為 `in_sample_or_unknown`、`both_snapshots_verified` 一律為假，即使只是樣本不足。依 `unavailable` 的 `reason`、`detail`、`next_step` 判斷與處理。

雙側序列建成前，來源僅有請求占位。對齊後，`overlap` 包含有缺值的共同時刻，`valid_observations` 為有效配對數。`excluded_counts` 按原因及側別計數，同一時刻可兩側各計一次。明細限量。未稽核格點時，零缺格數不能證明完整。[PairedComparisonResponse 與明細上限](../src/tradingdev/app/contracts/paired_comparison.py)
