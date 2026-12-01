# 保存序列的配對比較

有工作區存取權的 Python 呼叫端可比較兩個已發布的 signal 模式回測範圍，求共同有效觀察的平均報酬差（A 減 B）。服務在記憶體計算，原始結果保持不變。可用 Python 的 `RunService.get_run` 或同名 MCP 工具找範圍；MCP 的 `compare_runs` 可另比較[已存績效指標](performance_artifacts.md)。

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

兩側可選相同或不同的 run 與 scope。省略 `scope` 或傳 `None` 採保存的預設，空字串按名稱查詢。請選有逐棒觀察的已發布範圍，例如 walk-forward 的個別測試 fold 或最佳化的 `test`。分折摘要沒有逐期路徑；volume 的權益是累計金額損益，配對回報 `not_applicable`。

同一 run 共用一次歷史讀取，核驗已登錄的績效、觀察及適用的 manifest 與研究證據。`source_hash` 識別 run 及解析後範圍的績效、觀察（含原始時間標籤）與可取得的參數；無 manifest 的舊 run 只有範圍參數快照。省略或明選同一預設範圍會得到同一指紋。全檔 SHA-256 與研究核准分開核驗，判讀樣本外資格請用 `claim_scope`。[run_identity](../src/tradingdev/app/paired_sources.py)、[研究證據讀取條件](run_artifacts.md#research-evidence-records)

所選範圍必須各自保存可辨識的 `metadata.settings.frequency`，未知即回報 `frequency_unknown`。等長固定頻率（如 `24h` 與 `1d`）等價，月頻依日曆慣例比對。兩側的初始本金、年化期數與無風險利率也須相符，可雙側同缺；缺本金時兩側都須有保存報酬。年化設定須符合數值限制，字串和布林值無效。即使 `definitions_compatible` 為真，仍須核對標的、期間、費率與每筆報酬的持有期。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py)、[BacktestConfig](../src/tradingdev/domain/backtest/schemas.py)

已有報酬陣列時按原值取用，包括負權益時保存的報酬與空值。只有整條報酬未保存時才用權益推導，首筆以初始本金為分母，後續用前一筆保存的權益。權益列為空使當筆與下一筆報酬缺值；整根棒未保存則可能跨棒計算。缺本金回報 `not_applicable`；本金非正、負權益或某筆從零起算回報 `nonpositive_capital`，末筆從正值歸零仍為 −100%。要比較誰虧得較少，可用 `RunService.compare_runs` 選兩個不同的 run/scope，指定 `metric_ids=["total_pnl"]` 並核對金額單位與成本。[已存績效指標](performance_artifacts.md)

## 對齊與結果解讀

保存的 ISO 時間標籤依 UTC 嚴格遞增，無偏移量按 UTC 解讀。整條未保存回報 `timestamps_unavailable`；已登錄的觀察有重複或逆序時，歷史讀取回報 `performance_artifact_invalid`。精確交集的筆數與首末時間分別見 `overlap`、`common_period`，包含有缺值的共同座標。逐側排除涵蓋全部原始時間；首末共同時刻之間，預期格點缺任一側還會計入 `missing_timestamps_count`，兩種計數可重疊。共同座標上的空值會減少有效配對，並未缺少格點。[對齊與稽核](../src/tradingdev/domain/statistics/alignment.py)

雙側皆有限的觀察須達[重抽樣下限](../src/tradingdev/domain/statistics/sharpe.py)。預設 `descriptive` 依剩餘列位置重抽樣，缺口兩端視為相鄰。`inferential` 另要求首末共同時刻間 UTC 日頻或小時格點完整，各側整條序列暖機後的共同座標均有值。相同終點的報酬可能分別跨過一天與兩天，無論是原已保存或從權益推導；共同期間的格點稽核無法確認第一筆報酬的起點。其他已核實的相同頻率只可描述比較；稽核略過或有離格座標時，缺失格點為零仍不能證明完整。長跨度會提高格點稽核成本；長序列若已有可依據的區塊長度，可指定 `block_size` 略過反覆刪一配對的自動估算。

估計值 0.01 表示 A 的每筆算術平均報酬比 B 高一個百分點，未年化也未扣除無風險利率。區間以 A、B 共同重抽的區塊估計，雙尾 p 值由百分位區間反演。描述模式的 p 值只呈現零差值在重抽樣分布中的位置；條件推論依賴樣本、區塊及平穩性假設，未校正多重比較。[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

任一模式都只有在兩側均為經已核准研究證據核驗的測試 fold 或最佳化 `test` 時，才標為 `verified_out_of_sample`。訓練、完整回測或缺少核准證據的來源標為 `in_sample_or_unknown`。此標記核驗保存的測試選取，無法證明沒有資料洩漏；[歷史最佳化的搜尋次數](performance_artifacts.md#optimization-selection-evidence)另依可核驗的 objective 紀錄判定。

無效選擇器或選項在讀取前分別拋出 `ValidationError` 或 `PairedComparisonError`。預期的來源或統計問題以 `status="unavailable"` 傳回原因與下一步，其他操作錯誤可拋出例外。兩側序列建構完成才以解析身分替換請求占位，對齊完成才有實測計數；先檢查交集及有效樣本數，再判斷推論格點。只有 `status="available"` 時 `both_snapshots_verified` 為真，涵蓋可讀的舊 run。[選擇器與回覆](../src/tradingdev/app/contracts/paired_comparison.py)、[服務選項與錯誤](../src/tradingdev/app/paired_comparison_service.py)
