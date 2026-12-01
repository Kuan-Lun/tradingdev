# 保存序列的配對比較

有工作區存取權的 Python 呼叫端可用 `PairedComparisonService.compare` 比較保存回測在共同時間點的每期平均報酬。下例計算 A 減 B，結果留在記憶體，無須重跑策略。僅使用 MCP 時，可用 `get_run` 找範圍、`compare_runs` 比較已存指標；逐棒配對由上面的 Python 入口執行。[已存績效指標](performance_artifacts.md)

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

用 Python 的 `RunService.get_run` 或同名 MCP 工具找已發布的績效範圍。清單可能含摘要，配對時仍會核驗整份觀察及適用的研究證據。可選不同 run、同一 run 的兩個範圍或兩次選同一範圍。省略 `scope` 或傳 `None` 採保存的預設，空字串按名稱查詢。walk-forward 的預設 `test_summary` 沒有逐期觀察，請選個別 fold；最佳化須選已發布的逐期結果。

同一 run 共用一次已核驗的快照，必須能讀取已登錄的績效與觀察。已宣告的 manifest 必須吻合；研究證據從未宣告也無留存時，舊 run 仍可比較。有宣告、檔案或登錄卻缺少必要綁定時，歷史讀取會回報錯誤。`source_hash` 綁定 run 身分、範圍選擇及解析後的績效、觀察與有效參數。原檔 SHA-256 和研究核准證據另行核驗；既有成果不能用不同資料重新發布。[run_identity](../src/tradingdev/app/paired_sources.py)、[研究證據讀取條件](run_artifacts.md#research-evidence-records)

先核對所選範圍凍結的 `metadata.settings.frequency`；未記錄或無法辨識即回報 `frequency_unknown`，即使時間戳規律也一樣。等長固定頻率（如 `24h` 與 `1d`）等價，日曆月份保留原有慣例。含成本的 signal 模式逐棒報酬另核對觀察檔初始本金、保存的年化期數與無風險利率。各項須相符，可雙側同缺；缺本金時兩側均須有保存報酬。年化設定以嚴格數值核驗，即使兩側字串或布林值相同亦不接受。成功的 `definitions_compatible` 表示此比較基礎相符，期間、標的、費率與持有期仍須另外核對。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py)、[BacktestConfig 數值限制](../src/tradingdev/domain/backtest/schemas.py)

已有報酬陣列時按原值取用，包括負權益時保存的報酬與陣列內的空值。只有整條報酬未保存時才從權益推導，首期以初始本金、往後以上一期權益為分母。此時缺本金回報 `not_applicable`，初始本金非正、出現負權益或某期從零開始則回報 `nonpositive_capital`。末期從正值歸零仍是 −100%；權益缺值會使當期與下期都缺報酬。要比較誰虧得較少，將兩個**不同**的 run/scope 交給 `RunService.compare_runs`，指定 `metric_ids=["total_pnl"]`，核對期間、幣別、成本及 `metric_compatibility`。[已存績效指標](performance_artifacts.md)

## 對齊與結果解讀

保存的棒時間戳須為固定 ISO 日期，依 UTC 嚴格遞增。無時區按 UTC 解讀，帶偏移量轉為 UTC。先取精確交集，`overlap` 與 `common_period` 保留缺值與暖機座標；雙側皆有限的觀察須達 `MIN_BOOTSTRAP_OBSERVATIONS`。排除計數按來源側別，同一座標可各計一次；缺少整個格點則另計。回覆提供計數及有限範例。[align_masked_pair 與 MaskedPairAlignment](../src/tradingdev/domain/statistics/alignment.py)、[樣本數下限](../src/tradingdev/domain/statistics/sharpe.py)

預設 `descriptive` 可將缺口兩側的有效列視為相鄰。`inferential` 要求自首個共同座標至末個座標為完整 UTC 日頻或小時格點，且各側完整序列首次有限值之後，共同座標不得缺值。稽核格點在剔除缺值之前進行，耗用資源隨跨度增加。其他已核實且相同頻率可做描述比較，但 `alignment.cadence="unsupported"`；跳過稽核（例如共同點少於兩個）時，或含離格座標時，不能從零缺失格點推知 `cadence_complete`。

差 0.01 表示 A 的每期算術平均報酬比 B 高一個百分點，未年化也未扣除無風險利率。兩種模式均以相同區塊抽取 A、B 並計算百分位區間，雙尾 p 值由區間在零差值處反演。描述模式只呈現零在重抽樣分布中的位置；條件推論依賴所選樣本、區塊長度與平穩性假設，未校正多重比較。[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

兩側都是有已核准研究證據核驗的 walk-forward 測試 fold 或最佳化 `test` 時，任一模式的成功結果才標為 `verified_out_of_sample`。任一側是訓練、完整回測或缺少研究證據，成功結果即為 `in_sample_or_unknown`。這項標記核驗保存的選取與批准紀錄；資料洩漏、選樣歷史與泛化能力仍須另外評估。

選擇器與選項無效時，讀取前分別拋出 `ValidationError` 與 `PairedComparisonError`。預期的來源或統計問題傳回 `success=True`、`status="unavailable"`、原因及下一步；資料庫等其他操作錯誤可拋出例外。一側載入失敗時，保留依輸入順序的兩個選擇占位，兩側載入後才換成解析身分。對齊前的零計數與空範例是占位，`unavailable.detail` 會註明。對齊後的拒絕保留實測稽核。只有成功回覆的 `both_snapshots_verified` 為 true，包含無研究證據的有效比較。[選擇器 SeriesSelection 與回覆 PairedComparisonResponse](../src/tradingdev/app/contracts/paired_comparison.py)、[服務選項與錯誤](../src/tradingdev/app/paired_comparison_service.py)
