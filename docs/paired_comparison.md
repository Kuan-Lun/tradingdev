# 保存序列的配對比較

要比較兩個已保存回測在相同時間點的每期平均報酬，可在工作區使用 Python 的 `PairedComparisonService.compare`。下例以 A 減 B 計算差值，從各 run 的已發布範圍讀取，不重跑策略或更改原始成果。回覆留在記憶體中。若只想比較累計損益等既有績效指標，可用 `compare_runs`。[已存績效指標](performance_artifacts.md)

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

用 `get_run` 查已發布範圍，可選不同 run、同一 run 的兩個範圍，也可兩次選到同一範圍。省略 `scope` 或傳 `None` 會選保存的預設，空字串則按名稱查詢。walk-forward 的預設 `test_summary` 沒有逐期觀察，請選個別 fold。最佳化須選已發布的逐期結果。

歷史服務核驗 run 的績效、觀察及已宣告的 manifest 與研究證據。未曾登錄這些選用證據的舊 run 仍可比較，宣告後核驗失敗則回報原因。同一 run 共用一次快照。`source_hash` 識別所選範圍的績效、觀察及參數；例如重新發布不同的有效報酬會改變雜湊。原檔位元組與研究核准證據另行核驗。[歷史查詢](run_artifacts.md#mcp-lookup)、[研究證據](run_artifacts.md#research-evidence-records)

比較 signal 模式回測的含成本逐棒報酬。兩側保存的頻率須能核實且等價。初始本金取自觀察檔，年化期數與無風險利率取自凍結的績效設定。各項數值須相符，兩側同缺該項仍可比較，只有一側缺值就無法比較。已記錄的年化期數與利率須符合 [BacktestConfig 的數值限制](../src/tradingdev/domain/backtest/schemas.py)。解讀時另核對期間、標的與費率；相同棒時間戳可能涵蓋不同持有期間。

已有報酬陣列時按原值取用，包括負權益時保存的報酬與陣列內的空值。只有整條報酬未保存時才從權益推導，首期以初始本金、往後以上一期權益為分母。此時缺本金回報 `not_applicable`，初始本金非正、出現負權益或某期從零開始則回報 `nonpositive_capital`。末期從正值歸零仍是 −100%；權益缺值會使當期與下期都缺報酬。要比較誰虧得較少，將兩個**不同**的 run/scope 交給 `RunService.compare_runs`，指定 `metric_ids=["total_pnl"]`，核對期間、幣別、成本及 `metric_compatibility`。[已存績效指標](performance_artifacts.md)

## 對齊與結果解讀

保存的棒時間戳須為固定 ISO 日期，依 UTC 嚴格遞增。無時區時按 UTC 解讀，帶偏移量時轉為 UTC。`overlap` 與 `common_period` 涵蓋精確交集中的所有座標，包括缺值或暖機期。兩側都有限的 `valid_observations` 須達 `MIN_BOOTSTRAP_OBSERVATIONS` 才進行估計；資料不足或無有效重抽樣皆會說明原因。[對齊稽核](../src/tradingdev/domain/statistics/alignment.py)、[樣本數下限](../src/tradingdev/domain/statistics/sharpe.py)

預設 `descriptive` 對共同有效列做成對區塊重抽樣，可能將缺口兩側視為相鄰。`inferential` 要求首個共同座標至末個座標間為完整 UTC 日頻或小時頻格點，且各側完整序列首次有限值之後，共同座標不得有缺值。`cadence_complete` 只稽核時間格點；即使缺失格點數為零，也可能有離格座標，或因其他頻率跳過稽核。回覆提供排除總數及有上限的範例，完整格點的計算量隨時間跨度增加。

差 0.01 表示 A 的每期算術平均報酬比 B 高一個百分點，未年化也未扣除無風險利率。兩種模式均以相同區塊抽取 A、B 並計算百分位區間，雙尾 p 值由區間在零差值處反演。描述模式只呈現零在重抽樣分布中的位置；條件推論依賴所選樣本、區塊長度與平穩性假設，未校正多重比較。[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

兩側均通過已保存研究證據的測試範圍核驗時，成功結果才標為 `verified_out_of_sample`。這項核驗確定所選分折與已核准紀錄相符；選樣歷史、資料洩漏及泛化能力須分別評估。未曾保存研究證據的有效比較標為 `in_sample_or_unknown`。

無效選擇器與選項在讀取前分別拋出 `ValidationError` 和 `PairedComparisonError`。資料或統計不可用時回覆 `success=True`、`status="unavailable"`、一個原因及下一步。任一側載入失敗時按輸入順序保留兩個請求作為占位；都載入後則保留已解析的身分。完成對齊才有實測計數。所有不可用回覆的 `qualification.both_snapshots_verified` 都是 false，須配合原因解讀。[選項預設與 _validate_options](../src/tradingdev/app/paired_comparison_service.py)、[SourceIdentity 與回覆契約](../src/tradingdev/app/contracts/paired_comparison.py)
