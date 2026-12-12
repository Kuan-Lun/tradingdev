# 保存序列的配對比較

用 Python 比較工作區中兩個已發布的 signal 回測範圍，取得共同有效觀察上 A 減 B 的平均逐期報酬差與區間。比較只讀取原始結果。保存完整回覆可查閱當次結果；日後要重新核驗樣本外資格，還須保留原工作區的結果、登錄紀錄及核准研究證據。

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

## 選擇可比較的範圍

用同一工作區的 `WorkspacePaths` 建立 [RunService(workspace=workspace)](../src/tradingdev/app/run_service.py)，呼叫 `get_run(run_id)`。從成功回覆的 `response["run"]["available_scopes"]` 選取範圍。兩側可來自同一 run；省略 `scope` 或傳 `None` 會選預設範圍。walk-forward 請選個別分折，預設的 `test_summary` 缺逐棒觀察。volume、僅有舊摘要的 run 與未發布帳本也無法配對。

來源須通過績效檔、觀察檔及已宣告紀錄的核驗。任一範圍違反[觀察檔的日期契約](performance_artifacts.md#performance-scopes-and-provenance)都會使整份檔案失驗。舊格式允許 `timestamps=null`；其餘來源條件成立時，選到這類範圍會回報 `timestamps_unavailable`。成功比較時，只有兩側都是經[核准研究證據](run_artifacts.md#research-evidence-records)核驗的測試範圍，`claim_scope` 才是 `verified_out_of_sample`。舊 run 缺少研究登錄仍可比較，資格為 `in_sample_or_unknown`。`source_hash` 識別所選範圍的快照，核准研究證據另行核驗。

比較核對四項保存設定：頻率、觀察本金、年化期數及無風險利率。固定頻率按時長比對（如 `24h` 與 `1d`），月頻按月份數及宣告後綴比對。解讀差值前，請另核對兩側的標的、持有期間、費用、滑價及期末處置。

歷史設定不套用現行預設。同側省略年化期數時可採其他保存紀錄，明示 `null` 卻與已知值並存時會失敗；跨側比較時，省略與 `null` 同為未設定。零利率是有效值。本金以觀察檔為準，只有一側缺本金時不相容；兩側都有保存報酬時，本金可同缺。保存的年化期數與利率須各自符合 [BacktestConfig](../src/tradingdev/domain/backtest/schemas.py) 的數值限制，即使兩側的值相同。[source_settings](../src/tradingdev/app/paired_sources.py)

有保存報酬時直接採用並保留空值。整條報酬未保存時，才以初始本金和前一筆保存的權益回推。缺本金、本金非正、權益為負或分母為零時無法回推；可改查[完整範圍的金額損益](performance_artifacts.md#performance-scopes-and-provenance)。明示的權益空值會使當期與下一期缺報酬。若整根棒缺失，下一筆可能跨越多期，因此兩側 UTC 終點相同，報酬起點仍可能不同。

## 選擇模式與解讀結果

兩側在同一 UTC 時刻都有有限報酬才配對，缺棒與缺值均不補。兩種模式都用相同的區塊索引重抽兩側的有效配對。`result.estimate=0.01` 表示 A 的平均逐期報酬高一個百分點；`lower` 與 `upper` 為該差值的區間，均未年化。最低有效配對數見 [MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py)。

- 預設 `descriptive` 的區間與 p 值供描述，抽樣可將缺口兩端視為相鄰。相同的四小時頻率可作描述比較，此時 `alignment.cadence="unsupported"` 表示略過格點稽核。
- `inferential` 稽核兩側共有的 UTC 時刻，日頻或小時格點須完整；額外的共有離格點也會失格。只出現在單側的時刻列入排除明細。暖機按各側完整序列判定；該側首次出現有限值後，共同時刻再出現該側缺值就無法推論。p 值從百分位區間反推，解讀依賴區塊與平穩性假設，未校正多重比較。

日頻或小時序列至少有兩個共同時刻才會稽核格點；格點涵蓋整段，記憶體用量隨跨距增加。長序列可指定 `block_size` 省去逐筆留一估算。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

## 處理不可用的結果

讀取前，[SeriesSelection](../src/tradingdev/app/contracts/paired_comparison.py) 會以 `ValidationError` 拒絕格式錯誤的選擇器，[PairedComparisonService.compare 與 _validate_options](../src/tradingdev/app/paired_comparison_service.py) 會以 `PairedComparisonError` 拒絕無效的統計選項。範圍名稱則在載入後查詢，找不到時回報 `unknown_history_scope`。預期的資料問題仍回傳 `success=true`。以 `status` 判斷是否有估計值；若為 `unavailable`，`qualification.both_snapshots_verified` 一律為假，來源也可能已通過核驗。請依 `unavailable.reason`、`detail` 與 `next_step` 判斷原因。

先看 `detail` 是否指出對齊前已停止。此時即使兩側已有來源雜湊，零計數與空明細也只是占位。對齊後，`overlap` 才是共同時刻數，`valid_observations` 是其中兩側都有有限報酬的筆數。`excluded_counts` 按原因及側別計數，同一時刻可能在兩側各計一次。明細限量，略過格點稽核時，零缺格數也不能證明格點完整。[PairedComparisonResponse、AlignmentRecord 與明細上限](../src/tradingdev/app/contracts/paired_comparison.py)
