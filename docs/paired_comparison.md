# 保存序列的配對比較

在工作區用 Python 比較兩個已發布的 signal 回測範圍。結果是共同有效時間點上 A 減 B 的平均逐期報酬差與區間。服務在記憶體計算，保留原始結果。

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

用 `RunService.get_run` 或 MCP 的 `get_run` 查看 `available_scopes`。兩側可選相同或不同的 run 與範圍。省略 `scope` 或傳 `None` 會選保存的預設。walk-forward 的預設 `test_summary` 沒有逐棒觀察，請選個別分折。volume 模式、單有舊摘要或部分最佳化帳本的結果也無法作此比較。

兩側先通過[歷史來源與研究證據核驗](run_artifacts.md#research-evidence-records)。任一範圍的已存時間標籤失驗會使整份觀察檔無法用於配對，詳見[觀察檔契約](performance_artifacts.md#performance-scopes-and-provenance)。通過後，兩側須有等價的已存取樣頻率（如 `24h` 與 `1d`），觀察本金、年化期數與無風險利率須相符。採用範圍保存的頻率。無法核實即不可比較。兩側年化設定可同缺，有值時須為有效數值。觀察檔須有 `init_cash` 欄位，兩側都有保存報酬時，其值可同為 `null`。歷史讀取核對已登錄檔案與適用的研究證據。服務再由 run 身分、所選範圍的績效、原始觀察與參數計算 `source_hash`。[run_identity 與 source_settings](../src/tradingdev/app/paired_sources.py)

有保存的逐期報酬時按原值取用，包括其中的空值。只有整條報酬未保存時才由權益推導，第一期以初始本金、其後以前一筆權益為分母。此時缺本金無法推導。權益缺值使當期與下一期都缺報酬。推導時初始本金非正、權益為負或某期從零起算，整條百分比序列不可用。末期由正值歸零仍是 −100%。要比較誰虧得較少，可用 `compare_runs` 取兩個範圍的[整段金額損益 `total_pnl`](performance_artifacts.md#performance-scopes-and-provenance)。

## 對齊與結果解讀

兩側只在相同 UTC 時刻、雙側報酬皆有限時配對，缺棒與缺值均不補。成功時 `estimate=0.01` 表示 A 每筆平均高一個百分點，沒有年化。兩種模式都需要[足夠的共同有限配對](../src/tradingdev/domain/statistics/sharpe.py)，且應核對標的、持有期間、幣別與成本。

- 預設 `descriptive` 對有效配對做區塊重抽樣，可能把缺口兩端當作相鄰。區間及 p 值供描述。
- `inferential` 在首末共同時刻間要求完整 UTC 日頻或小時格點。暖機逐側判定。一側在自己首筆有限值前可有缺值，出現首筆有限值之後，該側在共同座標上的非有限值會使推論失格。額外的共同離格點會失格。單側獨有的時刻記為另一側缺棒，若因此少了預期共同格點，推論也會失格。相同的四小時頻率可做描述比較。推論依賴區塊與平穩性假設，未校正多重比較。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)、[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

成功比較時，只有在兩側都是已核准研究且經核驗的測試範圍時，`claim_scope` 才為 `verified_out_of_sample`。其他來源及不可用結果標為 `in_sample_or_unknown`。相同格點或樣本外標記都無法證明持有期間一致或沒有資料洩漏。

選擇器格式或統計選項無效時會在讀取前拋出例外。合法請求即使 `success=True` 也應先看 `status`，若為 `unavailable`，依 `reason` 與 `next_step` 處理。兩側序列尚未都建成時，`sources` 保留兩個請求占位。完成來源建構後才有解析身分，完成對齊後才有實測計數。`overlap` 包含有缺值的共同時間，`valid_observations` 是實際配對數。`excluded_counts` 按原因及側別計數，同一時刻可兩側各計一次，明細只給有限範例。略過格點稽核時，缺格數為零也無法證明時間完整。[回覆欄位與明細上限](../src/tradingdev/app/contracts/paired_comparison.py)、[選項與失敗回覆](../src/tradingdev/app/paired_comparison_service.py)
