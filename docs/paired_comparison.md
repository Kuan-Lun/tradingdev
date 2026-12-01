# 保存序列的配對比較

有工作區存取權的 Python 呼叫端可用 `PairedComparisonService.compare` 比較兩個已發布的 signal 模式回測範圍，求共同有效觀察的平均報酬差（A 減 B）。服務在記憶體計算，原始結果保持不變。以下範例開啟工作區時可能建立目錄或初始化 SQLite，須有對應權限。可用 Python 的 `RunService.get_run` 或同名 MCP 工具探索已存指標範圍，逐棒觀察仍須核驗；MCP 的 `compare_runs` 可另比較[已存績效指標](performance_artifacts.md)。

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

兩側可選相同或不同的 run 與 scope。省略 `scope` 或傳 `None` 採保存的預設，空字串按名稱查詢。請選有逐棒觀察的已發布範圍，例如 walk-forward 的個別測試 fold 或最佳化的 `test`。walk-forward 省略範圍會選到沒有逐期觀察的 `test_summary`，得到 `scope_has_no_observations`；部分最佳化的試驗帳本也無法用來配對。volume 的權益是累計金額損益，配對回報 `not_applicable`。

依 A、B 順序建構來源，遇到首個錯誤即停止；同一 run 共用一次歷史讀取。若回報 `performance_artifact_busy`，發布中請稍後重試。若工作已中斷，固定比較的子 run 有[專用復原流程](performance_artifacts.md#performance-scopes-and-provenance)；其他 run 請由工作區管理者檢查，或改選可核驗的結果。若為 `parameters_unavailable`，請依[歷史範圍查詢](run_artifacts.md#historical-observation-queries)核對保存的參數與 manifest，或改選可解析的範圍。

`get_run` 可列出舊摘要或缺觀察的指標；未登錄績效或觀察檔時，配對回報 `performance_artifact_unavailable`。已登錄的績效或觀察檔遺失或不符 SHA-256 時，回報 `performance_artifact_invalid`。有宣告的 manifest 須符合內容雜湊，有登錄時亦核對檔案 SHA-256；失驗回報 `execution_manifest_invalid`。整份 run 核驗研究宣告、已登錄副本與各範圍的研究歸屬；這一步失敗，在選取範圍前回報 `research_evidence_invalid`，兩種模式相同。`source_hash` 識別 run 及解析後範圍的績效、觀察（含原始時間標籤）與可取得的參數；無 manifest 的舊 run 只有範圍參數快照。省略或明選同一預設範圍會得到同一指紋；通過完整性核驗後，所選觀察不同則指紋不同。一般發布會拒絕以不同內容覆寫。指紋計算另採用預設範圍與選中訓練範圍的名稱，回覆的 `scope` 顯示實際選取者。僅所選範圍的內容納入指紋；其他範圍內容、bundle 共用指標定義、整檔雜湊與研究核准皆在其外。同一 UTC 時刻的不同保存拼法可改變指紋，JSON 的排版不參與範圍指紋；只改檔案排版、保留原登錄雜湊，會先在檔案核驗時失敗。樣本外資格須讀取 `claim_scope`。[run_identity](../src/tradingdev/app/paired_sources.py)、[研究證據讀取條件](run_artifacts.md#research-evidence-records)

歷史核驗通過後才比對兩側。經核准的最佳化會先依自身 manifest 核對分折及已記錄的績效設定（包括已保存的 `required_return`），原存 `1d` 改成 `24h` 也可能在單側失驗。配對不以 manifest 或目前預設補缺，所選範圍必須各自保存可辨識的 `metadata.settings.frequency`，未知即回報 `frequency_unknown`，兩側不等價則為 `frequency_mismatch`。等長固定頻率（如 `24h` 與 `1d`）等價，月頻須期數與後綴都相同（`MS` 與 `01MS` 等價，`M` 與 `ME` 不同）。觀察檔的 `init_cash`、保存的年化期數與無風險利率也須兩側相符，兩側同缺也相符，未提供與 `null` 在此相同；缺本金時兩側都須有保存報酬。年化設定須符合數值限制，字串和布林值無效。即使 `definitions_compatible` 為真，仍須核對指標定義、提供者、標的、期間、成本、執行慣例與實際持有期。[declared_cadence](../src/tradingdev/domain/statistics/alignment.py)、[BacktestConfig](../src/tradingdev/domain/backtest/schemas.py)、[_incompatible](../src/tradingdev/app/paired_comparison_service.py)

已有報酬陣列時按原值取用，沒有逐項對權益驗算，即使本金非正、缺本金或權益為負；兩側本金仍依上述規則比對。全為空值的報酬陣列也不改用權益。若兩側通過來源核驗、相容且有共同時間，會得到 `no_valid_observations`；無交集則為 `no_common_timestamps`。只有觀察檔的 `returns` 為 `null` 時才用權益推導，首筆以初始本金為分母，後續用前一筆保存的權益。權益列為空使當筆與下一筆報酬缺值；整根棒未保存則可能跨棒計算。在此推導路徑，缺本金回報 `not_applicable`；本金非正、負權益或某筆從零起算回報 `nonpositive_capital`，末筆從正值歸零仍為 −100%。要比較誰虧得較少，可用 `RunService.compare_runs` 選兩個不同的純量範圍，指定 `metric_ids=["total_pnl"]`。各側須有有限的已存金額，涵蓋各自整段期間。請核對 `metric_compatibility`、期間、幣別與成本。walk-forward 須選個別分折。[已存績效指標](performance_artifacts.md)

## 對齊與結果解讀

保存的 ISO 時間標籤依 UTC 嚴格遞增，無偏移量按 UTC 解讀。任一範圍有相對日期（如 `today`）、重複或逆序的時間，讀取[整份觀察檔](performance_artifacts.md)即回報 `performance_artifact_invalid`，即使選的是另一個範圍。經歷史核驗並取得報酬後，所選範圍未保存時間陣列才回報 `timestamps_unavailable`。精確交集的筆數與首末時間分別見 `overlap`、`common_period`，包含有缺值的共同座標。僅一側有時間標籤時只記另一側缺棒，無論現有值是否為空。共同座標的缺值按原因與側別計數（例如 `warmup:a`），整側無任何有限值時為 `empty_series`；同一座標可在兩側各計一次。至少有兩個共同時間時，日頻或小時格點從第一個共同時刻（含暖機）起算，到最後一個為止。任一側缺棒的預期格點會計入 `missing_timestamps_count`；兩側都無該格只計一格，沒有逐側排除記錄；單側缺棒則兩種計數可重疊。共同座標上的空值會減少有效配對，並未缺少格點。[align_masked_pair](../src/tradingdev/domain/statistics/alignment.py)

雙側皆有限的觀察須達[MIN_BOOTSTRAP_OBSERVATIONS](../src/tradingdev/domain/statistics/sharpe.py)。預設 `descriptive` 依剩餘列位置重抽樣，缺口兩端視為相鄰。`inferential` 另要求首末共同時刻間 UTC 日頻或小時格點完整，各側整條序列出現首筆有限值後，共同座標的雙側數值都須有限。已保存時間點的缺值或非有限報酬也會影響推論資格。相同終點的報酬可能分別跨過一天與兩天，無論是原已保存或從權益推導；共同格點無法確認第一筆報酬的起點，也無法排除後續兩點間只有一側另有觀察。其他已核實的相同頻率（例如 `4h`）可做描述比較，此時 `alignment.cadence="unsupported"`。額外的共同離格點會使格點不完整，即使缺失格點為零；僅一側離格只計逐側排除，共同格點仍可完整。長跨度會提高格點稽核成本；長序列若已有可依據的區塊長度，可指定 `block_size` 略過反覆刪一配對的自動估算。

估計值 0.01 表示 A 的每筆算術平均報酬比 B 高一個百分點，未年化也未扣除無風險利率。區間以 A、B 共同重抽的區塊估計，雙尾 p 值由百分位區間反演。描述模式的 p 值只呈現零差值在重抽樣分布中的位置；條件推論依賴樣本、區塊及平穩性假設，未校正多重比較。[difference_interval_outcome](../src/tradingdev/domain/statistics/comparison.py)

任一模式都只有在兩側均為經已核准研究證據核驗的測試 fold 或最佳化 `test` 時，才標為 `verified_out_of_sample`。成功比較訓練、完整回測或從未記錄核准證據的可讀來源時，標為 `in_sample_or_unknown`。此標記核驗保存的測試選取，無法證明沒有資料洩漏。即使測試選取已核驗，歷史 objective 缺漏仍可能無法給出[搜尋次數](performance_artifacts.md#optimization-selection-evidence)。

比較會先核驗兩側選擇器，無論是字典或已建立的 `SeriesSelection`。選擇器格式與選項無效時，在讀取前分別拋出 `ValidationError` 與 `PairedComparisonError`；資料庫等操作錯誤也可拋出例外。已識別的歷史錯誤保留原錯誤碼；其他被攔截的來源、對齊或重抽樣錯誤給予 `comparison_error`。預期結果都是 `success=True` 的字典，請檢查 `status`。合法選擇查無 run、scope 或原始觀察時，也要讀取 `unavailable.reason` 與 `next_step`。只有 `available` 的 `both_snapshots_verified` 為真，包含無核准研究的有效舊 run。

| 最後完成的步驟 | 回覆中的來源 | 如何讀取計數 |
| --- | --- | --- |
| 至少一側尚未建成所選序列 | 保留兩個選擇器及標籤、雜湊占位；原始字典可省略解析欄位，`saved_sources` 不指名失敗側 | 零與空範例為占位 |
| 兩側已建成，尚未完成對齊 | 兩側解析身分 | 零與空範例為占位 |
| 已完成對齊 | 兩側解析身分 | `excluded_counts` 為完整逐側計數；`missing_timestamps_count` 僅在已稽核格點時代表實測總數，略過時為零。明細只給有限範例，沒有續頁 |

`shared_index=true` 表示估計使用同一組有效交集，原序列仍可能有單側座標或缺格。兩側身分已核驗後，若因樣本或格點資格遭拒，`both_snapshots_verified` 仍為 false。對齊後依序判斷無交集、無共同有限值、樣本數不足及推論格點不合格。通過後，未定義的統計量或沒有有效重抽樣仍可能不可用，此時保留實測對齊資料。Python 可用 `PairedComparisonResponse.model_validate(result)` 補入模型預設欄位。完整輸入、回覆和範例上限見 [SeriesSelection、PairedComparisonResponse、AlignmentRecord 與 MAX_EXCLUDED_IN_RESPONSE／MAX_MISSING_IN_RESPONSE](../src/tradingdev/app/contracts/paired_comparison.py)。重抽次數範圍見同檔 `MIN_REPS` 與 `MAX_REPS`；參數預設與執行時驗證見 [PairedComparisonService.compare 與 _validate_options](../src/tradingdev/app/paired_comparison_service.py)。
