# 開發指南

本指南提供開發工具的負責範圍、使用方式與測試維護入口。命令均在 repository
根目錄執行；產品操作見 [README](../README.md)，開發政策與檢查時機以
[AGENTS.md](../AGENTS.md) 為準。
本指南的排障步驟可由開發者手動執行。測試或審查後，代理每輪自動修正、補證或重試前，
須依[獨立範圍審查與停止條件](#開發階段的程式碼審查)判斷是否繼續。

## 環境與常用命令

使用 Python 3.14 與 repository 的 `.venv`；版本和依賴以
[pyproject.toml](../pyproject.toml)、[uv.lock](../uv.lock) 為準。

```bash
uv sync --locked --all-extras --python 3.14
./scripts/install-git-hooks.sh
```

一般文件檢查不需要模型服務。本機簡報建置與檢查另需 Node.js 22.17 以上；
含 Mermaid 時另需 Chrome／Chromium。VS Code 的 build／watch 工作使用 uv，
啟動時先同步鎖定的 Python 依賴，再按需初始化本機 Marp 工具鏈；
只有工具鏈需要安裝或修復時才需要 npm。
Python 簡報 build／watch 命令未加 `--ensure-toolchain` 時，以及 check／package 與離線測試，
均要求工具鏈已初始化，執行時不呼叫 npm。Cloudflare 發布入口會先執行 `npm ci`。
完整 pytest 套件與 `tests/tooling` 包含真實圖表渲染測試，需要 Node.js、已初始化的工具鏈與瀏覽器。
備妥環境後可離線測試，不呼叫模型或下載依賴；唯一的外部版本查詢見[執行離線測試](#執行離線測試)。
初始化操作與替代瀏覽器設定見[簡報的編輯與輸出](#簡報的編輯與輸出)。
`scripts/check-full.sh` 另需初始化[離線 ML 報告瀏覽器](#離線-ml-報告瀏覽器)。
安裝器調整的 Git 設定及
執行環境限制見[注意事項](#注意事項)。

| 工具 | 負責範圍 | 修改時應維護的內容 |
| --- | --- | --- |
| `scripts/rebuild-env.sh` | 依 lock 重建本專案 `.venv`。 | 依賴變更同步設定、lock 及受影響套件測試。 |
| `scripts/format.sh` | 修改程式碼的 lint／格式修正。 | 品質政策維護於 `pyproject.toml`，流程實作見 `tooling/quality.py`。 |
| `scripts/check-docs.sh` | Markdown、連結及 SRS 結構與追溯引用。 | 改檢查器時維護 `tests/tooling/test_documentation.py`、`test_srs_requirements.py`；不執行引用的測試。 |
| `scripts/check-presentations.sh` | 文件品質、簡報來源建置、頁碼及離線資源。 | 改建置／檢查行為時維護 `tests/tooling/test_presentations.py`；打包與發布 staging 維護 `tests/tooling/test_presentation_bundle.py`；視覺與瀏覽器操作另行確認。 |
| `scripts/check-fast.sh` | Ruff、格式、strict Mypy、文件品質與 MCP 契約探索／上下文預算。 | 改工具契約時維護對應 MCP 測試；改機械檢查時維護 `tests/tooling/`。 |
| `scripts/check-full.sh` | 快速品質檢查、離線 ML 報告瀏覽器與完整預設 pytest 套件，不呼叫模型。 | 行為變更補對應模組及使用端回歸，修復問題須能重現原本失敗。 |
| `scripts/check-tooling.sh` | 快速品質檢查與完整 `tests/tooling`；不呼叫模型。 | 修改已登錄工具或其 Markdown 指引時，依[分流表](#2-在-github-建立-pr交由審閱者檢查)確認適用範圍。 |
| `uv run --no-sync python -m tooling.sharpe_calibration --output /tmp/tradingdev-sharpe-calibration.json` | 離線執行固定 Sharpe 推論校準矩陣，輸出 JSON 至 checkout 外。 | 改程序生成公式、seed、block size 或判讀規則時維護 `tests/domain/statistics/test_statistics_sharpe_calibration.py`。 |
| `scripts/check-llm.sh codex\|local` | 模型實際使用 MCP 的探索、互動、確認及成果交付。 | 改模型可見契約或流程時維護受影響的 `tests/e2e/` 情境。 |
| `scripts/check-llm-codebuddy.sh` | 以 CodeBuddy CLI 驗證選定且已接通的情境。 | 改工具事件或程序清理時維護 `tests/e2e/test_codebuddy_harness.py` 與 `tests/tooling/test_process_guard.py`。 |
| `scripts/check-llm-gemini.sh --llm-model 模型` | 由測試端橋接 Gemini REST API 與真實 MCP，驗證 Codex、Local 共用的情境。 | 改 Gemini 訊息／schema 轉換或啟動前置檢查時維護 `tests/e2e/test_gemini_client.py`、`tests/tooling/test_gemini_llm_script.py`。 |
| `scripts/check-pr.sh PR編號` | 固定合併候選的文件／程式檢查與遠端版本核對。 | 改 Git 流程、範圍規則或審查證據時維護 `tests/tooling/` 對應測試。 |
| `scripts/claim-issue.sh 編號 --repo OWNER/REPO --user LOGIN` | 核對 CLI 登入者並將本人加入 issue assignees。 | 改指派流程時維護 `tests/tooling/test_claim_issue.py`。 |
| `scripts/cleanup-pr.sh PR編號 --branch 分支` | 核對已合併 PR 後刪除符合條件的本地分支。 | 改清理條件時維護 `tests/tooling/test_pr_cleanup.py`。 |

Sharpe 校準入口以 `--profile full` 執行完整固定矩陣（900 秒），以 `--profile smoke`
做快速抽樣（120 秒）。兩者都在每個 seed 開始前與計算完成時檢查期限。單次計算可執行到結束。
若超時，命令會拋出 `TimeoutError`，保留既有檔案。期限涵蓋校準計算與報告彙整，JSON 寫檔另計。
兩種模式都要求 `--output` 指向 checkout 外的絕對路徑。成功寫出報告時會覆寫同名檔案，
要保留先前結果請使用不同檔名。報告欄位與適用限制
見 [`build_report`／`main`](../tooling/sharpe_calibration.py)。

檢查與格式化入口在開始工作前，以 [tooling/environment.py](../tooling/environment.py)
確認所需的 Python 工具；缺少時回報套件名稱與 `uv sync --locked --all-extras`。
格式化會在第一次修改檔案前完成工具確認。完整測試另共用產品的
`DockerRuntime.resolve()`，確認本機 Docker 端點、daemon 資源能力、策略映像及
有效資源設定；失敗時不啟動品質檢查或 pytest，也不自動下載或建置映像。
快速、文件與開發工具檢查不要求 Docker 或模型服務。本機 Python 簡報入口在安裝或編譯前
確認 Node.js 版本，檢查入口亦先核對已安裝的鎖定工具鏈。Cloudflare 發布腳本直接執行
npm／Node，使用平台的 `NODE_VERSION` 設定，未經此 Python 前置檢查；設定方式見
[簡報網站發布設定](#簡報網站發布設定)。

可只確認完整測試的前置環境：

```bash
uv run --no-sync python -m tooling.environment full
```

此命令回報解析到的策略映像 ID，不啟動策略容器；它確認的是當下的前置條件，
不保證映像與來源同步，也不取代實際容器、程序清理或策略行為測試。
依下方容器建置流程準備映像後，再執行完整檢查。直接執行 pytest 選測個別案例時，
仍須自行備妥該案例需要的環境。

Shell 入口位於 [scripts/](../scripts/)，Git hooks 位於 [.githooks/](../.githooks/)，
實作集中於 [tooling/](../tooling/)。測試按 domain、app、adapters、MCP、整合流程及
開發工具放在 [tests/](../tests/)；新增能力時依責任擴充相應測試，避免只依檔名選取。
測試案例、測資與斷言以測試程式為準，不在本指南逐項重述。

### 型別檢查與契約保護

Ruff 檢查程式品質與格式，Mypy 檢查靜態型別相容性；`strict` 通過仍可能包含
`Any`，不能據此判定型別契約足夠精確。未填元素型別的 `pd.Series` 也可能使用
stub 的 `Any` 預設值，使不存在的方法或錯誤輸入失去檢查。

已建立精確契約的核心模組在 [pyproject.toml](../pyproject.toml) 以逐模組
`disallow_any_explicit` 限制新增的 `Any`；模組範圍以該設定為準。
新增同類模組時，先確認輸入、輸出及使用端契約，再納入設定並執行快速檢查。
動態 JSON、外部套件等邊界若需要 `Any`，應在邊界說明來源及限制，並在可驗證後
收窄型別；不能用廣泛的忽略、`cast` 或擴大例外取代契約修正。
此規則不禁止所有推導出的 `Any`，第三方回傳值及跨模組傳遞仍需契約案例保護。

靜態型別案例以 `typing_*.py` 放在受測模組所屬的測試目錄，由快速檢查中的 Mypy
驗證，不由 pytest 執行。公開介面新增或變更時，選擇有風險的輸入與輸出，
以 `assert_type` 驗證跨模組型別保留；預期錯誤使用具錯誤代碼的局部忽略。
若型別退化成 `Any` 而不再報錯，strict Mypy 的 unused-ignore 檢查會使案例失敗。
這些案例驗證靜態契約，執行期資料驗證仍由相關行為測試負責。
設定的拒絕能力由 [test_quality.py](../tests/tooling/test_quality.py) 使用實際 Mypy 驗證。

快速檢查的 Python 目錄以 [tooling/quality.py](../tooling/quality.py) 的 `PYTHON_PATHS`
為準。新增目錄時，確認可執行、持續維護的 Python 已納入該入口；歷史案例與封存
證據另依其用途維護，不因副檔名相同就改寫。單獨執行 Mypy 時須指定 repository 的
`pyproject.toml`，不能用另一份較寬鬆設定代替快速檢查。

### 執行離線測試

離線測試可直接使用 `uv run --all-extras pytest`，加檔案路徑或 `-k` 執行相關範圍。
手動執行 `check-full.sh` 一律跑完整預設套件。`check-tooling.sh` 執行開發工具套件；
交付時先[產生整個任務差異的檢查計畫](#1-分階段提交並推送)，依 `delivery_profile` 執行相應命令。

[統計文件測試](../tests/tooling/test_statistics_docs_243.py) 會讀取
[統計分析](statistics_analysis.md)、[抽樣方法](statistics_bootstrap_methods.md) 與
[排行榜整合](statistics_leaderboard_integration.md)，並在同一命名空間依序執行
排行榜整合的 Python 範例。這三份指南在 [change_scope.py](../tooling/git/change_scope.py) 的
`_TOOLING_FILES` 登錄，修改時須執行開發工具分流或完整分流，
不能沿用修改前的測試證據。[ML 研究](ml_research.md) 同樣登錄為工具測試輸入，
因為[審查範圍測試](../tests/tooling/test_review_scope.py)會讀取實際章節，
核對排名與選擇偏誤的原文及其上層脈絡。`check-docs.sh` 只做靜態檢查。

[確認交付測試](../tests/mcp/test_server.py)直接讀取[操作說明](../README.md)、
[執行需求](requirements/execution.md)和[執行計畫](execution_plans.md)。
[舊報告查找測試](../tests/mcp/test_report_version_lookup.py)直接讀取
[結果需求](requirements/results.md)、[報告](reports.md)和[執行產物](run_artifacts.md)。
文件斷言只核對指定片語與參照，全文的契約語意仍須另行審閱。
這些文件在 [change_scope.py](../tooling/git/change_scope.py) 的
`_PRODUCT_TEST_DOCUMENTS` 登錄，變動時執行完整分流，修改前的測試證據失效。
檔案是否屬於測試輸入依登錄判斷，工具不會分析 pytest 的所有檔案讀取。

只有實際跑到原生 QuantStats 圖表的特定測試時，才會向 PyPI 查詢版本；每個 pytest
程序最多查一輪，沿用檢查證據時不重新查詢。查詢不會安裝或更新套件。若有新版、
版本與已驗證組合不符，或離線查不到版本，測試仍驗證報告，並保留原警告與維護提醒。

看到提醒時，可手動檢視鎖定版本是否落後上游：

```bash
uv tree --locked --outdated --depth 0 --package quantstats --package seaborn --package matplotlib
```

有新版時，視需要更新 `pyproject.toml` 與 `uv.lock`，以新版執行原生圖表測試並保留原始警告。
移除上游已修正的警告所對應的例外；只有測試確認已知警告仍會出現時，才將實測的依賴版本組合記入
[tests/quantstats_warnings.py](../tests/quantstats_warnings.py) 的 `_VERIFIED`。

### 離線 ML 報告瀏覽器

完整分流在快速檢查後、平行測試前執行
[ML 報告互動案例](../tests/browser/ml_report.py)。單獨執行 pytest 的預設套件、
tooling 分流、文件與簡報專項均不會啟動這組案例。

初次使用時連網初始化。已安裝且符合 lock 的簡報工具鏈可略過第一行。

```bash
scripts/presentations.sh setup
node tooling/report_browser.mjs setup
```

[檢查程式](../tooling/report_browser.mjs) 使用簡報工具鏈鎖定的 Puppeteer 與
該版本指定的 Chrome Headless Shell build，僅適用於可安裝及執行此 build 的桌面環境。
Linux 須備妥瀏覽器系統函式庫及 sandbox。預設快取位置是
`~/.cache/tradingdev/report-browser`，自訂時在初始化與檢查使用相同的
`TRADINGDEV_REPORT_BROWSER_CACHE` 絕對路徑。簡報瀏覽器設定不會取代這個 build。
缺少工具或版本不符時檢查失敗，請核對路徑、修復快取後重新初始化。
代理自動處理前須先做[範圍審查](#開發階段的程式碼審查)。

單獨離線驗證使用以下命令，不下載依賴、不呼叫模型。

```bash
uv run --no-sync pytest -qs tests/browser/ml_report.py
```

終端顯示案例、runtime 版本與失敗原因。超時會使一般案例失敗。
[ml_report.py](../tests/browser/ml_report.py) 的 `_exercise` 設定整次 Node `check` 呼叫的期限，
刻意測試逾時的負例另有較短期限。缺少瀏覽器的 `path` 負例由 `test_missing_browser_requires_explicit_setup` 設定期限，
版本探測期限由 [report_browser.mjs](../tooling/report_browser.mjs) 的 `main` 在呼叫 `--version` 時設定。
檢查以 1440 × 960 視窗開啟固定合成資料
產生的 ML 報告，封鎖外部資源，實際操作導覽、展開內容並比較下載的 JSON 位元組。
負例會向暫存副本注入錯誤，確認腳本、資源、下載及逾時故障可被偵測。
每個案例使用獨立的資料、瀏覽器設定與下載目錄，確認程序停止後清理。
單獨驗證時可將 `TRADINGDEV_REPORT_DIAGNOSTICS` 設為尚未建立的目錄，
保留原始案例的 `browser.log` 與已取得的 `initial.png`、`expanded.png`，
再人工查看兩個狀態的排版。完整分流不匯出診斷。

### 平行執行離線測試

`check-full.sh` 與 `check-tooling.sh` 使用 pytest-xdist 的 `worksteal` 排程，
將測試分配給多個程序；worker 異常退出時不自動重啟。完整檢查仍執行全部離線測試。
直接執行 pytest 預設循序執行，加 `-n auto --dist worksteal` 才啟用平行模式。

`-n auto` 的程序數由 [tests/parallel_plugin.py](../tests/parallel_plugin.py) 決定：
Apple Silicon macOS 使用 `hw.perflevel0.physicalcpu` 的最高效能層級核心數，
不計入節能核心；查詢失敗時顯示警告並使用一個 worker。
Linux／Windows 使用目前程序可用的邏輯核心數減二，最少一個 worker；
Intel Mac 與其他作業系統沿用 xdist 的實體核心偵測及其後備方式。
此設定只控制程序數，不綁定 CPU 核心，也不限制測試內啟動的子程序或容器。

可透過標準環境變數覆寫自動程序數，`0` 表示循序執行；負數或無效值會失敗。
此環境變數也覆寫 `-n logical`；未設定時，該選項沿用 xdist 的邏輯核心數。
直接使用 pytest 時，明示的 `-n 數字` 優先於此環境變數：

```bash
PYTEST_XDIST_AUTO_NUM_WORKERS=10 scripts/check-full.sh
PYTEST_XDIST_AUTO_NUM_WORKERS=0 scripts/check-tooling.sh
uv run --no-sync python -m pytest -n 4 --dist worksteal --durations=30
```

直接執行 pytest 時，以 `--durations=30` 檢視最慢的測試階段。完整與 tooling 檢查
腳本不讀取 `PYTEST_ADDOPTS`，以固定命令確保測試範圍。程序數增加不保證等比例加速，
須確認記憶體、Docker 資源與測試內部平行工作量。平行測試應隔離檔案、資料庫與
port，清理只處理自己擁有的程序；session fixture 會在各個使用它的 worker 分別建立。
未指定 `--basetemp` 時，每次平行執行會建立專屬 pytest 暫存根並於結束後清除，
不清掃其他 pytest 執行的目錄；既有自訂測試工作區仍逐案例清理。
偵錯時使用 `-n 0`，或將上述環境變數設為 `0`。

### 依賴相容性限制

本專案使用 Python 3.14、XGBoost 3 及 FLAML 基礎套件；可安裝不代表所有上游
功能均已驗證。修改 ML 依賴時須保留各 learner 的實際訓練與
評估驗證，入口見 [tests/domain/ml/](../tests/domain/ml/) 及
[整合測試](../tests/integration/)。安裝問題亦見 [README](../README.md)。

### 容器建置與驗證

[Dockerfile](../Dockerfile) 使用與專案相同的 Python 次版本，透過
`uv sync --locked --no-dev --no-editable` 安裝執行環境；Ruff、Mypy 與內建策略的
ML 套件屬執行期依賴，不能因為容器部署而移除。品質設定隨 wheel 收錄。
映像採多階段建置，執行層只複製安裝環境；[.dockerignore](../.dockerignore) 限定傳入建置的檔案。

獨立策略 worker 使用 `strategy-runtime` target。完整離線測試包含真實 Linux 容器邊界
檢查，需先準備可透過本機 Unix socket 連線、支援 cgroup v2 資源限制的 Docker Engine
與此映像；所有支援平台都不接受 SSH 或 TCP 遠端端點。建置另需 Docker CLI 的
Buildx 元件，不能只以 Engine 可用判定工具已齊備。先執行 `docker buildx version`，
再以 `docker buildx create --help` 確認包含 `docker-container` driver、
`docker buildx build --help` 確認支援 `--load`；缺少命令或能力時須先安裝或更新
Docker 安裝來源提供的 Buildx 元件，不能繼續下列建置。

在 repository 根目錄為本次檢查建立專用 builder 與標籤，明確選用 builder 而不切換預設 builder：

```bash
tradingdev_check_id="$(uv run --no-sync python -c 'import uuid; print(uuid.uuid4().hex)')"
tradingdev_check_builder="tradingdev-check-${tradingdev_check_id}"
tradingdev_check_image="tradingdev-strategy-runtime:check-${tradingdev_check_id}"
docker buildx create --name "$tradingdev_check_builder" --driver docker-container
docker buildx build --builder "$tradingdev_check_builder" --load \
  --target strategy-runtime -t "$tradingdev_check_image" .
export TRADINGDEV_STRATEGY_IMAGE="$tradingdev_check_image"
```

macOS 可使用 Docker Desktop 提供的 Linux Engine。
測試本身不下載映像；缺少 daemon、
必要能力或預建映像會失敗。`TRADINGDEV_STRATEGY_IMAGE` 可指定專用測試標籤，執行前
會解析為固定 image ID。建立 adapter 前，以 `TRADINGDEV_RUNTIME_LIMITS` 的 JSON 物件設定測試資源政策；
未設定時使用預設政策，直接呼叫明示的 `limits` 優先。可設定欄位、預設值及
欄位間限制以 [`RuntimeLimits`](../src/tradingdev/domain/runtime.py) 為準。

直接整合或診斷 adapter 時，查閱[容器執行 adapter](../ARCHITECTURE.md#容器執行-adapter)，
取得 `DockerRuntime.resolve/open`、`ContainerSession.exchange`、生成策略呼叫與身分綁定、
清理失敗判定及 `recover_abandoned` 的契約。傳輸、程序身分與故障清理的驗證入口為
[替代 daemon 的 adapter 測試](../tests/adapters/test_container_runtime.py)及
[真實容器測試](../tests/integration/test_strategy_isolation.py)。
生成策略資料協定另由 [codec 測試](../tests/adapters/test_frame_codec.py)及
[直接 worker／proxy 測試](../tests/integration/test_generated_protocol.py)驗證。

變更 worker、資料協定或其依賴後，須從待驗證內容重建策略映像，再執行相關測試。
固定 image ID 不會隨標籤重建而改變。保留上述變數值；確認本次 host 工作已停止、
所有關聯執行容器均已停止並移除，且映像沒有其他執行引用後，才在同一個 shell 清理：

```bash
docker image rm "$tradingdev_check_image" &&
  docker buildx rm "$tradingdev_check_builder"
```

移除專用 builder 時不加 `--keep-state`，會一併移除其建置快取。
只清理本次資源，不使用 force 或全域 prune。任一步驟失敗或無法確認清理時，
停止後續清理並保留剩餘資源、控制目錄及紀錄，依上述 adapter 復原契約處理。

MCP runtime target 含 Docker CLI，Compose 只把本機 socket 掛給可信控制端；操作權限與
安裝設定由 [README 的 Docker 部署](../README.md#使用-docker-部署) 說明。

若開發檢查回報未確認清理，保留所列控制目錄；停止相應 host 工作並恢復原 Docker daemon
後，依[容器執行 adapter 的復原契約](../ARCHITECTURE.md#容器執行-adapter)選定控制目錄並重試。

容器修改除完整離線檢查外，須驗證 Compose 解析、實際建置與 HTTP MCP 連線，
並檢查非 root 身分的工作區寫入、生成策略驗證所需工具／套件、容器重建後資料讀取，
以及錯誤 Host／Origin 的拒絕行為。使用獨立 Compose project、臨時工作區及映像標籤，
結束後先停止並移除該 project 容器，再清理測試資料與專用映像／建置快取；
不要清理共用 Docker 資源。未實測的 CPU 架構與 NAS 平台須明列限制。
使用者部署、設定與備份操作統一見 [README](../README.md#使用-docker-部署)。

## 測試設計與精簡

本節是落實 [AGENTS.md 測試政策](../AGENTS.md#測試與清理) 的本機設計基準。
涉及測試設計、修改、刪減或品質審查時讀取本節即可，不需閱讀外部準則或整份開發指南。
授權、必要檢查與清理依 AGENTS.md；下列方法按變更風險選用，不增加固定比例或工具門禁。

1. **撰寫前確認責任**：先辨識要保護的需求／契約、觸發情境與預期錯誤，再查既有
   測試。選擇能可靠捕捉該錯誤、成本合理的層級；高層測試聚焦跨層接線、序列化、
   設定傳遞、狀態與副作用，避免在各層重跑完整業務分支。不同使用端、模型實作及
   程序邊界可能有獨立風險，斷言相似不代表重複。
2. **依風險選案例**：從正常、邊界與失敗路徑選擇代表輸入。同樣處理方式的輸入
   可歸為等價類別，再涵蓋邊界值、狀態轉移及會改變結果的條件組合，避免無理由
   枚舉同類數值。公開預設值、schema 約束與回傳型別若影響契約，仍有驗證價值。
3. **斷言對準行為**：預期值來自契約、可手算案例、獨立參考或明確不變量，
   避免複製被測實作當答案。比較重複結果可驗證確定性，不能取代正確性與輸入
   敏感性驗證。名稱反映實際保證；測平倉先確認進場再確認期限內退出，測設定
   生效需觀察設定的影響，測 JSON 相容性就實際序列化，不能只檢查欄位或長度。
   內部名稱、簽名與呼叫順序，僅在其本身是必要契約或保護副作用時固定。
4. **避免斷言空跑**：檢查空集合、未進入的條件與零次迴圈，確保目標情境確實
   發生。測拒絕時讓其餘條件有效，核對錯誤原因與必要副作用，避免因別的錯誤
   而通過。刻意測空結果或不拋錯時，明確檢查該接受條件。
5. **控制替代物與重用**：mock／fake 適合隔離外部依賴、昂貴流程或製造失敗，
   不替換正在驗證的行為；只檢查 mock 回傳值不代表真實整合成立。共用契約可
   用有可辨識名稱的參數化案例，重複設定可抽成隔離 fixture，同時保留各實作及
   邊界必要的真實路徑。允許有助理解的重複，避免為縮短行數建立複雜框架，
   或讓案例依賴執行順序與前一案例的可變狀態。
6. **完成前驗證偵錯能力**：回歸案例先確認能因原缺陷失敗，再驗證修正後通過。
   高風險或斷言效力有疑慮時，可用反例、隔離環境內可還原的故障注入或局部
   mutation testing 確認測試會拒絕錯誤行為，不需每次跑全套 mutation testing。
   記錄實際驗證範圍；單一測試漏抓不代表整套失效，全部通過也不證明沒有缺陷。
7. **精簡前核對保護能力**：比對輸入、執行路徑、契約與故障種類，在差異審查／
   完成回報指出保留的測試及涵蓋範圍；有獨立邊界風險就保留。弱斷言但需求仍
   必要時優先改寫。資料洩漏、執行身分、保存完整性、授權與程序清理的驗證不能
   因精簡而遺失。重複設定與多餘案例分別評估，不只憑名稱、行數、coverage
   重疊或一次故障注入決定刪除；沒有合理預期效益時不為減少行數而改寫。

## 更新文件

| 文件 | 維護責任 |
| --- | --- |
| [軟體需求規格](requirements.md) | 產品需求、驗收條件與契約／驗證入口；按責任分冊。 |
| [README](../README.md) | 使用者安裝、操作與結果解讀。 |
| [架構](../ARCHITECTURE.md) | 模組責任與跨層流程。 |
| [策略契約](strategy_contract.md) | 策略作者的 Python／YAML、訊號、訓練與 revision 要求。 |
| [執行產物](run_artifacts.md) | Workspace、身分、保存格式及歷史查詢入口。 |
| [ML 研究](ml_research.md)、[執行計畫](execution_plans.md) | 各自的輸入、驗證、保存及執行邊界。 |
| [績效產物](performance_artifacts.md)、[報告](reports.md) | 保存數值及觀察值的語意、報告呈現與交付。 |
| [統計分析](statistics_analysis.md) | 單一已保存 run/scope 的摘要、推論限制與衍生分析檔。 |
| [簡報編輯指南](talks/tradingdev-introduction/README.md) | 編輯者的內容與版型維護、預覽、打包及日常發布。 |
| 本指南 | 工具入口、負責範圍、操作方式與測試維護位置。 |
| [AGENTS.md](../AGENTS.md) | 唯一代理開發政策來源。 |

依 [文件政策](../AGENTS.md#政策與溝通) 判斷本次變更是否改變使用方式、對外語意、
資料保存／讀取、相容性或安全邊界。修正受影響的敘述；既有說明仍正確且足夠時，
不因實作或測試調整再追加段落。契約保留行為與限制，schema、catalog、常數與
正式 model 負責可機械取得的定義，不逐欄複製到 Markdown。

整理契約時先找主要維護來源，合併重複敘述，再提供按需入口。參照應包含「何時讀、
檔案與類別／函式或工具、可取得的資訊」，例如設定欄位查 `BacktestRunConfig`，
MCP 使用端則取得 `get_strategy_contract(section="configuration")`。讀者需要的
範例、重要語意及失敗處理仍保留；新增小文件不是精簡的必要步驟。

新增、改名或拆分契約時，同步檢查 [review_scope.py](../tooling/review_scope.py) 的責任選取
及 [test_review_scope.py](../tests/tooling/test_review_scope.py) 的證據涵蓋。
若測試直接讀取契約，須對照讀取端更新[測試輸入登錄](#執行離線測試)，核對移除的舊路徑
及實際讀取的新路徑。只更新讀取端時，刪除舊檔仍可能觸發測試，日後單改未登錄的新文件
卻可能只做文件檢查或沿用舊測試證據。
新文件會自動納入
審查，但未知章節保守保留，拆檔本身不代表減少上下文。量測應分開報告文件閱讀量、
審查輸入與產品 MCP；不把 bytes 當成 tokens。

PR 文件 reviewer 無法自行開啟參照。缺少正式定義時，代理自動補件前先依
[範圍審查與停止條件](#開發階段的程式碼審查)判斷是否繼續。
補件時依 finding 將原文[補到實際需要的批次](#規劃證據與補充來源)後重查，避免把 schema 重抄回文件。

交付文件、簡報或工具指引前，依[整體差異的計畫](#1-分階段提交並推送)選擇檢查。
文件檢查不執行文件中的命令或驗證外部網址，也不代替語意與操作審閱。

### SRS 維護與檢核

`scripts/check-docs.sh` 自動檢查 `docs/requirements.md` 與 `docs/requirements/`
中的需求。規則及審查責任唯一來源是 [requirements.py](../tooling/requirements.py)：
`check_requirements` 拒絕重複／格式錯誤的編號、缺少需求／驗收／契約／驗證欄位、
未從入口連到的章節，以及未登錄於 `DOCUMENT_SCOPES` 的需求文件。
同一份責任登錄直接供 reviewer 選取文件，不另維護第二份章節清單。

需求使用二級標題 `FR-EXEC-001 名稱` 或 `NFR-UI-001 名稱`，四個頂層清單欄位以
`**需求**：`、`**驗收**：`、`**契約**：`、`**驗證**：` 開始。
契約欄連到本機 Markdown 詳細契約。驗證欄至少連到一個 `tests/` 中的 `test_*.py`，
也可一併引用獨立執行的入口，如[瀏覽器檢查](../tests/browser/ml_report.py)。
沒有自動化證據時，驗證欄可改以 `人工驗收：` 開頭，說明操作、預期結果與限制。
檢查器核對這些格式與引用存在性，失敗會指出檔案、需求及原因；不匯入或執行測試，
不驗證測試函式、驗收文字的語意或覆蓋充分性。引用是查核入口，不是通過收據。
SRS 入口與章節都不存在時允許尚未引入 SRS 的版本；部分缺失或導航斷裂則失敗。

SRS 的結構與引用由文件檢查驗證；需求與契約的一致性納入既有候選審查，
操作及限制見[PR 檢查](#2-在-github-建立-pr交由審閱者檢查)。

### 簡報的編輯與輸出

[簡報入口](talks/tradingdev-introduction/README.md)提供編輯、預覽與發布操作。
命令列建置前需備妥 Node.js 22.17 以上與鎖定的 Marp 工具鏈。
手動初始化工具鏈時另需 npm，再執行：

```bash
./scripts/presentations.sh setup
```

`setup` 會下載 npm 套件；命令列 build／watch 預設及 check 使用已安裝工具鏈。
執行 `setup` 前必須已安裝 Node.js 與 npm——它只安裝
[package.json](../tooling/marp/package.json) 定義並由 lock 鎖定的 npm 工具鏈，
不會安裝 Node.js 或 npm 本身。若報錯提示
`Node.js is unavailable` 或 `Node.js and npm are required`，
請先安裝 Node.js 與 npm，而不是執行 `setup`。
依賴更新須同步 `tooling/marp/package-lock.json` 並重新初始化。

#### 在 VS Code 儲存時自動編譯

[VS Code Tasks](../.vscode/tasks.json) 提供 `slides: watch` 與 `slides: build`。
備妥 uv 與 Node.js 後，在可信任的工作區允許自動工作，或以 **Tasks: Run Task** 啟動。
兩個工作會先依 `uv.lock` 同步專案 Python 環境及全部 extras，再檢查 Marp 工具鏈；
缺少套件或安裝版本與 npm lock 不符時才執行安裝，已齊備時直接開始建置或監看。
工具鏈需要安裝或修復時另需 npm；首次使用或鎖定依賴更新後可能需要網路，不會自行更新 lock。
Node.js 及 Mermaid 所需的 Chrome／Chromium 仍須先安裝；依賴安裝失敗時不會開始編譯。

兩個工作共用安裝鎖，避免同時初始化 Marp。監看開始後，儲存來源只會重建 HTML；
變更依賴後須重新啟動工作。結束使用 **Tasks: Terminate Task**。
命令列需要相同行為時，執行
`uv run --locked --all-extras python -m tooling.presentations build --ensure-toolchain`，
或將 `build` 改為 `watch`。此選項只適用於 build／watch，
不修改 `TRADINGDEV_PRESENTATION_TOOLCHAIN` 指定的外部工具鏈；外部安裝須由其維護者修復。
品質檢查與打包入口維持不下載依賴。
詳細操作見[簡報入口](talks/tradingdev-introduction/README.md#編輯與預覽)。

#### 手動輸出與預覽

```bash
./scripts/presentations.sh build
./scripts/check-presentations.sh
uv run python -m http.server 8765 --bind 127.0.0.1 \
  --directory docs/talks/tradingdev-introduction
```

瀏覽 `http://127.0.0.1:8765/` 確認版面、頁碼、導覽與講者模式；結束伺服器按
`Ctrl+C`。Git 保存來源與資源；本機產生的 `index.html` 由 `.gitignore` 忽略。

簡報採整包離線交付，`assets/` 圖片及 `evidence/` 報告沿用相對路徑。
`scripts/check-presentations.sh` 另核對交付 HTML 的 `href`、`src`、`poster`、`xlink:href`
靜態引用與 HTML 片段；這些本機引用須指向交付範圍內的檔案，整包不接受符號連結。
報告內的 CSS、`srcset` 與 JavaScript 動態資源不在此連結檢查範圍，須另用瀏覽器驗證。
案例證據依 [presentation_bundle.py](../tooling/presentation_bundle.py) 的
`evidence_content_allowed` 登錄相對路徑角色與格式，新增、更新或刪除已登錄的報告、
資料、截圖、下載包及保存的 `strategy.py` 走簡報專項；保存的策略只供閱讀／下載，
檢查不匯入或執行它。分類同時檢查變更前後的 Git 內容與檔案模式，未知角色、
不符格式、可執行檔、符號連結或混合產品修改仍走原有保守分流。
格式辨識不證明報告數值、ZIP 內容或策略正確，案例語意、來源與完整性仍須另行審閱。
`scripts/presentations.sh package --output <新資料夾>` 檢查後建立資料夾及同名 ZIP，
不覆寫既存輸出。打包與檢查都從來源建置，無須先保存預覽 HTML。
`scripts/stage-presentations.sh` 使用已安裝的簡報工具編譯來源，以 Python 標準函式庫
驗證成品後，將 HTML、圖片與案例證據放入 `site-dist/tradingdev/`；成功後才替換舊發布內容。
直接執行時預設使用 `python3`，可用 `TRADINGDEV_CHECK_PYTHON` 指定 interpreter；
腳本不選擇 Python 版本，Cloudflare 的 Python 3.14 由下方建置變數固定。
Cloudflare 使用 `scripts/build-presentations-site.sh` 先安裝鎖定的 npm 工具與 Chromium，
再呼叫上述編譯及發布準備步驟，不安裝 TradingDev 的 Python 產品依賴。
打包、解壓與發布的使用方式見[簡報編輯指南](talks/tradingdev-introduction/README.md)。
專項檢查在臨時目錄產生與驗證完整交付，不依賴本機預覽檔，也不覆寫工作樹；缺少工具鏈會失敗。
可用 `TRADINGDEV_PRESENTATION_TOOLCHAIN` 指定另一套已初始化且 lock 相符的工具鏈。

含 Mermaid 圖表時，build／check 及相關工具測試另需本機 Chrome，或以
`TRADINGDEV_PRESENTATION_BROWSER` 指定 Chromium 執行檔；`setup` 安裝雲端 Chromium
套件，不安裝本機 Chrome。
[render-diagrams.mjs](../tooling/marp/render-diagrams.mjs) 使用鎖定的 Mermaid 與 Noto Sans TC
在獨立 headless 瀏覽器產生 SVG，圖表頁面不載入網路資源；完成或失敗後關閉瀏覽器，
本機 Python 入口的程序監督器負責逾時清理。Cloudflare staging 直接呼叫 Node，
沒有這層 Python 逾時監督。[build.mjs](../tooling/marp/build.mjs) 是本機與雲端共用的
編譯入口。SVG 與所需字型嵌入 HTML，觀看端不需要建置工具。
[presentation-url.mjs](../tooling/marp/presentation-url.mjs) 讀取簡報來源的網址設定，
以鎖定的 QR 套件產生 PNG 並嵌入 HTML，同步填入圖片及頁尾連結。
此步驟不呼叫外部圖片服務，也不需要瀏覽器；設定與編輯方式見
[封面網址與 QR code](talks/tradingdev-introduction/README.md#封面網址與-qr-code)。
替代工具鏈的套件宣告、lock 及渲染腳本都須與受查 snapshot 相符。
瀏覽器版本仍可能影響 SVG 版面；須以瀏覽器確認本機與分支預覽的圖表。本機使用已安裝
的 Chrome 或明示執行檔；渲染器在 `WORKERS_CI=1` 的建置環境選用鎖定的 Linux x64
Chromium 套件與內附函式庫，在獨立臨時目錄解壓並於正常關閉後清理；
若無法確認瀏覽器關閉，會回報錯誤並保留該目錄。雲端使用該套件的
serverless 啟動參數，包含停用瀏覽器 sandbox；僅在隔離的建置環境渲染 repository 來源，
渲染時封鎖外部網路請求，不將此流程宣稱為執行任意來源的安全隔離。
圖表編輯方式與支援範圍見[簡報編輯指南](talks/tradingdev-introduction/README.md#頁面版型與撰寫方式)。

### 簡報網站發布設定

本節供維護簡報發布環境的管理者使用。日常編輯、檢查與發布確認見
[簡報編輯指南](talks/tradingdev-introduction/README.md#檢查與發布)。
變更網站設定前先確認使用的發布服務與網域責任；一般內容修改不需要重新設定網站。

#### Cloudflare 自動發布

Cloudflare Workers Builds 可連接本 repository，在 `main` 更新時從 `slides.md`、`theme.css`
與 Mermaid 建置 `index.html`，再將 HTML、`assets/` 與 `evidence/` 一起發布。
Git 不保存產生的簡報 HTML；雲端只安裝簡報專用的 npm 工具與瀏覽器，
成品驗證使用 Python 3.14 標準函式庫，不安裝 TradingDev 產品依賴或執行產品測試。

在 Cloudflare 的 **Workers & Pages → Create application → GitHub** 選擇本
repository；GitHub 授權範圍只選需要發布的 repository。設定如下：

| 欄位 | 設定 |
| --- | --- |
| Worker name | 與根目錄 [wrangler.jsonc](../wrangler.jsonc) 的 `name` 相同。 |
| Production branch | `main`。 |
| Root directory | repository 根目錄。 |
| Build command | 下方的安裝與編譯指令。 |
| Deploy command | `npx wrangler deploy`。 |
| Preview command（非正式分支） | 啟用分支預覽時使用 `npx wrangler preview`。 |

Build command：

```bash
bash scripts/build-presentations-site.sh
```

在 **Settings → Build → Build Variables and Secrets** 加入
`SKIP_DEPENDENCY_INSTALL=1`、`NODE_VERSION=24.22.1` 與 `PYTHON_VERSION=3.14.8`。
Workers Builds 自動提供 `WORKERS_CI=1`，供渲染器選擇雲端瀏覽器；
此變數由平台注入，建置腳本與 `wrangler.jsonc` 不設定它。
停用自動安裝後，由建置腳本只安裝簡報依賴。部署仍會使用 Wrangler；
Workers Builds 可自動建立部署 token，不需將 token 放進 repository。
`site-dist/tradingdev/` 是忽略的發布產物，每次重新建立，只包含簡報 HTML、圖片與明列的
案例證據；不會將整個 `docs/` 或一般使用者 workspace 發布。
`wrangler.jsonc` 的 `build.command` 呼叫 `scripts/stage-presentations.sh`，
使用已安裝的工具重新編譯及驗證成品；直接執行 Wrangler 前須先準備簡報工具與瀏覽器。
Workers Builds 的 Build command 由 Cloudflare 獨立保存；請將 **Production** 與
**Preview base** 同步設定為上述安裝與編譯腳本。
既有分支預覽保留各自的設定，不會因修改 Preview base 自動同步；亦須進入該預覽的
**Settings** 更新建置命令、建置變數與監看路徑，再重試建置。

分支預覽使用 `wrangler.jsonc` 的 `previews` 區塊；即使沒有獨立設定，也須保留空物件。
靜態資源仍使用頂層 `assets`，正式網域的 `routes` 不放入 `previews`。
在建置記錄確認分支與 commit，成功後開啟產生的預覽網址並加上 `/tradingdev/` 查看簡報。
分支預覽與 `main` 正式部署是兩次獨立建置，須分別核對結果；本機簡報檢查不代表雲端部署成功。

在 **Settings → Builds** 的 **Production** 與 **Preview base** 分頁，分別設定
**Build watch paths**：從 **Include paths** 移除預設的 `*`，加入以下路徑，
並讓 **Exclude paths** 保持空白。

- `docs/talks/tradingdev-introduction/slides.md`
- `docs/talks/tradingdev-introduction/theme.css`
- `tooling/marp/**`
- `tooling/presentation_bundle.py`
- `tooling/presentation_html.py`
- `tooling/presentation_errors.py`
- `scripts/build-presentations-site.sh`
- `docs/talks/tradingdev-introduction/assets/**`
- `docs/talks/tradingdev-introduction/evidence/**`
- `scripts/stage-presentations.sh`
- `wrangler.jsonc`

這項設定由 Cloudflare 保存，用來略過一般程式、測試與文件更新，不寫在 `wrangler.jsonc`。
`slides.md`、`theme.css` 或編譯工具的提交會觸發發布；產生的 HTML 不作為監看輸入。
Cloudflare 對零檔案變更、至少 3,000 個檔案變更或至少 20 個 commits 的推送會略過
路徑篩選，因此這些事件仍可能觸發建置。核對略過行為時，使用一般的小型文件提交，
不要用空提交作為不應建置的測試。

若建置設定顯示 Git 帳戶中斷連線，按 Git repository 旁的 **Manage**，在 GitHub
完成必要的重新驗證，確認 Cloudflare 應用程式仍可存取本 repository，再回到
Cloudflare 重新整理設定頁。確認連線警告消失、Production branch 為 `main`，
且 **Disable builds** 關閉。下一次主線更新後，核對建置記錄的 commit 與部署結果；
手動重試建置成功不代表 GitHub 自動觸發已驗證。

##### 共用網域與專案路徑

`slides.klwang.tw` 是多個專案共用的簡報網域。Custom Domain 綁定獨立的
`klwang-slides` 入口 Worker，由管理者在 Cloudflare 維護；本 repository
只部署 `klwang-slides-tradingdev`，不接管整個網域。

根目錄的 `wrangler.jsonc` 宣告本專案的兩條 Route：

- `slides.klwang.tw/tradingdev`：不帶尾端斜線的入口。
- `slides.klwang.tw/tradingdev/*`：簡報及其子路徑。

Route 優先於共用入口的 Custom Domain；路由保留原始路徑，因此發布檔案仍放在
`site-dist/tradingdev/index.html`。不要改成 `slides.klwang.tw/*` 或將整個
Custom Domain 綁回本專案，也不要使用會涵蓋 `/tradingdev-other` 的
`/tradingdev*`。不帶尾端斜線且附有 query 的網址由共用入口補上斜線後轉址。

首次設定時，管理者先在 **Workers & Pages → klwang-slides → Domains →
Add domain** 選擇 `klwang.tw`，在 Subdomain 填入 `slides`，啟用於 Production。
網域須屬於同一 Cloudflare 帳號的有效 zone，Cloudflare 負責 DNS 與 HTTPS。
TradingDev 的部署權限須包含該 zone 的
Workers Routes 編輯權限；部署後在本專案 Worker 的 **Domains** 核對兩條 Route。
沿用舊設定時，先建立上述 Route，再將 Custom Domain 移到共用入口，以保留簡報入口。

新增其他專案時，使用獨立 Worker 與不同的路徑前綴，各自連接自己的 repository；
不覆寫本專案 Worker，也不移動共用 Custom Domain。共用入口的根路徑 `/` 回應
HTTP 302，轉址目標（`Location`）為 `https://www.klwang.tw/talks/`；該入口由管理者
另外維護，不隨 TradingDev 發布更新。

簡報位址為 [https://slides.klwang.tw/tradingdev/](https://slides.klwang.tw/tradingdev/)。只有部署成功才會更新網站；
repository 中的設定檔不代表已連接 Cloudflare 或發布。

## MAE 研究原型

[research/mae_analysis.py](../research/mae_analysis.py) 是獨立的最大不利變動研究原型，
不屬於正式 Dashboard。先準備 `data/processed/btcusdt_1m_2024_2025.parquet`，
包含可轉換為 UTC 的 `timestamp` 與數值 `high`、`low`、`close`：

```bash
uv sync --locked --extra dashboard
uv run --locked --extra dashboard streamlit run research/mae_analysis.py
```

開啟終端機顯示的網址；結束按 `Ctrl+C`。此入口不下載行情。
日期範圍包含起訖日的 UTC 全日，以結束日次日 00:00 為排他上界。
分析只保留所選期間內具完整未來持倉視窗的進場點；資料不足時顯示警告，
不產生分位數或停損觸發率。可擴大日期範圍或縮短持倉視窗後重新分析。

## 研究成果工程回饋

需要把策略案例中的共通邏輯、檢查或方法整合回專案時，使用
[research-feedback skill](../.agents/skills/research-feedback/SKILL.md)。它提供來源固定、
共用價值判斷、元件整合、使用端探索與驗證的工作流程；Git、審查及授權政策仍由
[AGENTS.md](../AGENTS.md) 管理。單純建立策略或查看回測不需要此 skill。

在能存取 repository 與來源 workspace 的開發助手中呼叫 `$research-feedback`；
若客戶端未發現 repository skills，明確要求讀取上述 `SKILL.md` 再執行。
只有 MCP 工具存取權的客戶端無法藉此修改 server 程式，也不假設客戶端能讀 server
本機路徑。提供實際可讀取的來源，例如：

> 使用 $research-feedback，讀取 `/absolute/workspace-a` 的策略與指定版本，及
> `/absolute/workspace-b` 的另一個策略與指定版本。這些來源允許用於共用元件開發；
> 僅分享抽取後的邏輯與去識別化合成測資，保留私人策略、行情與原始報告。
> 請判斷是否有值得重用的機制，若有則在本專案完成整合、使用入口與驗證。

先提供策略 ID、選定 revision（或明示採目前版本）、實際授權範圍，以及相關 run／
筆記（若有）；不必為了使用 skill 重跑研究。只有評估需求時可以明示「唯讀分析，
不修改」。已有授權不重複確認，
缺少來源或可共用範圍時補齊後才處理相依工作。若沒有合適的抽取候選，回報理由與
證據即可，不為交付而新增元件。

原 workspace 的 revision、設定、驗證證據、結果與筆記保持唯讀。要驗證新的使用方式，
在隔離工作區建立新策略版本；匯入的共用程式不受舊 revision 雜湊完整凍結，須記錄
實作版本並驗證受影響使用端。需要使用者續查的驗收成果須保留，不能當測試暫存清理。

這是由人啟動、開發助手執行的流程，不會在每次策略保存時自動運行，也不會自行
掃描其他 workspace、分享私人研究或發布更新。效果以實際抽取、使用端採用及驗證
證據判斷；合成案例只能驗證流程，不能證明真實多人研究的改善成效。

## 選擇性 LLM 測試

此工具驗證模型透過真實 MCP 完成策略研究互動及成果交付。修改模型可見的指引、
工具 schema／回覆契約、策略生成修復或模型整合層時，依
[執行時機](../AGENTS.md#執行時機) 選擇受影響情境。
測試入口為 [scripts/check-llm.sh](../scripts/check-llm.sh)，另有
[scripts/check-llm-codebuddy.sh](../scripts/check-llm-codebuddy.sh) 與
[scripts/check-llm-gemini.sh](../scripts/check-llm-gemini.sh)，情境與驗證程式位於
[tests/e2e/](../tests/e2e/)，provider 選項定義於 [tests/llm_plugin.py](../tests/llm_plugin.py)。

```bash
./scripts/check-llm.sh codex --llm-timeout 1800
./scripts/check-llm.sh local --llm-model qwen3.8:27b --llm-timeout 1800
./scripts/check-llm-codebuddy.sh
GEMINI_API_KEY=... ./scripts/check-llm-gemini.sh --llm-model gemini-3.5-flash-lite --llm-timeout 1800
```

`check-llm.sh` 的第一個參數固定選擇 `codex` 或 `local`。pytest 展開 `@檔案` 後，
若 `--llm-provider` 與入口選擇不符，腳本會在環境探測與模型呼叫前拒絕執行。
Codex 需要已登入的 CLI 與所選模型存取權；Local 需要已啟動且支援工具呼叫的本機
服務，預設 `http://localhost:11434/v1`，以 `--llm-base-url` 指定其他 loopback 位址。

Gemini 執行時以 `--llm-model` 指定模型。省略時讀取 `TRADINGDEV_GEMINI_MODEL`。
預設連線至 `https://generativelanguage.googleapis.com/v1beta`。
以 `--gemini-base-url` 改用其他可信端點時，URL 不可含帳密、查詢字串或 fragment。
腳本與 pytest 情境使用 HTTPS 時請設定 `GEMINI_API_KEY`。直接呼叫
`run_gemini_model` 可用 `api_key` 覆寫環境值。去除首尾空白後金鑰只能含無空格的可見 ASCII 字元。
測試會把金鑰放入請求標頭送往指定的 HTTPS 端點，並沿用環境中的代理與憑證設定。
Google AI Pro 等帳號登入訂閱不提供此金鑰，須另於 Google AI Studio 建立；可用模型名稱依金鑰帳戶而定。
HTTP 僅供本機 loopback 測試，會略過環境代理與繼承的金鑰，直接呼叫測試端
`run_gemini_model` 時也不可傳入 `api_key`。端點與金鑰格式見
[tooling/environment.py](../tooling/environment.py) 的 `gemini_service_url` 與 `validate_gemini_api_key`。

Local 與 Gemini 共用 [run_direct_mcp_model](../tests/e2e/llm_client.py)。
請以啟用斷言的 Python 執行測試。兩者在探索模型工具前拒絕空白初始化指引，
Local 依賴 `assert`（`-O` 可移除），Gemini 明確拋錯。fixture 初始化時可能已呼叫 `tools/list`。
模型工具宣告只含名稱、說明及輸入 schema。兩者直接呼叫 `client.session.call_tool`，
以 `compact_tool_result` 整理送回模型的 MCP 回覆，保留 `isError` 等外層資訊。
Local 每次請求都會重送累積的 `messages`，可能包含推理內容、使用者回覆和序列化的工具結果。
測試觀察回呼另行解碼。鎖定版 SDK 會先驗證未標記 MCP 錯誤且有已知 `outputSchema` 的工具結果，
結構化內容缺失或不合規時可在通知前失敗。工具未快取時 SDK 只再查一頁，仍未找到或未宣告 schema 就略過這層驗證。
要同時要求工具已宣告輸出契約並核對結構化回覆，請用
[`MCPClient.call`](../tests/integration/mcp_harness.py)。它會確認 MCP 回覆未標記錯誤且有結構化內容，
並依 `tools/list` 的 `outputSchema` 驗證。應用操作是否成功仍須依各工具的回覆契約判斷。若需確認評估序列的欄位或模型無法取得定義，依
[逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)的診斷步驟查證。
Gemini 端點會收到初始化指引、選用工具的宣告和累積對話，包含提示詞、模擬使用者回覆、
模型回傳的完整 content（含思考片段與簽章）及工具結果。評估外送內容與請求大小時，
請核對 [run_gemini_model](../tests/e2e/gemini_client.py) 實際保存的歷史。
[compact_tool_result](../tests/e2e/llm_client.py) 僅可能移除全然重複的文字副本，
保留額外內容與中繼資料。Gemini 先把模型提供的原始參數送往 MCP。
HTTPS 模式在回呼的可見文字、工具參數與結果的字串（含字典鍵）中替換本次金鑰原文，
不涵蓋工具名稱，也不保證辨識其他編碼。loopback HTTP 不做此替換。重送的歷史仍可能含金鑰或短效下載連結。

[gemini_json_schema](../tests/e2e/gemini_client.py) 轉換後的 `parametersJsonSchema`
可能放寬遞迴參照或互斥選項、省略 `propertyNames`，也可能將嚴格的數值界限改成含端點，
把嚴格條件寫在說明中。模型依宣告提出的參數遭拒時，請回到 MCP `tools/list`
核對原始 `inputSchema`。
Gemini 轉接器在派送前檢查整批格式與工具允許清單。
任一筆格式錯誤（例如 `args: null`）或要求未允許的工具，整批都不會送往 MCP。
要核對參數與呼叫 ID 的格式，請查閱 [`run_gemini_model`](../tests/e2e/gemini_client.py)。
通過格式檢查後逐筆派送。輪到缺必填欄位的呼叫時，仍將參數物件交由 MCP 驗證。
同批其他呼叫可能產生副作用。整批完成後才會把結果送回模型供修正。
中途逾時、傳輸或回呼失敗，都可能讓後續呼叫未送出，模型也收不到該批結果。

Local 的 HTTP 錯誤本文節錄、Gemini 遮蔽金鑰後的 JSON 錯誤本文摘要及兩者的短文字進度
都經過 [`_short_text`](../tests/e2e/llm_client.py)，截短前會遮蔽符合樣式的 HTTP(S) 網址。
標點可能使比對提早結束。回呼與對話歷史仍可含原始連結。
Local 在驗證模型回覆失敗時，即使還沒執行回呼，也可能顯示完整的選項、訊息或工具呼叫。
Local 的 HTTP 狀態錯誤仍含原始錯誤文字，可能露出網址。
分享前請檢查這些診斷、原例外鏈、請求與回應物件及回呼例外的附註。

Gemini 在送出請求和清理連線時抑制程序共用的 `httpx`、`httpcore` 日誌。
並行測試可能缺少診斷，最後一個重疊區段結束後才復原。
[`_suppress_http_dependency_logs`](../tests/e2e/gemini_client.py) 在首個區段停用當時已有的相關
logger，並過濾當時的 root handlers。分享前也要檢查後來新設的 handler，
以及可能收到新子 logger 訊息的既有非 root handler。
分享測試進度與錯誤輸出前，請檢查回覆節錄、工具診斷、`httpx` 的 HTTP 狀態錯誤
訊息全文（含重新導向行）與關閉用戶端的錯誤。後兩者的原始錯誤訊息只替換 Gemini
金鑰，可能仍含有效的重新導向網址。本文摘要的處理見 [`_error_body_summary`](../tests/e2e/gemini_client.py)。
分享 Gemini 例外物件前，另查 HTTP 狀態錯誤所附的請求與回應、傳送錯誤的
`request`，並檢查狀態錯誤、傳送失敗及逾時包裝隱藏的 `__context__`。這些物件可能保留 HTTPS 請求的
`x-goog-api-key` 標頭和完整對話。遮蔽輸出不會刪掉送往端點的連結。
請使用可信的測試主機、端點與代理，不在情境放入私密資料，分享日誌前先檢查內容。
[`MCPWorkspace.connect`](../tests/integration/mcp_harness.py) 從繼承環境移除
`GEMINI_API_KEY`，再併入 `environment()` 的測試設定交給 stdio SDK。
鎖定版 SDK 合併的預設環境也不含此鍵。測試啟動 Codex、CodeBuddy 與策略容器的 Docker CLI
時也會移除此繼承值。這只限制啟動環境，無法保證程序不會從其他來源取得金鑰。
HTTP MCP 測試伺服器與 pytest 在同一程序內，共用環境。

Gemini 遇到 HTTP 429 時，每秒、每分鐘限流及無法分類的回應都可能重試。
測試端優先採用服務提供的等待提示，缺少可用提示時採有上限的指數退避，
只在同一情境期限內重送當前模型請求，不重播已完成的 MCP 呼叫。
排查 [`run_gemini_model`](../tests/e2e/gemini_client.py) 時，先區分以下情況。

- 非串流 `send` 在判斷 429 前讀完本文。未預載的回應正常讀完即關閉串流。
  讀取失敗時也會嘗試 `response.aclose()`，關閉錯誤可能取代讀取逾時。
  以 `send` 最後傳出的例外判讀，HTTPX 逾時進入情境逾時診斷，
  其他 `httpx.HTTPError` 包裝為 `RequestError`，其餘例外可能直接傳出。
  退避前的 `response.aclose()` 在傳送錯誤包裝之外，不會重關已關閉的串流。
  分享前仍須檢查原始訊息。用戶端 `AsyncClient.aclose()` 另有清理期限。
- 收到完整 429 且仍有重試次數時，若算出的等待時間不小於剩餘時間，請查 `rate-limit retry skipped`。
  此時及重試次數用盡時會回報 429。已進入退避後才耗盡情境期限則查逾時診斷。
- 免費層多回合情境可能耗盡每日配額。核對同檔 `_rate_limit_retry_delay` 與
  `_is_non_retryable_quota`。結構化判斷只讀 `@type` 以 `QuotaFailure` 結尾的明細中的
  `violations` 清單。配額 ID 或 metric 含 `perday` 或 `per_day`（不分大小寫）、
  配額解析為非正數或違規描述含可辨識的 `limit: 0`，即使有等待提示也停止重試。
  只有頂層訊息的 `limit: 0` 可依前文及同一配額的正額明細排除誤判，後置的其他名稱可能漏判。
- `_reports_daily_exhaustion` 從訊息或違規描述辨識出明示的每日配額耗盡時，即使有短期限流也停止重試。
  這項判定略過可辨識的條件句。`_is_non_retryable_quota` 另有 `per day` 後備判斷。
  這項後備判斷對違規描述只看該筆有無可辨識的秒或分鐘限流，對頂層訊息則合看各筆。缺少這類依據時，
  條件句仍可能觸發停止。服務措辭也可能導致額度耗盡時仍重試。

CodeBuddy 測試需要 POSIX 程序群組及已登入的 CodeBuddy Code CLI
（`codebuddy /login`，國際版 `.ai` 帳號）。若找不到 CLI，請核對 `codebuddy --version`，
或用 `TRADINGDEV_CODEBUDDY_BIN` 指定 CodeBuddy Code 執行檔。搜尋順序見
[`resolve_codebuddy_binary`](../tooling/environment.py)。
多回合測試在回呼提供下一則訊息時，需要 asyncio 的 stdout transport 支援暫停與恢復讀取，並能取得底層非阻塞管線。
缺少這些能力時請從 `_drain_between_turns` 排查。
`check-llm-codebuddy.sh` 已固定 `codebuddy` provider，不要再傳 `codebuddy` 位置參數，
也不要用 `--llm-provider`（含 `--llm-provider=...`）覆寫；兩種寫法都會以結束碼 2 拒絕。
pytest 的 `@檔案` 參數會在解析時展開，因此 provider 在展開後、環境確認與模型呼叫前
再次核對；response file 可以帶其他 pytest 選項，但不能把 provider 改成其他值。
直接使用 pytest 並指定 `--llm-provider codebuddy` 時，provider 選項同樣會在呼叫模型前
拒絕未接通的參數化情境；`--collect-only`、`--setup-plan` 等純資訊模式仍可列出這些
情境，不會執行模型。腳本預設 model `default-model`、timeout 1800 秒，並選取
`test_natural_request_recovers_saved_report_version`。`CODEBUDDY_MODEL`、
`CODEBUDDY_TIMEOUT`、`CODEBUDDY_SELECTION` 或後傳的選項可覆寫預設，例如：

```bash
./scripts/check-llm-codebuddy.sh --llm-model default-model \
  -k "novice_missing_input_asks_before_work and strategy_idea" --llm-timeout 1800
```

可執行的情境與參數組合見 [CODEBUDDY_SCENARIOS](../tooling/llm_check.py) 和同檔的 `unsupported_codebuddy_selection`。
混選尚未接通的參數組合也會在使用模型前失敗。直接啟動 pytest 時若省略
`--llm-model`，會讀取 `TRADINGDEV_CODEBUDDY_MODEL`，預設為 `default-model`。
它不支援 `--llm-temperature` 與 `--llm-reasoning-effort`。
工具不下載模型、不自動切換 provider；所選能力不可用會失敗。

Codex、Local、CodeBuddy 入口由 [tooling/llm_check.py](../tooling/llm_check.py) 啟動，
Gemini 入口由 [tooling/gemini_llm_check.py](../tooling/gemini_llm_check.py) 啟動。
兩者保留情境選擇與 pytest 選項，維持循序執行及即時進度輸出。
腳本拒絕透過命令列或 `PYTEST_ADDOPTS` 啟用 xdist 平行或監看重跑，
避免 worker 略過主程序的環境確認。離線套件的平行設定不套用到此入口。
Gemini 腳本固定 provider，請移除命令列與 `PYTEST_ADDOPTS` 中改選其他 provider 的設定。
為避免 traceback 顯示金鑰，Gemini 也拒絕從這兩處啟用 `-l`／`--showlocals`。
直接執行 pytest 並選擇 `--llm-provider gemini` 時仍有循序執行與 traceback 限制，
包括 `--collect-only`。可用 `-n 0` 停用平行執行。
直接使用 pytest 不執行腳本的策略容器與 API 前置檢查。

腳本在選定執行情境後、建立測試工作區前檢查策略容器前置條件，
再確認 Codex CLI 登入狀態、CodeBuddy CLI 登入探測、Local 服務連線，
或 Gemini 端點與 HTTPS 金鑰格式。help、列出情境／fixtures、
`--setup-plan` 等純資訊模式與沒有選到情境時不檢查服務；`--setup-only` 會執行
fixtures，仍須確認環境。Local 與 Gemini 前置確認不呼叫模型；它們不證明 API、
所選模型、工具呼叫或上下文容量可用，這些能力仍由真實情境驗證。

Codex 產品流程的預設參考配置為 `gpt-6.1-sol` 與 `high`。解析順序為 `--llm-model`／
`--llm-reasoning-effort`、專用環境變數 `TRADINGDEV_LLM_MODEL`／
`TRADINGDEV_LLM_REASONING_EFFORT`、固定基準；不沿用宿主或文件審查的模型設定。
啟動模型回合前核對及記錄實際模型與推理強度，所選能力不可用或不符即失敗。
推理強度的可接受值由 [provider 選項](../tests/llm_plugin.py) 的
`CODEX_REASONING_EFFORTS` 定義；不支援會自動委派的 Ultra。
這些情境驗證單一客戶端透過 MCP 操作，不允許子代理或其他原生工具代做，
也不修改使用者的全域 Codex 設定。

CodeBuddy 入口在選定情境後，以隔離 workspace 使用該次選定的模型執行一次最小
回覆探測確認登入。這個探測會呼叫一次模型，不使用其他情境的額度設定。
探測在共用上限內擷取 stdout、stderr，從兩者判讀登入錯誤，不轉印原文。
須正常結束且 stdout 有獨立的 `OK` 行。只有回報未登入時才提示重新登入。
其他非零狀態或未取得預期回覆會指出所選模型與 CLI 狀態，
不誤報為未登入。單純輸出超限且清理已核實時，會移除探測工作區並回報前置檢查失敗。
若擷取端記錄讀取錯誤，即使程序與讀取執行緒已停止，也會回報 `ProcessCleanupError`。
遇到此類例外會保留探測工作區，入口以狀態碼 86 結束，
依[清理診斷](#檢查失敗與程序清理)核對 stderr 的結構化紀錄。兩種情況都不會進入所選情境。
登入探測與正式情境都會移除 WorkBuddy 的環境覆蓋、`GEMINI_API_KEY`、
`CODEBUDDY_BASE_URL` 與 `CODEBUDDY_API_KEY`，讓 CLI 使用自己的登入狀態。
其他宿主環境與本機登入憑證仍可能由 CLI 讀取。完整清單見
[DESKTOP_OVERRIDE_KEYS](../tooling/environment.py)。

Codex、Local、Gemini 和 CodeBuddy 共用 [LIFECYCLE_TOOLS](../tests/e2e/codex_harness.py)
作為預設清單，含選讀案例的 `get_execution_plan_cases`。情境指定 `tool_names` 時取代預設清單。
Local 和 Gemini 在準備宣告時各查一次 `list_tools()`，用清單篩選該頁提供給模型的工具。
目前伺服器一次列出所有工具。stdio fixture 逐頁收集輸出契約，缺少 `outputSchema`
會在交付連線前斷言失敗。HTTP fixture 只查第一頁，略過未宣告的契約。
兩者都不會自動補齊模型宣告。`MCPClient.call` 派送後才核對 fixture 的契約，
遇到缺少契約的斷言時請先查操作是否已生效。
Codex 先以 [`_mcp_config`](../tests/e2e/codex_harness.py) 設定 `enabled_tools`，
[CodexAppServer.dispatch](../tests/e2e/codex_app_server.py) 再於工具開始與完成事件核對清單，
依呼叫 ID 計數。`failed` 事件須無 CLI 層 `error`，且 `result` 物件內的
`content` 或 `structuredContent` 至少一項有非空內容，否則會在通知前中止。
看見 `completed` 日誌不保證已通知 `on_tool_call` 或應用操作成功。
`completed_mcp_calls` 只保留狀態為 `completed` 或 `failed` 且 `result` 為物件的完成事件。
遭拒或未完成的嘗試可能不在回呼內。收到通知後回合仍可能失敗或逾時，無法進入模擬使用者回呼。
判讀交付時依 [`_final_turn_text`](../tests/e2e/codex_harness.py) 取最後一則已完成的助理訊息，
須標為最終回答或未指定階段。若該回合有已完成的工具呼叫，訊息須在最後一次呼叫之後。
無工具回合也可交付，進度與部分答案不算交付。
末回合無須回覆時，Codex 直接返回，不再排空事件。清理時等待 CLI 退出，未要求退出碼為零。

下列回合間檢查與退出碼規則適用於 CodeBuddy。它使用隔離 MCP 設定，停用對話保存並明確附加 MCP 初始化指引。
工具與次數限制由測試端在 CLI 呼叫後核對，無法阻止該次呼叫的副作用。
[run_codebuddy](../tests/e2e/codebuddy_harness.py) 的 `read_events` 略過無法解析的完整 JSON 行
與非物件值，不會將它們寫入事件檔。整次對話共用 stdout 位元組與已解析事件數上限，
單行過長也可能使讀取失敗。CLI 回報成功後，`codebuddy_calls` 只就已解析的事件
檢查同一回合內的工具與配對。呼叫與結果的 ID 都須是非空白字串，在該回合各自不可重複。
委派的 MCP `params` 省略時視為空物件，明示 `null` 會失敗。每筆結果都要能配對呼叫，
包括探索結果。MCP 呼叫必須有結果，探索工具可沒有結果，也不列入 MCP 清單或觀察回呼。
通過檢查及次數限制後，測試端才逐筆通知觀察回呼，並在交付回合前再檢查期限。
回呼拋錯或隨後逾時時，觀察者可能已收到部分或全部通知，模擬使用者仍收不到該回合。
缺少通知也無法證明工具未執行。

只有回呼傳回有效的下一則訊息且仍可繼續時，CodeBuddy 測試端才在送出前檢查已緩衝
及管線中當時可讀的事件。回合間和末回合後的 `_has_tool_activity` 只辨認已解析事件
`message.content` 陣列中的 `tool_use` 或 `tool_result`，包含探索工具及單獨結果。
殘行可在回合間補齊，若管線暫無可讀資料時仍有殘行，則拒送回覆。
此時若讀到 EOF 或讀取失敗，即使先前的事件已寫入日誌，也可能先回報提早退出或讀取錯誤。
請核對同檔的 `_drain_between_turns`。回呼返回後仍可能在檢查佇列前回報
`user reply after turn N` 逾時。稽核逾時或取消會阻止送出下一則訊息，進入清理，
本身不標記保留目錄。回呼可能已執行操作，獨立的輸入輸出管線無法證明跨管線的絕對時序。
末回合後，僅在讀取結束且對話、清理與讀取均無既有錯誤時，
才檢查佇列中剩餘的已解析事件有無工具活動。此檢查不會將事件補寫到日誌。
收尾時記錄到的 stdout 讀取錯誤會使成功回合的情境失敗。
若已有對話錯誤且無優先的清理錯誤，請查對話錯誤的附註。

CodeBuddy CLI 通常須以狀態 0 結束。成功回合後若 CLI 超過正常退出期限，
測試端確認其仍存活並成功送出停止訊號，且結果為相應的 SIGTERM 或 SIGKILL，
才可接受該終止狀態。正的非零退出碼與其他訊號都會失敗。
若後代仍持有 stdout，`process.wait()` 可能逾時。[`_wait_for_leader_exit`](../tests/e2e/codebuddy_harness.py) 會採用已記錄的
CLI 退出碼（若有），請另查 stdout 讀取工作的收尾。
CodeBuddy 的對話期限從 CLI 啟動後計算，登入探測與結束等待另有期限。
同步回呼可能阻塞，測試端須等控制權交回才能判定逾時。對話期限無法限制整次檢查耗時。

程序防護會嘗試停止已辨識的 CLI 和子程序。僅缺少群組身分時，仍可追蹤可見後代。
無權讀取個別程序時可能漏列，程序脫離與觀察時機也會影響追蹤。
若程序群組 ID 被重用，清理時可能把無關程序列為候選並終止它。
CodeBuddy 首次等待 stdin 關閉逾時就會使情境失敗。清理階段會另等一次，
若這次仍逾時就標記保留工作區，即使中止本機管線後才確認關閉也會保留。
清理時的關閉確認遭取消也會加上保留標記。排查時請對照
[`run_codebuddy` 與 `_settle_stdin_close`](../tests/e2e/codebuddy_harness.py)。
無法核實主程序身分、後代或群組掃描整體失敗，都可能使檢查失敗並保留工作區。
最後等待 CLI 或 stdout 讀取工作時逾時或遭中斷，也可能加上保留標記。
即使隨後取消讀取、關閉管線並確認停止，標記仍可保留。
程序檢查或終止發生的 `ProcessCleanupError` 可優先於對話錯誤，
先前的回呼錯誤可在例外鏈找到。也請從主錯誤的附註與原因鏈查找後續讀取或等待失敗，
核對保留位置，確認相關程序停止後再清理。

CodeBuddy 正式情境捨棄 CLI 的 stderr。進度和失敗訊息仍可能包含工具名稱、參數或回覆節錄。
工具進度中的結果摘要略去自由文字，參數則為可能截短的 JSON，未遮蔽網址。
CodeBuddy 工具回呼提供未節錄、未遮蔽網址的解碼值，模擬使用者收到的回合文字也未遮蔽。
回呼不保證取得原始 CLI 事件或全部內容區塊。`on_tool_call` 與回合證據共用
`ToolCall` 物件，要遮蔽或改寫內容時請先深拷貝。
`TRADINGDEV_CODEBUDDY_EVENTS` 去除首尾空白後仍有內容時，測試程式會把已解析且收錄的事件
寫到本次工作區的 `codebuddy_events.jsonl`，該變數不接受自訂路徑。
若因殘行收到 `Incomplete CodeBuddy event between turns`，該片段不會寫入事件檔。
排查時請看終端錯誤，事件檔沒有記錄不代表 CLI 沒有輸出。事件未經遮蔽，可能含可用的
短效下載連結。事件檔隨工作區清理或保留，請勿直接分享。

此處指定的是受測模型。驗證某個模型的相容性時，明確指定該模型及其支援的推理設定；
其他模型的結果不能代替。此測試不執行程式碼審查或 PR 文件一致性審查。

以 `-k` 選取相關情境。Codex、Local 與 Gemini 預設選取
[`_SCENARIOS`](../tooling/llm_check.py) 的全部 `live_llm` 情境，CodeBuddy 腳本預設只選取 `test_natural_request_recovers_saved_report_version`。
各腳本預設在首次失敗時停止（`-x`），核對結果時以實際執行的情境為準。
可先用 `--collect-only` 列出情境，不呼叫模型。Gemini 在這類純資訊模式可省略模型和金鑰，
一般執行即使 `-k` 最後未選到情境，仍會先驗證模型設定。

```bash
./scripts/check-llm.sh codex --collect-only -q
./scripts/check-llm-gemini.sh --collect-only -q
./scripts/check-llm.sh codex -k novice --llm-timeout 1800
```

依變更責任選擇與維護測試；下表只索引正式檢查的適用範圍與原始碼入口，
不記錄單次執行的驗證結果：

| 責任範圍 | 測試入口 |
| --- | --- |
| 策略生成、修復與既有結果查詢 | [test_llm_workflows.py](../tests/e2e/test_llm_workflows.py) |
| 自然需求、必要資訊追問與工具探索 | [test_llm_novice_intake.py](../tests/e2e/test_llm_novice_intake.py)、[test_llm_discovery.py](../tests/e2e/test_llm_discovery.py) |
| 執行計畫、使用者決策、訓練、已保存結果查詢與生成策略隔離／資源限制／清理復原指引 | [test_llm_execution_plans.py](../tests/e2e/test_llm_execution_plans.py)、[test_llm_strategy_execution_guidance.py](../tests/e2e/test_llm_strategy_execution_guidance.py) |
| 自動 walk-forward 設定、尾端覆蓋與結果交付 | [test_llm_automatic_walk_forward.py](../tests/e2e/test_llm_automatic_walk_forward.py)（`-k automatic_walk_forward`） |
| 固定參數比較、已保存 scope 排名、代表版本選取與參數提案 | [比較與排名](../tests/e2e/test_llm_comparison.py)、[代表版本](../tests/e2e/test_llm_representatives.py)（`-k representative`）、[參數提案](../tests/e2e/test_llm_research_proposal.py) |
| 參數平臺 MCP 工具的模型相容性 | [test_llm_plateau.py](../tests/e2e/test_llm_plateau.py)（`-k plateau`） |
| 保存回測報酬比較與同機雙檔交付；訊號比較與未知頻率拒絕 | [test_llm_paired_comparison.py](../tests/e2e/test_llm_paired_comparison.py)（`-k paired_comparison`）；另見[遠端副本驗收](requirements/results.md#fr-res-011-保存序列的配對比較)與[瀏覽器操作驗收](requirements/results.md#nfr-ux-001-報告可閱讀與操作)。 |
| ML 研究與已保存序列 | [test_llm_ml.py](../tests/e2e/test_llm_ml.py)、[test_llm_evaluation_series.py](../tests/e2e/test_llm_evaluation_series.py)（序列情境用 `-k evaluation_series`） |
| 已保存結果解讀、研究筆記更新、封存匯出與既有封存續讀 | [test_llm_research_delivery.py](../tests/e2e/test_llm_research_delivery.py) |
| 單一已保存 run/scope 統計分析 | [test_llm_statistics.py](../tests/e2e/test_llm_statistics.py) |
| 確認前的交易示範與已保存成交案例 | [test_llm_trade_cases.py](../tests/e2e/test_llm_trade_cases.py)（`-k trade_cases`） |
| HTTP 確認單可讀／不可讀、使用者拒絕執行、既有報告與封存網址交付 | [test_llm_http_delivery.py](../tests/e2e/test_llm_http_delivery.py)（`-k http_delivery`） |
| 授權後的草稿清理 | [test_llm_cleanup.py](../tests/e2e/test_llm_cleanup.py) |

排查訓練來源情境時，請對照上表 ML 測試的 `assert_training_provenance`。
重疊測資另核對評估時間戳集合是訓練時間戳集合的真子集，回覆只說明無法證實樣本外也可能通過。
檢查器按候選比對重疊、呼叫端陣列與歷史未知來源的常見表述。
[離線回歸](../tests/e2e/test_ml_workflow_evidence.py)使用真實 MCP 與固定回覆。
真實模型的解讀仍須逐候選人工核對，選擇性出版不保證報告已交付。

測試使用隔離工作區與固定合成行情，不下載市場資料。需要使用者決策的情境會在
同一對話注入模擬回覆。正常完成驗證後會清理測試工作區。
共用檔案情境使用 [`ObservedPlanUser`](../tests/e2e/conversation_user.py) 時，
每次呈現新建或修訂的計畫，模型都須在準備該計畫後的同一回合內，透過 MCP `get_artifact`
以登錄的雜湊完整讀取該版確認單。該檔的 `assert_verified_html` 會核對分頁、雜湊與檔案內容。
只提供正確連結仍無法進入模擬決策，包含 CodeBuddy 的模糊回覆與拒絕情境。
檢查器從該回合清單取準備成功之後的呼叫。清單順序無法證明準備回覆早於讀取派送，
尤其 CodeBuddy 按工具使用事件排序，結果可亂序抵達。核對時序請依
[確認單驗收](requirements/execution.md#fr-exec-001-準備與明確確認)比對起訖事件。
模擬使用者在後續澄清或拒絕時不要求重讀同一份確認單，呈現新計畫時則重新核驗。

交易案例仍屬選讀。若已查詢，請對照
[`assert_case_previews`](../tests/e2e/workflow_execution.py) 檢查同段紀錄中的準備順序、
計畫 ID、manifest 雜湊、狀態及免責說明。修訂與拒絕按各計畫的決策回覆判定狀態。
此處接受成功回覆中案例不可用，但無法解碼為成功物件或查詢遭拒都會失敗，即使後續重試成功。
產品的復原操作與狀態持久化須依[執行驗收](requirements/execution.md)另驗。

判讀工具觀察回呼時，先核對結果型別。[`run_direct_mcp_model`](../tests/e2e/llm_client.py)
轉送回呼設定。Local 與 Gemini 在每筆 MCP 呼叫完成並解碼後、下次模型請求前，
將獨立副本傳給 `on_tool_call`。後續派送或請求失敗時，觀察者可能已有紀錄，模擬使用者仍收不到完整回合。
`call.result` 不保證是物件。Local 與 CodeBuddy 使用同檔的 `tool_payload`，
優先解碼結構化內容，否則取首個能解析為 JSON 的文字區塊，並拆開僅含 `result` 的外層。
此函式不查錯誤旗標。缺少可解碼內容、JSON `null` 或僅含 `result: null` 的物件
都可得到 `None`，不能據此判斷成敗。Gemini 的
[`_normalized_tool_result`](../tests/e2e/gemini_client.py) 依 MCP 錯誤旗標，
Codex 的 [`codex_calls`](../tests/e2e/llm_client.py) 依完成事件的失敗狀態，
將尚未明示 `success=false` 的錯誤包成失敗物件。

人工核對決策前的派送順序時，請在隔離測試中於解碼前擷取 Codex、CodeBuddy 的 CLI 輸出，
或 Local、Gemini 的模型 HTTP 回覆。記錄 MCP 派送與回覆、模擬使用者回呼進入與返回及實際送出訊息的時序。
依對話、回合、呼叫 ID 對照起訖及結果，保留到程序結束，核對回呼前無未完成或重複完成的呼叫。
Local 與 Gemini 逐筆等待工具結果。Codex 的事件檢查未強制起訖配對或完成事件唯一，
CodeBuddy 的回合間稽核則在回呼之後。不能僅憑回呼或事件檔確認完整時序。
若有未解析輸出、無法關聯的事件或缺少必要時序，請記錄為未核實，勿推定沒有嘗試。
只在受控工作區保留查核所需資料，分享前移除金鑰、網址和對話原文。

分享輸出前，請檢查回呼例外、附註與 traceback 是否含完整回覆或仍可使用的連結。
這也適用於 CodeBuddy，例如 [`ObservedPlanUser`](../tests/e2e/conversation_user.py)
可能附上回合原文。[HTTP 交付情境](../tests/e2e/test_llm_http_delivery.py)的回呼另用
`redact_http_links` 遮蔽整則進度回覆中的符合樣式的網址，`require_redacted_reply` 也用它處理部分斷言。
下載時由 [`download_signed_url`](../tests/e2e/conversation.py)
發出 GET，只在 `httpx` logger 過濾含原樣簽名網址的訊息，傳輸例外與 traceback
仍可能顯示網址。請另檢查 HTTP 日誌。Codex 協定斷言可在回呼前含原始事件，
回呼的斷言失敗也可能保留原例外並帶出 `codex_stderr.log` 末段。

[HTTP 交付情境](../tests/e2e/test_llm_http_delivery.py)實際使用 loopback，
以模擬使用者說明瀏覽器能否使用轉送入口，下載由 pytest 執行。另驗遠端 DNS、
TLS、連接埠轉送及讀者瀏覽器的可達性。CodeBuddy 可用的參數組合請查
[CODEBUDDY_SCENARIOS](../tooling/llm_check.py)。若對下載結果呼叫 `.get()` 時出錯，
請先查解碼型別，同回合後續結果可能尚未受檢。

`test_remote_http_reading_and_followup` 的可交付分支使用 `_verify_link`。
每次交付只容許一個相異的可辨識 HTTP(S) 網址，須與簽發值一致。測試請求該簽發網址，
驗證狀態與雜湊。純文字或程式碼中的網址也可能被辨識，請人工確認可點開及期限指涉。
`verify_http_archive` 接受該回合最後一次成功匯出的 ZIP 網址，或同回合其後成功呼叫
`get_research_archive` 為同一封存重簽的網址。重簽須指定同一封存，結果的封存、產物、
筆記、版本與雜湊都須相符。測試另比對封存內的報告位元組，並要求非空的 `index.html`。
回覆須說明解壓及開啟 `index.html` 的方式。這項斷言只查原始回覆中的字樣，請人工確認讀者能看見指示。
[取回指定版本](../tests/e2e/test_llm_research_delivery.py)另查網址、狀態與雜湊，未套用下列期限斷言。
首回合的 `_assert_two_versions_were_compared` 會檢查兩版的章節說法，並禁止呼叫 `get_artifact_download`。
就列舉與讀取而言，只要求有清單嘗試及每版 HTML 或 manifest 的連續分頁與雜湊紀錄。
請依[已出版版本驗收](requirements/results.md#fr-res-003-紀錄查詢與可離線報告)
另核對完整列舉、逐版重組 manifest 與重算雜湊。

`_verify_link` 以 `_has_expiry_notice` 核對下載期限，請與計畫核准期限分開敘述。
兩種寫法都須有中文期限詞。可用「連結有效 15 分鐘」標示簽發有效期（勿寫剩餘分鐘），
或寫「連結有效至台北時間 2026-12-27 07:25」並換成實際到期時刻。
日期、時刻及一種時區標示須在同一子句，整組也可放在期限詞後以逗號分隔的下一個子句。
請用台北時間或 UTC（可用時間後的 `Z`），勿在同一子句混列。辨識到的分鐘數須為正且符合簽發有效期，
時刻比對至寫出的分或秒，略過小數秒。緊接時刻且可辨識的時區偏移（小時或小時與分鐘，如 `+08:00`）須符合標示。
單獨的數字偏移無法替代時區標示，含秒的偏移及其他寫法仍須人工核對。

期限請寫在一般 Markdown 段落。[`comparison_prose`](../tests/e2e/conversation.py)
保留連結文字與行內程式碼，略過連結目的地、圍欄或縮排程式碼區塊、原始 HTML 區塊與含行內 HTML 的段落。
即使能辨識 HTML 連結，期限也可能未被讀取。一般軟硬換行會接續，分段或換行引入新主詞可能中斷辨識，
請查 `_expiry_prose` 和 `_download_expiry_clauses` 並人工確認期限指涉。

若程序清理無法核實，請保留錯誤訊息指出的工作區，先依程序身分確認相關程序已停止。
[stdio](../tests/integration/mcp_harness.py) 與 [HTTP](../tests/mcp/http_harness.py)
fixture 都沿例外群組、cause 和 context 檢查 `ProcessCleanupError.retained_workspaces`，
只有列入自身目錄才會依標記保留。兩者自身的清理失敗也可能留下目錄。
stdio 的 `MCPWorkspace.connect` 在初始化及伺服器名稱與指引斷言成功後，才進入列舉工具及使用連線的區段。
離開該區段時會停止 worker，失敗可能成為最外層例外。初始化失敗時請另查外層清理。
外層 `temporary_mcp_workspace` 收到例外後，不論保留標記都會嘗試停止 host worker，
成功後呼叫 [`recover_test_strategy_units`](../tests/runtime_cleanup.py)。
此次清理若發生一般錯誤會附註在原例外上，只有未標記時才會重試。重試成功仍傳出原始失敗。
重試也失敗時會保留目錄，請沿最外層 `RuntimeError` 的例外鏈查清理錯誤與原始失敗。
未標記且清理成功才會移除目錄。若仍無法復原遺留的 Docker 執行單元或仍有活動租約，
工作區也會保留，請依[容器復原指引](#容器建置與驗證)排查。
HTTP fixture 使用替代 worker 執行方式，等待伺服器及 SSE 監看工作結束，未執行上述 worker 停止及 Docker 復原。
若無法確認關閉，會取消未結束的工作並保留目錄。最後的 `asyncio.gather` 沒有獨立期限，
返回後才拋出 `RuntimeError`。若等待未結束或再遭外部取消，可能看不到這項訊息，
請另查工作狀態及例外鏈。
它不替真人保留報告，也不驗證桌面客戶端的互動。自然語言解讀仍須審閱輸出的最終
回覆與報告評語；機械斷言通過不等於語意正確。使用者實際驗收的成果保存遵守
[AGENTS.md](../AGENTS.md#測試與清理)。

`--llm-timeout` 是每個情境的模型與工具執行期限。
Local 和 Gemini 接收已建立的 `MCPClient`。調高此值無法延長先前 fixture 建連、初始化及列舉工具的等待，
也不會改變上述 stdio、HTTP fixture 設定的 MCP session 讀取期限。
[`run_codex`](../tests/e2e/codex_harness.py) 在啟動程序後，用同一期限涵蓋
app-server 握手和各模型回合，之後另行清理程序樹與等待 CLI 結束。
啟動後若在進入 `try` 前取得程序身分時拋錯，此層清理不會執行，須另查程序狀態。
app-server 對 MCP 啟動和每次工具呼叫另設期限，設定見同檔 `_mcp_config`。
[離線逾時測試](../tests/e2e/test_codex_harness.py)在替身確認回合啟動、
觀察到預期呼叫數後才觸發期限，驗證該階段的取消與清理。
`terminate_tree` 回報 `ProcessCleanupError` 時會標記保留工作區，
即使最後的 `process.wait()` 也失敗，仍優先回報此清理錯誤。
否則等待失敗（含逾時或取消）可成為最外層例外，單獨的等待逾時不帶保留標記，
stdio fixture 清理成功後仍可能刪除目錄與 `codex_stderr.log`，錯誤訊息可能沒有保留路徑。

模擬使用者回呼採合作式逾時，所有轉接器都須等同步工作交回控制權。
Local 與 Codex 依賴 `asyncio.timeout`，若同步阻塞後直接回傳 `None`，
沒有另查經過時間，末回合可能未察覺逾期。Gemini 在離開回合迴圈後會再次檢查期限，
CodeBuddy 在回呼返回後就檢查。

Local 和 Gemini 會在情境或 HTTP 傳輸逾時時回報階段及近期工具結果摘要。
若回呼下載報告的 GET 先逾時，即使總期限尚未耗盡，也可能顯示模型逾時與 `model round`。
請對照最後回覆和下載紀錄判斷失敗位置。Gemini 的逾時包裝抑制顯示原例外鏈，
Local 保留原例外。一般回呼例外仍可能傳出，分享 traceback 前請檢查傳輸診斷與例外內容。
Codex 的回呼拋出內建 `TimeoutError` 時也可能收到 `Codex exceeded`。

Gemini 關閉 HTTP 用戶端另有 5 秒期限。若關閉操作阻塞，可能要等控制權交回後才能判定逾時。
攔截到的關閉逾時或一般例外會使原本成功的情境失敗。已有主要失敗時則保留它，
關閉失敗另見進度訊息。關閉期間遭外部取消時，`CancelledError` 可成為最外層例外，
先前的請求失敗請查 `__context__`。
長流程需要足夠上下文；已驗證的本地 Qwen 配置
為 64K，但不代表所有模型的最低需求。容量不足須調整服務配置後重跑完整情境。
代理自動處理前須先做[範圍審查](#開發階段的程式碼審查)。

Local 與 Gemini 固定傳送抽樣種子，可用 `--llm-temperature`、`--llm-reasoning-effort`
覆寫支援的溫度與推理強度，不讀取 Codex 專用環境變數。Gemini 的 `--llm-model` 與
`--llm-reasoning-effort` 各自優先於 `TRADINGDEV_GEMINI_MODEL` 與
`TRADINGDEV_GEMINI_REASONING_EFFORT`。溫度或推理強度未由適用的選項或環境變數
指定時才使用服務預設。Gemini 的解析與模型限制由
[tests/llm_plugin.py](../tests/llm_plugin.py) 的 `GEMINI_REASONING_EFFORTS`／`validate_gemini_model_reasoning_effort`／`validate_gemini_temperature`
及 `gemini_settings` 定義。推理強度轉換見 [gemini_thinking_config](../tests/e2e/gemini_client.py)。
若選用 Codex 或忽略自訂溫度的 Gemini 3.5 Flash-Lite／3.6+／4+／Helium，
請省略 `--llm-temperature`，否則啟動時會拒絕執行。

請在 Gemini 的 `response received` 紀錄核對 `requested_model` 與 `model_version`。
請求失敗、無法解析 JSON 或候選內容格式錯誤時，可能尚未產生這行紀錄。
用戶端接受可辨識的版本後綴，
回報的 `modelVersion` 缺失、不是字串或只有空白時標示 `unverified`，比對不符時標示 `substituted`。
兩種標記都不會自行使情境失敗。`substituted` 只表示版本比對未通過，回傳值可識別模型時
才可歸因於該模型。`unverified` 無法確認模型身分。兩者都不足以證明指定模型相容。
排查比對結果時可查閱 [`_gemini_model_version_summary`](../tests/e2e/gemini_client.py)。

### 量測模型上下文

```bash
uv run --no-sync python -m tooling.context_budget
uv run --no-sync python -m tooling.context_budget --tools list_strategies get_strategy_contract
uv run --no-sync python -m tooling.prompt_contracts
```

| 工具 | 負責範圍與維護入口 |
| --- | --- |
| [context_budget](../tooling/context_budget.py) | 量測實際註冊的指引、工具投影及 MCP wire metadata；修改量測時維護 `tests/tooling/test_context_budget.py`。 |
| [prompt_contracts](../tooling/prompt_contracts.py) | 機械檢查契約探索、schema、明示章節引用與 UTF-8 預算；已納入 `check-fast.sh`，修改時維護 `tests/tooling/test_prompt_contracts.py`。 |

兩者使用可清理的臨時工作區，不呼叫模型、下載行情或執行回測。Bytes 不是 tokens；
指定工具集合的量測也不能當成完整產品成本。預算集中於 `prompt_contracts.py`，
超量須檢查內容歸屬，不以截斷內容通過檢查。
Local 與 Gemini 測試用 [RequestSizes.observe](../tooling/context_budget.py)
在送出前記錄各模型請求本文的字元數與 UTF-8 bytes、相對首次請求的 byte 差值及單次峰值。
同一模擬使用者回合可因工具往返而有多筆紀錄。Gemini 重送相同請求不重複計入。
只有已解析的回應提供可辨識的用量時才另列 token 數。這些資料可觀察本文成長，
無法據以加總所有傳輸嘗試或推算帳單。Codex 完整上下文及內部壓縮不在此量測範圍。

## 開發階段的程式碼審查

1. 指派前，主代理從 [AGENTS.md](../AGENTS.md) 開頭讀至末節「完成回報」結束。
   可讀工作樹的受派代理也須在審查前補讀自動載入遺漏的內容。無工具 reviewer 所需原文由主代理提供。
2. 向獨立唯讀 reviewer 提供任務目的、基準與受查版本、差異範圍及相關契約。
   保持內容穩定，收到 findings 後逐項核實。

使用 CLI 執行階段程式碼審查時，明確指定 review 模型及推理強度。
以下範例以 `gpt-6.1-sol` 和 `high` 審查 Git 差異，範圍判定須另行交接。

```bash
codex -c 'review_model="gpt-6.1-sol"' -c 'model_reasoning_effort="high"' \
  review --base origin/main
```

| 命令 | 適用範圍 |
| --- | --- |
| `codex review --base origin/main` | 相對已取得遠端主線的分支差異；先確認工作樹乾淨並 fetch。 |
| `codex review --uncommitted` | 已暫存、未暫存及未追蹤內容；先排除其他任務修改。 |
| `codex review --commit HEAD` | 指定 commit 引入的差異。 |

CLI 參數以 `codex review --help` 核對。已由獨立 reviewer 涵蓋且無未解疑慮的相同內容
可沿用審查結果。程式碼審查、離線測試、文件一致性與真實模型流程驗證各有用途，
不能互相替代。本機 commit／push hooks 不會自動執行模型 code review。

測試或審查後，每輪自動修正、補證或重試前都要另請獨立代理唯讀判斷範圍。
即使測試失敗或逾時而未進入程式碼審查，也從這裡開始。
主代理先查 [AGENTS.md 的獨立範圍審查](../AGENTS.md#開發階段的程式碼審查)，
依該節的資格與完整交接清單指派，按同節的計輪、立即停止及連續無新增缺陷規則判斷能否續行。
行動前在對話回報判定與依據。可繼續時只處理判定範圍內的事項，修正後複查修正與連帶影響。
須停止時回報未解事項及檢查狀態，不再自動重試。

## 撰寫 issue

建立或改寫 GitHub issue 時，依下列步驟整理內容。發佈授權與接手指派仍依
[AGENTS.md](../AGENTS.md)。

1. **確認問題與讀者**：查核相關 issues 與 repository 現況，每個 issue 聚焦一個
   可獨立追蹤的問題。以未參與對話的接手者為讀者，標題點明問題或預期成果，
   開頭交代受影響的功能、現況與影響，不以對話經過或未解釋的事件代替背景。
2. **依類型補齊資訊**：bug 說明環境、重現方式、預期與實際結果；偶發或無法
   重現時保留已知證據並明示限制。改善工作說明能力缺口、範圍與完成條件；
   調查工作說明待解問題、已有證據與結束調查的判準，不把推測寫成已確認故障。
3. **安排資訊歸屬**：背景交代問題，範圍界定工作邊界，驗收描述可觀察的完成結果。
   每項資訊只在適當位置完整說明，不在各節重列同一份功能、交付或操作清單。
   標題與篇幅依任務調整，不強制套滿模板，也不以刪除必要限制換取簡短。
4. **保留必要參照與取捨**：實作入口只列有助接手的檔案／符號及用途；共用政策
   與既有契約引用負責來源，不複製到每個 issue。區分已確認需求、建議方案與
   待決事項，只保留影響範圍或結果的取捨，不將一般實作選擇包裝成需要使用者決策。
5. **發布前自查**：確認讀者不靠聊天紀錄能理解為何要做、要處理什麼及如何判定
   完成；合併重複資訊，移除過時方案與無關排程討論，保留必要證據和相依關係。

## 接手 issue

決定負責某個 issue 時，將自己的 GitHub 帳號加入 **Assignees**，讓協作者知道
由誰接手；僅閱讀或分析不算接手。AI 協作的判斷與授權依
[Issue 接手與指派政策](../AGENTS.md#issue-接手與指派)。

準備好 repository 的 `.venv` 與已登入本人帳號的 GitHub CLI（`gh`），代入實際值：

```bash
./scripts/claim-issue.sh 123 --repo OWNER/REPO --user YOUR_LOGIN
```

腳本僅支援 `github.com` 的開啟 issue，核對 `YOUR_LOGIN` 與登入帳號相符，
只新增本人、保留其他 assignees，並讀回確認；已指派時不重複變更。
若失敗或結果未確認，依輸出的 issue 連結查看 **Assignees**，必要時手動設定；
已授權的本機工作可繼續。參數說明可用 `./scripts/claim-issue.sh --help` 查看。

## 從開發到合併

以下以 `origin`、`main`、`feature/my-task` 示範，請代入實際名稱。
分支、提交與授權政策見 [AGENTS.md](../AGENTS.md#工作樹與分階段提交)。

### 1. 分階段提交並推送

更新遠端主線後建立 task branch；每階段完成相關測試與必要審查，再明確提交檔案：

```bash
git fetch origin main
git switch -c feature/my-task origin/main
./scripts/git-flow-commit.sh "feat: add strategy validation" path/to/changed_file.py
git push -u origin feature/my-task
```

已有開發分支時沿用。Commit hook 依暫存內容執行文件、簡報或快速檢查。
一般 push 的本機 hook 不執行完整 pytest 或呼叫模型。主線推送保護限於 GitHub remote。

交付前對整個任務差異取得機械可讀的檢查計畫；以下 `origin/main` 應替換成實際任務基準：

```bash
uv run --no-sync python -m tooling.git.change_scope --base origin/main --tree HEAD
```

有尚未提交的最後階段時，先暫存相關檔案並以 `--staged` 取代 `--tree HEAD`，base 仍涵蓋
先前所有階段，不能只比較 `HEAD` 與最後的暫存內容。`--repo <path>` 可指定 checkout。
`verification_planned` 回覆固定 tree 身分與 `ChangeScope.payload` 產生的計畫，並非通過證明。
`delivery_profile` 指定任務交付要跑的 `scripts/check-<profile>.sh`。
`candidate_checks` 列出以本次兩棵樹判定的候選檢查順序。若主線已有分支未包含的變更，
直接比較主線與 `HEAD` 的結果可能和實際合併候選不同。要預查 PR 分流，請依
[重建候選的步驟](#規劃證據與補充來源)使用 `merge_candidate`，在 `with` 區塊內
執行上方 `change_scope` 命令，將 `--repo`、`--base`、`--tree` 分別設為
`candidate.repository`、`candidate.base`、`candidate.tree` 的值。
`commit_profile` 只適用於本次比較。
若要預看下一次 commit hook，已有 HEAD 時另用
`uv run --no-sync python -m tooling.git.change_scope --base HEAD --staged`。
[提交檢查](../tooling/git/gate.py)的 `check_commit` 在沒有 HEAD tree 時採快速檢查。
每階段仍只要求受影響的相關測試，當次 PR 候選另外核對必要證據；計畫不新增逐階段完整檢查。
暫存模式不包含未暫存或未追蹤內容；這時提交使用 `git-flow-commit.sh "type: message"`，
不再傳檔名。工具失敗時不能假設可走較輕的分流。

### 2. 在 GitHub 建立 PR，交由審閱者檢查

啟用 Actions 並設定 `OPENAI_API_KEY` secret 後，以 GitHub 使用者帳號提出的非草稿 PR 在開啟、重開、轉為可審查或更新時
可自動觸發[網頁初審](pr_review.md)。[工作流程](../.github/workflows/pr-agent.yml)使用目標 repository 的設定與 GitHub API，
也能審查 fork PR，過程中不執行 PR 程式碼。確認作者具協作者資格後才將 PR 內容、差異、commit 訊息及先前發現送交 OpenAI。

作者在 **Files changed → Conversations** 核對未結討論，包含行號已過時的項目。僅見於一般留言或摘要的問題，
推送前逐項列為 PR 描述待辦，附原留言連結、受查 commit 與驗證情境。在原處回覆修正 commit 與驗證結果，再由審閱者結案。

身分查詢失敗或額度用完時，可在 **Actions → PR-Agent 初審** 查看原因。額度用完會標記當次初審未完成，
下次更新仍會嘗試，可用 **Disable workflow** 暫停。準備合併時仍須執行本機候選檢查：

```bash
./scripts/check-pr.sh 27
```

程式與開發工具候選先由 [check_environment](../tooling/environment.py)
檢查 Python 套件、Git 和 uv，完整分流另確認 Docker 與策略映像。
涉及簡報檢查時，簡報 snapshot 會先核對 Node.js 與 Marp 工具鏈。
文件語意審查前會確認 Codex CLI 登入。這些前置檢查不保證
[離線 ML 報告瀏覽器](#離線-ml-報告瀏覽器)可用。請在啟動前完成設定。
完整分流判斷能否[沿用測試證據](#測試證據與文件修正)前，會嘗試核對
Node.js、工具鏈及瀏覽器的環境指紋。實際執行瀏覽器測試時仍會驗證所需工具與瀏覽器。

須有乾淨且已提交的工作樹、可存取 repository 的 `gh`，以及開啟且指向主線的 PR。
PR 與本機候選都須從已包含[工具及產品測試輸入文件登錄](#執行離線測試)的 checkout 啟動。
[候選驗證](../tooling/git/candidates.py)在執行檢查快照前，以啟動端的
`classify_changes` 決定分流。只 fetch 主線或 PR 不會更新檢查器。舊版可能把只修改
統計指南、ML 研究契約或 `README.md` 的候選分到一般文件，漏掉 Codex 審查與必要測試。
候選的暫存 repository 隔開檔案，不切換開發分支。測試仍以本機帳號及環境執行，
包括排行榜整合指南的 Python 範例。即使只改 Markdown，啟動本機檢查前也應先審閱待執行內容。

同一 PR 或同組本機 refs
已有文件審查執行時，先等該次執行結束並核對結果。仍有需要時，審閱者可手動重查。
代理自動重試前須先依[獨立範圍審查與停止條件](#開發階段的程式碼審查)判斷是否繼續。

請依整個候選的 `delivery_profile` 查表。簡報搭配一般 SRS 仍可走 `presentations`。
若同時變動[產品測試輸入](#執行離線測試)中的執行或結果需求，則走 `full`，
完成前置檢查後依序檢查簡報、審查文件、核對或取得完整測試證據。

| 候選分流 | 執行檢查 |
| --- | --- |
| 一般文件（`docs`） | 檢查文件格式、連結與 SRS 結構。涉及 SRS 時再執行 Codex 一致性審查。 |
| 已登錄簡報（`presentations`） | 執行文件與簡報專項。涉及 SRS 時再執行 Codex 審查。視覺操作仍須人工確認。 |
| 開發政策／已登錄開發工具及其已登錄的 Markdown 指引／[已登錄的工具測試輸入文件](#執行離線測試)／已登錄工具專用測試支援檔案（`tooling`） | 必要的簡報專項、Codex 文件一致性審查、快速品質與完整 `tests/tooling`。 |
| 產品／依賴／[已登錄的產品測試輸入文件](#執行離線測試)／產品共用測試設施／未知或混合產品變更（`full`） | 必要的簡報專項、Codex 文件一致性審查、快速品質、[離線 ML 報告瀏覽器](#離線-ml-報告瀏覽器)與完整預設 pytest 套件。 |

查詢 PR 與本機候選的分流規則時，參閱 [change_scope.py](../tooling/git/change_scope.py) 的
`classify_changes` 與 `ChangeScope`。

### 測試證據與文件修正

乾淨 checkout 執行 `scripts/check-full.sh` 或 `scripts/check-tooling.sh` 時，會以 Git
snapshot 執行完整檢查；成功後由工具保存紀錄。手動要求完整檢查仍會實際執行，不讀取
舊紀錄略過測試。未提交的修改會在目前工作樹檢查，並使該分流的舊紀錄失效，不產生
可重用紀錄。兩個 scripts 可加 `--timeout-seconds <正整數>` 設定期限，預設 5400 秒；
PR snapshot 仍使用 PR 命令自己的期限。

PR 與本機候選會重新規劃文件審查。`Reused batch` 列出適用的先前審查與來源 tree，`Submitting` 顯示本次送審量。審查政策或裁決契約改版會讓舊批次重新送審。
跨範圍與具名題每次實審。批次沒有問題，或僅有 `Pre-existing suggestion`，皆可通過。工具核對引文與差異位置；認定為既存建議仍須比對變更前後的行為，即使引文所在檔案沒有修改。沿用時不重印先前的建議。

代理自動處理前先做[獨立範圍審查](#開發階段的程式碼審查)。判定可繼續時，依引文與差異修正本次變更造成的不一致。
若缺少必要原文，則[補件](#規劃證據與補充來源)後重查。[引文核對與日誌分享](#檢查失敗與程序清理)適用於當次審查輸出。
停止時仍須列出未通過的檢查。整合候選通過全部必要檢查後，才能[核對版本並合併](#3-在-github-審閱並合併)。

估算補件時請先用 [`--plan-only`](#規劃證據與補充來源)，它不動用沿用紀錄。
正式審查取得同一序列的鎖後，就先清空磁碟紀錄，舊紀錄只供當次比對。
若規劃失敗或在新紀錄保存前中斷，即使尚未呼叫模型，下次也要重送全部批次。
若所有批次都取得有效裁決，即使部分有阻擋，其他獨立通過的範圍仍可保存。
轉交具名題的範圍沒有獨立通過紀錄，即使專題通過也要重送。
所有具名題的原文身分都參與每個範圍的比對，任一來源改變都會影響沿用。
若有題目使用 wheel，身分也包含候選 `uv.lock` 的 Git blob。鎖檔內容改變後，
即使封裝和指定成員的位元組相同，重新規劃成功時所有範圍批次都無法沿用。
若原封裝已不符合候選鎖檔，規劃就會失敗，不會送出任何批次。
請依更新後的候選鎖檔選取能回答原問題的 wheel。
這些紀錄與下方的 pytest 證據分開核對。

隨後由[候選檢查](../tooling/git/candidates.py) 核對所需測試分流的最新紀錄：

- 測試輸入的路徑、Git blob 與 mode 全部相同，只有已登錄的一般文件改變時，
  沿用測試結果並補做文件格式、連結及 SRS 結構檢查。
- 程式、測試、政策、已登錄的開發工具、指引與測試輸入文件、模型提示詞、依賴、簡報或未知路徑改變，
  或環境指紋不同時，重新執行該候選所需的完整分流。`AGENTS.md` 按開發政策處理。
- 紀錄缺失、無法解析、執行中、失敗或不完整時不重用；不以最後一個文件 commit
  掩蓋更早的未驗證程式修改，也不退回較舊的成功紀錄。

Git common directory 下的 `tradingdev-checks/` 保存[測試紀錄](../tooling/git/receipts.py)，
文件審查紀錄位於其中的 `review-batches/`。各測試分流使用鎖，每次先保存
執行中狀態，才探查環境或補做檢查，避免後續磁碟寫入失敗時留下舊成功紀錄。
沿用測試證據時，若補做的 `check-docs.sh` 回傳退出碼 1，候選仍失敗。
確認清理完成且環境指紋穩定後，可保留原測試 tree 的成功紀錄。逾時、中斷或清理未確認則不恢復該紀錄。
修正後會重新匹配所需分流、測試輸入與環境。只有原紀錄仍適用時，該分流才能沿用
測試結果並補驗文件。若連帶修改已登錄的測試輸入文件，就須重新取得測試證據。
紀錄綁定實際
通過的 tree、指令、檢查工具內容及環境指紋。環境包含 Python 與已安裝套件、作業系統、
可用 CPU、Git／uv／Node、已安裝的簡報套件與瀏覽器；完整分流另核對 Docker CLI、
daemon 身分／版本／資源、容器映像及 ML 報告瀏覽器的版本和安裝檔案資訊。
完整與開發工具分流的舊版 v1 紀錄都須重新建立。只有完整分流需要 ML 報告瀏覽器。Python 與 Node 套件核對已安裝清單及檔案的
路徑、mode、大小與修改時間；不接受無檔案清單的 Python 套件或連結的 Node 套件目錄。
環境變數只保存雜湊，不把憑證內容寫入紀錄；runner 管理的工作目錄、暫存路徑及
主機的呼叫／工作階段追蹤身分不參與比較。權限、sandbox 與未知設定仍參與比較。
工具無法確認環境時仍執行檢查，但不產生可重用成功紀錄。這是本機執行證據，並非
防竄改或跨機器驗證機制；不匯入手寫摘要或把既有日誌轉成成功紀錄。

重用成功會輸出 `test_evidence_reused` JSON，列出 `tested_tree`、`candidate_tree`、
`profile` 與紀錄位置；這表示先前測試仍適用，不代表當次又執行了 pytest。
若要排查新疑慮，審閱者可手動執行對應的完整檢查 script 強制重新驗證。
代理須先核對原結果，並依[當輪範圍判定與停止條件](#開發階段的程式碼審查)決定能否自動重試。

### 檢查期間的主線更新

合併前一律[核對即時遠端版本](#3-在-github-審閱並合併)。檢查期間主線前進時，只有主線單獨更新已登錄的簡報檔、PR 本身未涉及簡報及其工具、且原候選及明示補件均未受到影響，工具才會重建候選並補驗簡報。

看到 `pr_base_refreshed` 時，使用新列出的 base／head／tree。已完成的文件審查對應原候選，請核對新增簡報差異的語意及必要的視覺行為。
若工具因版本或補件變動而停止，合併前仍須對最新候選重跑檢查。
可由審閱者手動重查。代理自動重試前先依[範圍審查與停止條件](#開發階段的程式碼審查)判斷是否繼續。

### 文件審查設定

涉及 SRS 的文件／簡報、開發工具與完整程式候選需要 Codex 文件一致性審查，
須有 CLI 登入與額度。預設模型為 `gpt-6-luna`、推理強度為 `high`；以
`TRADINGDEV_DOC_REVIEW_MODEL`、`TRADINGDEV_DOC_REVIEW_REASONING_EFFORT` 覆寫：

```bash
TRADINGDEV_DOC_REVIEW_MODEL=gpt-6-luna ./scripts/check-pr.sh 27
```

檢查會輸出實際模型與推理強度，不讀取使用者的全域 Codex 設定，也不在失敗時
自動切換模型。上述設定只影響文件審查；真實模型策略測試另依
[選擇性 LLM 測試](#選擇性-llm-測試) 執行，開發階段的獨立 code review 也須另行設定。

### 規劃證據與補充來源

一般審閱直接執行 `./scripts/check-pr.sh PR編號`。審查指出缺少原文時，代理先核對
[當輪範圍判定與停止條件](#開發階段的程式碼審查)，判定可繼續時才自動補件。補件方式依問題而定。

- 需要對照幾個檔案才能回答同一個問題時，用 `--review-question` 列出題目和所有必讀檔。獨立的問題可各給一題。
- 某個審查範圍需要原文時，用 `--review-context-for SCOPE:PATH`；跨範圍用 `cross_scope:PATH`。每批都需要的檔案才用 `--review-context=PATH`。
- Git 補件使用相對 repository 根目錄的路徑，指向候選中可讀的 UTF-8 一般檔案。核對刪除內容時先看 diff，必要時另外核對固定 base 的原文。

例如，核對 README 的命令是否已登錄，可以一次提供使用說明與套件定義：

```bash
review_question='{"question":"README 使用的 tradingdev-statistics 是否已登錄？","paths":["README.md","pyproject.toml"]}'
./scripts/check-pr.sh 27 --review-question "$review_question"
```

PR 檢查、本機候選檢查及直接預檢都由啟動命令的 checkout 解析選項。使用
`changes` 或 `wheels` 前，確認該版本支援這些欄位。即使只查刪除、已提供全域
補件或另附套件，每題的 `paths` 仍須列出至少一份候選檔案。輸入規則見
[`ReviewQuestion` 與 `WheelMember`](../tooling/review_options.py)。

具名題預設收到所有已選取變更的完整 diff。若單題只查部分變更，可在該題的 JSON
加上 `"changes":["README.md"]` 等非空清單，列出引起問題的變更路徑。每項都須有
已選取的 diff。候選中仍存在的檔案須同時列入 `paths` 或全域補件，已刪檔案只列在
`changes`。即使只列一個變更，該題必讀檔案與全域補件中所有變更的完整 diff
都會一併提供。無法確定相關路徑時省略 `changes`。
以計畫中該題的 `diff_paths` 核對實際送入的變更。這個選項只調整該題，原本的範圍
審查與跨範圍完整差異審查仍須通過。

查證改名時，工具分開處理刪除與新增。新舊路徑都有已選取的 diff 時才把兩者列入
`changes`。若舊路徑未被選取，列入會使規劃失敗，候選已無該檔也無法用 `paths` 補入。
請在倉庫根目錄以 `git show 'BASE_SHA:舊路徑'` 及
`git --literal-pathspecs diff --no-renames BASE_SHA TREE_SHA -- '舊路徑' '新路徑'`
核對。人工核對無法補足無工具 reviewer 的證據，仍缺必要原文時須停止合併判定。

若判定差異需要第三方套件的 Python 實作，先查看候選 `uv.lock` 的 `wheels`。
工具核驗封裝身分。要對特定平台或 Python ABI 下結論，須另核對目標環境實際選用的發行檔。
本機檔名須唯一符合其中一筆 URL 未解碼的路徑末段，且該筆須有大小及 SHA-256。
若 URL 把版本號中的 `+` 寫成 `%2B`，檔名無法同時符合 URL 和版本，規劃會失敗。
只有原始碼發行檔或僅套件名稱和版本相符都不夠。依該筆資料取得 wheel，保留原檔名。
比對規則見 [`locked_sources`](../tooling/review_evidence.py)。在該題的 JSON 另加 `wheels`，例如
`"wheels":[{"archive":"/tmp/sample-1.0-py3-none-any.whl","member":"sample/engine.py"}]`。
`archive` 必須是本機一般檔案的絕對路徑。同一檔名在一次審查只用一個本機來源。
`member` 使用封裝內的標準相對路徑，如 `sample/engine.py`，省略開頭的 `./`。
要同時核對多個成員時，逐項列出。

工具會在本機讀鎖檔核實封裝。若題目要查核依賴更新，請把 `uv.lock` 列入該題
的 `paths` 或全域 `--review-context`，讓 reviewer 收到鎖檔原文及其變更差異。
只設 `wheels` 不會自動選取鎖檔，單列 `changes` 也無法補入原文。
鎖檔差異不包含套件實作。只在 base 鎖檔登錄的舊版 wheel 無法通過候選核驗，
即使附上鎖檔差異，指定該舊版仍會使規劃失敗。若判斷行為變化需要舊版實作，
卻缺少其原文，須回報缺證並停止合併判定。
套件成員可供比對，裁決引文和變更區塊仍須來自該批的 Git 證據。

工具依候選 Git 版本的 `uv.lock` 比對唯一對應的發行檔名、套件、版本、大小及 SHA-256。
只讀取已核對的封裝內唯一、未加密、UTF-8 且不含 NUL 的一般 `.py` 成員。
64 MiB 是封裝大小上限。單一成員解壓後的位元組數不得超過證據與單批輸入兩項上限中較小者。
估算選取的證據量時，相同封裝 SHA-256 和成員路徑的原文只計一次。估算單批與全部輸入時，
每批都計入實際送出的文字和 JSON 編碼開銷，含重複原文。找不到來源、內容不符或超限時，規劃會失敗。
工具不下載、安裝或執行套件。重建審查時須重新提供相同的發行檔。
在計畫中查該批的 `wheel_sources`，可核對鎖檔 blob、套件身分、封裝及成員雜湊。
送審前請確認可分享的內容。成員的 Python 原文只送給要求它的具名題，封裝檔名與
成員路徑也會列在規劃清單及範圍、跨範圍批次的題目目錄。本機封裝目錄不隨該選項
送審，但絕對路徑經由命令列傳入，可能出現在命令紀錄或失敗訊息中。

[本機候選](#尚未建立-pr-的本機檢查)的 `full` 命令也接受這些選項。要直接預檢
`HEAD` 相對於 `origin/main` 的差異，可在開發環境執行下列命令，並加上預計使用的審查選項：

```bash
uv run --no-sync python -m tooling.review_docs --repo . --base origin/main --tree HEAD --plan-only
```

預檢 PR 時，主線可能已有分支未包含的鎖檔變更。請依本節末尾的
[`merge_candidate`](../tooling/git/candidates.py) 操作取得合併後的 tree，在暫存倉庫仍存在時，
將上例的 `--repo`、`--base`、`--tree` 分別換成 `candidate.repository`、
`candidate.base`、`candidate.tree` 的值。以此版本的 `uv.lock` 選取 wheel。

`planned_not_reviewed` 表示尚待實審。在計畫的 `batches` 依批號或題目查看實際收到的檔案與章節。
將每項缺證理由對到 `scope` 或 `question_id`，逐批核對 `candidate_file_blobs` 與
`document_sections`。別批已收到的檔案不會自動轉送。相同問題可交給一個含所有必讀原文的
具名題，不同問題即使引用同檔也須各自補齊。以相同版本和容量分別預檢補件方案，
比較 `prompt_utf8_bytes` 和整份計畫的 `total_prompt_utf8_bytes`。計畫涵蓋全部批次，
`Submitting` 只計待送批次。兩者都量測提示文字的 UTF-8 位元組，不能當作 token 數或
完整上下文用量。評估模型容量時還須預留輸出和另傳的裁決 schema 所需空間。
具名題越多，範圍及跨範圍批次的 schema 所列題目 ID 也越多。

核對跨介面變更時，從需求及讀者的操作入口追到實際變更，指出哪一步或哪項承諾失效。
同一產物可供新介面使用，未必影響原介面的操作。若須查早於 base 的行為，記明所需的
commit、路徑及理由，可在本機用 `git show COMMIT:PATH` 對照。Git 補件只讀候選版本，
不能將舊版原文提供給無工具 reviewer。與變更相關且缺乏必要證據時，仍須停止合併判定。

若超量，移除無關補件，將可分開判斷的問題拆題。各題都需要的完整 diff 或單題必讀原文若仍放不下，須縮小 PR，或先核實模型容量與輸出空間再調整預算。
可用範圍、容量與期限選項見 `./scripts/check-pr.sh --help`，範圍名稱可用 `uv run --no-sync python -m tooling.review_docs --list-scopes` 查詢。

明訂的功能驗收條件須逐項核對實測證據，即使具名文件審查通過也一樣。若候選分流只跑 snapshot，而驗收需要具名審查，先按原分流檢查，再對同一個 base 與候選 tree 獨立送審。

```bash
uv run --no-sync python -m tooling.review_docs --repo /path/to/candidate-repo \
  --base BASE_SHA --tree TREE_SHA --review-question "$review_question"
```

`--repo` 須持有受查版本的 Git 物件。PR 檢查在暫存倉庫執行，必要時從目標 remote fetch 主支與 `refs/pull/PR編號/head`，核對兩個提交。以本機倉庫絕對路徑及 Base、Head SHA 呼叫 [`merge_candidate`](../tooling/git/candidates.py)，在 `with` 區塊內用 `candidate.repository` 查證。重建已有日誌的候選時，先核對 `candidate.tree` 與日誌的 Tree 相同。取不到原提交就檢查最新候選；新結果只適用於該版本。[主線更新補驗](#檢查期間的主線更新)後，原審查引文對應開頭那組 Base／Head／Tree，最新候選的驗收與合併則使用最終那組。
實際文件審查須以退出碼 0 結束，且結尾顯示 `Documentation review passed.`；完整候選須確認退出碼 0，並在最終成功摘要中看到 `PR checks passed` 或 `Candidate checks passed`。`--plan-only` 與 `--list-scopes` 只輸出計畫或範圍。

維護審查工具時，[來源選取](../tooling/review_scope.py)的 `source_context_for_path` 可查路徑所需原文，
[批次規劃](../tooling/review_plan.py)的 `build_review_plan` 與 `ReviewPlan.verify` 可查分配方式與完整性檢查。

### 檢查失敗與程序清理

以下查證步驟也適用於人工排查。代理自動修正、補件或重試前，須先依
[獨立範圍審查與停止條件](#開發階段的程式碼審查)判斷是否繼續。停止自動處理仍須完成程序清理。

引文失驗時，該批可能還有未列出的發現，下次須重審所有批次。若只是有效裁決指出文件有誤，其他已通過的範圍批次仍可沿用。診斷會列出查無的引文或標頭，格式錯誤可能只有錯誤類別。若要查證：

1. PR 使用失敗日誌的 Base、Head、Tree。本機 `gate full` 只在成功時列出版本，可在執行前用 `git rev-parse --verify REF^{commit}` 記下 `--base` 與 `--head`（預設 HEAD）。
2. [重建候選](#規劃證據與補充來源)後，在 `with` 區塊內用原工具版本與選項呼叫 [`prepare_review(..., repo=candidate.repository)`](../tooling/review_docs.py)。核對 `plan_hash`，用 [`batch_content(批號 − 1)`](../tooling/review_plan.py) 查當批原文及差異。區塊標頭可取到第二個 `@@`，或逐字引用同一檔案的完整 Git 標頭行。檔案模式變更取模式標頭。既存建議的引文須在兩版同一路徑可查證。於同一區塊用 `git -C REPO show BASE_SHA:PATH` 與 `git -C REPO show TREE_SHA:PATH` 核對，`REPO` 取 `candidate.repository`。檔案已改名時，可另引兩版皆有的相關原文。
3. 缺原文時，向含該 diff 的批次[補件或指定具名問題](#規劃證據與補充來源)，核對新計畫後重查。原次已輸出的發現須查保存的日誌；清理後可重建原送審證據，再以獨立命令取得新裁決。
4. 排查無效轉交時，查看[裁決契約](../tooling/review_docs.py)。`SCHEMA` 定義一般及具名題回覆，`_baseline_schema` 限定可轉交的題目 ID。ID 由規劃器產生。範圍與跨範圍批次的 reviewer 只能在缺證且問題精確相符時轉交，同一裁決中每個 ID 最多列一次。已發現的不一致仍須回報。核對回覆與引文時查 `_validate_verdict` 和 `_cited_change`。

Codex 執行失敗時，先看批次身分、退出碼與錯誤摘要；診斷包含 stderr 尾端及可辨識的
`error`／`turn.failed` 事件。過長診斷以 `[truncated]` 標示，這只縮短錯誤輸出，
不裁減審查證據。成功與失敗日誌都可能包含 Git 原文或服務回傳的敏感內容，分享前須檢查；工具不會自動發布。
執行失敗或無效的審查回覆都不算通過。重查前須排除原因，代理僅在當輪判定可繼續時自動重試。

退出碼 `86` 表示程序清理未確認，整體檢查失敗。保留該次 stdout 的階段標記及完整 stderr，核對各層清理事件與保留路徑。原始日誌不足時，失敗階段仍未確認。重查的[紀錄核對](#測試證據與文件修正)只說明哪些證據當時可沿用。確認程序停止後才能清理。解析 JSON 診斷時，查看
[ProcessCleanupError.payload](../tooling/process_guard.py) 的欄位定義；文字 `message`
只供顯示。一般失敗或逾時且整體清理確認完成後，暫存工作區會自動移除。
收到退出碼 `86` 時，須保留列出的工作區，核對程序與輸出擷取工作的清理狀態。

長時間檢查保存完整日誌，透過[完成通知 skill](../.agents/skills/wait-for-check/SKILL.md)
等待原執行結束；完成後讀退出碼與摘要，有異常再讀診斷。未確認程序停止前保留臨時目錄。

### 3. 在 GitHub 審閱並合併

完成檢查與評論處理後，核對即時遠端版本與檢查輸出的 base／head SHA：

```bash
git ls-remote origin refs/heads/main refs/pull/27/head
```

任一 SHA 改變都須重新執行 `./scripts/check-pr.sh <PR編號>`，由工具判定可沿用的證據。
代理自動重查前須先依[獨立範圍審查與停止條件](#開發階段的程式碼審查)判斷是否繼續。
最新候選通過且版本核對相符後才合併。
本機檢查不會鎖住 GitHub 的遠端變更。

### 4. 合併後更新 main、清理本機分支

```bash
git fetch origin main
git switch main
git merge --ff-only origin/main
./scripts/cleanup-pr.sh 27 --branch feature/my-task
```

清理工具核對 PR、分支身分與祖先關係，只刪除符合條件的本地分支；無法確認時保留。
Squash／rebase 合併可能無法證明祖先關係。遠端分支、worktree 與 branch config
不由此工具刪除；遠端刪除須另核對來源倉庫及使用者授權。

## 尚未建立 PR 的本機檢查

啟動端的檢查器決定分流，單獨 fetch 比較基準不會更新它。
測試使用本機權限，請先[審閱待執行內容](#2-在-github-建立-pr交由審閱者檢查)。
請在乾淨、已提交且已包含[工具及產品測試輸入文件登錄](#執行離線測試)的工作樹執行下列命令。

```bash
uv run --no-sync python -m tooling.git.gate full --base main
```

`full` 使用與 PR 相同的分流，支援[具名問題、補件與期限選項](#規劃證據與補充來源)；`commit`、`push` 拒絕具名問題。
本機結果僅涵蓋指定版本，遠端 PR 仍須執行 `check-pr.sh`。若要強制執行完整離線檢查，使用 `check-full.sh`。

## 注意事項

- **環境**：使用 repository 的 `.venv`；腳本依賴 Bash，未保證原生 Windows 相容。
  Git 需支援 `merge-tree --write-tree`。更新依賴須執行 `uv lock` 並提交設定及 lock。
- **Git 設定**：hooks 安裝器只調整本 repository；實際變更見安裝輸出與
  [安裝腳本](../scripts/install-git-hooks.sh)。重新安裝時移除客戶端仍引用舊版 Stop hooks 的註冊。
- **模型**：日常 pytest 不呼叫模型。Codex 測試及程式候選文件審查需要 CLI、登入、網路與額度；
  可用 `TRADINGDEV_CODEX_BIN` 指定 CLI。Local 服務須自行啟動，模型與上下文配置須個別驗證；
  Gemini 雲端測試需要 `GEMINI_API_KEY`、網路與 API 配額，本機 loopback HTTP 測試不需金鑰。
  端點與各模型的驗證限制見[選擇性 LLM 測試](#選擇性-llm-測試)。
- **程序清理**：無法確認 worker 停止時，檢查失敗並保留臨時目錄；確認程序後才清理。
  外部強制終止不保證子程序停止。使用者成果不適用測試暫存清理規則。
- **PR 與 remote**：PR 工具僅支援 `github.com` 標準 HTTPS／SSH remote，預設 `origin`，
  可用 `--remote` 指定其他名稱；自訂主線使用 `git config tradingdev.primaryBranch 分支名稱`。
