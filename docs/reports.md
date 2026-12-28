# Reports

Offline report composition, navigation, export and publication contracts.
Reports read saved [performance artifacts](performance_artifacts.md) and
explicitly selected [ML evaluations](ml_research.md#recorded-signal-evaluations);
[Run Artifacts](run_artifacts.md#mcp-lookup) describes source lookup.

For a [saved-series comparison](paired_comparison.md), provide the comparison summary. Publish the separate Markdown and offline HTML files only on request. If the user also requests performance or risk interpretation for a run, apply the usual report delivery rules to that run.

## Composable Offline Reports

`get_report_sections` returns built-in section IDs and optional `standard`,
`comparison`, `trades` and `ml_research` recipes. `generate_report(run_ids, sections, commentary)`
accepts one to eight distinct runs.
Saved ML candidates can instead be selected with `ml_entry_ids`, either alone or
alongside one of the run/comparison selectors. Select 1–50 distinct entry IDs from
recorded evaluations or leaderboard results; never infer a model-to-run relationship.
The ML block and its presentation are absent when no ML evidence is selected.
Newly generated reports include interpretation, threshold diagnostics and typed
drawdown evidence and saved cases under template version 29, so their identity differs from
earlier templates even without ML.
Previously saved reports are not rewritten.
Alternatively, pass `comparison_job_id` with no `run_ids` (CLI:
`--comparison-job-id`, exclusive with repeatable `--run-id`). The parent must be
terminal with a complete ledger. This selector includes every approved candidate;
successes link to existing run detail views, while failures, cancellations and
unexecuted rows show reasons without fake metrics or detail links. Even `sections=[]`
retains the complete candidate table and effective parameters/rationales. Zero
successful runs still produce a report. The report identity includes the bundle,
ledger, verified snapshot/receipt and successful child artifacts. A failed or
cancelled job with only `not_run` candidates can omit the snapshot only when
neither the snapshot nor its receipt exists and the job records no data acquisition
or dataset binding. Otherwise the report requires both files and verifies them.
For each successful child, the report service checks the `full` timestamp list
in [observations.json](performance_artifacts.md#performance-scopes-and-provenance)
against the [shared snapshot](run_artifacts.md#fixed-comparison-evidence).
It converts the snapshot timestamps to UTC with `timestamp_index` and requires
an exact ordered match to their `isoformat()` strings. If publication returns
`comparison_report_invalid`, read the detail. A child timestamp mismatch shares
one error with parameter, performance and data-scope differences.
`get_run_equity` normalizes the labels. To check their original order and
spelling, find the child's `observations_json` through `list_artifacts` and
[verify all get_artifact pages](performance_artifacts.md#performance-scopes-and-provenance)
against the registered SHA-256. Comparing them with the verified parent
`snapshot.parquet` requires workspace access. Ask the operator to compare the `full` labels with the snapshot's
`timestamp_index` values formatted by `isoformat()`, in row order, as in
[the report comparison checks](../src/tradingdev/app/report_comparison.py).
A label ending in `Z` can pass observation validation yet fail this check
against `+00:00` for the same instant.
Final conversational delivery may identify the complete comparison by its exact
parent job ID and result scopes, with the report link and detail-view instructions.
Interpret every candidate using readable parameter names; exact internal labels
and child run IDs remain in the report and need not be repeated in conversation.
The parent's binding and report completeness are mechanically checked; natural
language completeness, parameter/metric correspondence and navigation wording
also require semantic review. Single-run delivery still identifies its run ID.

The report reads the selected entries from one leaderboard generation. Its ranking
and `source_sha256` cover the same ordered records, including entries outside
the current MCP page. Missing IDs, corrupt records or duplicate stored identities
stop publication. Generating this snapshot requires no model loading, retraining,
prediction or data download.
Leaderboard records carry the training dataset of the artifact they name, when it
records one. Equality with the evaluation dataset means the score is in-sample only
when the backend produced the signal from that artifact; under a caller-supplied
signal it says only where the named artifact was fitted. A different value does not
establish a holdout. A model entry with an empty value leaves the relationship
unknown. Only a rule produced by backend rule evaluation has its training dataset
labelled not applicable. Caller-supplied and unknown-source signals retain unknown
training history even when declared as rules, including whether an external model
produced them. Report commentary and final interpretation must
state that condition rather than infer a training relationship from model or dataset
identities alone.
By default, the report applies the
[ML comparison rules](ml_research.md#recorded-signal-evaluations).

**ML series evidence.** Newly recorded candidates carry `series_artifact_id`, the
stable reference to
their [saved pointwise evaluation series](ml_research.md#saved-pointwise-evaluation-series).
Historical leaderboard rows written before series publication may have no such
field; the store reads it as an empty string and the series stays unavailable
rather than being reconstructed. A report snapshot copies the reference only
when one exists and records an empty reference otherwise. Report generation
protects every cited series artifact before publication: the artifact must exist
and pass the series read checks described below. Its manifest must match the
cited scope's entry ID, dataset ID, training dataset ID, signal fingerprint,
producer source, row count and candidate identity
(model ID, method family, method name and complete parameters), and scoring
settings (horizon, window and quantile count). Only `signal_evaluation`
artifacts with a candidate object qualify. The serialized JSON values must
match even inside nested parameters. Object key order is immaterial, but
`1` and `1.0` differ. When both the candidate's `data_fingerprint` and
the series' `dataset_hash` are recorded they must agree. A missing hash
leaves the content match unknown and the dataset ID must still match.
A missing artifact, failed
verification or mismatch in these checks blocks publication and reuse,
even if ML is hidden or saved metrics remain readable. An absent reference
on a historical entry does not itself block a report.

If a currently cited `signal_evaluation` lacks any required column, including
either individual IC reason, report generation returns `report_generation_failed`.
The [CLI](../src/tradingdev/adapters/cli/reports.py) prints this failure as
JSON and exits with status 1. Retrying against the same incomplete original
cannot recover the rows. Read the published HTML independently using the
artifact ID and trusted file SHA-256 returned at publication, as described
below. This verifies the file only.

Protection is not rolled back if a later check or publication fails. A failed request
can leave some or all cited series protected without a published report.
Generating a report does protect the artifacts it cites; MCP tools otherwise
expose only discovery, row paging and export. Default cleanup protection,
explicit protected sets, partial cleanup and lock behavior are in the
[series lifecycle](ml_research.md#saved-pointwise-evaluation-series).

Report generation preserves the complete selected
leaderboard evidence in the report's ML block, including each scope's series
reference and metadata. The series rows are not embedded in the report or used to
recompute metrics. The separate artifact lets a reader later
inspect the exact scored rows, their original coordinates and unavailable-value
reasons without the model file. Missing artifacts or failed integrity checks make
row paging and export report unavailability or fail; they never reconstruct series.
Report verification, row paging and export share the
[series verification and cache contract](ml_research.md#saved-pointwise-evaluation-series):
each report request reaching verification opens a fresh series store.
Within a store, content checks run on first read or when the saved file
signature changes. An unchanged signature can reuse the previously verified
snapshot, including after a rewrite that preserves that signature.
The selected candidates must satisfy the
[ML comparison rules](ml_research.md#recorded-signal-evaluations).
`generate_report` and `tradingdev-report` expose the following ranking options.

| MCP argument | CLI flag | Purpose |
| --- | --- | --- |
| `ml_ranking_metric` | `--ml-ranking-metric` | Use the bare signal metric name. For a ranking on `signal.rank_ic_mean`, pass `rank_ic_mean`. The default is `ic_mean`. |
| `ml_allow_parameter_axes` | `--ml-allow-parameter-axes` | Allow a parameter sweep under the ML comparison rules. |
| `ml_allow_mixed` | `--ml-allow-mixed` | Include otherwise incompatible evaluation contexts with a caveat to interpret their ranks as display order only. |
| `ml_require_verified_baseline` | `--ml-require-verified-baseline` | Require valid saved raw evidence and matching baselines across the selected datasets. |

The strict baseline requirement also applies to mixed display. With one
candidate, the strict baseline option checks that candidate's saved evidence.
Review the evaluation-row verdict separately. Repeat
`--ml-entry-id` for the candidates.
Non-default ML options require selected IDs. Selecting the `ml` section also
requires evidence. The HTML, embedded JSON and manifest freeze the market
comparison verdict, including its reasons, for the selected candidates.

For either run/comparison selector, omitted/null sections select standard
(plus `ml` when ML candidates are also selected); ML-only requests default to `ml`.
An explicit ordered list chooses visible sections and their order within the detail
view. When selected, `overview` always belongs to the first navigation level.
With `[]`, no optional sections are rendered. Fixed report/source identity metadata,
research interpretation (or its missing-analysis notice), diagnostics for every
loaded backtest scope and any supplied commentary remain visible. Section selection
cannot hide interpretation or diagnostics. Unknown or duplicate sections fail.
Up to 20 plain-text title/text notes
(20000 characters total) are escaped and labelled LLM commentary. They cannot
replace computed values or inject HTML. The client selects information and writes
interpretation; the server renders tables, charts and document structure.

Report schema 4 / template 29 uses two navigation levels within one offline HTML
file when at least one detail section (`settings`, `metrics`, `benchmark`,
`equity`, `ledger`, `trades`, or `cases`) is selected. The overview compares every loaded
run/scope, including effective parameters, date coverage, train/test role,
principal saved metrics, and the baseline symbol, its buy-and-hold return and the
strategy's excess return over it.
Interactive and static overview tables show explicit `查看明細 →` links in the
result-sequence column, with a separate navigation hint beside the table.
The interactive table also supports plain row clicks; keyboard focus alone does
not navigate. A result link opens
the matching detail view (`#result-<run-index>-<scope-index>`); a return link brings
the reader back to the overview. This keeps all optimization training trials and
the selected parameter's test result distinct. A report is generated explicitly
after completed or historical result inspection, not automatically by execution.
MCP instructions request a standard report when completing an execution with
performance/risk interpretation, unless the user asks for summary/metrics only
or opts out. This is a client workflow requirement, not an automatic worker step.
Deliver the report link in the final response with its expiry if short-lived.
Identify the selected runs/scopes or ML candidates and explain the selected views.
`generate_report` returns
`navigation_instructions` from the same section-aware definition used by the HTML
introduction; this text is also saved in the payload and manifest. The client must
include it with the final link. It does not advertise unselected detail sections or
trade links for a comparison with no successful results. Tool success and an
intermediate link do not establish delivery. Reports and their source runs remain
workspace artifacts after server shutdown; shutdown does not authorize cleanup.
Preserve the saved sources after a failure. Retry a transient generation or
delivery failure using verified results. If source validation fails, report the
reason to the user.
When detail sections are selected without `overview`, use the `選擇結果`
list for ordinary run reports. In a fixed comparison, open the link on
a successful candidate in the candidate table. If no child succeeded,
there is no equity detail to open.
Without any detail sections, result links and result switching are absent;
selected `provenance` and `limitations` sections appear directly in the main view.
The overview, if selected, stays first; other sections keep their requested order.
Unknown result hashes leave the main view visible rather than opening empty details.
The standard recipe is `overview`, `research`, `settings`, `metrics`,
`benchmark`, `equity`, `ledger`, `trades`, `cases`, `limitations`, `provenance`;
comparison is `overview`, `research`, `metrics`, `benchmark`, `equity`,
`provenance`; trades is `overview`, `research`, `ledger`, `trades`, `provenance`.
The `ml_research` recipe contains `ml`. ML evidence stays in the main view and is
independent of the run/scope detail switcher; its own template version lives in
the optional block so future ML presentation changes affect only ML reports.
The `research` section belongs to the main view. It displays saved trading formulas,
plain-language rules, parameter origins and source claims, limitations and versioned
execution assumptions. Scalar backtest scopes show their own parameter origins
and saved policy. Aggregate walk-forward summaries do not repeat per-fold origins
or execution assumptions; inspect their original train/test folds instead.
Shared research snapshots are stored once under their content hash in
the report's `research_documents`; runs reference that hash. A comparison with no
successful runs still retains its parent's disclosure. Explicitly omitting the
section changes visibility, not the saved payload or evidence validation. Missing
legacy explanations remain labelled as absent; reports never synthesize formulas
or infer that reference URLs were actually visited.
The old `executions` and `account_history` section IDs are invalid, with no alias
or compatibility shim. See [Historical Observation Queries](run_artifacts.md#historical-observation-queries) for querying saved executions and account history. Existing reports retain their original versions.

Section selection determines the optional presentation without pruning the loaded
or embedded data. Every HTML report embeds the complete loaded payload as JSON,
including all scopes of the requested runs, saved metrics, trades, equity,
bounded saved cases, execution configuration and selected ML evidence, even for
`sections=[]`.
Omitting a section does not remove its underlying data from the HTML; recipients
of the file can still read that embedded data.

The HTML ML section uses one rule for default visibility: show a metric when
it is a summary metric and it declares an optimisation direction. Anything else
is stored in full but marked hidden by default. `beta` is the case
worth naming: it is a summary metric with no direction, so it describes exposure
rather than quality. A block reports `visible_metrics` and `hidden_metrics`
alongside the data. The HTML shows default metrics and lets readers expand other
metrics, candidate identities/settings and definitions, or download the entire
ML block as JSON. Null scores remain in each scope regardless of visibility;
HTML distinguishes unavailable scores, unrecorded keys and finite zero. The
ordering is not a guarantee of significance or out-of-sample performance.
ML tables retain saved numeric precision and unscaled fractional values; for
example, a hit rate of `0.2` remains `0.2`, not `20%`. Interpret units and meanings
using each metric's saved definition. The backtest tables' two-decimal and
percentage formatting rules and precision controls do not apply to ML tables.
ML JSON downloads use pre-encoded UTF-8 bytes, preserving numeric precision
without a browser JSON parse/stringify round trip.
Candidate details show the saved method family and name. Parameters come from
the model artifact or, for rules and other signals, the caller's declaration;
rule thresholds are not described as fitted model parameters. Family labels do
not establish training/selection history or out-of-sample validity.
The candidate's training dataset is shown when the artifact records one. Only a
saved backend rule origin establishes that model training does not apply;
caller-supplied and unknown-source signals retain unknown training history even
when their declared family is rule. Source interpretation follows the
[recorded evaluation contract](ml_research.md#recorded-signal-evaluations);
no missing source is inferred.

Selecting `metrics` also derives a native QuantStats HTML tear sheet for every
eligible scalar scope. It uses saved bar returns grouped by observed UTC date,
preserves the first return, does not fill missing dates and does not fetch market
or benchmark data. Each scope remains independent. The adapter records its
version, calculation/rendering package versions, saved settings, source artifact
hashes, input/daily-return digests and native calculation conventions. The native
HTML and metadata participate in report identity; `manifest.derived_analytics`
contains the metadata and explicit unavailable reasons, without duplicating HTML.
Original `performance.json` values and definitions are never replaced.

Native performance tables are rendered directly in the main HTML for text readers
without JavaScript, with percentage units written in headers instead of relying
on native CSS pseudo-elements. All scopes are expanded when JavaScript is disabled.
The full chart report is loaded from embedded JSON into a
sandboxed iframe when its scope is selected. A local download preserves the native
report together with a source banner and escaped JSON evidence. QuantStats' native
metric/chart names remain English; the surrounding explanation and saved metrics
are Traditional Chinese. Period win rates and profit factors are distinct from
closed-trade statistics. Native table Sharpe/Sortino use the saved risk-free rate;
native rolling Sharpe/Sortino charts use zero, while the saved Sortino metric uses
the separate configured required return. The native EOY table's `Return` sums daily
returns within each year; `Cumulative` compounds within each year, not across years.
Both columns use percentage units. These differences are disclosed.

Known unsupported data (including volume, fold summaries, missing dates/settings,
nonpositive capital, ambiguous large daily returns and negative risk-free rates
ignored by the native provider) produce explicit unavailable messages while saved
metrics remain readable. Unknown provider exceptions become `QuantStatsReportError`
and fail generation with `report_generation_failed`; process interrupts propagate.
The renderer
fixes SVG identifiers, removes generation dates and the external favicon, restores
plot state, and removes temporary output/new figures on success or failure. It
does not close pre-existing figures or silently substitute another HTML provider.

The `benchmark` section presents the baseline saved with each scalar scope: its
fixed identity (asset class, symbol, weighting and rationale), the requested provider and
effective market setting, whether the run's own frame was reused, the costs
applied, and how many of the scope's bars the baseline observed. A comparison
table puts the strategy's saved values beside the baseline's under the same
units, with a difference only where coverage is complete, both sides are finite
and the units match. The overview includes aligned/total bar counts and withholds
excess returns for incomplete or unknown coverage. Reused frames explicitly retain
the run's unverified cache provenance; they do not independently prove the provider.
When the baseline was normalized to one quote currency unit because the run had
no initial capital, its `amount` values are withheld instead of sitting beside
the strategy's amounts and no amount difference is computed. With initial
capital, strategy net P&L is ending equity less that capital. Volume mode
reports cumulative P&L from zero. If a position remained open, the final mark
contributes to the saved result. See [metric interpretation](performance_artifacts.md#metric-interpretation)
for these bases. Neither measure represents turnover.
The equity overlay requires positive strategy initial capital and saved strategy
timestamps. Without either prerequisite, use the saved comparison table.
When available, the overlay plots growth multiples at strategy bar positions, matching exact
UTC instants even when offsets are written differently. Unmatched or unavailable
baseline points leave gaps and imply no return estimate. Invalid or duplicate
strategy timestamps fail saved-result validation before rendering. So do
unequal timestamp and equity counts for an available baseline. An unavailable
or undefined baseline may retain timestamps without equity and shows its saved
reason. If otherwise readable baseline evidence has invalid or duplicate UTC
timestamps, the renderer omits the overlay and preserves the saved comparison table.
The baseline is not selected by the client: there is no request parameter for it,
and the same market always yields the same reference. An undefined asset class
or an unusable baseline is reported with its reason and never as a zero return.
The schema 4 manifest has a `benchmarks` mapping keyed first by run ID and then
by scope ID. Each entry summarizes `status`, baseline `id` and `symbol`,
`asset_class`, `source`, `dataset_id`, `reason` and `coverage`. Scopes without
saved benchmark evidence are omitted, so a run can have an empty mapping.
These manifest entries contain discovery and coverage summaries; the HTML's
embedded scope payload retains the complete benchmark evidence, including
costs, metric values, timestamps, returns and equity series, even when the
benchmark section is not selected.

The schema 4 manifest also carries a `cases` mapping keyed first by run ID and
then by scope ID, with `status`, `reason`, `empty_reason`, `case_count` and the
saved `kinds`. It records case availability for every loaded scope independently
of section selection: omitting the `cases` section hides the charts and tables but
does not remove this manifest entry or the embedded evidence. The provenance
list omits the case file's artifact ID and SHA-256. The registered HTML hash
verifies the report itself. Browse summaries and selected bar windows with
[`get_run_cases`](run_artifacts.md#historical-observation-queries) for the
run and scalar scope. To inspect the original `trade_cases.json`, use
`list_artifacts(run_id=..., artifact_type="trade_cases")` to obtain the
registered ID and SHA-256. Read all [`get_artifact` pages](run_artifacts.md#reading-artifact-text)
with that digest as `expected_sha256`.

Reports generated from results saved before benchmark evidence existed say so
explicitly; they are not recomputed from current market data. Walk-forward
`test_summary` scopes have no single equity path and therefore no baseline;
optimization trials currently have none because the optimization worker does not
capture one. Fold summaries say so instead of suggesting a re-run.

The `ledger` section combines saved order attempts and end-of-bar account states
into one chronological event table. Within a bar, original execution order comes
before the closing valuation. Each row identifies its event type and original
record; closing valuations never masquerade as orders or fills. Missing streams
show their reason, while `[]` means a recorded empty stream. No missing ledger is
reconstructed from paired trades. The manifest preserves each source stream's
original count, including null versus zero.

Bokeh widgets and tables provide filled/ignored/rejected/valuation filtering and
column visibility checkboxes. The runtime is bundled in the HTML for offline use.
The same ledger rows and column definitions produce the interactive view, a complete
static HTML table and full-precision CSV/JSON downloads. Static content is readable
without executing JavaScript; LLM consumers can instead use embedded JSON or the
original MCP history queries. Filters, sorting and column visibility affect only
the interactive presentation, never the exported records or columns.

Ledger columns begin with time, event sequence, bar index, event type and execution
status. They expose market OHLC, requested size and its unit/type, request reference
price, filled asset quantity and price, requested fee/slippage rates, charged fees,
and account before/change/after values. Cash flows and signed position changes are
kept distinct from fees and notional size. A percentage or value request is not
labelled as an asset quantity; an all-available request is not converted to an
invented fixed size. Closing rows carry the saved close mark and account valuation,
leaving unrecorded order/fill fields empty. Prices are saved bar references rather
than bid/ask quotes or order-book data. Valuation basis remains explicit: execution
snapshots use the request reference price, while closing states use the bar close.
Before/change/after valuation rows identify whether their prior state is the last
execution in the same bar or the preceding saved close. Without a prior state the
change stays unavailable. Arithmetic checks use complete precision and documented
tolerance to compare cash, position, fees, slippage and equity where the inputs are
recorded. A matching check does not validate the strategy, market quotes or exchange
accounting, and close records do not invent missing debt values.
The `trades` section is supplementary paired-trade PnL rather than the reconciliation
ledger; a reversal can close one paired trade and open another in a single fill.
The `cases` section renders the bounded execution cases saved with the run: an
offline SVG candlestick chart with signal and fill marks kept apart, plus a text
table of the same bars. The chart's price axis spans the saved highs, lows and
fill prices, so a fill that slipped outside the bar range stays visible. Each
signal mark identifies a long or short decision at that bar's close. Read
the signal column for flat decisions, which can close a position on the
following bar without a chart marker for the decision. The target starts flat
on the first bar of each execution scope, before any decision can take effect.
Later targets use the previous close's decision, which can precede the displayed
window. Rejections and
stops can leave a different position. Check the end-of-bar position column
and recorded fills for the outcome. Signal-driven orders use the next bar's
open as the price reference. The signal engine supplies open and close to
VectorBT for stop checks. A wick crossing a threshold in the chart alone
does not imply a stop. An existing position can hit a stop or take-profit on
a bar that also records a closing decision. That new decision does not
trigger the stop. Terminal liquidation uses the final close as its price
reference. Use the recorded fill for the simulated price. Under the
[signal execution policy](strategy_contract.md#signal-and-execution-semantics),
ordinary signal fills and terminal liquidation already reflect slippage.
Stop-loss and take-profit exits apply no exit slippage. Commission still applies.

In template 29, a rejected attempt without a trade shows `出場不適用`.
When a trade's case has no `exit_bar_index`, read the saved trade status.
An open trade can still have an `exit_idx` for final valuation.
An open position shows `期末未出場`, a closed
trade shows `已平倉（未記錄出場 K 線）`, and an absent or unrecognized status
shows `出場狀態不明`. Prices, fees and slippage come from the saved execution.
The report never downloads market data or reruns the strategy.
For a nonempty excerpt the section states the
selection rule, the case and window caps, the
kinds actually observed, and that the excerpt is not a complete behaviour or
performance sample. The section states when no event qualified for the excerpt.
Trades without an entry index can leave it empty even with recorded fills.
An unavailable scope shows its reason.

Check `template_version` in the saved manifest before interpreting older
reports. A missing case exit bar could be labelled `期末未出場` even for a closed
trade or a rejected attempt. An empty excerpt could be described as having
no fills. Check the saved trade status and execution records with
[`get_run_trades` and `get_run_executions`](run_artifacts.md#historical-observation-queries)
before concluding that a position remained open or no order filled.
Earlier text could also attribute failed signal or target capture to absent
OHLC data, or describe an unusable trace as absent. In current case
construction `missing_model_evidence` indicates a supplied, non-null trace
that could not be stored or did not provide usable evidence. It does not
prove retraining or identify which model ran. A null trace digest alone
cannot establish that a trace was supplied. Check the saved reason, detail
and [trace metadata](run_artifacts.md#saved-trade-cases).

The report service looks for registered cases on every loaded run before
composing sections. An absent registration or missing scope produces an
unavailable entry. A registered file that cannot be read or fails the
[saved case checks](run_artifacts.md#saved-trade-cases) against its digest
or the saved observations blocks generation and reuse, even with `sections=[]`.

All saved scopes are validated, including sources of omitted sections. Scalar
observations and aggregate fold statistics remain distinct. Missing or corrupt
sources fail generation. The report names selected/omitted sections rather than
claiming every suggested section is present. Included record tables expose all
records and local CSV export; the bounded cases excerpt renders as an HTML chart
and table without a separate export. SVG equity, drawdown and case charts
and scripts are embedded for offline use. UTC times, units, unavailable reasons,
provenance and known overlap/interpretation limits are supplied by the backend.
Static record tables are embedded as semantic HTML inside `noscript` elements.
With JavaScript enabled, their DOM is materialized only when expanded, printed or
needed after a Bokeh loading failure. With JavaScript disabled they render directly.
This retains complete source-readable tables without eagerly creating every scope's cells.
Overview, settings, metrics, provenance and record tables use Traditional Chinese
field names, known metric names, units and enum explanations. Saved metric definitions
remain authoritative and are expandable in their original form; current display
labels never replace saved units or descriptions. Unknown string codes remain
visible with a fallback, and strategy-defined parameters retain their original names.
In paired-trade tables, an absent or null status displays as `未知`. Other
non-string statuses display as `未識別狀態` with a null `filter_status`.
Closing time and price require `closed`, and end-of-period valuation time
and price require `open`. For any other status both pairs are blank, even
if an exit index or price was saved. Read the raw trade for those values
and the original status.
The unified ledger identifies before/change/after and closing balances explicitly.
These remain generic engine accounting, not exchange margin wallets.
Prices are quote currency
per asset unit; quantities are asset units, and PnL/fees are quote currency amounts.
Backtest numeric displays default to two decimal places; each overview, ledger and
paired-trade table has one full-precision checkbox shared by its interactive and static views.
The renderer supplies source decimal strings before browser number parsing; percent
text shifts decimal places exactly rather than multiplying a browser float. The switch
retains filters, sorting and column visibility, including lazy loading and printing.
Notional value is visible by default and included in the cash/position preset.
Readers must enable full precision before recalculating from quantities and prices.
Backtest fractional rates and returns display as percentages; identifiers and
integer counts retain exact integer form. Columns containing integers outside the JavaScript safe
range disable sorting to avoid ordering rounded values. Nullable numeric parameters
keep numeric formatting; truly mixed-type parameter columns use backend text for
all non-null values, preserving exact values in both interactive and static views. Fold statistics show
labelled mean/std/min/max and valid-fold counts instead of a raw JSON cell. Precision
notes accompany the tables; supported numeric sorting uses original values even when
displays are equal. Precision controls require JavaScript; static numeric cells also
carry full-value attributes and tooltips, and downloads always preserve original values.
CSV exports use Traditional Chinese headers with units and translated known enums.
Record columns follow a defined reading order rather than code-name sorting or
object insertion order: time/sequence, direction/status, prices/quantities, costs/PnL
and account balances. Ledger HTML/CSV share the same column definitions and preserve
before/change/after balance groups. Overview comparison, ledger and paired-trade
tables each provide CSV and JSON downloads. JSON contains the full table specification:
`columns`, `rows`, `full_precision_values` and applicable navigation, filtering and
presentation metadata. It uses stable code keys and full numeric precision, rather
than exporting only an array of raw ledger records; raw observations remain
separately embedded.
Paired-trade HTML and CSV begin with a display sequence and separate entry, closing
and valuation timestamps. Both then show direction/status, prices/quantities and
costs before PnL; source indices and original record JSON remain available later in
the same column order. Consumers relying on positional CSV columns must adjust.
All rows and columns remain present in export order, independent of screen filtering,
sorting or visibility; numeric values retain full precision. Rates remain
fractions (1 = 100%), timestamp displays/exports are normalized to UTC, and
missing values are empty cells. Ledger nested source fields are flattened with
distinct headers; original records retain source fields and timestamps. Paired-trade
closing time/price are empty for open trades, whose final mark uses separate valuation
columns; the source exit index still identifies that final valuation bar.
The renderer prepares UTF-8 BOM CSV bytes with CRLF records and quoted fields;
formula-leading text is prefixed with an apostrophe. Browsers download these embedded
bytes directly without parsing or rounding numeric values. Programs consuming old
code-based CSV headers must update their mappings for newly generated reports.
Expandable raw records and embedded observations retain original field names and
values. Presentation changes create a new template version and report
identity without modifying earlier reports or backtest results.

The payload and manifest both preserve the full `ml` block, including `entry_ids`,
the ML renderer's `template_version`, and `source_sha256` over the ordered selected
`LeaderboardEntry.to_record()` list (canonical sorted-key UTF-8 JSON plus newline).
That hash identifies the content read for this report, not proof of external data
provenance. The block contains all candidate metrics, parameters and context,
including the saved `producer_source`. Candidate tables and details display that
source so same-name evaluations from different origins remain distinguishable.
In ML block schema 3, `ranking.rank_by_scope_id` preserves shared ranks for ties.
Earlier blocks record only display order.
Legacy origin stays unknown; report generation does not consult the current model
registry to fill it in. Interpret the model's training dataset with the saved
source under the [ML evaluation contract](ml_research.md#recorded-signal-evaluations).
Source recording does not establish a held-out evaluation.
Subsequent re-recording or deletion does not change an existing report. A new
request selects the current stored version and obtains a new report ID when its
evidence differs. The block does not persist prediction or IC time series.

The content digest includes source snapshots, template version, section order and
commentary. `reports/<report_id>/report.html` and `manifest.json` are registered as
`research_report_html` and `research_report_manifest` with IDs
`report:<report_id>:html` and `report:<report_id>:manifest`. A report containing one
successful run is registered to that run; reports with zero or multiple successful
runs have no single `run_id` binding. Comparison report metadata also retains the
parent job identity.
ML report metadata and the response retain `ml_entry_ids`; the manifest embeds
the complete selected ML block. `scope_count` includes both run scopes and ML
candidates, while `available_scopes` remains the mapping of run scopes.
The response gives path, artifact IDs
and HTML SHA-256 without placing an unbounded document into the MCP response.

### Delivering registered report HTML

For HTTP, pass the HTML artifact ID and registered file SHA-256 to
`get_artifact_download`. Check the [link and refresh requirements](run_artifacts.md#reading-artifact-delivery).
The server checks the file at issuance and on GET. A client with HTTP access
should fetch and verify the bytes against the registered hash. Deliver the
link with its expiry only when the reader can reach the endpoint. Otherwise,
use a verified shared original or a complete verified copy as described below.

To retrieve a published report, follow the
[version lookup](#finding-a-previously-published-report-version) below.
Calling `generate_report` again uses current records and can fail even when
the original HTML is intact.

Over stdio or HTTP, `get_artifact` supports
[paged text retrieval and reassembly](run_artifacts.md#reading-artifact-text)
for registered HTML. Use the original artifact ID and pass its publication
file SHA-256 as `expected_sha256` from the first page onward. Pinning only
the first page's observed digest checks consistency across pages. For delivery
by text transfer, verify a readable client copy against the publication
digest or report that delivery could not be verified. Local paths require
actual file access.

When the reader can open the original report in the shared workspace, verify its
registered HTML using `get_artifact` with `include_content=true`, `offset=0`,
`limit=1` and the publication's `expected_sha256`. The server checks the whole file.
For a report HTML or manifest page, MCP returns `report_verification` when
the expected, observed and registered digests agree and the artifact ID and
type identify the same kind of report file. This confirms the file bytes
at read time. It does not confirm scope, access, or that text retrieval is
complete. Metadata alone provides no such verification. A successful text
read can match a caller-supplied hash without matching the registration.
Require a non-null `report_verification` on report pages before relying on
that registration. Clients with a closed response schema must refresh
`get_artifact`'s `outputSchema` via `tools/list` to accept the new field.
Link the verified original directly. Transferring a copy still requires every page.

Publication prevents overwriting different content. Reuse of a registered
report requires the current source checks to pass and the registered files
to be intact. Missing or modified registered files are errors.
Identical unregistered files may be registered on retry; conflicting registrations
are rejected rather than overwritten.
A per-report busy marker coordinates publishers. Handled write/registration
failures roll back newly created files and rows; files and SQLite are not a single
cross-resource transaction, and an external kill can leave a busy marker. Reads
do not repair old output or delete the marker. CLI and dashboard use the same
application service; LLM prose and report recipes require no new Python/HTML.

Dashboard sessions retain the generated report ID and expected HTML SHA-256.
On every rerun, `ReportService.get_report_download(report_id, expected_sha256=...)`
validates the registered HTML type, fixed report path and stored hash, then reads
and hashes the same bytes supplied to the download button. This in-process
interface returns HTML bytes on success, or an error without content; it does not
add document bytes to MCP responses. Missing, modified or unreadable files remove
the download from the dashboard and display an error. A failed generation also
clears the previous download, so an integrity error cannot fall back to a stale
file. Reads do not repair or regenerate the report.

## Finding a previously published report version

One run can have several general performance reports, and one report can cover
several runs. Each publication keeps its own immutable `report_id`, `report:<report_id>:html` and
`report:<report_id>:manifest` artifacts. Reuse requires passing current source
checks and an intact registration and files for the same resolved content
and template. Repeating the same arguments can produce a new version or fail
validation while the earlier HTML remains readable. The manifest records `sections`,
`omitted_sections`, `template_version`, `run_ids`, `content_sha256`, commentary and
analysis, so earlier versions can be distinguished from saved evidence alone.

For redelivery by exact HTML artifact ID or `report_id` alone, go directly
to HTML verification below. An exact ID avoids listing other versions.
Keep all other constraints, including when the ID is supplied after an
incomplete search. Verify `report:<report_id>:manifest` with `get_artifact`
as described below for scope, saved sections, template or commentary.
Check publication time against the registration and any visual clues against
the verified published HTML. Only deliver a confirmed match.

Never call `generate_report` for lookup.
Do not infer the saved report's scope from the request. It may name one run
even when the report covered several.
For a search by description or run, page
`list_artifacts(artifact_type="research_report_manifest")` without a run filter
regardless of whether the scope is known. If a run ID is available, also
page both `list_artifacts(run_id=..., artifact_type="research_report_manifest")`
and the matching `research_report_html` rows. Follow each list's `next_offset` to null.
Registration uses the sole manifest `run_ids` entry when there is one, otherwise
`run_id=None`. Even a report registered to one run can cover additional failed
candidates that a filter on their run ID would miss. Use the registration's
`created_at` for publication time and `sha256` for file verification.
Identify which file the timestamp belongs to. The HTML and manifest
registrations can have different timestamps.
`get_artifact` adds producer metadata to these listing fields. Treat
`metadata.run_ids` as a discovery hint only.

**Manifest verification.** Read each manifest before filtering by scope or
offering versions. For both discovery and constrained ID lookup, require the
`research_report_manifest` registration, matching `report:<report_id>:manifest`
ID and a valid registered SHA-256. A missing digest leaves the lookup
incomplete. Call
`get_artifact(artifact_id=artifact.artifact_id, include_content=true, offset=0, expected_sha256=artifact.sha256)`
with the registered manifest ID and hash. Follow `content_page.next_offset`
until null, pinning the same hash on every page. Each page must carry
[non-null `report_verification`](#delivering-registered-report-html).
Also verify the joined UTF-8
bytes against that digest and parse the JSON. Match the manifest's
`report_id` to the ID in the registration and any exact ID requested.
If a listing or manifest check fails or remains incomplete, report the gap. Do not filter or offer versions yet. Retry discovery or ask the user
for an exact ID. Keep any scope constraint in force on either path.

For an ordinary report, the saved scope is the manifest
`run_ids`. For a fixed comparison, use every `run_id` in
`fixed_comparison.candidates`, including failed, cancelled and not-run candidates.
The manifest's `run_ids` lists only successful candidates in that case.
For an explicit ML candidate set, also require exact agreement with
`ml_entry_ids`. ML-only reports have empty run sets and different reports
can cover the same runs. For a specific recording, match the candidate's
`scope_id` in `ml.scopes` and check its `metadata.series_artifact_id`.
This binds the series to that report. To attribute it to a separate
recording, use the original evaluation response or independent evidence
as described by `get_ml_contract` under `guidance.reports`.
Missing evidence cannot establish a match.

When the user explicitly limits the scope, keep only reports whose complete
saved scope equals the requested set. For example, an A+B report never
satisfies a request for only A, even if B failed. Use containment when the
requested scope is unknown. A search using B as a clue should find the A+B
report even when B failed. Compare the complete saved scope, `sections`,
`template_version`, commentary and publication time with the user's identifying
conditions. If more than one version matches, show the run sets and verified
differences. Where section sets differ, identify missing sections or show
the complete sets side by side. For identical sets, use other verified
distinctions such as commentary or analysis. Keep each label and any
displayed ID bound to its verified version and section set through delivery.
Then wait for the user's choice.
Do not pick one silently or regenerate a substitute.

Manifest `sections` are saved IDs. `get_report_sections` describes the current
template. Compare sections using the saved IDs. For original titles or clues
only available in the published HTML, such as a displayed figure, read the
relevant HTML with `get_artifact` using its own verified registration and
the same paging procedure. Use the published headings for titles and inspect
the rendered view for a displayed figure. The embedded `report-data` contains
values behind the views, including evidence for omitted sections. A saved
value alone cannot establish visibility. If a clue cannot be verified,
explain the gap and avoid claiming a match. Use saved IDs for unverified titles.

**HTML verification.** With `get_artifact`, check the
`research_report_html` registration, the exact `report:<report_id>:html` ID
and a valid registered SHA-256. This lookup also works when the HTML is
absent from a run-filtered listing. When using a manifest, verify that
its report ID matches and any `html_sha256` equals the HTML registration's
digest. A missing registration, missing digest or mismatch blocks delivery.
The report ID hashes the payload and cannot verify HTML bytes.

Follow the [report delivery procedure](#delivering-registered-report-html)
with this HTML ID and digest. If no route works, report the delivery failure.
If the original saved sources (`performance.json` or `observations.json`) become
unreadable later, an intact registered HTML is still delivered;
never regenerate it. A changed or missing HTML fails with an explicit artifact error and
no content, without falling back to the manifest, another version or a fresh
report. Lookup and delivery must never start a backtest, publish a report or
rewrite original files and versions.

## Research interpretation and diagnostic providers

`get_run_diagnostics(run_id, scope)` reads verified saved results without fetching
market data or rerunning a strategy. The [observation validation and inspection rules](performance_artifacts.md#performance-scopes-and-provenance)
apply before selecting the requested scope. Omitted scope selects the saved default.
The initial provider adapts six recommendation checks from MaverickMCP commit
`da70d074dcdac5fb21e3b2e6383cfebf391f28b5` (MIT). This is a limited source
adaptation, not an installed Maverick server or its complete analysis engine.
The adapter and distributed license identify the source and changes. Native
TradingDev data remains authoritative; providers receive the original scope and
observations so later diagnostics can use more than these aggregate metrics.
A second, independent provider (`drawdown_contribution`, algorithm version
`drawdown-contribution-1`) reads the same saved equity, timestamp, trade and
account observations. It remains a separate result beside the Maverick rules;
the heuristic thresholds are never converted into a causal policy.

The drawdown provider starts at the first usable saved equity value, excluding
any decline from initial capital to that value. It tracks episodes from a
running peak to recovery or the end of the series and reports up to three,
ranked by descending drawdown amount and then earliest peak.
Only reported segments carry `gap_bridged` and `gap_reason`. These flag
missing or non-finite equity values skipped within the segment's scan.
The provider does not check timestamp spacing or detect absent bars.
An unrecovered episode can have complete observations. Its gap scan
continues through the last saved row even though the reported period ends at
the trough. Each segment carries typed peak/trough/recovery
bar references with saved timestamps when recorded and `null` otherwise, a
closed observation period with an explicit accounting basis, and a bounded
contribution block. Attribution sums
only the net P&L of closed trades whose entry and exit bars are both inside the
peak-to-trough interval; trade `net_pnl` already includes recorded fees, so no
fee is subtracted again. Related-only references separate endpoint containment
from status: trades whose endpoints cross the interval use
`crosses_segment_boundary` regardless of status, while contained open positions
use `open_position_marked_not_realized` and contained trades with an unknown
status use `unknown_trade_status`. The count in `missing_evidence_reason`
includes contained closed trades without a finite `net_pnl`. If a trade omits
either bar index, the provider counts the record in every segment and omits
its reference because overlap is unknown. Both groups are excluded from the
contribution and make attribution `partial` even when the residual is zero.
An invalid saved index, including an explicit null, fails
[observation validation](performance_artifacts.md#performance-scopes-and-provenance)
before the report or `get_run_diagnostics` can compute attribution.
Use the linked inspection procedure to check the registered bytes.

The residual is the peak-to-trough equity change less the contribution.
Only an absolute residual above `1e-9` gets a `residual_reason`. Possible
explanations include open positions marked to market, trades spanning other
periods, other account equity changes or no fully contained contributing trades.
When account history is present, the saved interval changes in equity, cash and
position asset value are reported alongside the residual; legacy or volume-mode
results state
`account_history_unavailable` or `unsupported_volume_accounting`. Volume mode
uses cumulative P&L basis and keeps the drawdown fraction unavailable rather
than dividing by an unstable denominator. A finite zero drawdown uses
`unit="fraction"` only when portfolio-mode peak equity is positive; volume mode
or non-positive equity uses `unit="pnl"` and says the fraction is not
applicable. A finite zero amount is distinct from `unavailable`; absent or
too-short equity produces `unavailable`, not zero. A non-positive peak inside a
segment likewise keeps the fraction unavailable with reason
`non_positive_peak_equity` and reports the amount with `unit="pnl"`.
If a drawdown amount, trade sum, residual or account change overflows, only
the drawdown provider returns `unavailable`. Its `unavailable_rules` identifies
the failed calculation. When only the fraction overflows, the segment retains
its finite amount in `pnl` units with reason `drawdown_fraction_overflow`.
At most eight related trade references are returned per segment. The aggregate
includes qualifying trades omitted by that cap, so the full contribution cannot
be independently recomputed from the capped references alone.

Use a scope with observations. On a walk-forward `test_summary`, the two
built-in diagnostics can both return `unavailable` while `get_run_equity`
fails with `scope_has_no_observations`. Choose a specific train or test fold
and repeat `get_run_diagnostics` there before looking up its bars.
With the same `run_id` and `scope`, match each `bar_index` to the rows from
`get_run_equity` and, when available, `get_run_account_history`. Page through
`get_run_trades` to match the saved `trade_id` values and inspect trades
beyond the sample.

Both built-in providers record the run, scope, saved data identity and algorithm
version. Custom providers may omit those fields in
[`DiagnosticResult`](../src/tradingdev/domain/diagnostics.py). The enclosing
MCP result still identifies the run and scope. Each provider reports its name
and version, findings, evaluated and unavailable rules, and limitations.
Findings carry typed metric evidence and suggested checks.
The inherited thresholds are heuristic review
prompts, not user risk limits or causal evidence. Missing metrics are not zero;
aggregate folds are unavailable; portfolio-return rules do not apply to volume
mode. Trade counts mean closed trades and are not normalized by research duration.
Kelly/risk-reward checks lack a corresponding saved metric and are explicitly
unavailable. No finding is not a suitability verdict. Neither provider diagnoses
market regimes or volatility sensitivity, fetches market data, or starts a run.
Evidence shows what was observed; suggested checks are untested and do not
authorize execution.

Reports with template 29 show segment tables only for findings with segment
evidence. The heading can appear without rows, including in ML-only reports.
Expand **診斷來源、指標依據與適用限制** and the run and scope in the HTML to
read the full diagnostic JSON. Use this evidence or `get_run_diagnostics` to
distinguish a measured zero (`no_drawdown`) from an `unavailable` result.
Zero describes the usable observations only. For example, `[100, null, 110]`
has two usable points and no decline, so there is no segment or gap flag.
In both HTML and MCP, missing flags cannot establish complete coverage.
Check the [saved equity rows](run_artifacts.md#historical-observation-queries)
with `get_run_equity` for that run and scope. Leave time filters unset and
follow `next_offset` through the last page.
Older saved reports and research ZIPs keep their original bytes and template
version.

The normal MCP delivery supplies `analysis` to `generate_report`: `summary`,
`observations`, `hypotheses_and_limits`, `next_steps`, and `references` containing
exact `run_id`/`scope` pairs. Each text is nonblank and at most 4000 characters;
there are at most 32 distinct references, all belonging to the report. A report
with successful results needs at least one reference when analysis is supplied.
References identify what was interpreted, not proof of the prose's truth or
coverage of all scopes. The client must identify unanalysed scopes and explain
every comparison candidate, including failures. CLI accepts `--analysis-json`.
These references bind backtest scopes only. An ML-only report uses empty references
and names the selected entry IDs in its prose; it retains complete ML identities in
the ML evidence block. The backtest diagnostic provider is not an ML evaluator.
A table of ML training and evaluation sources alone can be answered from saved
evidence without producing a report.

The opening HTML section shows this interpretation, followed by inspectable
provider evidence. Analysis and per-scope diagnostics are saved in the manifest
and content identity. Clients providing no interpretation receive an explicit
not-provided notice; the server never invents LLM prose. Supplementary commentary
remains separate. Specific loss-period claims require original evidence; market
condition claims need defined regimes and aligned data. Hypotheses and proposed
experiments remain distinct from observations and do not approve execution.

## Research notebooks and archives

A notebook is a client-authored research summary, not an audit transcript or
execution authorization. The server does not observe messages outside MCP calls.
It keeps one editable current record; exported snapshots preserve chosen versions.
Notebook summaries do not capture client messages. Recorded conversations use the
separate [conversation recording service](#recorded-conversations).

`save_research_note(draft, note_id?, expected_version?)` creates with both optional
fields absent. An update requires both and replaces the complete draft, with an
atomic version check. Read and reconcile after `research_note_conflict`; never
blindly retry with a guessed version. `get_research_notes()` lists metadata with
`offset`/`limit` (default 20, maximum 100); `note_id` reads a complete bounded record
and does not accept nondefault paging. `export_research_note(note_id,
expected_version)` snapshots that selected version without modifying the note or
executing a strategy. A concurrent later edit does not alter the selected snapshot.

The canonical schema is in `domain/research_notes.py`. Draft example:

```json
{
  "title": "BTC strategy research",
  "current_brief": "Compare saved results; a later 4h experiment is pending.",
  "entries": [
    {
      "title": "Backtest review",
      "summary": "Limited sample; volatility sensitivity remains untested.",
      "artifact_ids": []
    }
  ],
  "next_steps": "Agree on an independent period before executing another run."
}
```

Titles allow 120 characters, summary/brief/next-step text 2000 each, at most
24 entries and 10 references per entry. The complete persisted record is capped
at 16384 UTF-8 bytes, including backend ID/version/timestamps; condense long notes.
References are registered `research_report_html` or `execution_confirmation`
artifact IDs, verified on export. A note may be saved before reports exist, but
unknown, missing, changed or unsupported referenced artifacts prevent export.
Keep [paired analysis](paired_comparison.md#出版閱讀與復原) IDs in the note text. Deliver the files separately when requested.

`research_notes` in SQLite stores current note ID, version, title, update time and
JSON document. This additive table does not change existing runs. Export storage:

```text
research_archives/<archive_id>/
  index.html
  research.json
  manifest.json
  reports/1.html
  research.zip
```

The ZIP contains all these files except itself; zero reports is valid. Its reading
page escapes client text and uses relative report links. The manifest records
attachment IDs/types/SHA-256 and every content file hash; its SHA-256 is archive_id.
ZIP metadata is deterministic. At most 20 distinct reports and 64 MiB of content
(including notebook/manifest) or ZIP bytes are accepted. Only the explicit allowlist
is copied: no arbitrary paths, symlinks, credentials, raw datasets or whole-workspace
backup. Embedded report contents remain complete, so sharing includes all data
already embedded in those reports, not only initially visible sections.

Publication stages in a temporary directory, serializes identical archive IDs with
a file lock, then registers `research:<archive_id>:zip` as `research_archive_zip`.
An identical retry verifies existing bytes and registration; conflicting files are
never repaired or replaced. Failed publication removes only newly created files.
Lock files remain for concurrency coordination. No saved notes or archives expire
automatically. Downloads verify registered identity and the exact returned bytes;
they remain readable if original reports later disappear.

HTTP exports return a capability URL using the common
[reading artifact delivery contract](run_artifacts.md#reading-artifact-delivery).
The former archive-only `/research-download/` route is replaced by
`/artifact-download/`; deployments must expose that route and obtain fresh links.
Use `get_research_archive(archive_id)` to refresh a saved ZIP. It verifies
the registered ZIP and checks the embedded manifest identity and note
without reopening the mutable source note or original reports.
For file delivery alone, `get_artifact_download` with the ZIP artifact ID
and registered SHA-256 verifies the ZIP bytes. Issuance can succeed even if
the configured address is unreachable. Check access from the reader's
environment before reporting delivery.
Discover IDs through `list_artifacts(artifact_type="research_archive_zip")`. CLI uses
`archive ARCHIVE_ID`. Missing or changed files fail rather than regenerate.
Stdio and CLI return server-local
`path`/`html_path`, with no fabricated remote URL; reading a saved archive returns
null `html_path` if any separately extracted reading file is missing, changed or
symlinked. The verified ZIP remains independently usable. Without an accessible
URL, share the verified ZIP file or transfer its bytes through a client that
supports binary files. Text pages cannot carry a ZIP. If neither option is
available, report the delivery failure. Extract the entire ZIP and open
`index.html` for offline use.

This archive is a reading package, not a restorable research workspace. Preserve
the original database/files for subsequent result queries. Client summary quality,
correct pending/completed distinctions and relevance need semantic review; hashes
and optimistic versions cannot prove that a user said or approved a statement.

## Recorded conversations

`app.conversation_service.ConversationService` records provider-neutral visible
conversation items supplied by client adapters. It is separate from editable
research summaries and does not observe arbitrary MCP clients. Canonical models
`ConversationRecord`, `ConversationTurn` and `ConversationItem`, with the record
limit `MAX_CONVERSATION_BYTES`, live in `domain/conversations.py`. The export limit
`MAX_EXPORT_BYTES` lives in `adapters/storage/conversation_exports.py`.

`create(provider, model)` creates an empty record. The adapter binds its source
thread before `start_turn(record, prompt)` persists the exact submitted input.
`save(record)` checks the selected version atomically and advances it; an adapter
must use the returned version. Source thread/turn identities, original inputs,
completed items, item order and finished turns cannot be rewritten. A reconnect
loads the existing record rather than creating a summary of earlier messages.
The SQLite `conversations` table is additive and does not change existing notes,
execution records or reports.

Items preserve visible text and selected public provider data, including tool
arguments, results, failures and message phases. Private reasoning, hidden
instructions and authentication material are outside the recording contract.
Adapters must persist partial output during a turn and mark missing or unsupported
evidence explicitly. `outcome` describes execution; `capture_complete` describes
record coverage. A failed model turn can have complete evidence, while an apparently
successful answer can have incomplete evidence. Neither field proves semantic
correctness or human authorization. Capacity errors retain the previous saved
version and must stop further recording rather than silently truncate.

`read(conversation_id)` returns the bounded record; `list(offset, limit)` returns
paged metadata. `export(conversation_id, expected_version)` produces an immutable
snapshot under `conversations/<export_id>/` with `index.html`, `conversation.json`
and a file-hash `manifest.json`. Its identity is the manifest SHA-256. HTML contains
selectable, escaped original text in turn/item order, expandable full tool records,
and clear partial/interrupted status. Assistant messages visibly distinguish
process updates from final replies using the recorded provider phase; missing or
unrecognized phases are labelled as unspecified, never inferred from message order.
Consecutive process updates and intervening tool records share one process block;
replies and unspecified assistant messages remain separate, preserving item order.
Message capture status is separate from that phase. It needs no network or scripts; the JSON link
needs its adjacent file. Exports contain no copied reports or full workspace data.
Sharing exposes all recorded messages and tool contents, including any sensitive
information submitted in those messages.

Publication checks existing snapshot bytes and artifact identity, rejects symlinks
and differing files, and removes only newly created files on failure. Repeated
exports reuse verified bytes when the record and rendered output are unchanged;
later turns or renderer changes produce a new snapshot without replacing earlier
exports. The HTML is registered as `conversation_html`, discoverable through the
existing artifact tools. Paths are local files, not public download URLs. No saved
conversation or export expires automatically; retain the workspace to resume.

The `tradingdev-conversation --workspace PATH` CLI provides `list --offset N
--limit N`, `read CONVERSATION_ID` and `export CONVERSATION_ID --expected-version N`.
It returns JSON and exits nonzero on invalid IDs, stale versions or storage errors.
This storage/reading interface does not itself start a model or import old chats.

### Codex CLI recording adapter

`adapters/clients/codex_session.py:record_turn` drives one text turn through the
installed Codex CLI's stdio app-server. `adapters/cli/codex.py` exposes
`tradingdev-codex`. A new managed conversation fixes the model, reasoning effort
and adapter protocol version in its immutable settings. Subsequent commands select
its ID explicitly; they cannot change those settings or import an arbitrary thread.
The adapter requires the initialize, config/read, thread/start, thread/resume,
thread/turns/list and turn/start methods, plus public item lifecycle events. It opts into the
experimental API; unsupported protocol versions fail rather than fall back to
scraping a UI or reading unrelated session files.

The adapter sets a dedicated working directory and per-conversation Codex SQLite
and log directories under `.conversation-clients/<conversation_id>/`. It uses the
existing Codex profile for authentication and native session persistence, without
copying credentials into exports. Native Codex session data may also reside in that
profile and is required for resume; the reading export alone cannot restore a live
model conversation. Codex's own internal state/logs are not the filtered reading
artifact and must not be included when sharing conversation exports.

A lifetime file lock prevents simultaneous recorder commands for the same ID.
Before resuming, the adapter pages source history, verifies turn identities and
compares complete saved items' text, phases, call arguments and results. Adjacent
tool-call groups are matched by item identity because native history can reorder
parallel calls; calls cannot move across visible message boundaries. Known native
text projections of successful tool results are checked against the full saved
wire result, including the retained prefix, suffix and exact omitted character
count. Omitted source content cannot be independently verified from that projection;
the original captured result remains complete and unchanged in the reading export.
Unknown projections or inconsistent retained evidence fail. Changed,
missing or still-running source history fails before a new input is sent. A stale
running local turn is sealed as interrupted with explicit missing-content status;
if its source ID is known and the source is terminal it can be followed by a new
turn, without rewriting or claiming to recover the partial turn. Unknown source
IDs require a new managed conversation.

Input is saved before turn/start; events arriving before its acknowledgement are
bound and persisted immediately, then checked against the acknowledged ID. Text
deltas save partial output; completed items supply authoritative final text. MCP
arguments, results, errors and progress remain in item order. Reasoning items and
private reasoning deltas are discarded. The adapter checks thread/turn identity,
visible item type and configured MCP server; unexpected events stop the capture
with an explicit issue. Retry errors can be recorded without treating them as
missing data. A terminal event alone does not make unfinished items complete.

Only the configured TradingDev MCP server is enabled for this client; other global
MCP servers, shell tools, plugins, web search, hooks, memories and extra agents are
disabled through per-process/thread overrides. Existing user configuration is not
rewritten. This integration does not add a sandbox guarantee to generated strategy
execution. Noninteractive MCP elicitations receive `cancel`, with both request and
client response saved; no user consent is inferred. Unsupported permission requests
receive an error and stop the turn.

The transport bounds individual JSON frames and uses nonblocking writes. Its direct
child remains unreaped until process-group teardown has been checked on success,
exception and timeout. TradingDev's independently managed research workers are not
cancelled merely because the client closes. Capture failures attempt to export the
last durably saved version. An already-persisted running turn is sealed as
interrupted/incomplete when that save succeeds. If a new input could not be saved,
for example because of capacity, it is absent from the export and earlier complete
turns remain labelled complete. Export failure returns the conversation identity
and reason for later inspection. Normal closure never
deletes a research workspace, conversation or export.
