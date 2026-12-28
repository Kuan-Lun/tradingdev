# Execution Plans

Preparation, confirmation and submission contracts. For the executable request
format, see [Execution Manifest](run_artifacts.md#execution-manifest); for
strategy authoring and revision eligibility, see [Strategy Contract](strategy_contract.md).

## Execution Plans and Confirmation Documents

`ExecutionPlan` schema version 3 binds a unique 32-character `plan_id`, the full
single execution or comparison manifest, `original_config_path`, the matching
`PreflightReceipt` or `ComparisonPreflightReceipt`, `ApprovedResearch`,
`ConfirmationDocument`, timezone-aware `created_at`/`expires_at`, and `plan_hash`.
The hash covers canonical JSON of every field except itself. The document and
preflight hashes must identify the same manifest; the document also identifies
the same plan. Plans currently expire one hour after preparation. The content
does not change when approval state changes.

`save_research_evidence(draft)` first stores the client-authored explanation and
returns a compact ID/hash receipt. All four MCP preparation tools require this
`evidence_id`, replacing their former inline `presentation` argument. Preparation
loads the record, binds every effective parameter and captures the current execution
policy; the plan retains its own full copy. Deleting or replacing the original draft
does not change an existing plan. Binding rejection returns
`research_evidence_binding_invalid` with `required_parameter_bindings` and
`required_parameter_paths`; corrections require a newly saved record.

`PreflightService` performs offline preparation in a supervised child with a
60-second default budget covering imports, configuration resolution, execution-mode
and parameter binding checks, generated signal-contract checks, manifest
serialization and [optional synthetic cases](#optional-synthetic-cases). Process
cleanup has its own deadline. The request contains only
`kind` and `arguments`. MCP and the worker share research-bound request DTOs;
`arguments.research` preserves explicit choices and always includes its `kind`. Supplied `research.start_date` and `research.end_date` reach the worker as resolved UTC instants. Optimization split dates and explicit walk-forward windows retain their separate calendar-day rules.
Omitted optional choices are not serialized as `null`. The worker resolves the
research against the selected strategy before capturing the manifest; it cannot
inherit bundled example dates. Before dispatch, optimization fills omitted research
bounds from the splits, also when inheriting a revision. The worker checks them against the
[training and test dates](strategy_contract.md#research-inputs-and-simulation-policy). MCP preparation no longer accepts the former flat market/date arguments,
`minimum_history_bars` or `sample_bars`. It does not load cached or remote market
data, run a formal or historical backtest, train a model or serialize performance
results.

Generated strategies use the existing fixed 80- and 240-row synthetic fixtures
with the captured base execution parameters. These check the returned DataFrame,
input preservation and the `signal` contract, including values in `{-1, 0, 1}`.
They do not prove the requested trading semantics, absence of look-ahead or
sufficient warm-up for real history. Standalone bundled strategies receive
configuration, execution-mode and parameter checks without calling `fit` or
`generate_signals`.
Training-dependent signal execution is deferred until formal training. Optimization
checks candidate bindings without evaluating any candidate's historical objective;
a successful plan does not imply that a rankable objective will be available.

The version 2 receipt records:

- `manifest_hash` and `elapsed_seconds`. The parent records elapsed time for
  the overall preflight, including any optional simulation and timeout recovery,
  before temporary-file cleanup.
- `checked_paths` includes `configuration`, `execution_capabilities`,
  `parameter_binding` and `manifest_serialization`. Generated strategies and
  every fixed-comparison candidate, including bundled ones, also record
  `signal_contract`. Optimization adds `candidate_binding`.
- `synthetic_fixture_rows` lists the fixture sizes used for the signal checks.
  It is empty for standalone bundled strategies.
- `signal_check`: `synthetic_contract_passed`, `deferred_until_training` or
  `bundled_not_executed`, together with `training_requirement`;
- `parameter_combinations_checked`: the number of parameter combinations whose
  bindings were checked, not the number of backtests or performance trials;
- `not_checked` lists `historical_data`, `backtest_engine`, `training` and
  `performance`. The required checks do not certify historical execution.
  The engine can still run on synthetic data for a separate illustration.

There are no market windows, fold coverage, trade counts or profitability claims
in this evidence. A fixed comparison instead uses `ComparisonPreflightReceipt`
schema 1, binding the bundle hash and ordered candidate IDs to individual schema 2
receipts. The outer `elapsed_seconds` measures the overall preflight as timed by
the parent. [PreflightService._result](../src/tradingdev/app/preflight_service.py)
replaces only this value. Each `candidates[].receipt.elapsed_seconds` runs
from the same start in worker preparation until that receipt is built. The
worker checks the entire comparison before building the first receipt.
Neither the cumulative values nor their differences measure individual
candidate preparation time. Read the overall duration from the MCP response's
`preflight.elapsed_seconds`. The comparison HTML and text show the cumulative
child times. The prepared chat summary omits both timings.
Use `get_execution_plan(plan_id)` to retrieve the status and any job ID.
When presenting a `ready` plan after preparation or lookup, quote
`confirmation_summary` verbatim only after
[delivering the complete confirmation HTML](#plan-states-and-confirmation-delivery).
For other states, report the saved status and any job ID without seeking approval.
The explicit walk-forward confirmation shows
each complete [UTC split](strategy_contract.md#strategy-walk-forward-settings).
The confirmation identifies what remains unchecked, including data coverage, usable
folds, training, execution costs and performance. After execution, `get_run_metrics`
reports the observed range and counts for the selected scalar scope. For individual
rows, use [historical observation queries](run_artifacts.md#historical-observation-queries).
Approval launches immediately. If the cutoff is still in the future, market loading
fails. For Binance Vision, wait until the UTC day containing the cutoff has ended.
Approve while the plan is valid and the source can supply the requested period.
Data or execution failures can still occur after a successful preparation.
To retry a failed job or replace an expired, unsubmitted plan, prepare and approve a new plan.

Temporary requests, responses and tool caches live in an independent directory,
outside regular run history. The child's `TMPDIR`, `TMP` and `TEMP` also point
inside that directory without changing the parent's environment. Successful,
failed and timed-out workers are stopped and verified before files are deleted.
If process cleanup cannot be verified, the directory is retained and the operation
reports failure; file cleanup failure is also an error. Preparation publishes no
regular job or run. For generated strategies, imports, constructor inspection and
synthetic calls additionally use the shared Linux container boundary described in
the [strategy security model](strategy_contract.md#security-model). Bundled
comparison candidates run their synthetic checks as trusted host code.
Host-worker termination alone is insufficient cleanup evidence when it owned
containers.

The plan schema is version 3; the confirmation-document schema remains version 2.
First submission checks the [fixed manifest](run_artifacts.md#execution-manifest),
research, source, policy, confirmation files and expiry. A compatible plan keeps its
saved cutoff. An unsupported plan requires fresh preparation and approval.

Within a research draft, `ConfirmationPresentation` accepts model-authored title, summary and
`parameter_descriptions`. Description keys are JSON pointers relative to captured
constructor arguments; each value contains a label, explanation and optional
unit, never an executable parameter value. Labels must distinguish values and
cover every scalar, null or empty-container leaf, including nested bundled
`config`/`fit_config` and the union of effective optimization or fixed-comparison
candidate leaves. Fixed comparisons display every complete constructor, selection
rationale and candidate check evidence separately; common settings appear once.
Candidate presentation and strategy loading share the same pure parameter merge:
partial objects preserve unnamed captured fields, empty objects preserve an
existing object, and non-object values replace the complete entry. Each search
group displays its merged candidate values; it does not present a partial
override as a complete replacement. Missing or extra descriptions and duplicate
labels are rejected during binding with `research_evidence_binding_invalid`,
`required_parameter_bindings` and `required_parameter_paths`. Save corrected
evidence and prepare again; wording repairs do not require a new strategy revision.
Model units do not rescale captured values.

The backend builds a version 2 typed document with fixed strategy, market, parameters,
execution, validation, optimization, preflight and limitations sections.
Non-applicable sections remain explicit. Known cost/rate semantics have backend
formatters; unknown effective setting fields fail preparation rather than being
silently omitted. Model explanations are labelled separately from backend
values and successful-check evidence. Parameter/settings keys and YAML are not
the user interface. Both text and HTML render the same document; technical
identity and file paths are outside the main explanation, in HTML details and
machine metadata. New optimization plans confirm full UTC split days.
The dates are fixed at preparation. Actual bar counts depend on what loads after approval. The HTML is offline, escapes text and disables scripts.

Market-type applicability follows the registered capabilities of the effective
`data.requirements.market.source`, rather than the default `data.source`.
Sources that do not use `data.market_type`, including Yahoo Finance and Binance
API, show that setting as not applicable. The stored, unused value remains in
HTML technical details and the captured configuration; it is not presented as
the instrument's market type. Existing saved confirmations are not rewritten.

When research provenance is present, market, period, capital, costs and annualization
fields identify their origins. The document separately displays the saved outline,
the observed-UTC-daily-return basis and unavailable sampling reasons. Technical
details include the saved strategy name, policy version, annualization decision,
and any selected revision/config hash. The model's presentation title remains a
separate HTML page title. Research provenance does not prove that the Python
implements the outline. Saved research adds conditions, actions, formulas, variable
units, parameter-value provenance and source claims to the same typed document.
These are client explanations, not a backend proof of equivalence with arbitrary
strategy code. The full document retains the versioned execution policy; its short
chat summary uses the policy's selected plain-language assumptions. Program checks
retain their stated coverage.

`execution_plans/<plan_id>/confirmation.txt` and `confirmation.html` preserve the
reviewable documents. The HTML is registered as `execution_confirmation` under
`<plan_id>:confirmation_html`, without a run ID. Reads verify plan identity and
both saved file digests. File publication and SQLite updates are separate
resources; publication rolls back its new directory on handled failure.

### Optional Synthetic Cases

Viewing cases is optional. It does not approve a plan, change its expiry or
start a job. The following rules govern case generation during preparation.

- For a single execution using a generated strategy, preparation attempts to
  run the shared engine on the same 240-row synthetic frame that passed the
  signal checks. Optimization
  uses the captured base execution parameters. The example provides no evidence
  about a searched candidate. The simulation may compute metrics in memory.
  Preparation neither returns nor saves performance metrics. The example
  illustrates only the observed outcomes on that fixture and cannot verify
  historical fills, costs or liquidity.
- Standalone bundled plans save an unavailable notice. A strategy requiring a
  trained model has no applicable model before approval. Generated strategies
  declare `unknown` training requirements. These examples never call `fit` or
  validate training-dependent behavior.
- Fixed comparisons save no case files. Successful preparation checks both
  synthetic fixtures for every candidate, including bundled strategies.
  [Preparation](../src/tradingdev/app/research_preparation.py) stops at the
  first candidate failure. A declared `training_requirement="required"`
  blocks comparison before the loop. A generated strategy marked `unknown`
  can still need training and fail later. Inspect it with `get_strategy`.
  If the user wants walk-forward evaluation, confirm the
  [validation settings](strategy_contract.md#strategy-walk-forward-settings)
  before using `prepare_walk_forward`.

`PreflightService.prepare` [sets `NUMBA_DISABLE_JIT=1`](../src/tradingdev/app/preflight_service.py)
for the preflight worker only. For a single execution, the
[worker's `main`](../src/tradingdev/adapters/execution/preflight_worker.py)
first saves a complete response with the mandatory receipt and an unavailable
notice, then runs just the case builder under a separate short budget.
The Python signal handler enforcing this budget can be delayed by native
calls.
A simulation failure, an invalid optional binding or expiry of that budget
yields an unavailable reason. Validation of the resulting payload and atomic
replacement of the checkpoint run under the overall worker deadline. Even if
the simulation finishes on time, a timeout before replacement can leave only
the unavailable checkpoint. The worker can also exit normally with that
checkpoint if optional work raises an exception, including a failed final
write before atomic replacement. The parent can then accept the original
receipt with the time-limit notice even if simulation finished. This recovery
applies to the worker response. Once the service publishes plan files, the
write and registration requirements below still apply.

[`PreflightService`](../src/tradingdev/app/preflight_service.py) returns
evidence only on `success: true`. It validates the manifest, receipt and any
case bindings and checks that the manifest kind matches the request.
On normal completion a well-formed `success: false` propagates the worker's
code and message, including validated guidance for a training-mode rejection.
A missing or non-Boolean `success` yields `invalid_preflight_response`.
Timeout recovery requires verified process cleanup and a valid success
response in that invocation's result file after cleanup. The worker can
replace the checkpoint while stopping. The parent does not verify when
that replacement occurred. It discards both rejections and
invalid responses and reports `preflight_timeout`.
The service does not compare each resolved input with the original request
arguments. The saved response may contain the earlier notice or completed
cases. An early timeout without a valid response, unverified process
cleanup or failed temporary-file
cleanup blocks preparation. A failed mandatory check or invalid worker response
also blocks preparation. If rendering cases raises `OSError` or `ValueError`,
the service attempts to render an unavailable notice. Other rendering exceptions
can prevent preparation without a notice. Failure to render the notice, write
the files or register them prevents publication.

#### Reading a case

See [`CaseEvidence` and `SyntheticCase`](../src/tradingdev/domain/confirmation_cases.py)
for the `cases.json` schema and bounds. Behavior and untriggered lists cover
only the bars in each displayed window.

Each case keeps 8–40 bars, at most two numeric indicator columns, and at most
two windows per plan. The first window starts up to three bars before the first
non-zero signal (or at the first bar when no signal exists); when that would
leave fewer than eight bars, it starts at the last eight bars of the fixture
instead, which can be more than three bars before the signal. A second window
covers the remaining final bars (8–16) only when they are separate and contain a
fill, rejection or open position. A fixture shorter than eight bars reports
`insufficient_synthetic_bars` rather than failing preparation.

At bar N's close, `signal` is the strategy decision. The synthetic
`target_position` gives the intended direction at that close. It follows
the current signal in signal mode and with `signal_as_position` in volume
mode. Otherwise volume mode carries the last nonzero direction through zero
signals. In [saved historical cases](run_artifacts.md#saved-trade-cases),
the target instead describes the direction applied after the delay.

An ordinary signal order, if filled, uses bar N+1's open as the price basis.
The order to liquidate a remaining position uses the final close as its
price basis. A final-bar entry or reversal followed by liquidation appears
in the behavior list even though `position_after` shows the final flat
position. The SVG shows at most one outcome marker per bar, for fills or a rejection. Read the table to
distinguish a reversal from the subsequent liquidation on the same bar.
HTML and text show each fill's side, price, label, fee and slippage cost,
or the reason for an unfilled attempt. For fill sizes, signal-bar links
or the requested price of an unfilled attempt, use the
`application/json` descriptor in `get_execution_plan_cases` and
[verify the saved file](#binding-and-reading-the-saved-files).

For stop references, triggering ranges and execution costs see
[Signal and Execution Semantics](strategy_contract.md#signal-and-execution-semantics).
In signal mode the displayed slippage cost explains the difference
between requested and filled prices times size, in absolute terms.
Do not deduct it again. In volume mode the charge is separate.

Only a fill with reason `signal` links to the preceding bar via `signal_bar_index`.
Both `engine` and `terminal_liquidation` leave that link null. Only the separate
end-of-data closing fill counts as `terminal_liquidation`. Signal mode identifies
it by execution ID and classifies other fills using the prior signal, position
change, requested price and stop rules. A stop at the open retains priority
even when its price matches the signal exit. In signal mode `engine` is
also a fallback. For example, a same-side reduction does not match
`_signal_requested`. Neither the label nor a missing signal-bar link
identifies the specific trigger. Volume mode uses recorded
entry and exit reasons, grouping stop exits, stop re-entries and monthly loss
exits under `engine`. For example, with re-entry enabled, a nonzero shifted
signal and order size can reopen a position at the stop bar's close, even in
the opposite direction, if the monthly loss limit allows it. Both fills carry
`engine`, unlike a regular next-open reversal.

In signal mode a non-filled attempt, including `ignored`, carries the requested
price and `status_info` or the status as fallback. Only the last such attempt
per bar is retained. The builder checks every bar before selecting windows.
If any bar has both a fill and an unfilled attempt, even outside the excerpts,
the entire preview becomes unavailable with `case_evidence_failed`.
This includes an unfilled ordinary order followed by successful liquidation
on the last bar. If the liquidation order itself fails to close the full
position, simulation fails earlier with `case_simulation_failed`.
Confirmation can continue without cases under the
[plan verification rules](#binding-and-reading-the-saved-files). The display label
`拒絕` marks an unfilled attempt. Volume cases do not record rejections.
Timestamps are explicit UTC.

#### Binding and reading the saved files

For an available preview, the [case builder](../src/tradingdev/domain/confirmation_cases.py)
includes the manifest hash (strategy revision and effective parameters), fixture
identity (ID, rows, timeframe, start and a digest over timestamps and OHLCV),
effective execution settings, execution-policy version and case-algorithm
version in a binding hash. An unavailable notice can omit fixture identity.
The worker and parent require a fixture identity for available cases and
compare every supplied identity to the current fixture. When the optional
builder returns cases without an identity, the worker substitutes an
unavailable notice and keeps the required receipt. A normal worker response
that still contains such cases fails parent validation.
The case availability statement in the confirmation document is
covered by `plan_hash`. Case data, the binding and the file digests are
verified separately. The binding identifies the manifest and omits the plan ID.
Two plans with the same manifest can have equivalent evidence.

Each single-execution plan publishes `cases.json`, `cases.html` and `cases.txt`
in the plan directory, including when only an unavailable notice and known
rules can be shown. Their registration types are `confirmation_cases`,
`confirmation_cases_html` and `confirmation_cases_text`. Exclusive creation
prevents replacement by another publisher. Automated preflight cleanup leaves
them intact. The HTML has an offline SVG chart with signal and fill markers
above the table when cases are available. Both offline views contain the
disclaimer `假設示意，非歷史回測、非績效證據。` and no scripts.
[`render_case_documents`](../src/tradingdev/adapters/presentation/confirmation_cases.py)
enforces 256 KiB each for HTML and JSON and 64 KiB for text.

- Preparation and `get_execution_plan` may return a
  [`CaseSummary`](../src/tradingdev/app/contracts/plans.py) from registration
  metadata alone. Descriptors can point to an unavailable notice. An available
  summary does not verify file contents. A detected registration or metadata
  error can produce `cases.reason="case_integrity_failed"` in a successful plan
  response. Keep the plan status and handle the preview failure separately.
- Before relying on the evidence, call `get_execution_plan_cases(plan_id)`.
  It first verifies the saved plan and the digests of both main confirmation
  files. With no case registrations it returns an unavailable reason without descriptors,
  as for fixed comparisons and older plans. Otherwise it checks all three
  canonical files against their registered digests. It parses the same bounded
  `cases.json` bytes it verified. It compares the binding's manifest hash
  with the plan's, recomputes the binding digest and compares the fixture
  identity with the current fixture when supplied. This does not independently
  compare the copied strategy ID, revision, source hash or execution settings
  with the manifest. Even older available cases require `binding.fixture`.
  If absent, structured case lookup fails without changing the original files
  or the plan's approval state. A registration summary can still say available.
  Partial registrations, failed integrity checks or a fixture mismatch block
  lookup. Success returns bounded summaries and three descriptors.
- An unavailable preview (`available=false`) can still be a successful lookup.
  A failed lookup (`success=false`) such as `execution_plan_invalid` can reflect
  damage to the case files or the main confirmation. An MCP error can also
  leave the caller without a structured response. In all three situations,
  explain the failure and check `get_execution_plan(plan_id)` separately.
  To continue without a preview,
  require a ready plan and deliver its verified confirmation HTML. Otherwise
  follow the [confirmation delivery rules](#plan-states-and-confirmation-delivery).
- Each file is verified separately. If a file changes after its read, the
  current response can still describe the verified snapshot. A later lookup
  or download checks the file again and can fail.
- Only structured lookup reports `stale=true` when the saved case algorithm
  differs from the current version. This leaves plan approval and expiry
  unchanged. Treat the case as a historical illustration and disclose the
  warning separately when delivering it. Saved HTML and text retain their
  original wording and gain no current warning on download. For example, v1
  notices can imply that every signal fills and that slippage always adjusts
  the price. The `confirmation-case-v2` notices distinguish conditional fills,
  price bases and mode-specific costs. Saved fill labels and cost explanations
  may differ from current rules.
- To deliver a file, use its descriptor ID and SHA-256 from `get_execution_plan_cases` with
  [HTTP delivery](run_artifacts.md#reading-artifact-delivery) or `get_artifact`
  paging. HTTP issuance and download each check the selected registration,
  file type, canonical path, absence of symlinks, size limit and digest.
  Text paging reads UTF-8 from the registered path without those HTTP
  eligibility checks. Pass the descriptor's `sha256` as `expected_sha256`
  on every page to verify the file bytes. Disclose any HTTP policy rejection
  even if text delivery succeeds. Neither route checks the plan, other case
  files or the fixture binding.

### Plan states and confirmation delivery

Plan states are `ready`, `awaiting_confirmation`, `submitting`, `submitted`,
`cancelled`, or `failed`. A retained `.approval.lock` and state comparison
serialize transitions; only one submission reservation can be active. The plan
stays `ready` while the user reads it. Before first submission, the service checks expiry and
current executable-source integrity and the saved execution policy before reserving
and again before submitting. A policy change requires a newly prepared plan.
Lookup preserves the saved document and its HTML and text files. It renders
`confirmation_summary` from that document with the installed renderer, so
the chat wording can change after an upgrade. Older main confirmation files
can still imply that no engine ran, even when preparation ran the optional
synthetic simulation. The current summary refers to the formal backtest.
Before a first launch,
the [retired optimization policies](run_artifacts.md#execution-manifest) require
fresh preparation and approval, even if the plan still says `ready`.
An internal server-owned challenge binds the submission to the same plan content;
the client is responsible for truthfully relaying user consent. Repeating a
successful submission returns its original job ID rather than launching twice.
The deterministic job ID equals the plan ID. If worker launch succeeds but the
final `submitted` state write fails, the response still identifies that job and
warns about the pending state update. Plan lookup retains `submitting` and exposes
the job ID. A later confirmation request can reconcile an existing job only when
its manifest matches and it has a complete worker-control identity; it records
`submitted` and returns the same job without another launch. Failed launches or
queued records lacking that identity remain inspectable through the returned job
ID but are not reported as successfully started work.

Successful preparation and lookup return a
[`PlanResponse`](../src/tradingdev/app/contracts/plans.py) with
`confirmation_summary` and a nested `ConfirmationArtifact` in
`confirmation_artifact`. MCP clients can inspect the corresponding tool's
`outputSchema` through `tools/list`. The artifact descriptor
binds the registered HTML to its saved SHA-256 and server-local storage path; it is
not a user-facing link. For the separate `cases` summary, see
[case verification](#binding-and-reading-the-saved-files). The former
`confirmation_link`, `html_path` and top-level `artifact_id` response fields are
removed. Clients must refresh tool schemas and consume the descriptor; stored plans
and confirmation files are unchanged.

For HTTP delivery, call `get_artifact_download` with the descriptor's artifact ID
and `sha256` as `expected_sha256`, then present its `download_url` unchanged.
Tell the reader when the link expires using `download_expires_at` (Unix seconds).
The plan's approval deadline is its own `expires_at`. Refreshing the link leaves it unchanged.
The [reading artifact delivery contract](run_artifacts.md#reading-artifact-delivery)
defines verification, expiry, refresh and deployment requirements.

When the short link is unavailable or cannot be opened, call `get_artifact` with
the descriptor's artifact ID, `include_content=true` and its `sha256` as
`expected_sha256` on every page, starting at zero. Follow `content_page.next_offset`
until null and preserve the concatenated UTF-8 text exactly; a partial page or
model-reconstructed HTML is not delivery. The target depends on file access. A
verified shared original is sufficient: when `server_path` is known readable by the
user, those hash-bound reads verify that exact file and it is delivered and linked
as-is, without a copy. A private server path requires a complete verified copy:
save the bytes through the host's file/attachment mechanism and verify the saved
bytes against the descriptor hash before linking that copy. Link `server_path`
only when that exact path is accessible to the user; stdio or HTTP transport alone
does not establish file access. The artifact tool documents paging bounds and
failures.

Present one readable HTML link, preserving the exact destination and encoding
special path characters. Once a client copy is delivered, omit the inaccessible
server path. Reading MCP text alone or formatting a path as a link cannot
establish delivery. A synthetic case preview cannot replace the confirmation.

When presenting a `ready` plan after preparation or `get_execution_plan`, explain
any failure to verify or deliver the complete confirmation and stop. Withhold
`confirmation_summary` even on request. Do not claim the document is readable,
seek approval or launch a job. A pending plan remains `ready`, waiting for confirmation.
Delivery retries keep the plan state and expiry unchanged. Use the same artifact
ID and hash and restart paging at offset zero.

If the reader cannot open the file but the saved plan and both confirmation
files are intact, a later explicit refusal (`decline`) or revision request
(`revise`) can still cancel the pending plan. A revision requires a new plan,
complete HTML delivery and fresh approval. If either saved confirmation file
is missing or fails its digest check, lookup, structured case preview and
cancellation fail with `execution_plan_invalid`. Do not report a cancellation.
The same checks block an initial approval and prevent a repeated approval
from returning the job. Earlier delivery cannot establish current file integrity.

Full confirmation text remains in the saved plan; it is not copied into ordinary
tool responses. The short summary starts with the model's
strategy explanation, omits the title and saved name, and includes capital/cost
origins plus annualization settings, sampling basis and the inclusive bar-timestamp
boundaries of the research interval. Only after delivering the complete HTML
may the assistant quote `confirmation_summary` verbatim, end the turn and wait
for the user to review it. Reading or transferring the artifact does not
submit a job or extend plan expiry.

`submit_execution_decision(plan_id, decision)` relays an explicit later user reply.
The client must verify and deliver the HTML and obtain explicit later consent
before calling `approve`. The server checks the plan and saved files but cannot
prove delivery or human consent.
`approve` submits the fixed manifest; `decline` cancels without running;
`revise` cancels and returns `confirmation_adjustment_requested`, requiring a new
plan and fresh confirmation after changes. Questions, ambiguous replies and the
initial task request are not approval. Conversation waiting leaves the plan
`ready`; there is no five-minute form deadline, but the one-hour plan lifetime
still applies. With the saved plan and files intact, lookup can recover a submitted job ID
and repeating approval returns that job even after expiry.

The server trusts the assistant to convey the user's decision; it cannot prove
human consent from a tool argument. Source and effective-setting checks, internal
submission reservations and duplicate-job prevention remain enforced. The former
native MCP form tool is removed. Direct backtest CLI commands remain explicit
execution requests and do not use this conversation workflow. The
`tradingdev-codex` conversation client uses TradingDev MCP and follows the same
preparation, review and conversational confirmation workflow as other MCP clients.
