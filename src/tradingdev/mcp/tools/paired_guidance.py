"""Shared operating instructions for the nested and flat comparison tools."""

SIGNAL_SELECTION = """\
Signal: artifact_id, column. IDs: get_evaluation_series_page.
Pair like ICs or realized_return (pre-cost forward market return). Page/export folds:
forward_return is ineligible; absent eligible columns unavailable. Both modes
reject irregular/unequal UTC spacing. Match settings except candidate; integer
horizon>=1, window>=2. Missing/non-string producer tags fail loading; empty/unknown
blocks inference. caller_array can pass; tags cannot prove origin."""

COMPARISON_RULES = """\
Match known frequencies; >=20 finite pairs. Descriptive allows value/grid gaps and
cadence=unsupported; descriptive p only. Inference: complete shared UTC day/hour grid,
producer tags. Each side must stay finite at shared times after its first finite value,
even during the other's warm-up. Stationarity/coverage unverified.
reps 100..10000, seed>=0, block_size>=1 (finite as float) or null (auto),
0<confidence<1.
Unavailable: reason/next_step; pre-alignment counts are placeholders. Bad schema:
tool error. Fix invalid_comparison_request options. Follow publication errors.
Optional Markdown + offline HTML (date filter/sort/full export); no signed URLs.
File lookup/read needs list_artifacts/get_artifact."""

SAVED_SERIES_DESCRIPTION = f"""\
Mean(A)−mean(B), shared UTC, no fill/rerun. StrictMCPServer rejects
unknown top-level keys. Use lookups below if listed, else known IDs/scopes or the
full server.
Run/benchmark: readable run_id; benchmark needs benchmark_mode. Run/product default
scope on omitted/null/empty; history/analyze_run_statistics on omitted/null only.
find_runs lists folds; test_summary has no rows. Run needs signal mode.
get_run_equity: saved returns. Pairing derives absent series from equity.
Run/run, run/product and product/product match init_cash, periods_per_year,
risk_free_rate. Fees/instruments/spans may differ. Volume product can qualify.
Inspect via list_artifacts(run_id, artifact_type="performance_json") and get_artifact.
Each zero_cost needs price_artifact_id; scope ignored. Find raw_price_series via
list_artifacts or ask an operator to register prices. No cache import. UTC-midnight
daily returns pair only with run/zero_cost. Hash checks bytes only.
verified_out_of_sample needs two research-verified kind=run test scopes; reuse unknown.

{SIGNAL_SELECTION}

{COMPARISON_RULES}"""


def signal_series_description(*, has_saved_series_tool: bool) -> str:
    """Refer to shared rules only if the host registered the tool that carries them."""
    intro = (
        "Pointwise signals. Empty ID: tool error. Matching settings may span "
        "instruments, datasets and label periods. Signals: in_sample_or_unknown."
    )
    if has_saved_series_tool:
        return (
            f"{intro} IDs: get_evaluation_series_page. "
            "Eligibility/modes/options/recovery: compare_saved_series."
        )
    return f"{intro}\n\n{SIGNAL_SELECTION}\n\n{COMPARISON_RULES}"
