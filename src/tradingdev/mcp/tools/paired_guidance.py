"""Shared operating instructions for the nested and flat comparison tools."""

SIGNAL_SELECTION = """\
Signal: artifact_id, column. IDs: get_evaluation_series_page. Match IC type or
realized_return (pre-cost forward market return). Page/export standard folds:
forward_return is ineligible. Both modes reject irregular/unequal UTC spacing.
Match settings except candidate; integer horizon>=1, window>=2. Missing/non-string
producer tags fail loading; empty/unknown block inference. caller_array can pass;
tags cannot prove origin."""

COMPARISON_RULES = """\
Equal known frequencies, >=20 finite pairs. A/B share stationary bootstrap blocks.
Descriptive: valid pairs across gaps are adjacent, cadence=unsupported allowed; p
descriptive only. Inference: complete shared UTC day/hour grid, producer tags. Each
side stays finite at shared times after its first finite value, even in the other's
warm-up. A full grid cannot establish stationarity or coverage.
reps 100..10000, seed>=0, block_size>=1 (finite as float) or null (auto),
0<confidence<1. Unavailable: reason/next_step; pre-alignment counts are placeholders.
Bad schema: tool error. Request/publication errors guide recovery.
Optional Markdown + offline HTML (date filter/sort/full export); no signed URLs.
Verify via get_artifact or locally. Lost IDs: list_artifacts. Blocked? Ask operator."""

SAVED_SERIES_DESCRIPTION = f"""\
Mean(A)−mean(B), shared UTC; no fill/rerun. Product rejects extra top-level keys.
Use listed tools, else known IDs/scopes or full server.
Run/benchmark: readable run_id; benchmarks: benchmark_mode. Default
run/product scope: omitted/null/empty; history/analyze_run_statistics: omitted/null.
find_runs lists folds; test_summary has no rows. Run needs signal mode.
get_run_equity: stored returns. Pairing derives only whole missing series from each
side's equity/positive capital; individual nulls stay gaps.
Run/run, run/product, product/product match init_cash, periods_per_year, risk_free_rate.
Fees/instruments/spans may differ. Volume products can qualify. Read via
list_artifacts(run_id, artifact_type="performance_json") and get_artifact.
Each zero_cost needs price_artifact_id; scope ignored. Find raw_price_series via
list_artifacts or ask operator to register. No cache import. UTC-midnight daily
returns pair only with run/zero_cost. Hash checks bytes only.
verified_out_of_sample needs two research-verified kind=run test scopes; reuse unknown.

{SIGNAL_SELECTION}

{COMPARISON_RULES}"""


def signal_series_description(*, has_saved_series_tool: bool) -> str:
    """Refer to shared rules only if the host registered the tool that carries them."""
    intro = (
        "Pointwise IC/returns. Empty ID fails. Instruments, datasets and label "
        "periods may differ. Signals: in_sample_or_unknown."
    )
    if has_saved_series_tool:
        return (
            f"{intro} IDs: get_evaluation_series_page. "
            "Rules/options/recovery: compare_saved_series."
        )
    return f"{intro}\n\n{SIGNAL_SELECTION}\n\n{COMPARISON_RULES}"
