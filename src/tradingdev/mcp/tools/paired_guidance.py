"""Shared operating instructions for the nested and flat comparison tools."""

SIGNAL_SELECTION = """\
Signal IDs: get_evaluation_series_page. Pair like ICs or realized_return (pre-cost
forward market return). Page/export standard folds; forward_return is ineligible.
Both modes need equal regular UTC spacing. Match settings except candidate; integer
horizon>=1, window>=2. Missing/non-string producer tags fail loading; empty/unknown
block inference. caller_array can pass; tags cannot prove origin."""

COMPARISON_RULES = """\
Equal known frequencies, >=20 finite pairs. Descriptive allows gaps/cadence=unsupported;
p descriptive only. Inference: complete shared UTC day/hour grid, producer tags. Each
side stays finite at shared times after its first finite value, even in the other's
warm-up. See limitations for bootstrap assumptions.
reps 100..10000, seed>=0, block_size>=1 (finite as float) or null (auto),
0<confidence<1. See unavailable.next_step. Optional Markdown/offline HTML, no signed
URLs. Verify locally or via get_artifact; lost IDs: list_artifacts or operator."""

SAVED_SERIES_DESCRIPTION = f"""\
Mean(A)−mean(B), shared UTC; no fill/rerun. Use listed tools, else known IDs/scopes
or full server. Run/benchmark need readable run_id; benchmarks need benchmark_mode.
Default run/product scope: omitted/null/empty; history/analyze_run_statistics:
omitted/null. find_runs lists folds; test_summary has no rows. Run needs signal mode.
get_run_equity: saved returns. Pairing derives a missing whole series from that side's
equity/positive capital; individual nulls stay gaps.
Run/run, run/product, product/product match init_cash, periods_per_year, risk_free_rate.
Fees/symbols/spans may differ; volume products can qualify. Read performance_json
via list_artifacts(run_id, artifact_type) and get_artifact.
zero_cost: price_artifact_id, ignores scope. raw_price_series: list_artifacts or
operator registration (no cache import). Midnight UTC daily; only run/zero_cost.
Check price source/period independently; retain selector for run ID, omitted in results.
verified_out_of_sample needs two research-verified run test scopes; reuse unknown.

{SIGNAL_SELECTION}

{COMPARISON_RULES}"""


def signal_series_description(*, has_saved_series_tool: bool) -> str:
    """Refer to shared rules only if the host registered the tool that carries them."""
    if has_saved_series_tool:
        return (
            "Match column/settings except candidate, equal regular UTC, >=20 finite "
            "pairs. Inference: complete shared UTC days/hours, producer tags, each "
            "side finite at shared times after its own warm-up. Known IDs or "
            "get_evaluation_series_page. See unavailable.next_step; lost files: "
            "list_artifacts or operator. Details: compare_saved_series if listed."
        )
    return f"{SIGNAL_SELECTION}\n\n{COMPARISON_RULES}"
