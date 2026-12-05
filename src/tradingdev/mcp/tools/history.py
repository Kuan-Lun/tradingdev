"""Saved-run discovery, paginated observations, and standard research reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from mcp_types import ToolAnnotations

from tradingdev.app.contracts.common import ErrorResponse
from tradingdev.app.contracts.history import (
    FindRunsResponse,
    HistoryQueryError,
    RunAccountHistoryResponse,
    RunEquityResponse,
    RunExecutionsResponse,
    RunTradesResponse,
)
from tradingdev.app.contracts.reports import (
    ReportAnalysis,
    ReportCommentary,
    ReportResponse,
    ReportSectionCatalog,
)
from tradingdev.app.diagnostic_service import DiagnosticService, RunDiagnostics

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.report_service import ReportService
    from tradingdev.app.trade_history_service import TradeHistoryService


def register(
    mcp: MCPServer, history: TradeHistoryService, reports: ReportService
) -> None:
    """Keep all clients on the same verified historical data services."""
    read_only = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )

    @mcp.tool(annotations=read_only)
    def get_run_diagnostics(
        run_id: str, scope: str | None = None
    ) -> RunDiagnostics | ErrorResponse:
        """Apply heuristic diagnostics to the specified or default saved scope.
        Whole-run checks: get_run_equity. Aggregates are unavailable. Inspect
        trades/equity before specific claims. Suggestions establish neither cause
        nor approval to execute. Regime and volatility effects are unmeasured.
        """
        return DiagnosticService(history).get(run_id, scope)

    @mcp.tool(annotations=read_only)
    def find_runs(
        strategy_id: str | None = None,
        parameters: dict[str, Any] | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> FindRunsResponse | HistoryQueryError:
        """Find saved run/scopes by historical effective parameter subsets.

        Check complete/issues: invalid saved dates omit the whole run (get_run_equity).
        Trials match separately. Select run_id and scope for trades; identical
        parameters can differ in dates, costs, revisions and data. limit 1..500.
        """
        result = history.find_runs(
            strategy_id=strategy_id,
            parameters=parameters,
            symbol=symbol,
            timeframe=timeframe,
            offset=offset,
            limit=limit,
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return FindRunsResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_run_trades(
        run_id: str,
        scope: str | None = None,
        offset: int = 0,
        limit: int = 50,
        status: Literal["open", "closed"] | None = None,
        direction: Literal["long", "short"] | None = None,
        entry_start: str | None = None,
        entry_end: str | None = None,
    ) -> RunTradesResponse | HistoryQueryError:
        """Page paired trades, not orders. Open positions have a mark, not an exit.
        Only entry-time filters omit unknown entries. UTC bounds and missing time
        arrays: get_run_equity. Omit scope for default. Aggregates lack trades.
        limit 1..500.
        """
        result = history.get_run_trades(
            run_id,
            scope=scope,
            offset=offset,
            limit=limit,
            status=status,
            direction=direction,
            entry_start=entry_start,
            entry_end=entry_end,
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunTradesResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_run_equity(
        run_id: str,
        scope: str | None = None,
        offset: int = 0,
        limit: int = 100,
        start: str | None = None,
        end: str | None = None,
    ) -> RunEquityResponse | HistoryQueryError:
        """Page per-bar equity or cumulative volume PnL (no capital), limit 1..500.
        UTC filters take full YYYY-MM-DD days or inclusive instants (naive is UTC).
        Absent bar times allow unfiltered reads; bounds return timestamps_unavailable.
        Across scopes, present bar/benchmark series require strictly increasing UTC
        at common lossless precision. Typed dates including benchmark endpoints use
        canonical UTC (2024-01-02T00:00:00+00:00); order/account times match the bar.
        Violations: performance_artifact_invalid. Bound research also verifies its
        windows (research_evidence_invalid). If only observations fail, get_run_metrics
        can read performance. list_artifacts and get_artifact expose original files.
        """
        result = history.get_run_equity(
            run_id, scope=scope, offset=offset, limit=limit, start=start, end=end
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunEquityResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_run_executions(
        run_id: str,
        scope: str | None = None,
        offset: int = 0,
        limit: int = 50,
        status: Literal["filled", "ignored", "rejected"] | None = None,
        side: Literal["buy", "sell"] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> RunExecutionsResponse | HistoryQueryError:
        """Read saved order attempts, fill costs and before/after account states.

        One reversal fill may close and open positions. OHLC are bar references;
        requested_price precedes slippage, filled_price is simulated. Before/after
        equity uses request price. Time identifies the bar, not an intrabar fill.
        Simulated VectorBT balances, not exchange margin. After run and bounds verify
        (get_run_equity), check availability before interpreting empty records.
        An absent ledger returns before time filtering. Never infer missing orders.
        side filters fills only. limit 1..500.
        """
        result = history.get_run_executions(
            run_id,
            scope=scope,
            offset=offset,
            limit=limit,
            status=status,
            side=side,
            start=start,
            end=end,
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunExecutionsResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_run_account_history(
        run_id: str,
        scope: str | None = None,
        offset: int = 0,
        limit: int = 100,
        start: str | None = None,
        end: str | None = None,
    ) -> RunAccountHistoryResponse | HistoryQueryError:
        """Page end-of-bar cash, free cash, signed position, asset value and equity.
        Equity/asset value use bar close. Generic VectorBT accounting excludes
        exchange margin, funding and liquidation. Run/date checks: get_run_equity.
        Check availability before interpreting empty states: absent ledgers
        return before time filtering. No replay. limit 1..500.
        """
        result = history.get_run_account_history(
            run_id, scope=scope, offset=offset, limit=limit, start=start, end=end
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunAccountHistoryResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_report_sections() -> ReportSectionCatalog:
        """Discover available report sections, their meanings and suggested recipes.

        Recipes are optional. The client chooses sections and writes interpretation;
        the backend renders saved evidence. Read section descriptions before choosing
        ledger (order/account reconciliation) or trades (paired-trade PnL).
        """
        return ReportSectionCatalog.model_validate(reports.get_report_sections())

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def generate_report(
        run_ids: list[str] | None = None,
        sections: list[str] | None = None,
        commentary: list[ReportCommentary] | None = None,
        comparison_job_id: str | None = None,
        analysis: ReportAnalysis | None = None,
        ml_entry_ids: list[str] | None = None,
        ml_ranking_metric: str = "ic_mean",
        ml_allow_parameter_axes: bool = False,
        ml_allow_mixed: bool = False,
        ml_require_verified_baseline: bool = False,
    ) -> ReportResponse | ErrorResponse:
        """Select run_ids (1..8) or comparison_job_id, never both. The comparison
        parent must be terminal with a complete ledger. Every candidate and failure
        reason remains visible even with [] or no
        successes. All run scopes must verify (get_run_equity). Each successful
        child must match the snapshot's UTC sequence (get_strategy_contract, core).
        Invalid snapshot times or mismatched verified timelines:
        comparison_report_invalid.

        ML alone or with either: select 1..50 distinct ml_entry_ids from evaluate_signal
        or rank_candidates(metric="signal.<name>"). Pass <name> as ml_ranking_metric.
        ML is cost-free signal research. Never infer run links or missing series.
        get_ml_contract covers ML options and frozen market checks.

        get_report_sections lists sections/recipes. Default: standard plus selected ML,
        ['ml'] for ML alone. [] omits optional sections. Overview leads ordered details;
        switching needs a detail section. Even [] embeds all loaded scopes, configs,
        trades and equity in the shared HTML.
        Pointwise series stay separate. For native analytics errors omit metrics.
        Give analysis with summary, supported observations, hypotheses_and_limits,
        next_steps and exact run/scope references ([] for ML alone, name ML IDs).
        Cover every candidate and identify unanalysed scopes. Inspect evidence before
        loss/regime claims. Missing analysis is labelled. Commentary is plain text
        (20 entries, 20,000 characters total).

        No strategy rerun or market download. Returns an artifact and server-local path.
        Use get_artifact_download or verified get_artifact pages for remote delivery.
        Give the readable link, selected IDs/scopes and navigation_instructions in
        the final answer. Preserve report and sources after shutdown.
        """
        result = reports.generate_report(
            run_ids,
            sections=sections,
            commentary=[item.model_dump() for item in commentary]
            if commentary is not None
            else None,
            comparison_job_id=comparison_job_id,
            analysis=analysis.model_dump() if analysis is not None else None,
            ml_entry_ids=ml_entry_ids,
            ml_ranking_metric=ml_ranking_metric,
            ml_allow_parameter_axes=ml_allow_parameter_axes,
            ml_allow_mixed=ml_allow_mixed,
            ml_require_verified_baseline=ml_require_verified_baseline,
        )
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        return ReportResponse.model_validate(result)
