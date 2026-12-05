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
        """Inspect bounded heuristic findings with saved metric evidence and limits.

        Omit scope for the default. All scopes must verify (see get_run_equity);
        aggregates lack diagnostics. Suggestions are untested, not causes or approval.
        Inspect trades/equity for specific claims; regimes/volatility are unmeasured.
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
        """Read per-bar equity or volume cumulative PnL (no initial capital).
        Bounds need YYYY-MM-DD prefixes (invalid_history_query). Naive is UTC.
        End dates exclude next midnight, even beyond ns range; instants are inclusive.
        Filters without bar times: timestamps_unavailable. All recorded typed times
        must be canonical UTC (2024-01-02T00:00:00+00:00). Each bar/benchmark
        series must increase at a common lossless resolution, in every scope.
        Violations: performance_artifact_invalid. Bars outside approved windows:
        research_evidence_invalid. Check the approved interval/fold or trial split.
        If only observations fail, use get_run_metrics. For original text, page
        get_artifact with the registered expected_sha256.
        limit 1..500.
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
        (get_run_equity),
        an absent ledger returns unavailable before time filtering. Never infer
        missing orders. side filters fills only. limit 1..500.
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
        """Read saved end-of-bar cash, free cash, signed position and equity.

        Equity/asset_value use bar close. This is VectorBT generic accounting,
        not exchange margin, funding or liquidation balances. After run and bounds
        verify (get_run_equity), an absent legacy/volume ledger returns unavailable
        before time filtering. No replay. limit 1..500.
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
        """Report on 1..8 run_ids or a terminal comparison_job_id, never both.
        ML alone or with either: select 1..50 distinct ml_entry_ids via rank_candidates
        (signal.<metric>) or recorded evaluate_signal results. Pass the bare metric.
        ML is cost-free signal research. Never infer run links or missing series.
        get_ml_contract covers ML options and frozen market checks.
        Use the parent ID even with zero successes. A complete ledger retains every
        candidate and failed/cancelled/not_run reason.

        get_report_sections lists choices. Default: standard plus selected ML, ['ml']
        for ML alone. [] omits optional sections. Fixed candidates lead, overview
        precedes ordered details; switching needs details. Even [] embeds all loaded
        scopes, settings, trades, equity and selected ML snapshots. Pointwise ML
        rows stay separate.
        Run verification (see get_run_equity) precedes sections. For fixed comparisons,
        snapshot bar times (get_strategy_contract, core) must match each verified
        child's UTC sequence or yield comparison_report_invalid, even for [].
        If native analytics fail, retry without the metrics section.
        Analysis needs summary, evidence-based observations, hypotheses_and_limits,
        next_steps and exact run/scope references ([] for ML alone; name ML IDs).
        Cover each candidate and identify unanalysed scopes. Ground loss/regime
        claims in inspected evidence. Missing analysis is labelled. Optional
        plain-text commentary: 20 entries, 20,000 characters total. No rerun or
        download. In the final answer deliver the readable link, selected IDs/scopes
        and navigation_instructions. Preserve report and sources after shutdown.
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
