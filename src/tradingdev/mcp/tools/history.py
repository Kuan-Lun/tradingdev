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
        trades/equity before specific claims. Suggestions are untested experiments.
        They establish neither cause nor approval. Regime and volatility are unmeasured.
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
        """Page equity or cumulative volume PnL (no capital), limit 1..500.
        Verify all scopes. Each bar/benchmark series must strictly increase at a
        lossless common precision. Typed dates require canonical UTC (for example
        2024-01-02T00:00:00+00:00); coverage endpoints validate individually.
        Bad saved times or ledger/bar mismatches give performance_artifact_invalid.
        Bound research also verifies windows (research_evidence_invalid).
        Bad request bounds give invalid_history_query.
        Filters need a YYYY-MM-DD prefix and saved times (timestamps_unavailable).
        A date-only end includes the whole UTC day, even beyond the ns range.
        Instants are inclusive, naive UTC. If only observations fail, use
        get_run_metrics. Find originals with list_artifacts/get_artifact.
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
        """Choose sections using their descriptions or optional recipes. Ledger shows
        orders/accounts; trades shows paired PnL. Supply your interpretation;
        the backend renders saved evidence.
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
        """Choose run_ids (1..8) or comparison_job_id. ML works alone or with either:
        use 1..50 distinct ml_entry_ids from evaluate_signal(record=True) or
        rank_candidates with signal.<metric>. Pass its bare name as ml_ranking_metric.
        ML scores exclude backtest costs. Never infer model/run links or missing
        series. get_ml_contract covers ml_ options and frozen market checks.
        Terminal comparison parent ID and complete ledger required. HTML lists all
        candidates and failed/cancelled/not_run reasons even with no successes
        or sections=[].
        All run scopes must verify (get_run_equity), even with sections=[].
        For successful children, invalid snapshot dates or a mismatch with a
        verified child timeline return comparison_report_invalid. If generation fails,
        use list_artifacts and digest-verified get_artifact for an existing HTML
        matching the requested sources and settings.

        Choose sections via get_report_sections: standard plus selected ML by default
        (ML alone: ['ml']). Order or omit details with []. Overview leads if selected.
        Switching needs a detail. Even [] embeds all loaded
        scopes/config/trades/equity and selected ML. Supply analysis with summary,
        evidence-based observations, hypotheses_and_limits, next_steps and exact
        run/scope references (ML-only: empty references, name the entry IDs).
        Explain each candidate; identify unanalysed scopes. Specific loss/regime claims
        require inspected evidence. Missing analysis is visibly not provided.
        Optional labelled plain-text commentary: 20 entries, 20,000 characters total.
        Returns artifact and path without rerun/download. Deliver the link, selected
        IDs/scopes and navigation_instructions. Keep reports and sources after shutdown.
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
