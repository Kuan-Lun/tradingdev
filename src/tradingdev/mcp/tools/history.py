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
        """Derive heuristic findings from saved evidence. All observations must verify.
        Omit scope for default. Aggregate diagnostics are unavailable; select a scalar
        fold. Check trades/equity before specific claims. Untested suggestions grant
        no approval. Regimes and volatility sensitivity are unmeasured.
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
        Invalid observations exclude that run. Check issues and complete. Select
        run_id and scope: dates, costs, revisions and datasets may differ.
        Each optimization trial is a match. limit 1..500. No strategy rerun.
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
        """Page original paired trades; open positions have a final mark, not an exit.
        All observations must verify. Omit scope for default; aggregates lack trades.
        Entry bounds include exact timestamps or the whole UTC end date (YYYY-MM-DD).
        UTC filters skip trades lacking entry time; a scope without timestamps
        returns timestamps_unavailable for any time filter. limit 1..500.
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
        """Page original equity or volume-mode cumulative PnL (no initial capital).
        All observations must verify. UTC bounds include explicit timestamps or
        the whole UTC end date (YYYY-MM-DD). Filtering needs saved times. limit 1..500.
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

        Distinct from paired trades: one reversal fill may close and open positions.
        OHLC are bar market references, requested_price is before slippage, and
        filled_price is simulated execution. Equity marks before/after at the
        request price. Time identifies the bar, not an exact intrabar execution.
        Generic VectorBT accounting is not an exchange margin wallet. Check
        availability: legacy/volume results may not record this ledger. Never
        reconstructs absent records. All observations must verify. Time filters need
        timestamps on recorded streams; UTC end dates include the day, times the
        exact instant. Side filters fills only. limit 1..500.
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
        not exchange margin, funding or liquidation balances. Check availability
        before interpreting an empty page; old or volume-mode results have no
        account ledger. All observations must verify. Stream filters need
        timestamps. UTC bounds include exact instants or whole end dates. limit 1..500.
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
        """Use 1..8 run_ids or one comparison_job_id. ML can accompany either or stand
        alone. A terminal comparison needs its final ledger; show every candidate and
        failure/cancellation/not-run reason, even with zero successes or sections=[].
        Select 1..50 distinct ml_entry_ids via rank_candidates (signal.<metric>) or
        evaluate_signal(record=True). Use the bare name as ml_ranking_metric.
        Cost-free ML is not a backtest. No inferred run links. Unsaved series stay
        unavailable; an invalid cited series blocks publication even if hidden.
        ML flags and frozen market checks: get_ml_contract().guidance.reports.

        get_report_sections lists views. Default: standard + ML if selected, or
        ['ml'] for ML alone. [] hides optional views. All loaded scopes, settings,
        trades, equity and selected ML stay embedded. Every run’s observations and
        performance, including hidden benchmarks, must verify. Successful comparison
        children must match the snapshot’s ordered bars. Fixed candidates come first,
        otherwise overview if selected. Switching requires runs and a detail view.
        Analysis needs summary, observations, hypotheses_and_limits, next_steps and
        references to analysed run/scope pairs ([] for ML alone or zero successes).
        Cover every candidate, name ML entries and unanalysed scopes. Ground specific
        claims in inspected evidence. Missing analysis is labelled. Commentary:
        20 entries, 20,000 chars. Deliver the readable link, IDs/scopes and returned
        navigation_instructions in the final answer. Preserve reports and sources
        after shutdown. No strategy rerun or market download.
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
