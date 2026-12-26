"""Saved-run discovery, paginated observations, and standard research reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from mcp_types import ToolAnnotations

from tradingdev.app.contracts.common import ErrorResponse
from tradingdev.app.contracts.history import (
    FindRunsResponse,
    HistoryQueryError,
    RunAccountHistoryResponse,
    RunCasesResponse,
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
from tradingdev.app.diagnostic_service import RunDiagnostics  # noqa: TC001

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
        """Saved thresholds and drawdowns (default scope; no aggregates).
        At most three segments, eight related trade references each. Check gap flag
        and residuals. Only closed trades whose entry and exit bars fall within
        peak-to-trough contribute; open-position reason is for contained trades.
        No causal/regime claims or authorization. Verify trades/equity.
        """
        return reports.diagnostics.get(run_id, scope)

    @mcp.tool(annotations=read_only)
    def find_runs(
        strategy_id: str | None = None,
        parameters: dict[str, Any] | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> FindRunsResponse | HistoryQueryError:
        """Find saved scopes by effective parameter subset (limit 1..500).
        Trials match separately. Select run_id and scope before trades:
        dates, costs, revisions and datasets may vary. No rerun.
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
        """Read saved position/trade records with UTC dates and stable pagination.

        Paired trades; an open position's final mark is not an exit fill.
        Inclusive entry-time bounds work alone or at one instant.
        Dates: get_strategy_contract(section="research").
        With bounds, a missing time array gives timestamps_unavailable; unknown
        entries are skipped. Without bounds they remain. Default: saved scope;
        aggregate folds have no trades. limit 1..500. Reads saved results only.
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
        """Read aligned saved per-bar equity or cumulative volume-mode PnL.

        Inclusive bar-time bounds work alone or at one instant. No matching rows:
        empty page. Missing time array with a bound: timestamps_unavailable.
        Dates: get_strategy_contract(section="research"). limit 1..500.
        Volume mode reports cumulative PnL without initial capital.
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
        reconstructs absent records. A recorded ledger without times returns
        timestamps_unavailable for date filters. Either inclusive bound alone or
        equal instants are valid.
        Calendar syntax: get_strategy_contract(section="research").
        limit 1..500. side filters fills only.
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
        account ledger; absent records stay unavailable without replay. A recorded
        ledger without times returns timestamps_unavailable
        for date filters. Either inclusive bound alone or equal instants are valid.
        Calendar syntax: get_strategy_contract(section="research"). limit 1..500.
        """
        result = history.get_run_account_history(
            run_id, scope=scope, offset=offset, limit=limit, start=start, end=end
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunAccountHistoryResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_run_cases(
        run_id: str,
        scope: str | None = None,
        trade_id: int | None = None,
        case_id: str | None = None,
    ) -> RunCasesResponse | HistoryQueryError:
        """Signal cases saved by the original backtest execution, never
        re-downloaded or re-simulated. Viewing never reruns a strategy.
        Volume is unsupported. Omit scope for default. Walk-forward: train/test
        fold even by ID (test_summary lacks observations).
        case_artifact_missing: no registered file despite scalar observations
        (legacy/optimization). missing_model_evidence: see
        get_strategy_contract(section="runtime").
        Lists and windows are bounded excerpts. No ID: fills, costs, rejections.
        empty_reason=no_trades: no event qualified. Check fills:
        get_run_trades/get_run_executions. Both IDs: invalid_history_query.
        trade_id: first saved match. case_id reaches a rejected attempt that has
        no trade. Detail: OHLC, signals, positions. Each target applies on its bar,
        one bar after the close signal. Stops/take-profits may fill on a decision bar.
        Successful not_selected keeps selection. trade_not_found: absent trade,
        listing skipped. Others return a possibly empty list.
        trade_outside_saved_cases: trade exists, no case selected.
        Unknown case_id gives case_not_found and proves nothing about trades.
        """
        result = history.get_run_cases(
            run_id, scope=scope, trade_id=trade_id, case_id=case_id
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunCasesResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_report_sections() -> ReportSectionCatalog:
        """Section IDs and recipes. Omit sections unless explicitly chosen.
        Topics and missing data do not count. See ledger for order/account
        reconciliation and trades for paired PnL.
        Client interprets. Server renders saved data.
        For previously published reports do not call generate_report.
        Compare verified manifests via list_artifacts/get_artifact for discovery.
        If several match, show differences including missing sections where
        sets differ and wait for the user's choice.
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
        """Render saved evidence. For existing reports use get_artifact by ID
        or list_artifacts by description/run. Never rerender for lookup.

        Use run_ids (1..8) OR comparison_job_id. ML may accompany either or
        stand alone. Select 1..50 distinct ml_entry_ids from rank_candidates
        (signal.<metric>) or recorded evaluate_signal results. For the same
        score pass the bare name as ml_ranking_metric. Never infer model/run
        links. ML is cost-free signal research, not a backtest. HTML omits
        pointwise signal rows. Never recompute missing series.
        A referenced signal_evaluation missing a required column
        (including either IC reason) causes report_generation_failed
        on generation and reuse even if ML is hidden. See get_ml_contract for
        ml_ comparison options and frozen market checks.
        For fixed comparisons use a terminal parent job ID with a complete ledger
        even if all failed. Every candidate including failed/cancelled/not_run
        reasons stays visible before any selected overview. Switching needs a
        loaded result and a detail section.
        Omit sections unless explicitly selected. Topics and missing data
        don't count. Default full standard + selected ML (['ml'] for ML alone).
        Use get_report_sections IDs in detail order or [] to omit optional
        sections. Even [] embeds all loaded scopes/config/trades/equity.
        Section selection never redacts data.
        Supply analysis with summary, evidence-based observations,
        hypotheses_and_limits, next_steps and references. Nest exact backtest
        run_id/scope pairs in analysis.references, never at top level. For ML
        alone use [] and name entry IDs in prose. Explain each candidate,
        identify unanalysed scopes and inspect evidence for loss/regime claims.
        Absent analysis is marked. Optional commentary is separate plain text
        (max 20 entries, 20,000 total characters).
        Returns artifact and local path. No strategy run or market download.
        Verify HTML via get_artifact or get_artifact_download. Include link,
        selected IDs/scopes and navigation_instructions in the final answer.
        Preserve reports and sources after shutdown.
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
