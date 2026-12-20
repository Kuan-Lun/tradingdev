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
        """Signal cases saved by the original backtest execution, never re-downloaded or
        re-simulated. Viewing never reruns a strategy. Volume is unsupported.
        Legacy and optimization runs lack cases (case_artifact_missing).
        Omit scope for default. For walk-forward select train/test fold even
        with ID (test_summary has no observations).
        Omit trade_id and case_id for selection limits and summaries with fills,
        costs and rejections. Excerpts cannot represent performance.
        trade_id gets first saved match. case_id picks a window and reaches a
        rejected attempt that has no trade. Both IDs give invalid_history_query.
        Only a match adds OHLC, signals and positions by bar.
        Signals are close decisions. Saved targets apply after a one-bar delay
        already reflected in each row.
        Existing stops or take-profits can fill independently on a decision bar.
        For not_selected, trade_outside_saved_cases means a trade outside
        the excerpt. trade_not_found means no such trade. An unknown
        case_id gives case_not_found and proves nothing about trades.
        """
        result = history.get_run_cases(
            run_id, scope=scope, trade_id=trade_id, case_id=case_id
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunCasesResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_report_sections() -> ReportSectionCatalog:
        """Section IDs and optional recipes. Omit sections for full defaults unless
        the user explicitly selects them. Topics and missing data do not count.
        Read descriptions for ledger (order/account reconciliation) and trades
        (paired-trade PnL). Client interprets. Server renders saved data.
        For a previously published version, do not call generate_report.
        Follow list_artifacts and get_artifact to verify the original.
        If several match, list differences including missing sections for each
        version and wait for the user's choice.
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
        """Render saved evidence: run_ids (1..8), comparison_job_id, or ML entries.

        run_ids and comparison_job_id are mutually exclusive. ML can stand alone or
        accompany either: select 1..50 distinct ml_entry_ids from rank_candidates
        with a signal.<metric> or from recorded evaluate_signal results. For the
        same score, pass the bare name as ml_ranking_metric. Never infer model/run
        associations.
        ML is cost-free signal research, not a backtest;
        unsaved series stay unavailable.
        If a currently referenced signal_evaluation fails validation for a missing
        required column (including either IC reason), generation and reuse return
        report_generation_failed even if ML is hidden. Do not recompute the rows.
        Recover published HTML by artifact_id without rerendering. For a known
        report_id use report:<report_id>:html. Otherwise follow list_artifacts
        for verified manifest lookup and resolve ambiguity before delivery.
        Pin HTML sha256 (not report_id) as expected_sha256. For shared paths,
        get_artifact(include_content=true, limit=1) checks all bytes. Link the
        original. For copies pin every page and verify joined UTF-8. For HTTP
        use get_artifact_download.
        The HTML omits pointwise signal rows.
        Read get_ml_contract for ml_ comparison options and frozen market checks.
        A comparison needs a terminal job and complete ledger; every candidate,
        including failed/cancelled/not_run reasons, remains visible with any sections.
        Use its parent job ID even when zero candidates succeeded.

        Omit sections unless the user explicitly selects them. Analysis topics
        and missing data do not count. Default is full standard + selected ML
        (['ml'] for ML alone). Use get_report_sections IDs in detail order or
        [] to omit optional sections.
        Fixed candidates precede the selected overview. Switching requires a loaded
        result and a detail section.
        Every report embeds all loaded scopes/config/trades/equity even with []; section
        selection does not redact data. Supply analysis with summary, evidence-based
        observations, hypotheses_and_limits, next_steps and references. Nest exact
        backtest run_id/scope pairs in analysis.references. Never pass references
        at top level. For ML alone use [] and name selected entry IDs in prose.
        Explain each candidate; identify unanalysed scopes. Specific loss/regime claims
        require inspected evidence. Missing analysis is visibly not provided.
        Commentary is optional supplementary plain text, labelled
        separately from calculations (at most 20 entries, 20,000 total characters).
        Returns an artifact and local path; no strategy or market download runs. Deliver
        the link with selected IDs/scopes and the returned navigation_instructions
        in the final answer, not only an intermediate message. Preserve reports and
        source evidence after server shutdown.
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
