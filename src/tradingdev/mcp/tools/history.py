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
        """Saved signal backtest cases. No market downloads or strategy reruns.
        Volume unsupported. Scope defaults. Walk-forward needs train/test
        fold even by ID (no test_summary bars). case_artifact_missing means
        no registered file despite scalar observations (legacy/optimization).
        missing_model_evidence: get_strategy_contract(section="runtime").
        Bounded excerpts cannot represent overall behavior or performance.
        Omit IDs for summaries and selection. A match adds bars with OHLC,
        signals, targets and actual positions. Target is flat at scope bar 0,
        then prior close signal (possibly outside excerpt).
        Stops/take-profits can fill on decision bars.
        empty_reason=no_trades means no event qualified. Check get_run_trades
        and get_run_executions. trade_id selects first saved match. Use case_id
        for rejections without trades. Both IDs give invalid_history_query.
        not_selected keeps selection. trade_not_found skips listing (absent trade).
        Other lists can be empty. trade_outside_saved_cases means existing
        trade omitted. case_not_found says nothing about trades.
        """
        result = history.get_run_cases(
            run_id, scope=scope, trade_id=trade_id, case_id=case_id
        )
        if result.get("success") is False:
            return HistoryQueryError.model_validate(result)
        return RunCasesResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_report_sections() -> ReportSectionCatalog:
        """Current sections and recipes. See ledger for order/account reconciliation,
        trades for paired PnL. Interpret saved data.
        For previously published reports do not call generate_report. Exact ID alone
        uses get_artifact HTML. Compare verified manifests for searches or constraints
        per list_artifacts/get_artifact. If several match show missing sections or full
        sets, other differences if identical. Keep labels/IDs bound to versions and
        wait for the user's choice.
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
        """Render saved evidence. Never rerender for lookup. Use get_artifact by ID or
        list_artifacts by description/run (page and verify all unfiltered
        research_report_manifest entries before matching, even with a run ID).

        Use run_ids (1..8) OR comparison_job_id. ML optional or standalone. Select
        1..50 distinct ml_entry_ids from rank_candidates (signal.<metric>) or recorded
        evaluate_signal results. Pass the bare name as ml_ranking_metric to match.
        No implied model/run link. ML is cost-free signal research, not a backtest.
        HTML omits pointwise rows. Never recompute missing series. Missing required
        signal_evaluation columns (including either IC reason) cause
        report_generation_failed on generation/reuse even if ML hidden. See
        get_ml_contract for ml_ options and frozen market checks.
        Fixed comparisons need a terminal parent ID and complete ledger, even if all
        failed. Show all candidates and failed/cancelled/not_run reasons before
        overview. Switching needs loaded result and detail section.
        Omit sections unless explicitly selected. Topics or missing data don't count.
        Default full standard + selected ML (['ml'] for ML alone). Use
        get_report_sections IDs in detail order or [] to omit optional sections. Even
        [] embeds all loaded scopes/config/trades/equity. No redaction.
        Give analysis with summary, evidence-based observations, hypotheses_and_limits,
        next_steps and references. Put exact run_id/scope pairs in analysis.references,
        never at top level. ML alone uses [] and prose entry IDs. Explain each
        candidate. Flag unanalysed scopes. Check loss/regime evidence. Absent analysis
        marked. Optional plain commentary (max 20 entries, 20,000 characters total).
        Returns artifact and local path. No strategy run or market download. Verify
        HTML via get_artifact or get_artifact_download. Deliver link, selected
        IDs/scopes and navigation_instructions in final answer. Preserve reports and
        sources after shutdown.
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
