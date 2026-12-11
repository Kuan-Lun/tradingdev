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

        Omitted scope selects the saved default; aggregate scopes are explicitly
        unavailable. Suggestions are untested experiments, not causes or approval.
        Market regimes/volatility sensitivity are not measured by this provider.
        Read trades/equity for specific claims. For invalid dates in any scope, see
        get_run_equity. If only observations fail, get_run_metrics can read performance.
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

        Each matching scalar scope has a row. Select run_id and scope for trades. Dates,
        costs, revisions and data can differ. Invalid times in any scope omit the run
        (issues, complete=false). See get_run_equity. For a known run, get_run_metrics
        can read intact performance. limit 1..500. No rerun.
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
        """Read paired trades. For order attempts use get_run_executions.

        Open positions have a final mark without an exit fill. Filter by entry
        time, including both exact bounds. See get_run_equity for whole UTC days,
        request precision and saved-time checks. Omit scope for the saved default.
        For an aggregate, choose an available_scopes entry. limit 1..500. No replay.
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

        Before scope selection, a validation failure in the saved performance or
        observations bundle returns performance_artifact_invalid. Bar/ledger
        times, benchmark series and coverage endpoints require canonical UTC (e.g.
        2024-01-02T00:00:00+00:00); bar and benchmark series must increase at one
        lossless resolution. If only observations fail, get_run_metrics can still
        read intact performance.
        Bounds start YYYY-MM-DD. A date-only start includes UTC midnight; a date-only
        end excludes the following midnight, which must be representable. Exact bounds
        are inclusive. Padded fractions can require ns; beyond nine digits precision
        may truncate. Whole days can lie outside int64 ns. Unrepresentable bounds
        give invalid_history_query.
        With bound research, bars outside an approved window cause
        research_evidence_invalid. limit 1..500. Volume is PnL without capital.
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
        availability for missing ledgers. See get_run_equity for saved-time checks
        and UTC filter syntax and precision. No reconstruction. limit 1..500.
        side filters fills only.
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
        account ledger. See get_run_equity for saved-time checks and UTC filter
        syntax and precision. No replay. limit 1..500.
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
        """Render saved evidence: run_ids (1..8), comparison_job_id, or ML entries.

        Choose run_ids or comparison_job_id. Use ML alone or with either:
        1..50 distinct ml_entry_ids from rank_candidates (signal.<metric>) or
        evaluate_signal(record=true).recorded.entry_id. For the same score, pass the
        bare name as ml_ranking_metric.
        ML is cost-free signal research, not a backtest. Never infer model/run
        associations. See get_ml_contract for ml_ options and frozen market checks.
        A series reference is optional. Even with [], a cited manifest (inspect via
        get_evaluation_series_page by artifact_id) must match its candidate/settings
        or return report_generation_failed. All run scopes must verify; get_run_equity
        explains date/window errors. For QuantStats see get_report_sections.
        Comparisons retain all outcomes/reasons from a terminal parent and complete
        ledger, even with no successes. For comparison_report_invalid, check
        get_job_status for comparison.candidates or detail_error. Successful child
        IDs let get_run_equity read full times for comparison with the parent
        snapshot. A workspace operator can inspect its receipt and snapshot.

        get_report_sections lists choices. Omit for standard plus selected ML (ML
        alone defaults to ['ml']). Order details or use [] for none. Selected overview
        comes first; switching results needs detail. Scopes/config/trades/equity stay
        embedded. Supply analysis with summary, evidence-based observations,
        hypotheses_and_limits, next_steps and exact run/scope references. ML-only:
        empty references; name selected entries. Explain each candidate and identify
        unanalysed scopes. Specific loss/regime claims require inspected evidence.
        Missing analysis is labelled. Optional plain-text commentary is distinct from
        calculations (20 entries, 20,000 characters total). No run or market download.
        Deliver readable HTML, selected IDs/scopes and navigation_instructions in the
        final answer. The returned path is server-local.
        Pin the producer's artifact_id and sha256. For a lost ID, page list_artifacts
        (artifact_type=research_report_html) and match any known hash. Without the
        original hash, get_artifact(report:<id>:manifest) gives artifact.sha256;
        read all manifest pages with that expected_sha256. Require report_id == <id>
        from report:<id>:html and matching selections/evidence before using html_sha256.
        Stop on conflict; clarify ambiguity. Use navigation from the verified manifest
        or HTML introduction. Deliver via get_artifact_download or follow get_artifact
        for a verified accessible original or copy. Keep reports and sources.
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
