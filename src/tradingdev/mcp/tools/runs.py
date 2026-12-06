"""Run MCP tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mcp_types import ToolAnnotations

from tradingdev.adapters.storage.performance import PerformanceArtifactError
from tradingdev.app.contracts.common import (
    DEFAULT_PAGE_LIMIT,
    ErrorResponse,
    Page,
    PageLimit,
    PageOffset,
)
from tradingdev.app.contracts.optimization import (  # noqa: TC001
    OptimizationTrialsResponse,
    SelectionEvidencePage,
)
from tradingdev.app.contracts.research import (
    CompareRunsResponse,
    MetricCatalogResponse,
    MetricQueryError,
    RunMetricsResponse,
    RunResponse,
    RunScopeSelection,
    RunSummary,
)
from tradingdev.app.contracts.statistics import (
    StatisticsAnalysisResponse,
    StatisticsQueryError,
)

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.run_service import RunService
    from tradingdev.app.statistics_service import StatisticsService


def register(mcp: MCPServer, service: RunService) -> None:
    """Register run tools."""

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_runs(
        strategy_id: str | None = None,
        revision_id: str | None = None,
        offset: PageOffset = 0,
        limit: PageLimit = DEFAULT_PAGE_LIMIT,
    ) -> Page[RunSummary]:
        """Discover completed run identities; get_run reads metrics and scope choices.

        Exact filters precede paging; order is created_at descending, run_id ascending.
        total counts matches; follow next_offset. Restart at offset=0 after inventory
        changes because pages do not retain a cross-call snapshot.
        """
        return service.list_runs_page(
            strategy_id=strategy_id, revision_id=revision_id, offset=offset, limit=limit
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_run(run_id: str) -> RunResponse | ErrorResponse:
        """Read a run summary; use display_metrics for ready-to-present values.

        On invalid performance, the identity retains detail_error and empty metrics.
        Read available metric IDs and their definitions with get_run_metrics.
        """
        payload = service.get_run(run_id)
        if payload.get("success") is False:
            return ErrorResponse.model_validate(payload)
        return RunResponse.model_validate(payload)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def compare_runs(
        selections: list[RunScopeSelection],
        metric_ids: list[str] | None = None,
    ) -> CompareRunsResponse | MetricQueryError | ErrorResponse:
        """Compare saved pairs distinct after resolving scope. Omit scope for default,
        metric_ids for summaries. Invalid benchmark dates fail as in get_run_metrics.
        Check metric_compatibility and reasons, source, units and settings.
        Folds retain valid_count.
        Prefer display_metrics. Label legacy raw values with saved units if known.
        For rolling_trace, page its artifact_id with get_artifact(include_content=true)
        and locate the trace with json_pointer.
        """
        payload = service.compare_runs(
            [(item.run_id, item.scope) for item in selections],
            metric_ids=metric_ids,
        )
        if payload.get("success") is False:
            if "available_metric_ids" in payload:
                return MetricQueryError.model_validate(payload)
            return ErrorResponse.model_validate(payload)
        return CompareRunsResponse.model_validate(payload)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_metric_catalog(
        mode: str | None = None,
    ) -> MetricCatalogResponse | ErrorResponse:
        """Discover current metric IDs, units, meanings, and optimization direction.

        Optional mode is signal or volume. Historical runs retain their own
        definitions; get_run_metrics returns that saved snapshot.
        """
        payload = service.get_metric_catalog(mode)
        if payload.get("success") is False:
            return ErrorResponse.model_validate(payload)
        return MetricCatalogResponse.model_validate(payload)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_optimization_trials(
        job_id: str,
        offset: PageOffset = 0,
        limit: PageLimit = DEFAULT_PAGE_LIMIT,
    ) -> OptimizationTrialsResponse | ErrorResponse:
        """Page grid positions and recorded outcomes, with separate test status.

        completed counts fully observed trials; rankable requires a finite objective.
        Overflow: null, metric_outside_numeric_range. search_complete needs all
        trials observed. The leader uses observed trials. Pages verify all hashes;
        completed scopes can still fail metric date checks.
        Follow trials.next_offset. Use get_run_metrics(job ID, explicit scope)
        for values and get_job_status for lifecycle.
        """
        try:
            return service.get_optimization_trials(job_id, offset=offset, limit=limit)
        except PerformanceArtifactError as exc:
            return ErrorResponse(success=False, code=exc.code, error=str(exc))

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_selection_evidence(
        run_id: str,
        performance_sha256: str,
        offset: PageOffset = 0,
        limit: PageLimit = DEFAULT_PAGE_LIMIT,
    ) -> SelectionEvidencePage | ErrorResponse:
        """Page training trials with run_id and performance_sha256 from rank_candidates'
        selection_evidence.reference. Follow trials.next_offset for parameters,
        objective, Sharpe, settings and null reasons. source=trial_ledger reads the
        embedded summary; verified_historical_bundle requires all observations.
        Independence is unknown. Training trials cannot establish test deflated Sharpe.
        """
        try:
            return service.get_selection_evidence(
                run_id, performance_sha256, offset=offset, limit=limit
            )
        except PerformanceArtifactError as exc:
            return ErrorResponse(success=False, code=exc.code, error=str(exc))

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_run_metrics(
        run_id: str,
        metric_ids: list[str] | None = None,
        scope: str | None = None,
    ) -> RunMetricsResponse | MetricQueryError:
        """Read scope metrics, definitions, settings and null reasons. Indexed runs use
        published performance alone (default or named scope). Invalid benchmark times
        give performance_artifact_invalid; observation-only failures leave metrics.
        For partial optimization, use job ID and a completed get_optimization_trials
        scope. Both verify all committed hashes. Only the metric read decodes the
        selected dates (canonical UTC) and split: optimization_evidence_invalid.
        Use display_metrics. Use returned scope/metric choices when present.
        test_summary gives distributions; numbered folds give scalars. Published
        rolling trace: page its artifact_id with get_artifact(include_content=true)
        and use json_pointer. Partial runs give summaries.
        """
        payload = service.get_run_metrics(run_id, metric_ids=metric_ids, scope=scope)
        if payload.get("success") is False:
            return MetricQueryError.model_validate(payload)
        return RunMetricsResponse.model_validate(payload)


def register_statistics(mcp: MCPServer, statistics: StatisticsService) -> None:
    """Register saved-run analysis for the caller's workspace."""

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def analyze_run_statistics(
        run_id: str, scope: str | None = None, save_artifact: bool = False
    ) -> StatisticsAnalysisResponse | StatisticsQueryError:
        """Saved scalar scope (default/named), frozen settings, no rerun. All scopes
        verify: get_run_equity. For saved performance alone use get_run_metrics.
        Dates/UTC days beyond int64 ns may block summary/Sharpe; breakeven may
        survive. Other verified trial gaps/ranges block only DSR. save_artifact
        publishes immutable Markdown; find it via list_artifacts.
        """
        payload = statistics.analyze(run_id, scope, save_artifact=save_artifact)
        if payload.get("success") is False:
            return StatisticsQueryError.model_validate(payload)
        return StatisticsAnalysisResponse.model_validate(payload)
