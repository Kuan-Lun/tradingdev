"""Run MCP tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mcp_types import ToolAnnotations
from pydantic import StrictBool, StrictFloat, StrictInt  # noqa: TC002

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
from tradingdev.app.contracts.paired_comparison import (  # noqa: TC001
    PairedComparisonResponse,
    SeriesSelection,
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
from tradingdev.app.paired_comparison_service import PairedComparisonService

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.run_service import RunService
    from tradingdev.app.statistics_service import StatisticsService


def register(
    mcp: MCPServer,
    service: RunService,
    paired: PairedComparisonService | None = None,
) -> None:
    """Register run tools. create_server() adds ML discovery and artifact delivery."""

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

        get_run_metrics reads any available metric IDs with saved definitions.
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
        """Compare distinct saved run/scope measurements without ranking. Omit scope for
        the run default; select two scopes of one run if needed. Omit metric_ids for
        summaries. Rows include bundle/legacy_summary source, fold valid_count and
        incompatible definitions, modes or settings. Present display_metrics; raw
        values retain saved units. For rolling traces, follow artifact_id/json_pointer
        with get_artifact(include_content=true).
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

        completed counts fully observed trials, including undefined objectives;
        rankable counts finite objectives. The leader is among observed trials.
        Out-of-range objectives are null with reason metric_outside_numeric_range.
        Follow trials.next_offset. Read values with get_run_metrics(job ID, explicit
        scope). search_complete requires every trial to be observed.
        Use get_job_status for lifecycle.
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
        """Page the saved training trials behind a ranked optimization run.

        Use run_id and performance_sha256 from selection_evidence.reference;
        follow trials.next_offset. Includes parameters, training objective and
        Sharpe, settings and null reasons. Trial independence is unknown, and
        training values cannot establish deflated Sharpe for test returns.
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
        """Read saved metrics, definitions, settings and null reasons for one scope.
        Omit scope for a run's default. For partial trials, pass job ID and scope
        from get_optimization_trials. Unknown IDs/scopes return choices. Fold
        summaries span folds. Use display_metrics; follow rolling trace
        artifact_id/json_pointer via get_artifact.
        """
        payload = service.get_run_metrics(run_id, metric_ids=metric_ids, scope=scope)
        if payload.get("success") is False:
            return MetricQueryError.model_validate(payload)
        return RunMetricsResponse.model_validate(payload)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def compare_saved_series(
        a: SeriesSelection,
        b: SeriesSelection,
        mode: Literal["descriptive", "inferential"] = "descriptive",
        reps: StrictInt = 1000,
        seed: StrictInt = 20261127,
        block_size: StrictInt | None = None,
        confidence: StrictFloat = 0.95,
        save_artifact: StrictBool = False,
    ) -> PairedComparisonResponse | ErrorResponse:
        """Compare mean(A) − mean(B) at shared UTC times. No gap filling or reruns.

        Run/benchmark: readable run_id. find_runs lists folds; test_summary has no rows.
        Run: signal strategy observations via get_run_equity. Benchmark: benchmark_mode
        product or zero_cost. For run/run, run/product and product/product match
        init_cash, periods_per_year, risk_free_rate. Volume product returns may qualify.
        Inspect benchmarks via list_artifacts(run_id, artifact_type="performance_json")
        and get_artifact. Fees, instruments and return spans can differ.
        zero_cost ignores scope; find price_artifact_id via list_artifacts
        (artifact_type="raw_price_series").
        JSON: unique increasing date strings (all aware or all naive), finite positive
        closes and source label. Hash verifies bytes, not provenance or run association.
        UTC daily returns pair with run/zero_cost only. No cache import.
        Signal: artifact_id and column; see compare_signal_series.

        Match known frequencies and >=20 finite pairs. Descriptive permits other
        grids/gaps; p is descriptive only. Inference needs a complete shared UTC
        day/hour grid, valid values after each side's warm-up and recorded producer.
        Tags do not authenticate origin; stationarity and coverage are unverified.
        verified_out_of_sample needs two research-verified test scopes; reuse unknown.
        reps 100..10000, seed>=0, block_size>=1 (omit/null for auto), 0<confidence<1.
        Unavailable: read reason/next_step; pre-alignment counts are placeholders.
        Bad schema: tool error. invalid_comparison_request: fix options.
        artifact_publication_failed: compare with save_artifact=false for fresh stats.
        Find partial files via list_artifacts by type paired_comparison or
        paired_comparison_html without run_id; match recorded sources/settings and
        verify each hash via get_artifact. On request save Markdown and offline HTML
        (filter/sort/export all); no signed URLs.
        """
        from tradingdev.app.paired_comparison_service import PairedComparisonError

        paired_service = paired or PairedComparisonService(
            workspace=service.workspace, store=service.store
        )
        try:
            payload = paired_service.compare(
                a,
                b,
                mode=mode,
                reps=reps,
                seed=seed,
                block_size=block_size,
                confidence=confidence,
                save_artifact=save_artifact,
            )
        except PairedComparisonError as exc:
            return ErrorResponse(success=False, code=exc.code, error=str(exc))
        return PairedComparisonResponse.model_validate(payload)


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
        """Analyze a saved run's default or specified scope without rerunning it.

        Returns a summary, breakeven and available Sharpe inference using frozen
        settings. Set save_artifact to publish an immutable Markdown analysis.
        """
        payload = statistics.analyze(run_id, scope, save_artifact=save_artifact)
        if payload.get("success") is False:
            return StatisticsQueryError.model_validate(payload)
        return StatisticsAnalysisResponse.model_validate(payload)
