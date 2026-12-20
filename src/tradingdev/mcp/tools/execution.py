"""Offline program checks, HTML review and explicit conversational decisions."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import anyio
from mcp_types import ToolAnnotations
from pydantic import JsonValue, ValidationError  # noqa: TC002

from tradingdev.app.contracts.common import ErrorResponse  # noqa: TC001
from tradingdev.app.contracts.execution_requests import (
    BacktestInput,
    ComparisonInput,
    OptimizationInput,
    ParameterCandidateInput,  # noqa: TC001
    WalkForwardInput,
)
from tradingdev.app.contracts.plans import (
    CaseResponse,  # noqa: TC001
    ExecutionDecision,  # noqa: TC001
    PlanRejected,
    PlanResponse,  # noqa: TC001
    PlanStarted,  # noqa: TC001
)
from tradingdev.app.contracts.research_evidence import ResearchEvidenceSaved  # noqa: TC001
from tradingdev.domain.preflight import PreflightRequest
from tradingdev.domain.research import OptimizationResearchSpec, ResearchSpec  # noqa: TC001
from tradingdev.domain.research_evidence import (
    EvidenceId,  # noqa: TC001
    ResearchEvidenceDraft,  # noqa: TC001
)
from tradingdev.domain.validation.config import WalkForwardConfig  # noqa: TC001
from tradingdev.mcp.tools.input_errors import invalid_arguments

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.execution_plan_service import ExecutionPlanService
    from tradingdev.domain.execution import ExecutionKind


def register(mcp: MCPServer, service: ExecutionPlanService) -> None:
    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def save_research_evidence(
        draft: ResearchEvidenceDraft,
    ) -> ResearchEvidenceSaved | ErrorResponse:
        """Save client-reported rules, sources and parameter origins as a new record.

        Read get_strategy_contract(section="evidence") for exact binding requirements.
        Use only references actually supplied by the user or retrieved by your host;
        without retrieval use model_proposal. The server never fetches URLs or proves
        browsing/source truth. Reference parameter origins require explicit source
        value claims. Revisions create a new evidence_id; saved records are immutable.
        """
        return service.evidence.save(draft)

    prepare_annotations = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    )

    async def prepare(
        kind: ExecutionKind | Literal["comparison"],
        arguments: dict[str, Any],
        evidence_id: EvidenceId,
    ) -> PlanResponse | PlanRejected:
        try:
            parsed = (
                ComparisonInput.model_validate(arguments)
                if kind == "comparison"
                else OptimizationInput.model_validate(arguments)
                if kind == "optimization"
                else WalkForwardInput.model_validate(arguments)
                if kind == "walk_forward"
                else BacktestInput.model_validate(arguments)
            )
            request = PreflightRequest(
                kind=kind,
                arguments=parsed.model_dump(mode="json", exclude_unset=True),
            )
        except ValidationError as exc:
            raise invalid_arguments(exc) from exc
        result = await anyio.to_thread.run_sync(
            partial(service.prepare, request, evidence_id)
        )
        if isinstance(result, PlanRejected) and result.execution_guidance is not None:
            return result.model_copy(
                update={
                    "next_tool": "prepare_walk_forward",
                    "error": (
                        f"{result.error} Use prepare_walk_forward after confirming "
                        "the strategy has valid validation settings. Read "
                        "get_strategy to inspect its configuration first."
                    ),
                }
            )
        return result

    @mcp.tool(annotations=prepare_annotations)
    async def prepare_backtest(
        strategy_id: str,
        research: ResearchSpec,
        evidence_id: EvidenceId,
        revision_id: str | None = None,
        parameters: dict[str, JsonValue] | None = None,
        backtest_overrides: dict[str, JsonValue] | None = None,
    ) -> PlanResponse | PlanRejected:
        """Prepare one frozen backtest plan using synthetic program checks only.

        Requires a runnable/promoted revision and saved evidence_id. parameters
        recursively overrides base parameters; costs belong only in research,
        backtest_overrides changes other execution settings. Explicit inheritance
        of a generated strategy requires revision_id.
        Deliver confirmation_artifact as readable HTML first. Only then quote
        confirmation_summary verbatim, end the turn and await
        explicit approval."""
        args = {
            "strategy_id": strategy_id,
            "research": research,
            "revision_id": revision_id,
            "parameters": parameters,
            "backtest_overrides": backtest_overrides,
        }
        return await prepare("backtest", args, evidence_id)

    @mcp.tool(annotations=prepare_annotations)
    async def prepare_comparison(
        strategy_id: str,
        research: ResearchSpec,
        candidates: list[ParameterCandidateInput],
        evidence_id: EvidenceId,
        revision_id: str | None = None,
        backtest_overrides: dict[str, JsonValue] | None = None,
    ) -> PlanResponse | PlanRejected:
        """Prepare 1–8 fixed parameter sets for independent backtests on shared data.

        Each candidate needs a label, rationale and parameter overrides. Ordinary
        backtest strategies only; training-required research needs walk-forward.
        evidence_id must cover every candidate's effective parameter leaves;
        see get_strategy_contract(section="evidence"). Preparation is synthetic only.
        Deliver confirmation_artifact as readable HTML first. Only then quote
        confirmation_summary verbatim, end the turn and await
        whole-set approval.
        Report the completed set with generate_report(comparison_job_id=job_id)."""
        return await prepare(
            "comparison",
            {
                "strategy_id": strategy_id,
                "research": research,
                "candidates": candidates,
                "revision_id": revision_id,
                "backtest_overrides": backtest_overrides,
            },
            evidence_id,
        )

    @mcp.tool(annotations=prepare_annotations)
    async def prepare_walk_forward(
        strategy_id: str,
        research: ResearchSpec,
        evidence_id: EvidenceId,
        revision_id: str | None = None,
        parameters: dict[str, JsonValue] | None = None,
        backtest_overrides: dict[str, JsonValue] | None = None,
        validation_config: WalkForwardConfig | None = None,
    ) -> PlanResponse | PlanRejected:
        """Prepare walk-forward with synthetic checks. Bundled YAML without validation
        uses a matching preset if available. Omit validation_config or pass null to
        keep it; a mapping replaces validation with mode defaults for omitted fields.
        Modes: automatic, explicit, purged (positive label_horizon). Research must
        cover each full UTC day in explicit splits; next midnight is excluded.
        Naive times are UTC. If an exact cutoff conflicts, ask before proceeding;
        never widen it yourself. Supply evidence_id.
        Deliver confirmation_artifact as readable HTML first. Only then quote
        confirmation_summary verbatim, end the turn and await explicit approval."""
        args = {
            "strategy_id": strategy_id,
            "research": research,
            "revision_id": revision_id,
            "parameters": parameters,
            "backtest_overrides": backtest_overrides,
            "validation_config": validation_config,
        }
        return await prepare("walk_forward", args, evidence_id)

    @mcp.tool(annotations=prepare_annotations)
    async def prepare_optimization(
        strategy_id: str,
        research: OptimizationResearchSpec,
        param_ranges: dict[str, list[JsonValue]],
        optimization_metric: str,
        train_start: str,
        train_end: str,
        test_start: str,
        test_end: str,
        evidence_id: EvidenceId,
        revision_id: str | None = None,
        parameters: dict[str, JsonValue] | None = None,
        backtest_overrides: dict[str, JsonValue] | None = None,
    ) -> PlanResponse | PlanRejected:
        """Prepare an explicitly requested parameter search; no candidate backtests.

        All four UTC split fields accept only YYYY, YYYY-MM or YYYY-MM-DD, not
        exact times or /PT1S. Years/months start on their first day and end on
        their last. Splits include the final day. After expansion require
        train_start < train_end < test_start < test_end. Omit outer dates or match
        the split bounds. See get_strategy_contract(section="research").
        For search bindings read get_strategy_contract(section="evidence").
        Deliver confirmation_artifact as readable HTML first. Only then quote
        confirmation_summary verbatim, end the turn and await
        explicit approval."""
        args = {
            "strategy_id": strategy_id,
            "research": research,
            "param_ranges": param_ranges,
            "optimization_metric": optimization_metric,
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "revision_id": revision_id,
            "parameters": parameters,
            "backtest_overrides": backtest_overrides,
        }
        return await prepare("optimization", args, evidence_id)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_execution_plan_cases(plan_id: str) -> CaseResponse | PlanRejected:
        """Read optional synthetic cases; never approval or execution.

        Returns bounded case summaries and offline HTML/text/JSON descriptors.
        Cases are fixed synthetic illustrations, not history or performance.
        If stale, disclose that saved fill labels may differ from current rules.
        Viewing changes no state. Explain missing cases and continue confirmation.
        Deliver only returned descriptors via get_artifact_download with ID/hash.
        If no URL is available or it fails, page get_artifact with expected_sha256.
        Link the verified original if user-readable. For a private path, deliver
        a hash-verified copy via the host or report the delivery limit."""
        return service.get_cases(plan_id)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_execution_plan(plan_id: str) -> PlanResponse | PlanRejected:
        """Read saved confirmation and program-check evidence without rerunning code.

        Deliver readable confirmation HTML first. If unavailable, explain and
        withhold confirmation_summary even on request. Never solicit approval
        without delivery. A later explicit decline is still valid."""
        return service.get(plan_id)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def cancel_execution_plan(plan_id: str) -> PlanResponse | PlanRejected:
        """Cancel a ready or awaiting plan; use cancel_job for a started job."""
        return service.cancel(plan_id)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    async def submit_execution_decision(
        plan_id: str, decision: ExecutionDecision
    ) -> PlanStarted | PlanRejected:
        """Relay the user's explicit later decision about this exact plan.

        approve requires HTML delivery and submits; repeats return the verified job.
        decline/revise can cancel without delivery. Before submission, changes,
        expiry or retired policy require a new plan and fresh approval.
        The backend cannot prove the decision's human origin."""
        return await anyio.to_thread.run_sync(
            partial(service.decide, plan_id, decision=decision)
        )
