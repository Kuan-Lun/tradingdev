"""MCP analysis of saved parameter collections, without execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from mcp_types import ToolAnnotations
from pydantic import Field

from tradingdev.app.contracts.common import PageLimit, PageOffset  # noqa: TC001
from tradingdev.app.contracts.plateau import (
    PlateauAxes,
    PlateauEntries,
    PlateauError,
    PlateauResponse,
)

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.plateau_service import PlateauService


def register(mcp: MCPServer, service: PlateauService) -> None:
    """Expose one creation and one immutable continuation entry."""

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def analyze_parameter_plateau(
        metric: str,
        axes: PlateauAxes,
        run_id: str | None = None,
        entry_ids: PlateauEntries | None = None,
        radius: Annotated[int, Field(ge=1, strict=True)] = 1,
        min_neighborhood: Annotated[int | None, Field(ge=1, strict=True)] = None,
        limit: PageLimit = 20,
    ) -> PlateauResponse | PlateauError:
        """Analyze saved parameter stability and save a fixed collection.

        Use run_id + run.<metric> for a complete published grid. All observations
        must verify (get_run_equity date rules), including held-out data. Score
        training only.
        For signals use entry_ids + signal.<metric>. Supply all numeric levels,
        even undefined.
        Use parameter JSON pointers (/window, /threshold); bare horizon, window
        and n_quantiles are signal evaluation settings. Radius counts grid steps;
        min_neighborhood sets the neighbor count needed for plateau-best.
        Read limitations and derived_definitions before interpreting results.
        Read via get_parameter_plateau. Deliver the fixed JSON artifact.
        """
        payload = service.analyze(
            metric=metric,
            axes=axes,
            run_id=run_id,
            entry_ids=entry_ids,
            radius=radius,
            min_neighborhood=min_neighborhood,
            limit=limit,
        )
        return (PlateauResponse if payload["success"] else PlateauError).model_validate(
            payload
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_parameter_plateau(
        analysis_id: str,
        offset: PageOffset = 0,
        limit: PageLimit = 20,
    ) -> PlateauResponse | PlateauError:
        """Read saved cells even after source loss. Follow cells.next_offset."""
        payload = service.read(analysis_id, offset=offset, limit=limit)
        return (PlateauResponse if payload["success"] else PlateauError).model_validate(
            payload
        )
