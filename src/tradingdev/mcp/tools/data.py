"""Data MCP tools."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import ValidationError

from tradingdev.app.contracts.common import (
    DEFAULT_PAGE_LIMIT,
    Page,
    PageLimit,
    PageOffset,
)
from tradingdev.app.contracts.data import (
    CachedDataset,
    DatasetInspection,
    DataSourceDescription,
    EnsureDataResponse,
)
from tradingdev.domain.data.crawlers.registry import available_sources, describe_sources
from tradingdev.domain.data.schemas import (
    FutureMarketRequestError,
    MarketDataRequest,
    UnpublishedMarketDataError,
)
from tradingdev.mcp.tools.input_errors import invalid_arguments

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.data_service import DataService


def register(mcp: MCPServer, service: DataService) -> None:
    """Register data tools."""

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_available_data(
        symbol: str | None = None,
        timeframe: str | None = None,
        source: str | None = None,
        market_type: str | None = None,
        offset: PageOffset = 0,
        limit: PageLimit = DEFAULT_PAGE_LIMIT,
    ) -> Page[CachedDataset]:
        """Page default-root OHLCV by exact source/market/symbol/timeframe, sorted.
        Invalid annual receipts/missing files can abort before filters. No legacy
        files. Follow next_offset; restart after changes. Custom roots: inspect_dataset.
        """
        return service.list_available_data_page(
            symbol=symbol,
            timeframe=timeframe,
            source=source,
            market_type=market_type,
            offset=offset,
            limit=limit,
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_data_sources() -> list[DataSourceDescription]:
        """Discover sources, assets, symbols, intervals and markets.
        YAML: data.requirements.market.source. Null timeframes: upstream-dependent.
        Check local capabilities offline; execution checks data after approval.
        """
        return [
            DataSourceDescription.model_validate(item) for item in describe_sources()
        ]

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def inspect_dataset(config_path: str | None = None) -> DatasetInspection:
        """Offline. No config: default inventory. Existing server YAML: its roots,
        distinct endpoints to microseconds. Invalid annual/DVOL receipts or missing
        files may abort. market_available: every slice covered, file present,
        fetched >=7d past end. Gaps possible. market.rows sums readable years,
        possibly partial (null if none, zero if empty); see market.errors.
        Managed DVOL: exact query, same 7d rule, absent receipt: unknown rows.
        """
        path = Path(config_path) if config_path else None
        if path is not None and not path.is_file():
            raise ToolError(f"config_path must point to an existing file: {path}")
        return DatasetInspection.model_validate(service.inspect_dataset(path))

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def ensure_data(
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        source: str = "binance_vision",
        market_type: str = "futures/um",
    ) -> EnsureDataResponse:
        """OHLCV download to default ML roots on request. Limits:
        list_data_sources. Inclusive ISO day (UTC midnight)/timestamp; naive/offset
        to UTC, <=9 decimals if representable. Invalid input/future end fail.
        Vision today: retry after UTC midnight. Annual reuse: coverage
        fetched >=7d past slice end, even empty. Missing/early/recognized damage:
        fetch Jan 1 to available year end. No force; fix access. rows: requested
        bars (gaps/zero); processed_path: first annual file.
        """
        try:
            MarketDataRequest.model_validate(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "start_date": start_date,
                    "end_date": end_date,
                }
            )
        except ValidationError as exc:
            raise invalid_arguments(exc) from exc
        sources = available_sources()
        if source not in sources:
            raise ToolError(
                f"Unknown data source {source!r}. Known sources: {', '.join(sources)}"
            )
        try:
            dataset = service.ensure(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date,
                source=source,
                market_type=market_type,
            )
        except FutureMarketRequestError as exc:
            raise ToolError("end_date must not be in the future") from exc
        except UnpublishedMarketDataError as exc:
            raise ToolError(str(exc)) from exc
        return EnsureDataResponse(
            success=True,
            rows=len(dataset.frame),
            processed_path=str(dataset.processed_path),
            dataset_id=dataset.dataset_id,
        )
