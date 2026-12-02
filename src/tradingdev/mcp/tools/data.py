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
        """Discover providers, assets, symbols, intervals and markets offline. YAML:
        data.requirements.market.source. null timeframes: upstream-dependent.
        Preparation needs no cache; approved execution may fetch.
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
        """Offline. No config_path: default inventory. With existing server YAML: its
        roots/dates. Invalid annual/DVOL receipts or missing files can abort.
        market_available: all year slices covered, files present, fetched >=7d
        after each slice; gaps/read errors
        possible. market.rows: whole readable years, possibly partial (null: none
        read; 0: read empty). Managed DVOL: exact query, same 7d rule; no receipt =
        unknown rows, readable empty = 0. See market.errors and feature rows.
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
        """Download OHLCV to default ML roots only on explicit request. Sources:
        list_data_sources.
        Inclusive ISO date (UTC midnight) or timestamp; naive/offset to UTC,
        <=9 representable decimals. Invalid dates/order/source or future end: input
        error. Reuse coverage fetched >=7d after each year slice, even empty.
        Missing/early/recognized damage: fetch Jan 1 to available UTC year end.
        No force; restore access. rows: requested bars (gaps/zero); processed_path:
        first annual file.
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
