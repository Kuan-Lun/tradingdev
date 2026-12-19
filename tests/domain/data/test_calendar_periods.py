"""A request names whole calendar units while stored observation times stay exact."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from tradingdev.domain.backtest.schemas import BacktestConfig
from tradingdev.domain.data.cache import CacheReceipt
from tradingdev.domain.data.schemas import MarketDataRequest
from tradingdev.domain.research import NewResearchSpec


@pytest.mark.parametrize(
    ("label", "first", "next_start"),
    [
        ("2024", "2024-01-01", "2025-01-01"),
        ("2024-02", "2024-02-01", "2024-03-01"),
        ("2023-02", "2023-02-01", "2023-03-01"),
        ("2024-12", "2024-12-01", "2025-01-01"),
        (date(2024, 12, 31), "2024-12-31", "2025-01-01"),
        ("2024-12-31T23", "2024-12-31T23:00", "2025-01-01"),
        ("2025-01-01T07:59+08:00", "2024-12-31T23:59", "2025-01-01"),
        ("2024-12-31T23:59:59Z/PT1S", "2024-12-31T23:59:59", "2025-01-01"),
        ("2025-01-01T075959+08:00/PT1S", "2024-12-31T23:59:59", "2025-01-01"),
    ],
)
def test_request_selects_the_complete_named_unit(
    label: object, first: str, next_start: str
) -> None:
    args = {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "start_date": label,
        "end_date": label,
    }
    research = NewResearchSpec.model_validate(dict(args, strategy_outline="trend"))
    config = BacktestConfig.model_validate(dict(args, init_cash=100))
    request = MarketDataRequest.model_validate(args)
    start, following = (pd.Timestamp(v, tz="UTC") for v in (first, next_start))
    final = following - pd.Timedelta(1, unit="ns")
    for entry in (research, config, request):
        assert pd.Timestamp(entry.start_date) == start
        assert pd.Timestamp(entry.end_date) == final
        assert (
            type(entry).model_validate_json(entry.model_dump_json(exclude_unset=True))
            == entry
        )


@pytest.mark.parametrize(
    "label",
    [
        "2024-12+08:00",
        "2024-12-31+08:00",
        "2024-12-31T23:5959Z/PT1S",
        "2024-12-31T2359:59Z/PT1S",
    ],
)
def test_request_rejects_invalid_calendar_labels(label: str) -> None:
    with pytest.raises(ValueError, match="ISO calendar unit"):
        MarketDataRequest.model_validate(
            {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": label,
                "end_date": label,
            }
        )


@pytest.mark.parametrize("label", ["2024-12", "20241201T2359Z", "2024-12-01T23:59Z"])
def test_calendar_labels_cannot_supply_a_saved_receipt_timestamp(label: str) -> None:
    receipt = {
        "identity": {
            "source": "binance_vision",
            "market_type": "spot",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
        },
        "generation": "0" * 32,
        "bars_sha256": "0" * 64,
        "query_start": "2024-12-01T00:00:00Z",
        "query_end": "2024-12-31T23:59:59.999999999Z",
        "fetched_at": "2025-01-08T00:00:00Z",
    }
    CacheReceipt.model_validate(receipt)
    with pytest.raises(ValueError, match="must include seconds"):
        CacheReceipt.model_validate({**receipt, "query_end": label})
