"""Versioned market query reuse and failure-safe publication."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pyarrow as pa
import pytest
from pyarrow import parquet

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.data_manager import DataManager
from tradingdev.app.data_service import DataService
from tradingdev.domain.data.cache import CacheReceipt, DataIdentity
from tradingdev.domain.data.crawlers.base import BaseCrawler
from tradingdev.domain.data.processor import DataProcessor
from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest
from tradingdev.domain.research import NewResearchSpec


@pytest.mark.parametrize(
    ("start", "end", "first", "last", "rows"),
    [
        ("2024-01-01", "2024-01-08", "2024-01-01", "2024-01-08T23:00", 192),
        (
            "2024-01-01T08:00:00+08:00",
            "2024-01-08T08:00:00+08:00",
            "2024-01-01",
            "2024-01-08",
            169,
        ),
        (
            "2024-01-01T00:30:00Z",
            "2024-01-08T00:30:00Z",
            "2024-01-01T01:00:00",
            "2024-01-08",
            168,
        ),
    ],
    ids=["complete-end-day", "explicit-offset", "no-exact-boundary-candle"],
)
def test_research_period_filters_candle_timestamps_inclusively(
    tmp_path: Path, start: str, end: str, first: str, last: str, rows: int
) -> None:
    research = NewResearchSpec.model_validate(
        {
            "strategy_outline": "Buy a rising trend.",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": start,
            "end_date": end,
        }
    )
    manager = DataManager(
        data_config=DataConfig(
            source="binance_vision",
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
        ),
        request=MarketDataRequest(
            symbol=research.symbol,
            timeframe=research.timeframe,
            start_date=research.start_date,
            end_date=research.end_date,
        ),
    )
    frame = pd.DataFrame(
        {"timestamp": pd.date_range("2023-12-31", "2024-01-09", freq="h", tz=UTC)}
    )
    with patch.object(manager._crawler, "fetch") as fetch:
        selected = manager._trim_to_range(frame)
    fetch.assert_not_called()
    assert len(selected) == rows
    assert selected["timestamp"].iloc[0] == pd.Timestamp(first, tz=UTC)
    assert selected["timestamp"].iloc[-1] == pd.Timestamp(last, tz=UTC)


def _crawler() -> Mock:
    crawler = Mock(spec=BaseCrawler)

    def fetch(
        symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": pd.date_range(start, end, freq="D"),
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
                "volume": 1.0,
            }
        )

    crawler.fetch.side_effect = fetch
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    return crawler


def _manager(
    tmp_path: Path,
    crawler: Mock,
    now: list[datetime],
    *,
    start: str = "2026-01-01",
    end: str = "2026-01-02T00:00:00Z",
) -> DataManager:
    return DataManager(
        DataConfig(
            source="binance_api",
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
        ),
        MarketDataRequest(
            symbol="BTC/USDT", timeframe="1d", start_date=start, end_date=end
        ),
        crawler=crawler,
        now_fn=lambda: now[0],
    )


def test_daily_cache_keeps_the_dated_close_and_leaves_other_days_missing(
    tmp_path: Path,
) -> None:
    crawler = _crawler()
    crawler.fetch.side_effect = None
    crawler.fetch.return_value = pd.DataFrame(
        {
            "timestamp": ["2023-12", "2024-01", "2024-01-02"],
            "open": [3, 7, 50],
            "high": [3, 7, 52],
            "low": [3, 7, 48],
            "close": [3, 7, 51],
            "volume": 1,
        }
    )
    now = [datetime(2025, 1, 20, tzinfo=UTC)]
    bars, path = _manager(
        tmp_path, crawler, now, start="2024-01-02", end="2024-01-02"
    ).load()
    assert bars["close"].tolist() == [51]
    assert pd.read_parquet(path)["timestamp"].tolist() == [
        pd.Timestamp("2024-01-02", tz=UTC)
    ]
    missing, _ = _manager(
        tmp_path, crawler, now, start="2024-01-01", end="2024-01-01"
    ).load()
    assert missing.empty
    assert crawler.fetch.call_count == 1


def test_entire_december_is_loaded_and_cached_without_querying_january(
    tmp_path: Path,
) -> None:
    times = pd.to_datetime(
        [
            "2024-11-30T23:59:59.999999999Z",
            "2024-12-01T00:00:00Z",
            "2024-12-31T23:59:59.999999999Z",
            "2025-01-01T00:00:00Z",
        ],
        format="ISO8601",
    )
    crawler = _crawler()
    crawler.fetch.side_effect = None
    crawler.fetch.return_value = pd.DataFrame(
        {
            "timestamp": times,
            **dict.fromkeys(("open", "high", "low", "close", "volume"), 100.0),
        }
    )
    manager = _manager(
        tmp_path,
        crawler,
        [datetime(2025, 2, 1, tzinfo=UTC)],
        start="2024-12",
        end="2024-12",
    )
    for _ in range(2):
        selected, _path = manager.load()
        assert selected.timestamp.tolist() == times[1:3].tolist()
    crawler.fetch.assert_called_once()
    assert crawler.fetch.call_args.kwargs["end"] == times[2]


def test_extended_and_still_forming_intervals_refresh_until_settled(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 2, tzinfo=UTC)]
    crawler = _crawler()
    first, old_path = _manager(tmp_path, crawler, now).load()
    assert first.timestamp.max() == pd.Timestamp("2026-01-02", tz=UTC)
    now[0] = datetime(2026, 1, 3, tzinfo=UTC)
    manager = _manager(tmp_path, crawler, now, end="2026-01-03T00:00:00Z")
    later, path = manager.load()
    assert later.timestamp.max() == pd.Timestamp("2026-01-03", tz=UTC)
    assert crawler.fetch.call_count == 2 and path != old_path
    assert old_path.is_file()  # Existing readers retain an immutable generation.
    manager.load()
    assert crawler.fetch.call_count == 3  # Even the same recent interval can change.
    now[0] = datetime(2026, 1, 10, tzinfo=UTC)
    manager.load()
    assert crawler.fetch.call_count == 4  # Earlier acquisition was not settled.
    manager.load()
    _manager(tmp_path, crawler, now).load()
    assert crawler.fetch.call_count == 4


@pytest.mark.parametrize(
    "failure",
    [
        "fetch",
        "timeout",
        "process",
        "raw",
        "parquet",
        "publish",
        "receipt_only",
        "csv_read",
    ],
)
def test_refresh_failure_preserves_previous_generation_and_cleans_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    now = [datetime(2026, 1, 2, tzinfo=UTC)]
    crawler = _crawler()
    manager = _manager(tmp_path, crawler, now)
    _, path = manager.load()
    receipt = manager.cache.receipt("2026")
    assert receipt is not None
    raw_path = manager.cache.raw_path(receipt)
    before = {
        file: file.read_bytes()
        for file in (path, raw_path, manager.cache.processed_dir / "2026.json")
    }
    files_before = set(tmp_path.rglob("*"))

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise (
            TimeoutError("injected failure")
            if failure == "timeout"
            else OSError("injected failure")
        )

    now[0] = (
        datetime(2026, 1, 2, 12, tzinfo=UTC)
        if failure in {"receipt_only", "csv_read"}
        else datetime(2026, 1, 3, tzinfo=UTC)
    )
    if failure in {"fetch", "timeout"}:
        crawler.fetch.side_effect = fail
    elif failure == "process":
        monkeypatch.setattr(DataProcessor, "process", fail)
    elif failure == "raw":
        monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    elif failure == "parquet":
        monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    elif failure == "csv_read":
        monkeypatch.setattr(
            "tradingdev.adapters.storage.data_cache.sha256_file",
            Mock(side_effect=PermissionError("injected failure in /corrupt/raw.csv")),
        )
    else:
        replace = Path.replace

        def fail_pointer(file: Path, target: Path) -> Path:
            if target.suffix == ".json":
                fail()
            return replace(file, target)

        monkeypatch.setattr(Path, "replace", fail_pointer)
    expected_error = PermissionError if failure == "csv_read" else OSError
    with pytest.raises(expected_error, match="injected failure"):
        manager.load()
    assert {file: file.read_bytes() for file in before} == before
    assert set(tmp_path.rglob("*")) == files_before
    with manager.cache.lock("2026").acquire(timeout=0):
        pass


@pytest.mark.parametrize("damage", ["missing_file", "invalid_receipt", "wrong_year"])
def test_acquisition_rebuilds_damaged_cache_only_after_a_successful_fetch(
    tmp_path: Path,
    damage: str,
) -> None:
    crawler = _crawler()
    manager = _manager(tmp_path, crawler, [datetime(2026, 2, 1, tzinfo=UTC)])
    original, path = manager.load()
    pointer = manager.cache.processed_dir / "2026.json"
    if damage == "invalid_receipt":
        pointer.write_text("{")
    elif damage == "wrong_year":
        receipt = json.loads(pointer.read_bytes())
        for field in ("query_start", "query_end"):
            receipt[field] = receipt[field].replace("2026-", "2025-")
        pointer.write_text(json.dumps(receipt))
    else:
        path.unlink()
    before = pointer.read_bytes()
    fetch = crawler.fetch.side_effect
    crawler.fetch.side_effect = TimeoutError("provider unavailable")
    with pytest.raises(TimeoutError, match="provider unavailable"):
        manager.load()
    assert pointer.read_bytes() == before
    crawler.fetch.side_effect = fetch
    rebuilt, new_path = manager.load()
    assert new_path != path and new_path.is_file()
    pd.testing.assert_frame_equal(rebuilt, original)
    _, reused = manager.load()
    assert reused == new_path and crawler.fetch.call_count == 3


@pytest.mark.parametrize(
    "damage",
    [
        "thrift_page",
        "gzip_page",
        "missing_close",
        "duplicate_time",
        "invalid_time",
        "outside_receipt",
        "index_hides_close",
        "invalid_column_metadata",
        "unreadable_attrs",
    ],
)
def test_acquisition_rejects_damaged_parquet_with_an_existing_receipt(
    tmp_path: Path,
    damage: str,
) -> None:
    manager = _manager(tmp_path, _crawler(), [datetime(2026, 2, 1, tzinfo=UTC)])
    original, path = manager.load()
    if damage == "unreadable_attrs":
        table = parquet.read_table(path)
        metadata = dict(table.schema.metadata or {})
        metadata[b"PANDAS_ATTRS"] = b"invalid JSON"
        parquet.write_table(table.replace_schema_metadata(metadata), path)
    elif damage in {"index_hides_close", "invalid_column_metadata"}:
        table = parquet.read_table(path)
        metadata = json.loads(table.schema.metadata[b"pandas"])
        if damage == "index_hides_close":
            metadata["index_columns"] = ["close"]
        else:
            metadata["columns"] = [None]
        table = table.replace_schema_metadata(
            {b"pandas": json.dumps(metadata).encode()}
        )
        parquet.write_table(table, path)
    elif damage == "thrift_page":
        encoded = path.read_bytes()
        path.write_bytes(encoded[:4] + encoded[16:])
    elif damage == "gzip_page":
        original.to_parquet(path, index=False, compression="gzip")
        encoded = path.read_bytes()
        header = bytes.fromhex("1f 8b 08")
        assert header in encoded
        path.write_bytes(encoded.replace(header, b"bad", 1))
    else:
        if damage == "missing_close":
            original = original.drop(columns="close")
        elif damage == "duplicate_time":
            original = pd.concat([original, original.iloc[:1]])
        elif damage == "invalid_time":
            original["timestamp"] = [[1]] * len(original)
        else:
            original["timestamp"] -= pd.Timedelta(days=365)
        original.to_parquet(path, index=False)
    assert (
        manager.cache.load_for_acquisition(
            "2026",
            datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 1, 2, tzinfo=UTC),
        )
        is None
    )
    rebuilt, replacement = manager.load()
    assert replacement != path and rebuilt["close"].tolist() == [100.0, 100.0]


def test_cache_access_error_preserves_the_generation_without_downloading(
    tmp_path: Path,
) -> None:
    crawler = _crawler()
    manager = _manager(tmp_path, crawler, [datetime(2026, 2, 1, tzinfo=UTC)])
    _, path = manager.load()
    error = PermissionError("read denied: /corrupt/cache")
    with (
        patch("pandas.read_parquet", side_effect=error),
        pytest.raises(PermissionError, match="read denied"),
    ):
        manager.load()
    assert path.is_file() and crawler.fetch.call_count == 1


def test_empty_success_records_query_coverage_and_reuses_history(
    tmp_path: Path,
) -> None:
    crawler = _crawler()
    crawler.fetch.side_effect = None
    crawler.fetch.return_value = pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    now = [datetime(2026, 1, 10, tzinfo=UTC)]
    manager = _manager(tmp_path, crawler, now, start="2025-01-01", end="2025-12-31")
    frame, _ = manager.load()
    assert frame.empty
    receipt = manager.cache.receipt("2025")
    assert receipt is not None and receipt.query_end == pd.Timestamp(
        "2025-12-31T23:59:59.999999999Z"
    )
    manager.load()
    assert crawler.fetch.call_count == 1


def test_yearly_files_keep_the_last_nanosecond_and_own_their_midnight(
    tmp_path: Path,
) -> None:
    midnight = pd.Timestamp("2025-01-01", tz="UTC")
    bars = pd.DataFrame(
        {
            "timestamp": [midnight - pd.Timedelta(1, "ns"), midnight],
            **dict.fromkeys(("open", "high", "low", "close", "volume"), 1.0),
        }
    )
    crawler = _crawler()
    crawler.fetch.side_effect = lambda **args: bars.loc[
        bars["timestamp"].between(args["start"], args["end"])
    ]
    manager = _manager(
        tmp_path,
        crawler,
        [datetime(2026, 1, 10, tzinfo=UTC)],
        start="2024-12-31",
        end="2025-01-01",
    )
    selected, first_path = manager.load()
    pd.testing.assert_frame_equal(selected, bars)
    assert pd.read_parquet(first_path)["timestamp"].tolist() == [bars["timestamp"][0]]
    again, _ = manager.load()
    pd.testing.assert_frame_equal(again, bars)
    assert crawler.fetch.call_count == 2

    # A valid microsecond receipt cannot attest to the final 999 nanoseconds.
    receipt_path = manager.cache.processed_dir / "2024.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["query_end"] = "2024-12-31T23:59:59.999999Z"
    receipt_path.write_text(json.dumps(receipt))
    service = DataService(WorkspacePaths(tmp_path / "workspace"))
    assert not service.data_available(
        "BTC/USDT",
        "1d",
        "2024-12-31",
        "2025-01-01",
        raw_config={
            "data": {
                "source": "binance_api",
                "raw_dir": str(tmp_path / "raw"),
                "processed_dir": str(tmp_path / "processed"),
            }
        },
    )
    for invalid, reason in (
        ("09:15:00+00:00", "Receipt timestamps must include seconds and a timezone"),
        (20240101, "calendar date"),
        ("9999-12-31T23:01:00-02:00", "calendar year"),
    ):
        receipt["query_end"] = invalid
        receipt_path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match=reason):
            manager.cache.receipt("2024")


@pytest.mark.parametrize(
    ("acquired", "last"),
    [
        ("2025-01-01T00:30+01:00", "2024-12-31T23:30:00Z"),
        ("2024-12-31T23:30-01:00", "2024-12-31T23:59:59.999999999Z"),
    ],
)
def test_annual_query_uses_the_utc_year_of_acquisition(
    tmp_path: Path, acquired: str, last: str
) -> None:
    manager = _manager(
        tmp_path,
        _crawler(),
        [datetime.fromisoformat(acquired)],
        start="2024-12-30",
        end="2024-12-31T00:00:00Z",
    )
    manager.load()
    receipt = manager.cache.receipt("2024")
    assert receipt is not None and receipt.query_end == pd.Timestamp(last)


def test_early_year_cache_receipt_keeps_its_representable_end(tmp_path: Path) -> None:
    from tests.data_cache import seed_market_cache

    frame = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("1600-01-01", tz="UTC")],
            **dict.fromkeys(("open", "high", "low", "close", "volume"), 1.0),
        }
    )
    path = seed_market_cache(tmp_path, frame, year=1600)
    receipt = CacheReceipt.model_validate_json((path.parent / "1600.json").read_bytes())
    assert receipt.query_end == datetime(1600, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)


def test_cache_settlement_is_exact_near_the_nanosecond_limit() -> None:
    end = pd.Timestamp("1677-09-22T00:00:00.000000001Z")
    identity = DataIdentity(
        source="binance_api", market_type="spot", symbol="BTC/USDT", timeframe="1d"
    )
    for age, settled in (
        (pd.Timedelta(0), False),
        (pd.Timedelta(days=7) - pd.Timedelta(1, "ns"), False),
        (pd.Timedelta(days=7), True),
    ):
        receipt = CacheReceipt(
            identity=identity,
            generation="a" * 32,
            query_start=end,
            query_end=end,
            fetched_at=end + age,
            bars_sha256="0" * 64,
        )
        assert receipt.reusable(end, end) is settled


def test_year_end_keeps_submicrosecond_bars_without_querying_january(
    tmp_path: Path,
) -> None:
    end = "2024-12-31T23:59:59.999999999Z"
    timestamps = pd.to_datetime(
        ["2024-12-31T23:59:59.999999000Z", end, "2025-01-01T00:00:00Z"],
        format="ISO8601",
    )
    bars = pd.DataFrame(
        {
            "timestamp": timestamps,
            **dict.fromkeys(("open", "high", "low", "close", "volume"), 1.0),
        }
    )
    crawler = _crawler()
    crawler.fetch.side_effect = None
    crawler.fetch.return_value = bars
    manager = _manager(
        tmp_path,
        crawler,
        [datetime(2025, 1, 10, tzinfo=UTC)],
        start="2024-12-30",
        end=end,
    )
    for _ in range(2):
        selected, path = manager.load()
        assert selected["timestamp"].tolist() == list(timestamps[:2])
    assert pd.read_parquet(path)["timestamp"].tolist() == list(timestamps[:2])
    crawler.fetch.assert_called_once()
    assert crawler.fetch.call_args.kwargs["end"] == timestamps[1]
    assert manager.cache.receipt("2025") is None


def test_refresh_extends_annual_coverage_without_rewriting_equal_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [datetime(2025, 12, 31, tzinfo=UTC)]
    crawler = _crawler()
    manager = _manager(
        tmp_path, crawler, now, start="2025-01-01", end="2025-12-31T00:00:00Z"
    )
    _, old = manager.load()
    original = manager.cache.receipt("2025")
    assert original is not None
    raw = manager.cache.raw_path(original)
    original_stats = [p.stat().st_mtime_ns for p in (raw, old)]
    now[0] = datetime(2026, 1, 8, tzinfo=UTC)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", Mock(side_effect=AssertionError))
    _, latest = manager.load()
    updated = manager.cache.receipt("2025")
    assert updated is not None and updated.generation == original.generation
    assert updated.query_end > original.query_end and updated.fetched_at == now[0]
    assert latest == old
    assert [p.stat().st_mtime_ns for p in (raw, old)] == original_stats
    manager.load()
    assert crawler.fetch.call_count == 2


def test_identical_refresh_replaces_generation_with_missing_arrow_timestamp(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 2, tzinfo=UTC)]
    manager = _manager(tmp_path, _crawler(), now)
    expected, original = manager.load()
    broken = pd.read_parquet(original)
    broken["timestamp"] = pd.Series(
        [None, broken.timestamp.iloc[1]],
        dtype=pd.ArrowDtype(pa.timestamp("us", tz="UTC")),
    )
    broken.to_parquet(original, index=False)
    now[0] = now[0].replace(hour=12)
    actual, current = manager.load()
    assert current != original
    pd.testing.assert_frame_equal(actual, expected)
    assert pd.read_parquet(original).timestamp.isna().tolist() == [True, False]


def test_refresh_replaces_changed_parquet_type_even_when_pandas_values_match(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 2, tzinfo=UTC)]
    crawler = _crawler()
    crawler.fetch.return_value = crawler.fetch(
        "BTC/USDT", "1d", datetime(2026, 1, 1, tzinfo=UTC), now[0]
    ).assign(open=pd.Series([None, 100], dtype=object))
    crawler.fetch.side_effect = None
    manager = _manager(tmp_path, crawler, now)
    expected, original = manager.load()
    # Pandas reads the nullable integer as float, so a round trip changes its type.
    expected.to_parquet(original, index=False)
    actual, revised = manager.load()
    assert revised != original
    assert parquet.read_schema(original).field("open").type == pa.float64()
    assert parquet.read_schema(revised).field("open").type == pa.int64()
    pd.testing.assert_frame_equal(actual, pd.read_parquet(original))


@pytest.mark.parametrize("opening", [[100.0, 100.0], [None, 100]])
def test_recent_price_revision_uses_a_new_path_only_when_stored_values_change(
    tmp_path: Path,
    opening: list[float | None],
) -> None:
    now = [datetime(2026, 1, 2, tzinfo=UTC)]
    crawler = _crawler()
    bars = crawler.fetch(
        "BTC/USDT", "1d", datetime(2026, 1, 1, tzinfo=UTC), now[0]
    ).assign(open=pd.Series(opening, dtype=object))
    crawler.fetch.side_effect = None
    crawler.fetch.return_value = bars
    manager = _manager(tmp_path, crawler, now)
    _, original = manager.load()
    now[0] = now[0].replace(hour=12)
    _, repeated = manager.load()
    assert repeated == original
    crawler.fetch.return_value = bars.assign(open=101.0)
    _, revised = manager.load()
    assert revised != original
    pd.testing.assert_series_equal(
        pd.read_parquet(original)["open"], pd.Series(opening, dtype=float, name="open")
    )
    assert pd.read_parquet(revised)["open"].tolist() == [101.0, 101.0]


def test_delayed_refresh_reads_clock_after_acquiring_the_annual_lock(
    tmp_path: Path,
) -> None:
    published = datetime(2026, 1, 3, 12, 1, tzinfo=UTC)
    crawler = _crawler()
    manager = _manager(tmp_path, crawler, [published])
    manager.load()
    # Another caller began before this publication but acquired the lock afterwards.
    started = published.replace(minute=0)
    acquired = published.replace(minute=2)
    lock = manager.cache.lock("2026")

    def clock() -> datetime:
        return acquired if lock.is_locked else started

    manager._now_fn = clock
    with patch.object(manager.cache, "lock", return_value=lock):
        manager.load()
    ends = [call.kwargs["end"] for call in crawler.fetch.call_args_list]
    assert ends == [published, acquired]


def test_future_request_fails_before_provider_or_cache_write(tmp_path: Path) -> None:
    crawler = _crawler()
    manager = _manager(tmp_path, crawler, [datetime(2026, 1, 1, tzinfo=UTC)])
    with pytest.raises(ValueError, match="future"):
        manager.load()
    crawler.fetch.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_cached_only_recent_query_explains_why_immediate_retry_cannot_help(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 3, tzinfo=UTC)]
    crawler = _crawler()
    manager = _manager(tmp_path, crawler, now)
    service = DataService(WorkspacePaths(tmp_path / "workspace"))
    config = {
        "data": {
            "source": "binance_api",
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
        }
    }
    for _ in range(2):
        manager.load()
        with pytest.raises(ValueError, match="seven days.*wait"):
            service.load_cached(
                symbol="BTC/USDT",
                timeframe="1d",
                start_date="2026-01-01",
                end_date="2026-01-02",
                raw_config=config,
            )
    assert crawler.fetch.call_count == 2


def test_inspection_distinguishes_missing_observations_from_empty_query(
    tmp_path: Path,
) -> None:
    crawler = _crawler()
    crawler.fetch.side_effect = None
    crawler.fetch.return_value = pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    manager = _manager(tmp_path, crawler, [datetime(2026, 1, 10, tzinfo=UTC)])
    service = DataService(WorkspacePaths(tmp_path / "workspace"))
    config = DataConfig(
        source="binance_api",
        raw_dir=str(tmp_path / "raw"),
        processed_dir=str(tmp_path / "processed"),
    )
    before = service._inspection.market(
        manager._request, service._market_cache(manager._request, config)
    )
    assert before["rows"] is None and before["queries"] == []
    _, path = manager.load()
    after = service._inspection.market(
        manager._request, service._market_cache(manager._request, config)
    )
    assert after["rows"] == 0 and len(after["queries"]) == 1

    query = {
        "symbol": "BTC/USDT",
        "timeframe": "1d",
        "start_date": "2026-01-01",
        "end_date": "2026-01-02T00:00:00Z",
    }
    raw = {"data": config.model_dump(mode="json")}
    assert service.data_available(**query, raw_config=raw)
    with pytest.raises(
        ValueError, match="no cached market data in the requested interval"
    ):
        service.load_cached(**query, raw_config=raw)
    path.unlink()
    assert not service.data_available(**query, raw_config=raw)
    with pytest.raises(ValueError, match="missing data generation"):
        service.load_cached(**query, raw_config=raw)


def test_concurrent_requests_do_not_publish_out_of_order_or_lose_coverage(
    tmp_path: Path,
) -> None:
    first, second = _crawler(), _crawler()
    entered, release, second_started = Event(), Event(), Event()
    now = [datetime(2026, 1, 10, tzinfo=UTC)]
    original = first.fetch.side_effect

    def blocked(**kwargs: Any) -> pd.DataFrame:
        entered.set()
        assert release.wait(10)
        result = original(**kwargs)
        assert isinstance(result, pd.DataFrame)
        return result

    first.fetch.side_effect = blocked
    manager = _manager(tmp_path, first, now, end="2026-01-02")
    later = _manager(tmp_path, second, now, end="2026-01-03T00:00:00Z")

    def load_later() -> tuple[pd.DataFrame, Path]:
        second_started.set()
        return later.load()

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(manager.load)
        try:
            assert entered.wait(10)
            other = pool.submit(load_later)
            assert second_started.wait(10)
        finally:
            release.set()
        _, first_path = pending.result(timeout=10)
        result, second_path = other.result(timeout=10)
    assert first_path == second_path
    assert result.timestamp.max() == pd.Timestamp("2026-01-03", tz=UTC)
    second.fetch.assert_not_called()
    assert not list(tmp_path.rglob(".pending-*"))
