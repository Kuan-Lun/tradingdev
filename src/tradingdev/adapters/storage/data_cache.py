"""Publish immutable data generations with an atomic successful-query receipt."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

from filelock import FileLock

from tradingdev.domain.data.cache import (
    CacheReceipt,
    DataIdentity,
)
from tradingdev.domain.data.loader import DataLoader

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from datetime import datetime

    import pandas as pd


@contextmanager
def _allow_cache_repair() -> Iterator[None]:
    """Allow repair of recognized damage and propagate storage access errors."""
    try:
        yield
    except FileNotFoundError, LookupError, OverflowError, TypeError, ValueError:
        pass
    except OSError as error:
        if isinstance(error, PermissionError) or error.errno is not None:
            raise
        # Arrow can report damaged pages and codec failures as plain OSError.
        diagnostic = str(error).lower()
        if not any(
            marker in diagnostic
            for marker in (
                "deserializ",
                "decompress",
                "corrupt",
                "page header",
                "codec failed",
            )
        ):
            raise


class DataCache:
    """Serialize refreshes and keep already-published generation paths readable."""

    def __init__(
        self, raw_dir: Path, processed_dir: Path, identity: DataIdentity
    ) -> None:
        self.identity = identity
        self.raw_dir = raw_dir / "cache-v2" / identity.key
        self.processed_dir = processed_dir / "cache-v2" / identity.key

    def lock(self, key: str) -> FileLock:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        return FileLock(self.processed_dir / f"{key}.lock", timeout=60)

    def _metadata(self, key: str) -> CacheReceipt | None:
        try:
            encoded = (self.processed_dir / f"{key}.json").read_bytes()
        except FileNotFoundError:
            return None
        receipt = CacheReceipt.model_validate_json(encoded)
        if receipt.identity != self.identity:
            raise ValueError("Cache identity does not match the requested data")
        receipt.validate_key(key)
        return receipt

    def receipt(self, key: str) -> CacheReceipt | None:
        receipt = self._metadata(key)
        if receipt is None:
            return None
        path = self.processed_path(receipt)
        try:
            exists = S_ISREG(path.stat().st_mode)
        except FileNotFoundError:
            exists = False
        if not exists:
            raise ValueError("Cache receipt references a missing data generation")
        return receipt

    def load_for_acquisition(
        self, key: str, start: datetime, end: datetime
    ) -> tuple[pd.DataFrame, Path] | None:
        """Under the writer lock, reuse readable bars or allow one fresh query."""
        with _allow_cache_repair():
            receipt = self.receipt(key)
            if receipt is not None and receipt.reusable(start, end):
                path = self.processed_path(receipt)
                try:
                    frame = DataLoader().load_parquet(path)
                except AttributeError:
                    return None  # pandas could not decode the saved column metadata.
                receipt.validate_bars(frame)
                return frame, path
        return None

    def processed_path(self, receipt: CacheReceipt) -> Path:
        return self.processed_dir / f"{receipt.generation}.parquet"

    def raw_path(self, receipt: CacheReceipt) -> Path:
        return self.raw_dir / f"{receipt.generation}.csv"

    def publish(
        self,
        key: str,
        *,
        raw: pd.DataFrame,
        frame: pd.DataFrame,
        query_start: datetime,
        query_end: datetime,
        fetched_at: datetime,
        save_raw: Callable[[pd.DataFrame, Path], None],
    ) -> CacheReceipt:
        """Call under lock; a failed refresh never changes the previous pointer.

        Readers can retain old immutable paths after dropping the lock. Published
        generations are retained; only this attempt's unpublished files are removed.
        """
        receipt = CacheReceipt(
            identity=self.identity,
            generation=uuid4().hex,
            query_start=query_start,
            query_end=query_end,
            fetched_at=fetched_at,
        )
        receipt.validate_key(key)
        # Keep valid prior coverage even when its Parquet file disappeared.
        try:
            previous = self._metadata(key)
        except ValueError:
            previous = None
        if previous is not None and (
            receipt.fetched_at < previous.fetched_at
            or not receipt.covers(previous.query_start, previous.query_end)
        ):
            raise ValueError(
                "Refresh cannot replace newer or wider cached query evidence"
            )
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        raw_path, processed_path = self.raw_path(receipt), self.processed_path(receipt)
        published = False
        try:
            with (
                TemporaryDirectory(prefix=".pending-", dir=self.raw_dir) as raw_temp,
                TemporaryDirectory(
                    prefix=".pending-", dir=self.processed_dir
                ) as processed_temp,
            ):
                raw_stage = Path(raw_temp) / "raw.csv"
                data_stage = Path(processed_temp) / "data.parquet"
                receipt_stage = Path(processed_temp) / "receipt.json"
                save_raw(raw, raw_stage)
                frame.to_parquet(data_stage, index=False)
                receipt_stage.write_text(receipt.model_dump_json(), encoding="utf-8")
                for path in (raw_stage, data_stage, receipt_stage):
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                raw_stage.replace(raw_path)
                data_stage.replace(processed_path)
                receipt_stage.replace(self.processed_dir / f"{key}.json")
                published = True
            return receipt
        finally:
            if not published:
                raw_path.unlink(missing_ok=True)
                processed_path.unlink(missing_ok=True)
