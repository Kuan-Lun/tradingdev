"""Publish immutable data generations with an atomic successful-query receipt."""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from io import TextIOBase
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

import pyarrow as arrow
from filelock import FileLock
from pyarrow import parquet

from tradingdev.adapters.storage.filesystem import sha256_file
from tradingdev.domain.data.cache import (
    CacheReceipt,
    DataIdentity,
)
from tradingdev.domain.data.loader import DataLoader

if TYPE_CHECKING:
    from collections.abc import Iterator
    from datetime import datetime

    import pandas as pd


class _CsvDigest(TextIOBase):
    """Hash pandas' UTF-8 CSV output without buffering the complete download."""

    mode = "w"

    def __init__(self) -> None:
        super().__init__()
        self.digest = hashlib.sha256()

    def write(self, text: str, /) -> int:
        self.digest.update(text.encode("utf-8"))
        return len(text)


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

    def _matches_generation(
        self, receipt: CacheReceipt, raw: pd.DataFrame, frame: pd.DataFrame
    ) -> bool:
        fresh = arrow.Table.from_pandas(frame, preserve_index=False)
        expected = fresh.to_pandas()
        stored_digest: str | None = None
        with _allow_cache_repair():
            receipt.validate_bars(frame)
            data_path, raw_path = self.processed_path(receipt), self.raw_path(receipt)
            if not all(S_ISREG(path.stat().st_mode) for path in (data_path, raw_path)):
                return False
            with data_path.open("rb") as stream:
                saved = parquet.read_table(stream)
            if saved.column_names != fresh.column_names or len(saved) != len(fresh):
                return False
            # A pandas round trip can turn nullable integers into floats. Compare
            # the payload first and then the view a reader gets from its metadata.
            if not saved.drop(["timestamp"]).equals(fresh.drop(["timestamp"])):
                return False
            try:
                observed = DataLoader().load_parquet(data_path)
            except AttributeError:
                # Malformed pandas metadata, e.g. a null column descriptor.
                return False
            times = expected["timestamp"]
            if not times.eq(observed["timestamp"]).fillna(False).all():
                return False
            if not observed.assign(timestamp=times).equals(expected):
                return False
            stored_digest = sha256_file(raw_path)
        if stored_digest is None:
            return False
        with _CsvDigest() as output:
            raw.to_csv(output, index=False)
            return output.digest.hexdigest() == stored_digest

    def _replace_receipt(self, key: str, receipt: CacheReceipt, stage: Path) -> None:
        path = stage / "receipt.json"
        with path.open("w", encoding="utf-8") as stream:
            stream.write(receipt.model_dump_json())
            stream.flush()
            os.fsync(stream.fileno())
        path.replace(self.processed_dir / f"{key}.json")

    def publish(
        self,
        key: str,
        *,
        raw: pd.DataFrame,
        frame: pd.DataFrame,
        query_start: datetime,
        query_end: datetime,
        fetched_at: datetime,
    ) -> CacheReceipt:
        """Publish under lock. The old pointer survives failures before replacement.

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
        if previous is not None and self._matches_generation(previous, raw, frame):
            receipt = receipt.model_copy(update={"generation": previous.generation})
            with TemporaryDirectory(prefix=".pending-", dir=self.processed_dir) as tmp:
                self._replace_receipt(key, receipt, Path(tmp))
            return receipt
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
                raw.to_csv(raw_stage, index=False)
                frame.to_parquet(data_stage, index=False)
                for path in (raw_stage, data_stage):
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                raw_stage.replace(raw_path)
                data_stage.replace(processed_path)
                self._replace_receipt(key, receipt, Path(processed_temp))
                published = True
            return receipt
        finally:
            if not published:
                raw_path.unlink(missing_ok=True)
                processed_path.unlink(missing_ok=True)
