"""Tests for the data loader."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from tradingdev.domain.data.loader import DataLoader

if TYPE_CHECKING:
    from pathlib import Path


class TestDataLoader:
    def setup_method(self) -> None:
        self.loader = DataLoader()

    def test_parquet_round_trip(
        self, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        path = tmp_path / "test.parquet"
        sample_ohlcv_df.to_parquet(path, index=False)

        result = self.loader.load_parquet(path)
        assert len(result) == len(sample_ohlcv_df)
        assert result["timestamp"].dt.tz is not None

    def test_csv_round_trip(
        self, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        path = tmp_path / "test.csv"
        sample_ohlcv_df.to_csv(path, index=False)

        result = self.loader.load_csv(path)
        assert len(result) == len(sample_ohlcv_df)
        assert result["timestamp"].dt.tz is not None

    def test_csv_checks_day_before_pandas_date_inference(self, tmp_path: Path) -> None:
        path = tmp_path / "bars.csv"
        path.write_text("timestamp,close\n2024-02,100\n", encoding="utf-8")
        with pytest.raises(ValueError, match="fixed ISO date"):
            self.loader.load_csv(path)
        path.write_text("timestamp,close\n20240201T080000+0800,100\n", encoding="utf-8")
        assert (
            self.loader.load_csv(path)["timestamp"].iloc[0].isoformat()
            == "2024-02-01T00:00:00+00:00"
        )

    def test_parquet_validates_the_utc_year_on_typed_columns(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "bars.parquet"
        pd.DataFrame(
            {"timestamp": np.array(["10000-01-01"], dtype="datetime64[ms]")}
        ).to_parquet(path)
        with pytest.raises(ValueError, match="calendar year"):
            self.loader.load_parquet(path)
