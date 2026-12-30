import datetime as dt

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal


def rolling_5d_ekb(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["region", "date"])
    return (
        (
            df.with_columns(
                pl.col("revenue")
                .rolling_sum(window_size=5, min_samples=1)
                .over("region")
                .alias("roll5_sum"),
                pl.col("revenue")
                .rolling_median(window_size=5, min_samples=1)
                .over("region")
                .alias("roll5_median"),
            )
        )
        .filter(pl.col("region") == "Екатеринбург")
        .head(7)
    )


@pytest.fixture
def sample_df() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    start_date = dt.date(2025, 1, 1)
    dates = [start_date + dt.timedelta(days=i) for i in range(60)]
    regions = ["Москва", "Казань", "Екатеринбург"]
    base_level = {"Москва": 140.0, "Казань": 95.0, "Екатеринбург": 80.0}

    rows = []
    for reg in regions:
        for day_idx, d in enumerate(dates):
            trend = 0.8 * day_idx
            season = 12.0 * np.sin(2 * np.pi * day_idx / 7.0)
            revenue = round(base_level[reg] + trend + season + rng.normal(0, 7.5), 2)
            orders = int(max(5, round(revenue / 4.2 + rng.normal(0, 2.0))))
            rows.append(
                {
                    "date": d,
                    "region": reg,
                    "revenue": revenue,
                    "orders": orders,
                }
            )

    return pl.DataFrame(rows).sort(["region", "date"])


def test_rolling_5d_ekb(sample_df: pl.DataFrame) -> None:
    actual = rolling_5d_ekb(sample_df)

    expected = (
        sample_df.sort(["region", "date"])
        .with_columns(
            roll5_sum=pl.col("revenue").rolling_sum(window_size=5, min_samples=1).over("region"),
            roll5_median=pl.col("revenue")
            .rolling_median(window_size=5, min_samples=1)
            .over("region"),
        )
        .filter(pl.col("region") == "Екатеринбург")
        .head(7)
    )

    assert actual.height == 7
    assert actual["region"].to_list() == ["Екатеринбург"] * 7
    assert "roll5_sum" in actual.columns
    assert "roll5_median" in actual.columns
    assert_frame_equal(
        actual.select(["date", "region", "revenue", "roll5_sum", "roll5_median"]),
        expected.select(["date", "region", "revenue", "roll5_sum", "roll5_median"]),
        check_exact=False,
        rel_tol=1e-2,
    )


if __name__ == "__main__":
    df = sample_df.__wrapped__()
    print(df)
    print(rolling_5d_ekb(df))
