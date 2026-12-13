import datetime as dt

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal


def region_summary(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by("region")
        .agg(
            pl.col("revenue").mean().alias("mean_rev"),
            pl.col("revenue").median().alias("median_rev"),
            pl.col("revenue").min().alias("min_rev"),
            pl.col("revenue").max().alias("max_rev"),
            pl.corr("revenue", "orders").alias("corr_rev_orders"),
        )
        .sort("mean_rev", descending=True)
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


def test_region_summary(sample_df: pl.DataFrame) -> None:
    actual = region_summary(sample_df)

    expected = (
        sample_df.group_by("region")
        .agg(
            mean_rev=pl.col("revenue").mean(),
            median_rev=pl.col("revenue").median(),
            min_rev=pl.col("revenue").min(),
            max_rev=pl.col("revenue").max(),
            corr_rev_orders=pl.corr("revenue", "orders"),
        )
        .sort("mean_rev", descending=True)
    )

    assert actual.height == 3
    assert set(actual.columns) >= {
        "region",
        "mean_rev",
        "median_rev",
        "min_rev",
        "max_rev",
        "corr_rev_orders",
    }
    assert actual["region"].to_list() == ["Москва", "Казань", "Екатеринбург"]
    assert_frame_equal(
        actual.select(
            ["region", "mean_rev", "median_rev", "min_rev", "max_rev", "corr_rev_orders"]
        ),
        expected,
        check_exact=False,
        rel_tol=1e-2,
    )


if __name__ == "__main__":
    df = sample_df.__wrapped__()
    print(df)
    print(region_summary(df))
