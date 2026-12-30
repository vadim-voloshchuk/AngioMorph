import datetime as dt

import numpy as np
import polars as pl
import pytest


def top3_diff_from_mean(df: pl.DataFrame) -> pl.DataFrame:
    return (
        (
            df.with_columns(
                (pl.col("revenue") - pl.col("revenue").mean().over("region")).alias(
                    "diff_from_mean"
                )
            )
        )
        .filter(pl.col("diff_from_mean") > 0)
        .sort("diff_from_mean", descending=True)
        .group_by("region", maintain_order=True)
        .head(3)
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


def test_top3_diff_from_mean(sample_df: pl.DataFrame) -> None:
    actual = top3_diff_from_mean(sample_df)

    expected = (
        sample_df.with_columns(
            diff_from_mean=pl.col("revenue") - pl.col("revenue").mean().over("region")
        )
        .with_columns(rank_in_reg=pl.col("diff_from_mean").rank(descending=True).over("region"))
        .filter(pl.col("rank_in_reg") <= 3)
        .drop("rank_in_reg")
    )

    assert "diff_from_mean" in actual.columns
    assert actual.height == 9

    counts_by_reg = actual.group_by("region").len().sort("region")
    assert counts_by_reg["len"].to_list() == [3, 3, 3]

    actual_sorted = actual.sort(["region", "diff_from_mean"], descending=[False, True])
    expected_sorted = expected.sort(["region", "diff_from_mean"], descending=[False, True])
    assert actual_sorted["region"].to_list() == expected_sorted["region"].to_list()
    assert actual_sorted["date"].to_list() == expected_sorted["date"].to_list()


if __name__ == "__main__":
    df = sample_df.__wrapped__()
    print(df)
    print(top3_diff_from_mean(df))
