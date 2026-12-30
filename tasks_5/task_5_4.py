import datetime as dt

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest


def plot_kazan_dual_axis(df: pl.DataFrame) -> plt.Figure:
    kazan_df = (
        df.filter(pl.col("region") == "Казань")
        .sort("date")
        .with_columns(
            pl.col("revenue").rolling_mean(window_size=7, min_samples=1).alias("roll7_mean"),
            pl.col("revenue").cum_sum().alias("cum_revenue"),
        )
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))

    (l1,) = ax1.plot(
        kazan_df["date"], kazan_df["roll7_mean"], color="tab:blue", label="Скользящее среднее 7 дн."
    )
    ax1.set_xlabel("Дата")
    ax1.set_ylabel("Скользящее среднее выручки", color="tab:blue")

    ax2 = ax1.twinx()
    (l2,) = ax2.plot(
        kazan_df["date"], kazan_df["cum_revenue"], color="tab:green", label="Накопленная выручка"
    )
    ax2.set_ylabel("Накопленная выручка")

    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(handles=[l1, l2])
    ax1.set_title("Казань: динамика выручки", color="tab:green")
    fig.tight_layout()

    return fig


matplotlib.use("Agg")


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


def test_plot_kazan_dual_axis(sample_df: pl.DataFrame) -> None:
    fig = plot_kazan_dual_axis(sample_df)
    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 2
        ax1, ax2 = fig.axes

        assert len(ax1.lines) >= 1
        assert len(ax2.lines) >= 1

        legend = ax1.get_legend()
        assert legend is not None
        assert len(legend.get_texts()) == 2
    finally:
        plt.close(fig)


if __name__ == "__main__":
    df = sample_df.__wrapped__()
    fig = plot_kazan_dual_axis(df)
    fig.savefig("kazan_plot.png")
    print("График сохранен")
