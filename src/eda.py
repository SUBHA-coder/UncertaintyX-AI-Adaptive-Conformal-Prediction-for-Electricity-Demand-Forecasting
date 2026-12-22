from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.stattools import acf

from src.data_loader import load_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


def analyze_data():

    df = load_data()

    demand = df["PJME_MW"].astype(float)

    print("\n========== MATHEMATICAL EDA ==========")

    # ----------------------------------------
    # 1. Basic statistical properties
    # ----------------------------------------

    print("\n1. BASIC STATISTICS")

    print("Mean:", demand.mean())
    print("Median:", demand.median())
    print("Variance:", demand.var())
    print("Standard deviation:", demand.std())
    print("Skewness:", demand.skew())
    print("Kurtosis:", demand.kurt())

    # ----------------------------------------
    # 2. Timestamp continuity
    # ----------------------------------------

    print("\n2. TIMESTAMP CONTINUITY")

    expected_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h"
    )

    missing_timestamps = expected_index.difference(
        df.index
    )

    print("Expected hourly timestamps:", len(expected_index))
    print("Available timestamps:", len(df))
    print("Missing hourly timestamps:", len(missing_timestamps))

    print("\nFirst 10 missing timestamps:")
    print(missing_timestamps[:10])

    # ----------------------------------------
    # 3. Demand distribution
    # ----------------------------------------

    plt.figure(figsize=(12, 5))

    sns.histplot(
        demand,
        bins=60,
        kde=True
    )

    plt.title("Electricity Demand Distribution")
    plt.xlabel("Electricity Demand (MW)")
    plt.ylabel("Frequency")

    save_plot("01_demand_distribution.png")

    # ----------------------------------------
    # 4. Historical demand
    # ----------------------------------------

    plt.figure(figsize=(15, 5))

    plt.plot(
        demand.index,
        demand.values,
        linewidth=0.5
    )

    plt.title("Historical Electricity Demand")
    plt.xlabel("Year")
    plt.ylabel("Demand (MW)")

    save_plot("02_historical_demand.png")

    # ----------------------------------------
    # 5. Hourly seasonality
    # ----------------------------------------

    hourly_average = demand.groupby(
        demand.index.hour
    ).mean()

    plt.figure(figsize=(12, 5))

    plt.plot(
        hourly_average.index,
        hourly_average.values,
        marker="o"
    )

    plt.title("Average Electricity Demand by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Demand (MW)")

    save_plot("03_hourly_seasonality.png")

    # ----------------------------------------
    # 6. Weekly seasonality
    # ----------------------------------------

    weekly_average = demand.groupby(
        demand.index.dayofweek
    ).mean()

    plt.figure(figsize=(10, 5))

    plt.bar(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        weekly_average.values
    )

    plt.title("Average Electricity Demand by Weekday")
    plt.ylabel("Average Demand (MW)")

    save_plot("04_weekly_seasonality.png")

    # ----------------------------------------
    # 7. Rolling statistics
    # ----------------------------------------

    rolling_mean = demand.rolling(
        window=24
    ).mean()

    rolling_std = demand.rolling(
        window=24
    ).std()

    recent = demand.iloc[:24 * 30]

    plt.figure(figsize=(15, 6))

    plt.plot(
        recent.index,
        recent.values,
        label="Actual Demand",
        alpha=0.5
    )

    plt.plot(
        rolling_mean.loc[recent.index],
        label="24-Hour Rolling Mean"
    )

    plt.plot(
        rolling_std.loc[recent.index],
        label="24-Hour Rolling Std"
    )

    plt.title("Rolling Mean and Standard Deviation")
    plt.legend()

    save_plot("05_rolling_statistics.png")

    # ----------------------------------------
    # 8. Autocorrelation
    # ----------------------------------------

    print("\n3. AUTOCORRELATION")

    # Use an uninterrupted sequence of hourly data.
    hourly_series = demand.asfreq("h")

    # Select a continuous segment for exploratory ACF.
    valid_segments = hourly_series.notna().groupby(
        hourly_series.isna().cumsum()
    )

    segments = [
        segment
        for _, segment in valid_segments
        if segment.notna().all() and len(segment) >= 24 * 30
    ]

    if not segments:
        print("No sufficiently long continuous segment found.")

    else:
        longest_segment = max(
            segments,
            key=len
        )

        acf_values = acf(
            longest_segment.values,
            nlags=168,
            fft=True
        )

        print("Lag 1 correlation:", acf_values[1])
        print("Lag 24 correlation:", acf_values[24])
        print("Lag 168 correlation:", acf_values[168])

        plt.figure(figsize=(14, 5))

        plt.plot(
            range(len(acf_values)),
            acf_values
        )

        plt.title("Autocorrelation Function")
        plt.xlabel("Lag (Hours)")
        plt.ylabel("Autocorrelation")

        save_plot("06_autocorrelation.png")

    # ----------------------------------------
    # 9. Yearly distribution changes
    # ----------------------------------------

    yearly_stats = demand.groupby(
        demand.index.year
    ).agg(["mean", "std"])

    print("\n4. YEARLY STATISTICS")
    print(yearly_stats)

    plt.figure(figsize=(12, 5))

    plt.plot(
        yearly_stats.index,
        yearly_stats["mean"],
        marker="o",
        label="Yearly Mean"
    )

    plt.title("Yearly Average Electricity Demand")
    plt.xlabel("Year")
    plt.ylabel("Average Demand (MW)")
    plt.legend()

    save_plot("07_yearly_demand.png")

    print("\nEDA completed successfully!")
    print("Plots saved to:", REPORT_DIR)


if __name__ == "__main__":
    analyze_data()