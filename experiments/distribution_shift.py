from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp, wasserstein_distance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_distribution_shift():

    print("\n========== DISTRIBUTION SHIFT ANALYSIS ==========")

    fixed = pd.read_csv(
        REPORT_DIR / "fixed_validation_predictions.csv",
        parse_dates=["Datetime"]
    ).set_index("Datetime")

    adaptive = pd.read_csv(
        REPORT_DIR / "adaptive_predictions.csv",
        parse_dates=["Datetime"]
    ).set_index("Datetime")

    # Align both methods to identical timestamps
    common_index = fixed.index.intersection(
        adaptive.index
    )

    fixed = fixed.loc[common_index].sort_index()
    adaptive = adaptive.loc[common_index].sort_index()

    # Absolute prediction errors
    fixed["error"] = np.abs(
        fixed["actual"] - fixed["prediction"]
    )

    adaptive["error"] = np.abs(
        adaptive["actual"] - adaptive["prediction"]
    )

    # ----------------------------------------
    # 1. Compare first and second halves
    # ----------------------------------------

    midpoint = len(fixed) // 2

    first_half = fixed.iloc[:midpoint]["error"]
    second_half = fixed.iloc[midpoint:]["error"]

    ks_stat, ks_pvalue = ks_2samp(
        first_half,
        second_half
    )

    wasserstein = wasserstein_distance(
        first_half,
        second_half
    )

    print("\n========== STATISTICAL TESTS ==========")

    print("KS statistic:", round(ks_stat, 4))
    print("KS p-value:", round(ks_pvalue, 6))
    print("Wasserstein distance:", round(wasserstein, 2))

    if ks_pvalue < 0.05:
        print("Evidence of distribution differences detected.")
    else:
        print("No statistically significant difference detected.")

    # ----------------------------------------
    # 2. Coverage by time period
    # ----------------------------------------

    records = []

    for label, start, end in [
        ("First Half", 0, midpoint),
        ("Second Half", midpoint, len(fixed))
    ]:

        fixed_part = fixed.iloc[start:end]
        adaptive_part = adaptive.iloc[start:end]

        records.append({
            "period": label,
            "fixed_coverage": fixed_part["covered"].mean(),
            "adaptive_coverage": adaptive_part["covered"].mean(),
            "fixed_width": (
                fixed_part["upper"] - fixed_part["lower"]
            ).mean(),
            "adaptive_width": (
                adaptive_part["upper"] - adaptive_part["lower"]
            ).mean()
        })

    summary = pd.DataFrame(records)

    print("\n========== PERIOD COMPARISON ==========")
    print(summary.to_string(index=False))

    summary.to_csv(
        REPORT_DIR / "distribution_shift_summary.csv",
        index=False
    )

    # ----------------------------------------
    # 3. Error distribution visualization
    # ----------------------------------------

    plt.figure(figsize=(12, 5))

    plt.hist(
        first_half,
        bins=60,
        alpha=0.5,
        density=True,
        label="First Half"
    )

    plt.hist(
        second_half,
        bins=60,
        alpha=0.5,
        density=True,
        label="Second Half"
    )

    plt.title("Prediction Error Distribution Shift")
    plt.xlabel("Absolute Prediction Error (MW)")
    plt.ylabel("Density")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "13_error_distribution_shift.png",
        dpi=150
    )
    plt.close()

    # ----------------------------------------
    # 4. Rolling mean absolute error
    # ----------------------------------------

    rolling_error = fixed["error"].rolling(
        window=168
    ).mean()

    plt.figure(figsize=(15, 5))

    plt.plot(
        rolling_error.index,
        rolling_error
    )

    plt.title("Rolling 168-Hour Mean Absolute Error")
    plt.xlabel("Date")
    plt.ylabel("Rolling MAE (MW)")

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "14_rolling_prediction_error.png",
        dpi=150
    )
    plt.close()

    # ----------------------------------------
    # 5. Coverage over time
    # ----------------------------------------

    fixed_rolling = (
        fixed["covered"].astype(float)
        .rolling(168).mean()
    )

    adaptive_rolling = (
        adaptive["covered"].astype(float)
        .rolling(168).mean()
    )

    plt.figure(figsize=(15, 6))

    plt.plot(
        fixed_rolling.index,
        fixed_rolling * 100,
        label="Fixed"
    )

    plt.plot(
        adaptive_rolling.index,
        adaptive_rolling * 100,
        label="Adaptive"
    )

    plt.axhline(
        90,
        linestyle="--",
        color="red",
        label="Target Coverage"
    )

    plt.title("Coverage Stability Under Distribution Changes")
    plt.xlabel("Date")
    plt.ylabel("Rolling Coverage (%)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "15_coverage_under_shift.png",
        dpi=150
    )
    plt.close()

    print("\nDistribution shift analysis completed!")


if __name__ == "__main__":
    analyze_distribution_shift()