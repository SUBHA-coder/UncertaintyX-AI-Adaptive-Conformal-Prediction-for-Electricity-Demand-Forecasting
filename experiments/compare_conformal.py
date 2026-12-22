from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def compare_methods():

    print("\n========== RESEARCH COMPARISON ==========")

    fixed = pd.read_csv(
        REPORT_DIR / "fixed_validation_predictions.csv",
        parse_dates=["Datetime"]
    )

    adaptive = pd.read_csv(
        REPORT_DIR / "adaptive_predictions.csv",
        parse_dates=["Datetime"]
    )

    fixed = fixed.set_index("Datetime")
    adaptive = adaptive.set_index("Datetime")

    # Ensure identical evaluation timestamps
    common_index = fixed.index.intersection(
        adaptive.index
    )

    fixed = fixed.loc[common_index]
    adaptive = adaptive.loc[common_index]

    if len(common_index) == 0:
        raise ValueError(
            "No matching validation timestamps found."
        )

    print("Compared observations:", len(common_index))

    # ----------------------------------------
    # Coverage and width comparison
    # ----------------------------------------

    fixed_coverage = fixed["covered"].mean()
    adaptive_coverage = adaptive["covered"].mean()

    fixed_width = (
        fixed["upper"] - fixed["lower"]
    ).mean()

    adaptive_width = (
        adaptive["upper"] - adaptive["lower"]
    ).mean()

    summary = pd.DataFrame({
        "method": ["Fixed", "Adaptive"],
        "coverage": [
            fixed_coverage,
            adaptive_coverage
        ],
        "average_width": [
            fixed_width,
            adaptive_width
        ]
    })

    print("\n========== SUMMARY ==========")
    print(summary.to_string(index=False))

    summary.to_csv(
        REPORT_DIR / "research_comparison.csv",
        index=False
    )

    # ----------------------------------------
    # 1. Coverage comparison
    # ----------------------------------------

    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["method"],
        summary["coverage"] * 100
    )

    plt.axhline(
        90,
        color="red",
        linestyle="--",
        label="Target Coverage"
    )

    plt.ylabel("Coverage (%)")
    plt.title("Fixed vs Adaptive Coverage")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "08_coverage_comparison.png",
        dpi=150
    )
    plt.close()

    # ----------------------------------------
    # 2. Interval width comparison
    # ----------------------------------------

    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["method"],
        summary["average_width"]
    )

    plt.ylabel("Average Interval Width (MW)")
    plt.title("Prediction Interval Width Comparison")

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "09_interval_width_comparison.png",
        dpi=150
    )
    plt.close()

    # ----------------------------------------
    # 3. Rolling coverage
    # ----------------------------------------

    window = 168

    fixed_rolling = (
        fixed["covered"].astype(float)
        .rolling(window).mean()
    )

    adaptive_rolling = (
        adaptive["covered"].astype(float)
        .rolling(window).mean()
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
        color="red",
        linestyle="--",
        label="Target"
    )

    plt.title("Rolling 168-Hour Coverage")
    plt.ylabel("Coverage (%)")
    plt.xlabel("Date")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "10_rolling_coverage.png",
        dpi=150
    )
    plt.close()

    # ----------------------------------------
    # 4. Prediction interval visualization
    # ----------------------------------------

    sample = adaptive.iloc[:168]

    plt.figure(figsize=(15, 6))

    plt.plot(
        sample.index,
        sample["actual"],
        label="Actual Demand",
        color="black"
    )

    plt.plot(
        sample.index,
        sample["prediction"],
        label="Predicted Demand"
    )

    plt.fill_between(
        sample.index,
        sample["lower"],
        sample["upper"],
        alpha=0.25,
        label="Adaptive Interval"
    )

    plt.title("Adaptive Prediction Intervals: First 168 Hours")
    plt.ylabel("Electricity Demand (MW)")
    plt.xlabel("Date")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "11_adaptive_intervals.png",
        dpi=150
    )
    plt.close()

    # ----------------------------------------
    # 5. Adaptive alpha evolution
    # ----------------------------------------

    plt.figure(figsize=(15, 5))

    plt.plot(
        adaptive.index,
        adaptive["alpha_t"]
    )

    plt.axhline(
        0.10,
        color="red",
        linestyle="--",
        label="Target Alpha"
    )

    plt.title("Adaptive Miscoverage Level Over Time")
    plt.xlabel("Date")
    plt.ylabel("Adaptive Alpha")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "12_adaptive_alpha.png",
        dpi=150
    )
    plt.close()

    print("\nResearch plots generated successfully!")


if __name__ == "__main__":
    compare_methods()