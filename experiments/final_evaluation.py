from pathlib import Path
from collections import deque
import json

import joblib
import numpy as np
import pandas as pd

from src.conformal import conformal_quantile


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "PJME_MW"
TARGET_ALPHA = 0.10
GAMMA = 0.01
WINDOW_SIZE = 1000


def evaluate():

    print("\n========== FINAL RESEARCH EVALUATION ==========")

    model = joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )

    features = joblib.load(
        MODEL_DIR / "feature_columns.joblib"
    )

    calibration = pd.read_parquet(
        DATA_DIR / "calibration.parquet"
    )

    validation = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    test = pd.read_parquet(
        DATA_DIR / "test.parquet"
    )

    calibration = calibration[
        calibration["is_interpolated"] == 0
    ]

    validation = validation[
        validation["is_interpolated"] == 0
    ]

    test = test[
        test["is_interpolated"] == 0
    ]

    # ---------------------------------------
    # Calibration scores
    # ---------------------------------------

    cal_predictions = model.predict(
        calibration[features]
    )

    cal_scores = np.abs(
        calibration[TARGET].to_numpy()
        - cal_predictions
    )

    fixed_q = conformal_quantile(
        cal_scores,
        TARGET_ALPHA
    )

    # ---------------------------------------
    # Initialize adaptive method
    # ---------------------------------------

    scores = deque(
        cal_scores[-WINDOW_SIZE:],
        maxlen=WINDOW_SIZE
    )

    alpha_t = TARGET_ALPHA

    # Warm up the adaptive method on validation.
    # This uses each observed value only after prediction.

    val_predictions = model.predict(
        validation[features]
    )

    for actual, prediction in zip(
        validation[TARGET].to_numpy(),
        val_predictions
    ):

        q_t = conformal_quantile(
            list(scores),
            alpha_t
        )

        covered = (
            prediction - q_t
            <= actual
            <= prediction + q_t
        )

        error = 0 if covered else 1

        alpha_t = float(np.clip(
            alpha_t + GAMMA * (TARGET_ALPHA - error),
            0.001,
            0.999
        ))

        scores.append(
            abs(actual - prediction)
        )

    print("Adaptive warm-up completed.")
    print("Starting test alpha:", round(alpha_t, 4))

    # ---------------------------------------
    # Evaluate on test
    # ---------------------------------------

    test_predictions = model.predict(
        test[features]
    )

    records = []

    for timestamp, actual, prediction in zip(
        test.index,
        test[TARGET].to_numpy(),
        test_predictions
    ):

        fixed_lower = prediction - fixed_q
        fixed_upper = prediction + fixed_q

        fixed_covered = (
            fixed_lower <= actual <= fixed_upper
        )

        adaptive_q = conformal_quantile(
            list(scores),
            alpha_t
        )

        adaptive_lower = prediction - adaptive_q
        adaptive_upper = prediction + adaptive_q

        adaptive_covered = (
            adaptive_lower <= actual <= adaptive_upper
        )

        records.append({
            "Datetime": timestamp,
            "actual": actual,
            "prediction": prediction,
            "fixed_lower": fixed_lower,
            "fixed_upper": fixed_upper,
            "fixed_covered": fixed_covered,
            "adaptive_lower": adaptive_lower,
            "adaptive_upper": adaptive_upper,
            "adaptive_covered": adaptive_covered,
            "adaptive_alpha": alpha_t
        })

        error = 0 if adaptive_covered else 1

        alpha_t = float(np.clip(
            alpha_t + GAMMA * (TARGET_ALPHA - error),
            0.001,
            0.999
        ))

        scores.append(
            abs(actual - prediction)
        )

    results = pd.DataFrame(records)

    # ---------------------------------------
    # Metrics
    # ---------------------------------------

    fixed_coverage = results[
        "fixed_covered"
    ].mean()

    adaptive_coverage = results[
        "adaptive_covered"
    ].mean()

    fixed_width = (
        results["fixed_upper"]
        - results["fixed_lower"]
    ).mean()

    adaptive_width = (
        results["adaptive_upper"]
        - results["adaptive_lower"]
    ).mean()

    mae = np.mean(
        np.abs(
            results["actual"]
            - results["prediction"]
        )
    )

    summary = pd.DataFrame([
        {
            "method": "Fixed Conformal",
            "coverage": fixed_coverage,
            "average_width": fixed_width,
            "mae": mae
        },
        {
            "method": "Adaptive Conformal",
            "coverage": adaptive_coverage,
            "average_width": adaptive_width,
            "mae": mae
        }
    ])

    print("\n========== FINAL TEST COMPARISON ==========")
    print(summary.to_string(index=False))

    results.to_csv(
        REPORT_DIR / "final_test_predictions.csv",
        index=False
    )

    summary.to_csv(
        REPORT_DIR / "final_test_comparison.csv",
        index=False
    )

    print("\nFinal evaluation completed successfully!")


if __name__ == "__main__":
    evaluate()