from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error

from src.conformal import conformal_quantile


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


TARGET = "PJME_MW"

TARGET_ALPHA = 0.10
GAMMA = 0.01
WINDOW_SIZE = 1000


def load_artifacts():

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

    calibration = calibration[
        calibration["is_interpolated"] == 0
    ]

    validation = validation[
        validation["is_interpolated"] == 0
    ]

    return model, features, calibration, validation


def adaptive_conformal():

    print("\n========== ADAPTIVE CONFORMAL ==========")

    model, features, calibration, validation = (
        load_artifacts()
    )

    # Initial calibration scores
    cal_predictions = model.predict(
        calibration[features]
    )

    cal_scores = np.abs(
        calibration[TARGET].to_numpy()
        - cal_predictions
    )

    val_predictions = model.predict(
        validation[features]
    )

    val_actual = validation[TARGET].to_numpy()

    alpha_t = TARGET_ALPHA

    scores = list(cal_scores[-WINDOW_SIZE:])

    records = []

    for timestamp, actual, prediction in zip(
        validation.index,
        val_actual,
        val_predictions
    ):

        # Current adaptive quantile
        q_t = conformal_quantile(
            scores,
            alpha_t
        )

        lower = prediction - q_t
        upper = prediction + q_t

        # Check coverage
        covered = lower <= actual <= upper

        error = 0 if covered else 1

        records.append({
            "Datetime": timestamp,
            "actual": actual,
            "prediction": prediction,
            "lower": lower,
            "upper": upper,
            "covered": covered,
            "alpha_t": alpha_t,
            "q_t": q_t
        })

        # Update alpha
        alpha_t = alpha_t + GAMMA * (
            TARGET_ALPHA - error
        )

        # Keep alpha within valid range
        alpha_t = np.clip(
            alpha_t,
            0.001,
            0.999
        )

        # Update rolling calibration scores
        new_score = abs(actual - prediction)

        scores.append(new_score)

        if len(scores) > WINDOW_SIZE:
            scores.pop(0)

    results = pd.DataFrame(records)

    coverage = results["covered"].mean()

    average_width = (
        results["upper"] - results["lower"]
    ).mean()

    mae = mean_absolute_error(
        results["actual"],
        results["prediction"]
    )

    print("\n========== RESULTS ==========")

    print("Target coverage:", 1 - TARGET_ALPHA)

    print(
        "Adaptive coverage:",
        round(coverage * 100, 2),
        "%"
    )

    print(
        "Average interval width:",
        round(average_width, 2),
        "MW"
    )

    print("MAE:", round(mae, 2))

    print(
        "Final adaptive alpha:",
        round(float(alpha_t), 4)
    )

    results.to_csv(
        REPORT_DIR / "adaptive_predictions.csv",
        index=False
    )

    metrics = {
        "target_coverage": 1 - TARGET_ALPHA,
        "adaptive_coverage": float(coverage),
        "average_width": float(average_width),
        "mae": float(mae),
        "gamma": GAMMA,
        "window_size": WINDOW_SIZE,
        "final_alpha": float(alpha_t)
    }

    with open(
        REPORT_DIR / "adaptive_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nAdaptive experiment completed!")


if __name__ == "__main__":
    adaptive_conformal()