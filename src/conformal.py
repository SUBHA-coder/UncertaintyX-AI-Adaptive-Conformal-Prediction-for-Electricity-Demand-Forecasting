from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


TARGET = "PJME_MW"
ALPHA = 0.10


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

    test = pd.read_parquet(
        DATA_DIR / "test.parquet"
    )

    # Remove interpolated target observations
    calibration = calibration[
        calibration["is_interpolated"] == 0
    ]

    validation = validation[
        validation["is_interpolated"] == 0
    ]

    test = test[
        test["is_interpolated"] == 0
    ]

    return model, features, calibration, validation, test


def conformal_quantile(scores, alpha):

    scores = np.asarray(scores, dtype=float)

    if len(scores) == 0:
        raise ValueError("Calibration scores cannot be empty.")

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")

    n = len(scores)

    rank = int(
        np.ceil((n + 1) * (1 - alpha))
    )

    if rank > n:
        return float("inf")

    sorted_scores = np.sort(scores)

    return float(sorted_scores[rank - 1])


def evaluate_intervals(y_true, lower, upper):

    y_true = np.asarray(y_true)

    covered = (
        (y_true >= lower) &
        (y_true <= upper)
    )

    coverage = np.mean(covered)

    width = np.mean(upper - lower)

    return coverage, width


def run_conformal():

    print("\n========== CONFORMAL PREDICTION ==========")

    model, features, calibration, validation, test = (
        load_artifacts()
    )

    # ----------------------------------------
    # 1. Calibration
    # ----------------------------------------

    X_cal = calibration[features]
    y_cal = calibration[TARGET].to_numpy()

    cal_predictions = model.predict(X_cal)

    calibration_scores = np.abs(
        y_cal - cal_predictions
    )

    q = conformal_quantile(
        calibration_scores,
        ALPHA
    )

    print("\nCalibration samples:", len(y_cal))
    print("Target coverage:", 1 - ALPHA)
    print("Conformal threshold:", round(q, 2), "MW")

    # ----------------------------------------
    # 2. Validation evaluation
    # ----------------------------------------

    X_val = validation[features]
    y_val = validation[TARGET].to_numpy()

    val_predictions = model.predict(X_val)

    val_lower = val_predictions - q
    val_upper = val_predictions + q

    val_coverage, val_width = evaluate_intervals(
        y_val,
        val_lower,
        val_upper
    )

    print("\n========== VALIDATION ==========")
    print("MAE:", round(mean_absolute_error(
        y_val, val_predictions
    ), 2))

    print("Coverage:", round(val_coverage * 100, 2), "%")
    print("Average interval width:", round(val_width, 2), "MW")

    # ----------------------------------------
    # 3. Test evaluation
    # ----------------------------------------

    X_test = test[features]
    y_test = test[TARGET].to_numpy()

    test_predictions = model.predict(X_test)

    test_lower = test_predictions - q
    test_upper = test_predictions + q

    test_coverage, test_width = evaluate_intervals(
        y_test,
        test_lower,
        test_upper
    )

    print("\n========== TEST ==========")
    print("MAE:", round(mean_absolute_error(
        y_test, test_predictions
    ), 2))

    print("Coverage:", round(test_coverage * 100, 2), "%")
    print("Average interval width:", round(test_width, 2), "MW")
        # ----------------------------------------
    # Save validation predictions
    # ----------------------------------------

    validation_results = pd.DataFrame({
        "actual": y_val,
        "prediction": val_predictions,
        "lower": val_lower,
        "upper": val_upper,
        "covered": (
            (y_val >= val_lower) &
            (y_val <= val_upper)
        )
    }, index=validation.index)

    validation_results.to_csv(
        REPORT_DIR / "fixed_validation_predictions.csv",
        index_label="Datetime"
    )
    # ----------------------------------------
    # 4. Save test predictions
    # ----------------------------------------

    results = pd.DataFrame({
        "actual": y_test,
        "prediction": test_predictions,
        "lower_bound": test_lower,
        "upper_bound": test_upper,
        "covered": (
            (y_test >= test_lower) &
            (y_test <= test_upper)
        )
    }, index=test.index)

    results.to_csv(
        REPORT_DIR / "conformal_predictions.csv",
        index_label="Datetime"
    )

    metrics = {
        "alpha": ALPHA,
        "target_coverage": 1 - ALPHA,
        "calibration_samples": len(y_cal),
        "conformal_threshold": q,
        "validation_coverage": float(val_coverage),
        "validation_width": float(val_width),
        "test_coverage": float(test_coverage),
        "test_width": float(test_width)
    }

    with open(
        REPORT_DIR / "conformal_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nResults saved successfully!")


if __name__ == "__main__":
    run_conformal()