from pathlib import Path
import json

import mlflow
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"


def load_json(filename):

    with open(
        REPORT_DIR / filename,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def track_experiments():

    print("\n========== MLFLOW TRACKING ==========")

    mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

    mlflow.set_experiment(
        "UncertaintyX_AI_Research"
    )

    fixed = load_json(
        "conformal_metrics.json"
    )

    adaptive = load_json(
        "adaptive_metrics.json"
    )

    # ----------------------------------------
    # 1. Fixed conformal experiment
    # ----------------------------------------

    with mlflow.start_run(
        run_name="Fixed_Conformal"
    ):

        mlflow.log_param(
            "method",
            "split_conformal"
        )

        mlflow.log_param(
            "base_model",
            "random_forest"
        )

        mlflow.log_param(
            "target_coverage",
            fixed["target_coverage"]
        )

        mlflow.log_metric(
            "validation_coverage",
            fixed["validation_coverage"]
        )

        mlflow.log_metric(
            "validation_width",
            fixed["validation_width"]
        )

        mlflow.log_metric(
            "test_coverage",
            fixed["test_coverage"]
        )

        mlflow.log_metric(
            "test_width",
            fixed["test_width"]
        )

        mlflow.log_metric(
            "conformal_threshold",
            fixed["conformal_threshold"]
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "conformal_metrics.json")
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "08_coverage_comparison.png")
        )

        print("Fixed conformal experiment logged.")

    # ----------------------------------------
    # 2. Adaptive conformal experiment
    # ----------------------------------------

    with mlflow.start_run(
        run_name="Adaptive_Conformal"
    ):

        mlflow.log_param(
            "method",
            "adaptive_conformal"
        )

        mlflow.log_param(
            "base_model",
            "random_forest"
        )

        mlflow.log_param(
            "target_coverage",
            adaptive["target_coverage"]
        )

        mlflow.log_param(
            "gamma",
            adaptive["gamma"]
        )

        mlflow.log_param(
            "window_size",
            adaptive["window_size"]
        )

        mlflow.log_metric(
            "validation_coverage",
            adaptive["adaptive_coverage"]
        )

        mlflow.log_metric(
            "validation_width",
            adaptive["average_width"]
        )

        mlflow.log_metric(
            "validation_mae",
            adaptive["mae"]
        )

        mlflow.log_metric(
            "final_alpha",
            adaptive["final_alpha"]
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "adaptive_metrics.json")
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "10_rolling_coverage.png")
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "12_adaptive_alpha.png")
        )

        print("Adaptive conformal experiment logged.")

    print("\nMLflow tracking completed successfully!")


if __name__ == "__main__":
    track_experiments()