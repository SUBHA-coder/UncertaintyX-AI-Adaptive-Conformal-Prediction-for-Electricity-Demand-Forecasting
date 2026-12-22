from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


TARGET = "PJME_MW"

EXCLUDE_COLUMNS = [
    TARGET,
    "is_interpolated"
]


def load_datasets():

    train = pd.read_parquet(
        DATA_DIR / "train.parquet"
    )

    validation = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    features = [
        col for col in train.columns
        if col not in EXCLUDE_COLUMNS
    ]

    # Exclude interpolated target observations
    train = train[train["is_interpolated"] == 0]
    validation = validation[
        validation["is_interpolated"] == 0
    ]

    X_train = train[features]
    y_train = train[TARGET]

    X_val = validation[features]
    y_val = validation[TARGET]

    print("\nTraining samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Feature count:", len(features))

    return X_train, y_train, X_val, y_val, features


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    mae = mean_absolute_error(
        y,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y, predictions)
    )

    return mae, rmse


def train_models():

    X_train, y_train, X_val, y_val, features = (
        load_datasets()
    )

    models = {

        "linear_regression": LinearRegression(),

        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "xgboost": XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    print("\n========== MODEL TRAINING ==========")

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(
            X_train,
            y_train
        )

        train_mae, train_rmse = evaluate_model(
            model,
            X_train,
            y_train
        )

        val_mae, val_rmse = evaluate_model(
            model,
            X_val,
            y_val
        )

        print("Train MAE:", round(train_mae, 2))
        print("Validation MAE:", round(val_mae, 2))
        print("Validation RMSE:", round(val_rmse, 2))

        joblib.dump(
            model,
            MODEL_DIR / f"{name}.joblib"
        )

        results.append({
            "model": name,
            "train_mae": train_mae,
            "train_rmse": train_rmse,
            "validation_mae": val_mae,
            "validation_rmse": val_rmse
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_mae"
    )

    results_df.to_csv(
        MODEL_DIR / "baseline_results.csv",
        index=False
    )

    joblib.dump(
        features,
        MODEL_DIR / "feature_columns.joblib"
    )

    print("\n========== MODEL COMPARISON ==========")

    print(results_df.to_string(index=False))

    print("\nModels saved successfully!")


if __name__ == "__main__":
    train_models()