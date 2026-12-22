from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import preprocess_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def create_features():

    df = preprocess_data().copy()

    print("\n========== FEATURE ENGINEERING ==========")

    # Identify timestamps absent from the original data.
    # original = df["PJME_MW"].copy()

    # Calendar features
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.day_of_week
    df["month"] = df.index.month
    df["day_of_year"] = df.index.day_of_year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Cyclical mathematical transformations
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    # Historical lag features
    for lag in [1, 2, 3, 24, 48, 168]:
        df[f"lag_{lag}"] = df["PJME_MW"].shift(lag)

    # Rolling statistics using only past demand
    previous_demand = df["PJME_MW"].shift(1)

    for window in [24, 168]:

        df[f"rolling_mean_{window}"] = (
            previous_demand.rolling(window).mean()
        )

        df[f"rolling_std_{window}"] = (
            previous_demand.rolling(window).std()
        )

    # Remove rows without enough history
    df = df.dropna()

    print("Feature-engineered shape:", df.shape)

    return df


def split_data(df):

    print("\n========== CHRONOLOGICAL SPLIT ==========")

    n = len(df)

    train_end = int(n * 0.60)
    calibration_end = int(n * 0.75)
    validation_end = int(n * 0.85)

    train = df.iloc[:train_end]
    calibration = df.iloc[train_end:calibration_end]
    validation = df.iloc[calibration_end:validation_end]
    test = df.iloc[validation_end:]

    datasets = {
        "train": train,
        "calibration": calibration,
        "validation": validation,
        "test": test
    }

    for name, dataset in datasets.items():

        dataset.to_parquet(
            PROCESSED_DIR / f"{name}.parquet"
        )

        print(
            f"{name.upper()}: "
            f"{dataset.shape} | "
            f"{dataset.index.min()} to "
            f"{dataset.index.max()}"
        )

    return datasets


if __name__ == "__main__":

    df = create_features()

    df.to_parquet(
        PROCESSED_DIR / "features.parquet"
    )

    split_data(df)

    print("\nFeature engineering completed successfully!")