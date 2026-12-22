from pathlib import Path

import pandas as pd

from src.data_loader import load_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_data():

    df = load_data()

    print("\n========== PREPROCESSING ==========")

    df = df.asfreq("h")

    # Mark originally missing observations
    df["is_interpolated"] = (
        df["PJME_MW"].isna().astype(int)
    )

    print("\nMissing values before interpolation:")
    print(df["PJME_MW"].isna().sum())

    # Fill short gaps
    df["PJME_MW"] = df["PJME_MW"].interpolate(
        method="time",
        limit=2
    )

    df = df.dropna(subset=["PJME_MW"])

    print("\nInterpolated observations:")
    print(df["is_interpolated"].sum())

    print("\nFinal shape:", df.shape)

    return df


if __name__ == "__main__":

    df = preprocess_data()

    df.to_parquet(
        PROCESSED_DIR / "cleaned_data.parquet"
    )

    print("\nPreprocessing completed!")