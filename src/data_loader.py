from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "PJME_hourly.csv"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== RAW DATA ==========")
    print("Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())

    # Convert datetime column
    df["Datetime"] = pd.to_datetime(
        df["Datetime"],
        errors="coerce"
    )

    # Remove invalid timestamps
    df = df.dropna(subset=["Datetime"])

    # Sort chronologically
    df = df.sort_values("Datetime")

    # Remove duplicate timestamps
    duplicate_count = df["Datetime"].duplicated().sum()

    print("\nDuplicate timestamps:", duplicate_count)

    df = df.drop_duplicates(
        subset=["Datetime"],
        keep="first"
    )

    df = df.set_index("Datetime")

    # Validate electricity demand
    df["PJME_MW"] = pd.to_numeric(
        df["PJME_MW"],
        errors="coerce"
    )

    print("\n========== DATA VALIDATION ==========")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDate range:")
    print(df.index.min(), "to", df.index.max())

    print("\nStatistics:")
    print(df.describe())

    print("\nFinal shape:", df.shape)

    return df


if __name__ == "__main__":
    data = load_data()

    print("\nDataset loaded successfully!")