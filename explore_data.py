from pathlib import Path

import pandas as pd


DATA_PATH = Path("dataset") / "Crop_recommendation.csv"


def load_crop_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the crop recommendation dataset from a CSV file."""
    return pd.read_csv(data_path)


def show_dataset_overview(data: pd.DataFrame) -> None:
    """Print beginner-friendly facts about the dataset."""
    print("\nFirst 5 rows:")
    print(data.head())

    print("\nDataset shape:")
    print(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nBasic statistics:")
    print(data.describe())

    print("\nAverage rainfall by crop:")
    print(data.groupby("label")["rainfall"].mean().sort_values())

    print("\nExample comparison:")
    rainfall_by_crop = data.groupby("label")["rainfall"].mean()
    print(f"Rice average rainfall: {rainfall_by_crop['rice']:.2f}")
    print(f"Cotton average rainfall: {rainfall_by_crop['cotton']:.2f}")


def main() -> None:
    data = load_crop_data()
    show_dataset_overview(data)


if __name__ == "__main__":
    main()
