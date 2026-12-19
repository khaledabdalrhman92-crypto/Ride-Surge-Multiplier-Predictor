import pandas as pd


def clean_rides(rides):

    rides = rides.copy()

    print("=" * 45)
    print("DATA CLEANING STARTED")
    print("=" * 45)

    # 1. Check missing values
    print("\n1. Missing Values Before Cleaning:")
    print(rides.isnull().sum())

    # 2. Remove duplicate records
    before = len(rides)

    if "id" in rides.columns:
        rides = rides.drop_duplicates(subset=["id"])
    else:
        rides = rides.drop_duplicates()

    print("\n2. Duplicates Removed:", before - len(rides))

    # 3. Remove rows with missing essential values
    required_columns = [
        "distance",
        "source",
        "destination",
        "time_stamp",
        "surge_multiplier",
        "cab_type"
    ]

    rides = rides.dropna(subset=required_columns)

    # 4. Keep Lyft rides only
    rides = rides[
        rides["cab_type"].str.strip().str.lower() == "lyft"
    ].copy()

    # 5. Remove invalid values
    rides = rides[
        (rides["distance"] > 0) &
        (rides["surge_multiplier"] > 0)
    ].copy()

    # 6. Display cleaning results
    print("\n3. Missing Values After Cleaning:")
    print(rides.isnull().sum())

    print("\n4. Final Dataset Shape:", rides.shape)

    print("\nDATA CLEANING COMPLETED")
    print("=" * 45)

    return rides


if __name__ == "__main__":

    from data_loading import load_datasets
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    rides, weather = load_datasets(
        PROJECT_ROOT / "cab_rides.csv",
        PROJECT_ROOT / "weather.csv"
    )

    cleaned_rides = clean_rides(rides)