import pandas as pd


def process_timestamps(rides):

    rides = rides.copy()

    print("=" * 45)
    print("TIMESTAMP PROCESSING STARTED")
    print("=" * 45)

    # 1. Convert Unix milliseconds to datetime
    rides["time_stamp"] = pd.to_datetime(
        rides["time_stamp"],
        unit="ms",
        errors="coerce"
    )

    # 2. Remove invalid timestamps
    before = len(rides)

    rides = rides.dropna(subset=["time_stamp"]).copy()

    print("\nInvalid timestamps removed:", before - len(rides))

    # 3. Extract time features
    rides["hour"] = rides["time_stamp"].dt.hour

    rides["day"] = rides["time_stamp"].dt.day

    rides["dayofweek"] = rides["time_stamp"].dt.dayofweek

    rides["month"] = rides["time_stamp"].dt.month

    # 4. Weekend feature
    rides["is_weekend"] = (
        rides["dayofweek"] >= 5
    ).astype(int)

    # 5. Rush hour feature
    rides["is_rush"] = (
        rides["hour"].isin([7, 8, 9, 16, 17, 18, 19])
    ).astype(int)

    # 6. Display results
    print("\nTimestamp conversion completed.")

    print("\nNew Time Features:")
    print([
        "hour",
        "day",
        "dayofweek",
        "month",
        "is_weekend",
        "is_rush"
    ])

    print("\nFinal Dataset Shape:", rides.shape)

    print("\nSample Results:")
    print(
        rides[
            ["time_stamp", "hour", "dayofweek", "month", "is_weekend", "is_rush"]
        ].head()
    )

    print("\nTIMESTAMP PROCESSING COMPLETED")
    print("=" * 45)

    return rides


if __name__ == "__main__":

    from pathlib import Path
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    sys.path.insert(
        0,
        str(Path(__file__).resolve().parent)
    )

    from data_loading import load_datasets
    from data_cleaning import clean_rides

    rides, weather = load_datasets(
        PROJECT_ROOT / "cab_rides.csv",
        PROJECT_ROOT / "weather.csv"
    )

    cleaned_rides = clean_rides(rides)

    processed_rides = process_timestamps(cleaned_rides)