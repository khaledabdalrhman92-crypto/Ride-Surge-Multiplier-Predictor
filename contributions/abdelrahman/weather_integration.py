import pandas as pd
from pathlib import Path
import sys


def integrate_weather(rides, weather):

    rides = rides.copy()
    weather = weather.copy()

    print("=" * 45)
    print("WEATHER INTEGRATION STARTED")
    print("=" * 45)

    # 1. Convert rides timestamp
    rides["time_stamp"] = pd.to_datetime(
        rides["time_stamp"],
        errors="coerce"
    )

    # 2. Convert weather timestamp
    weather["time_stamp"] = pd.to_datetime(
        weather["time_stamp"],
        unit="s",
        errors="coerce"
    )

    # 3. Remove invalid timestamps
    rides = rides.dropna(subset=["time_stamp"]).copy()

    weather = weather.dropna(
        subset=["time_stamp", "location"]
    ).copy()

    # 4. Create hourly time buckets
    rides["hour_bucket"] = rides["time_stamp"].dt.floor("h")

    weather["hour_bucket"] = weather["time_stamp"].dt.floor("h")

    # 5. Select weather features
    weather_columns = [
        "temp",
        "clouds",
        "pressure",
        "rain",
        "humidity",
        "wind"
    ]

    # 6. Aggregate weather by location and hour
    weather_hourly = (
        weather.groupby(
            ["location", "hour_bucket"]
        )[weather_columns]
        .mean()
        .reset_index()
    )

    # 7. Merge rides with weather
    rides_weather = rides.merge(
        weather_hourly,
        left_on=["source", "hour_bucket"],
        right_on=["location", "hour_bucket"],
        how="left"
    )

    # 8. Calculate weather matching rate
    matched = rides_weather["temp"].notna().sum()

    total = len(rides_weather)

    match_rate = (matched / total) * 100 if total > 0 else 0

    # 9. Remove unnecessary columns
    rides_weather = rides_weather.drop(
        columns=["location", "hour_bucket"],
        errors="ignore"
    )

    # 10. Display results
    print("\nWeather Records:", len(weather))

    print("Hourly Weather Records:", len(weather_hourly))

    print("Rides Records:", total)

    print("Matched Weather Records:", matched)

    print(f"Weather Match Rate: {match_rate:.2f}%")

    print("\nWeather Features Added:")
    print(weather_columns)

    print("\nFinal Dataset Shape:", rides_weather.shape)

    print("\nMissing Weather Values:")
    print(rides_weather[weather_columns].isnull().sum())

    print("\nWEATHER INTEGRATION COMPLETED")
    print("=" * 45)

    return rides_weather


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    sys.path.insert(
        0,
        str(Path(__file__).resolve().parent)
    )

    from data_loading import load_datasets
    from data_cleaning import clean_rides
    from timestamp_processing import process_timestamps

    # Load datasets
    rides, weather = load_datasets(
        PROJECT_ROOT / "cab_rides.csv",
        PROJECT_ROOT / "weather.csv"
    )

    # Clean rides
    cleaned_rides = clean_rides(rides)

    # Process timestamps
    processed_rides = process_timestamps(cleaned_rides)

    # Integrate weather
    final_data = integrate_weather(
        processed_rides,
        weather
    )