import pandas as pd
from pathlib import Path


def load_datasets(rides_path, weather_path):

    rides_path = Path(rides_path)
    weather_path = Path(weather_path)

    # Check files
    if not rides_path.exists():
        raise FileNotFoundError(f"Rides file not found: {rides_path}")

    if not weather_path.exists():
        raise FileNotFoundError(f"Weather file not found: {weather_path}")

    # Load datasets
    rides = pd.read_csv(rides_path)

    weather = pd.read_csv(
        weather_path,
        encoding="utf-8-sig"
    )

    # Display information
    print("DATA LOADING COMPLETED")
    print("-" * 40)

    print("Rides shape:", rides.shape)
    print("Weather shape:", weather.shape)

    print("\nRides columns:")
    print(rides.columns.tolist())

    print("\nWeather columns:")
    print(weather.columns.tolist())

    return rides, weather


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    rides, weather = load_datasets(
        PROJECT_ROOT / "cab_rides.csv",
        PROJECT_ROOT / "weather.csv"
    )