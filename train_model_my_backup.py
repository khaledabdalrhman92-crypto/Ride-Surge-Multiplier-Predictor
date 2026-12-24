import os
import sys
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


# =========================================================
# 0. CONFIGURATION
# =========================================================

warnings.filterwarnings("ignore")

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 20)

sns.set_theme(style="whitegrid")

RIDES = r"C:\Users\hp\Downloads\uber_surge_project1\uber_surge_project\cab_rides.csv"
WEATHER = r"C:\Users\hp\Downloads\uber_surge_project1\uber_surge_project\weather.csv"

OUT = sys.argv[1] if len(sys.argv) > 1 else "surge_output"

CAB_TYPE = "Lyft"
USE_PRICE = False

SAMPLE = int(os.environ.get("SAMPLE", 100_000))
TUNE_SAMPLE = int(os.environ.get("TUNE_SAMPLE", 30_000))
TOP_K_TUNE = int(os.environ.get("TOP_K_TUNE", 4))

SEED = 42
TARGET = "surge_multiplier"

os.makedirs(OUT, exist_ok=True)


# =========================================================
# 1. LOAD & CLEAN
# =========================================================

heading("1. LOAD & CLEAN")

rides = pd.read_csv(RIDES)

weather = pd.read_csv(
    WEATHER,
    encoding="utf-8-sig"
)

print("Original rides:", rides.shape)
print("Weather:", weather.shape)


print("\nMissing values in rides:")

print(
    rides.isna().sum()[
        rides.isna().sum() > 0
    ]
)


print("\nMissing values in weather:")

print(
    weather.isna().sum()[
        weather.isna().sum() > 0
    ]
)


print("\nSurge distribution by cab type:")

print(

    rides.groupby("cab_type")[TARGET]

    .value_counts()

    .unstack(0)

    .fillna(0)

    .astype(int)

)


# REMOVE DUPLICATES

before = len(rides)

if "id" in rides.columns:

    rides = rides.drop_duplicates(
        subset="id"
    )

else:

    rides = rides.drop_duplicates()


print(
    "Duplicates removed:",
    before - len(rides)
)


# REMOVE INVALID ROWS

before = len(rides)

rides = rides.dropna(

    subset=[
        TARGET,
        "distance",
        "source",
        "destination",
        "time_stamp"
    ]

)

print(
    "Rows removed for missing target/key fields:",
    before - len(rides)
)


# LYFT ONLY

rides = rides[
    rides["cab_type"] == CAB_TYPE
].copy()


print(
    f"Using {CAB_TYPE} rides:",
    len(rides)
)


# CONVERT TIMESTAMPS

rides["ts"] = pd.to_datetime(

    rides["time_stamp"],

    unit="ms",

    errors="coerce"

)


weather["ts"] = pd.to_datetime(

    weather["time_stamp"],

    unit="s",

    errors="coerce"

)


rides = rides.dropna(
    subset=["ts"]
).copy()


weather = weather.dropna(
    subset=["ts"]
).copy()