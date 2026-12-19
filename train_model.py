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
# OUTLIER HANDLING - IQR METHOD
# =========================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None):

        self.columns = columns
        self.bounds_ = {}

    def fit(self, X, y=None):

        X = X.copy()

        columns = self.columns

        if columns is None:

            columns = X.select_dtypes(
                include=np.number
            ).columns.tolist()

        self.bounds_ = {}

        for col in columns:

            if col not in X.columns:
                continue

            values = pd.to_numeric(
                X[col],
                errors="coerce"
            ).dropna()

            if values.empty:
                continue

            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.bounds_[col] = (
                lower,
                upper
            )

        return self

    def transform(self, X):

        X = X.copy()

        for col, (lower, upper) in self.bounds_.items():

            if col in X.columns:

                X[col] = X[col].clip(
                    lower=lower,
                    upper=upper
                )

        return X


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def heading(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT, filename),
        dpi=150
    )

    plt.close()


def evaluate(y_true, predictions):

    mse = mean_squared_error(
        y_true,
        predictions
    )

    return {

        "MSE": float(mse),

        "RMSE": float(np.sqrt(mse)),

        "MAE": float(
            mean_absolute_error(
                y_true,
                predictions
            )
        ),

        "R2": float(
            r2_score(
                y_true,
                predictions
            )
        )

    }


def make_preprocessor(
    numeric_features,
    categorical_features
):

    numeric_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=20
            )
        )

    ])

    return ColumnTransformer([

        (
            "num",
            numeric_pipeline,
            numeric_features
        ),

        (
            "cat",
            categorical_pipeline,
            categorical_features
        )

    ])


# =========================================================
# OUTLIER REPORT
# =========================================================

def report_outliers(X_train, columns):

    heading("OUTLIER DETECTION - IQR METHOD")

    report = []

    for col in columns:

        if col not in X_train.columns:
            continue

        values = pd.to_numeric(
            X_train[col],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        Q1 = values.quantile(0.25)
        Q3 = values.quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        count = (
            (values < lower) |
            (values > upper)
        ).sum()

        report.append({

            "Feature": col,

            "Outliers": int(count),

            "Lower Bound": float(lower),

            "Upper Bound": float(upper)

        })

        print(
            f"{col:<15} Outliers: {count}"
        )

    report_df = pd.DataFrame(report)

    report_df.to_csv(
        os.path.join(
            OUT,
            "outlier_report.csv"
        ),
        index=False
    )

    print("\nOutlier report saved.")

    return report_df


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


# =========================================================
# 2. WEATHER JOIN & FEATURE ENGINEERING
# =========================================================

heading("2. WEATHER JOIN & FEATURE ENGINEERING")


rides["hour_bucket"] = rides["ts"].dt.floor("h")

weather["hour_bucket"] = weather["ts"].dt.floor("h")


WEATHER_COLS = [

    "temp",
    "clouds",
    "pressure",
    "rain",
    "humidity",
    "wind"

]


weather_hourly = (

    weather.groupby(
        ["location", "hour_bucket"]
    )[WEATHER_COLS]

    .mean()

    .reset_index()

)


df = rides.merge(

    weather_hourly,

    left_on=[
        "source",
        "hour_bucket"
    ],

    right_on=[
        "location",
        "hour_bucket"
    ],

    how="left"

)


match_rate = (

    df[WEATHER_COLS]

    .notna()

    .all(axis=1)

    .mean() * 100

)


print(
    f"Exact weather match rate: {match_rate:.2f}%"
)


# =========================================================
# DATE FEATURES
# =========================================================

df["hour"] = df["ts"].dt.hour

df["dayofweek"] = df["ts"].dt.dayofweek

df["day"] = df["ts"].dt.day

df["month"] = df["ts"].dt.month


df["is_weekend"] = (

    df["dayofweek"] >= 5

).astype(int)


df["is_rush"] = (

    df["hour"].isin(
        [7, 8, 9, 16, 17, 18, 19]
    )

).astype(int)


df["is_raining"] = (

    df["rain"] > 0

).astype(int)


# =========================================================
# FEATURE SELECTION
# =========================================================

NUM = [

    "distance",

    "hour",

    "dayofweek",

    "day",

    "month",

    "is_weekend",

    "is_rush",

    "is_raining",

    "temp",

    "clouds",

    "pressure",

    "rain",

    "humidity",

    "wind"

]


CAT = [

    "source",

    "destination",

    "name"

]


if CAB_TYPE is None:

    CAT.append("cab_type")


if USE_PRICE:

    NUM.append("price")

    df = df.dropna(
        subset=["price"]
    ).copy()


NUM = [

    col for col in NUM

    if col in df.columns

]


CAT = [

    col for col in CAT

    if col in df.columns

]


# CATEGORICAL CLEANING

for col in CAT:

    df[col] = (

        df[col]

        .fillna("Unknown")

        .astype(str)

    )


# =========================================================
# CHRONOLOGICAL ORDER
# =========================================================

df = (

    df.sort_values("ts")

    .reset_index(drop=True)

)


# KEEP LATEST SAMPLE

if SAMPLE and len(df) > SAMPLE:

    df = df.tail(
        SAMPLE
    ).reset_index(drop=True)


print("\nModeling rows:", len(df))

print("Numeric features:", len(NUM))

print("Categorical features:", len(CAT))


# =========================================================
# 3. EXPLORATORY DATA ANALYSIS
# =========================================================

heading("3. EXPLORATORY DATA ANALYSIS")


print(
    df[TARGET].describe().round(4)
)


print("\nSurge distribution (%):")


print(

    (

        df[TARGET]

        .value_counts(
            normalize=True
        )

        .sort_index() * 100

    ).round(2)

)


fig, axes = plt.subplots(

    1,

    3,

    figsize=(19, 5)

)


df[TARGET].value_counts().sort_index().plot(

    kind="bar",

    ax=axes[0]

)

axes[0].set_title(
    "Surge multiplier distribution"
)


df.groupby("hour")[TARGET].mean().plot(

    marker="o",

    ax=axes[1]

)

axes[1].set_title(
    "Mean surge by hour"
)


df.groupby("is_raining")[TARGET].mean().rename(

    {
        0: "No rain",
        1: "Rain"
    }

).plot(

    kind="bar",

    ax=axes[2]

)

axes[2].set_title(
    "Mean surge: rain vs no rain"
)


save_plot(
    "01_eda.png"
)


# =========================================================
# CORRELATION
# =========================================================

correlation_columns = [

    col for col in NUM

    if pd.api.types.is_numeric_dtype(
        df[col]
    )

]


corr = (

    df[correlation_columns + [TARGET]]

    .corr()[TARGET]

    .drop(TARGET)

)


plt.figure(
    figsize=(9, 7)
)


corr.sort_values().plot(
    kind="barh"
)


plt.title(
    "Correlation with surge multiplier"
)


save_plot(
    "02_correlation.png"
)


# =========================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# =========================================================

heading("4. CHRONOLOGICAL DATA SPLIT")


X = df[NUM + CAT].copy()

y = df[TARGET].astype(float).copy()


n = len(df)


train_end = int(n * 0.64)

validation_end = int(n * 0.80)


X_train = X.iloc[
    :train_end
].copy()


y_train = y.iloc[
    :train_end
].copy()


X_validation = X.iloc[
    train_end:validation_end
].copy()


y_validation = y.iloc[
    train_end:validation_end
].copy()


X_test = X.iloc[
    validation_end:
].copy()


y_test = y.iloc[
    validation_end:
].copy()


print(
    "Training rows:",
    len(X_train)
)


print(
    "Validation rows:",
    len(X_validation)
)


print(
    "Test rows:",
    len(X_test)
)


# =========================================================
# 4.1 OUTLIER DETECTION & HANDLING
# =========================================================

heading("4.1 OUTLIER DETECTION & HANDLING")


OUTLIER_COLS = [

    "distance",
    "price",
    "temp",
    "clouds",
    "pressure",
    "rain",
    "humidity",
    "wind"

]


OUTLIER_COLS = [

    col for col in OUTLIER_COLS

    if col in NUM

]


outlier_report = report_outliers(
    X_train,
    OUTLIER_COLS
)


print("\nOutlier handling method: IQR Capping")

print("Outliers are detected using training data only.")

print("No rows will be deleted because of outliers.")

print("IQR clipping will be applied inside each model pipeline.")


# =========================================================
# 5. PREPROCESSING & MODEL DEFINITIONS
# =========================================================

heading("5. PREPROCESSING & MODEL DEFINITIONS")


model_specs = [

    (

        "Baseline (mean)",

        DummyRegressor(
            strategy="mean"
        ),

        {}

    ),

    (

        "Linear Regression",

        LinearRegression(),

        {}

    ),

    (

        "SGD Regressor",

        SGDRegressor(

            max_iter=3000,

            tol=1e-3,

            random_state=SEED

        ),

        {

            "model__alpha": [
                1e-5,
                1e-4,
                1e-3
            ],

            "model__penalty": [
                "l2",
                "l1"
            ]

        }

    ),

    (

        "Decision Tree",

        DecisionTreeRegressor(

            random_state=SEED

        ),

        {

            "model__max_depth": [
                4,
                8,
                12
            ],

            "model__min_samples_leaf": [
                5,
                20,
                50
            ]

        }

    ),

    (

        "Random Forest",

        RandomForestRegressor(

            n_estimators=150,

            n_jobs=-1,

            random_state=SEED

        ),

        {

            "model__max_depth": [
                10,
                20,
                None
            ],

            "model__min_samples_leaf": [
                3,
                10
            ]

        }

    )

]


# =========================================================
# XGBOOST BONUS
# =========================================================

BONUS_MODELS = set()


if XGBRegressor is not None:

    model_specs.append(

        (

            "XGBoost",

            XGBRegressor(

                n_estimators=300,

                n_jobs=-1,

                random_state=SEED,

                verbosity=0

            ),

            {

                "model__max_depth": [
                    4,
                    6
                ],

                "model__learning_rate": [
                    0.05,
                    0.1
                ]

            }

        )

    )

    BONUS_MODELS.add(
        "XGBoost"
    )


# =========================================================
# 6. DEFAULT MODEL TRAINING
# =========================================================

heading("6. DEFAULT MODEL TRAINING")


default_results = []

default_pipelines = {}


for name, estimator, grid in model_specs:

    start = time.time()


    pipe = Pipeline([

        (

            "outliers",

            IQRClipper(
                columns=OUTLIER_COLS
            )

        ),

        (

            "pre",

            make_preprocessor(
                NUM,
                CAT
            )

        ),

        (

            "model",

            estimator

        )

    ])


    pipe.fit(
        X_train,
        y_train
    )


    validation_predictions = pipe.predict(
        X_validation
    )


    metrics = evaluate(

        y_validation,

        validation_predictions

    )


    metrics.update({

        "Model": name,

        "Seconds": round(
            time.time() - start,
            2
        )

    })


    default_results.append(
        metrics
    )


    default_pipelines[name] = pipe


    print(

        f"{name:<25} "

        f"Validation RMSE={metrics['RMSE']:.5f} "

        f"R2={metrics['R2']:.5f}"

    )


default_df = (

    pd.DataFrame(default_results)

    .set_index("Model")

)


default_df.to_csv(

    os.path.join(
        OUT,
        "results_default_validation.csv"
    )

)


# =========================================================
# 7. GRID SEARCH WITH TIMESERIESPLIT
# =========================================================

heading("7. GRID SEARCH WITH TIMESERIESPLIT")


ranked_candidates = [

    name

    for name in default_df.drop(

        index="Baseline (mean)",

        errors="ignore"

    ).sort_values("RMSE").index

    if next(

        spec[2]

        for spec in model_specs

        if spec[0] == name

    )

]


to_tune = ranked_candidates[
    :max(1, TOP_K_TUNE)
]


print(
    "Models selected for tuning:",
    to_tune
)


# USE LATEST TRAINING ROWS FOR TUNING

if TUNE_SAMPLE and len(X_train) > TUNE_SAMPLE:

    X_tune = X_train.tail(
        TUNE_SAMPLE
    ).copy()


    y_tune = y_train.tail(
        TUNE_SAMPLE
    ).copy()


else:

    X_tune = X_train.copy()

    y_tune = y_train.copy()


tscv = TimeSeriesSplit(
    n_splits=3
)


tuned_results = []

tuned_params = {}


for name in to_tune:

    _, estimator, param_grid = next(

        spec

        for spec in model_specs

        if spec[0] == name

    )


    if not param_grid:

        continue


    start = time.time()


    search = GridSearchCV(

        estimator=Pipeline([

            (

                "outliers",

                IQRClipper(
                    columns=OUTLIER_COLS
                )

            ),

            (

                "pre",

                make_preprocessor(
                    NUM,
                    CAT
                )

            ),

            (

                "model",

                estimator

            )

        ]),

        param_grid=param_grid,

        cv=tscv,

        scoring="neg_mean_squared_error",

        n_jobs=1,

        refit=True

    )


    search.fit(
        X_tune,
        y_tune
    )


    validation_predictions = (

        search.best_estimator_

        .predict(X_validation)

    )


    metrics = evaluate(

        y_validation,

        validation_predictions

    )


    tuned_params[name] = search.best_params_


    metrics.update({

        "Model": name + " (tuned)",

        "CV_RMSE": float(
            np.sqrt(-search.best_score_)
        ),

        "Best_Params": str(
            search.best_params_
        ),

        "Seconds": round(
            time.time() - start,
            2
        )

    })


    tuned_results.append(
        metrics
    )


    print(

        f"{name:<25} "

        f"CV RMSE={np.sqrt(-search.best_score_):.5f} "

        f"Validation RMSE={metrics['RMSE']:.5f}"

    )


tuned_df = (

    pd.DataFrame(tuned_results)

    .set_index("Model")

    if tuned_results

    else pd.DataFrame()

)


if not tuned_df.empty:

    tuned_df.to_csv(

        os.path.join(
            OUT,
            "results_tuned_validation.csv"
        )

    )


# =========================================================
# 8. FINAL MODEL SELECTION
# =========================================================

heading("8. FINAL MODEL SELECTION")


comparison_parts = [

    default_df[
        ["MSE", "RMSE", "MAE", "R2"]
    ].copy()

]


if not tuned_df.empty:

    comparison_parts.append(

        tuned_df[
            ["MSE", "RMSE", "MAE", "R2"]
        ].copy()

    )


validation_comparison = pd.concat(
    comparison_parts
)


validation_comparison = (

    validation_comparison

    .sort_values("RMSE")

)


validation_comparison.to_csv(

    os.path.join(
        OUT,
        "results_validation_comparison.csv"
    )

)


print(
    validation_comparison.round(5)
)


best_validation_name = (
    validation_comparison.index[0]
)


is_tuned = best_validation_name.endswith(
    "(tuned)"
)


base_model_name = best_validation_name.replace(
    " (tuned)",
    ""
)


best_spec = next(

    spec

    for spec in model_specs

    if spec[0] == base_model_name

)


best_estimator = best_spec[1]


if is_tuned:

    final_params = tuned_params[
        base_model_name
    ]

else:

    final_params = {}


# TRAIN + VALIDATION

X_train_validation = pd.concat(

    [
        X_train,
        X_validation
    ],

    axis=0

)


y_train_validation = pd.concat(

    [
        y_train,
        y_validation
    ],

    axis=0

)


best_pipe = Pipeline([

    (

        "outliers",

        IQRClipper(
            columns=OUTLIER_COLS
        )

    ),

    (

        "pre",

        make_preprocessor(
            NUM,
            CAT
        )

    ),

    (

        "model",

        best_estimator

    )

])


if final_params:

    best_pipe.set_params(
        **final_params
    )


best_pipe.fit(

    X_train_validation,

    y_train_validation

)


print(
    "\nSelected model:",
    best_validation_name
)


print(
    "Selection basis: lowest validation RMSE."
)


# =========================================================
# 9. FINAL TEST EVALUATION
# =========================================================

heading("9. FINAL TEST EVALUATION")


test_predictions = best_pipe.predict(
    X_test
)


test_metrics = evaluate(

    y_test,

    test_predictions

)


print(
    "Best model:",
    best_validation_name
)


for metric, value in test_metrics.items():

    print(
        f"{metric}: {value:.6f}"
    )


# BASELINE COMPARISON

baseline_pipe = Pipeline([

    (

        "outliers",

        IQRClipper(
            columns=OUTLIER_COLS
        )

    ),

    (

        "pre",

        make_preprocessor(
            NUM,
            CAT
        )

    ),

    (

        "model",

        DummyRegressor(
            strategy="mean"
        )

    )

])


baseline_pipe.fit(

    X_train_validation,

    y_train_validation

)


baseline_predictions = baseline_pipe.predict(
    X_test
)


baseline_metrics = evaluate(

    y_test,

    baseline_predictions

)


print(
    "\nBaseline test RMSE:",
    round(baseline_metrics["RMSE"], 6)
)


print(
    "Selected model test RMSE:",
    round(test_metrics["RMSE"], 6)
)


# =========================================================
# 10. PLOTS
# =========================================================

heading("10. PLOTS")


plt.figure(
    figsize=(10, 7)
)


validation_comparison["RMSE"].sort_values().plot(
    kind="barh"
)


plt.title(
    "Validation RMSE comparison (lower is better)"
)


save_plot(
    "03_validation_model_comparison.png"
)


# ACTUAL VS PREDICTED

sample_count = min(
    4000,
    len(y_test)
)


rng = np.random.default_rng(
    SEED
)


sample_indices = rng.choice(

    len(y_test),

    sample_count,

    replace=False

)


fig, axes = plt.subplots(

    1,

    2,

    figsize=(15, 6)

)


axes[0].scatter(

    y_test.iloc[sample_indices],

    test_predictions[sample_indices],

    alpha=0.25,

    s=12

)


low = min(

    float(y_test.min()),

    float(np.min(test_predictions))

)


high = max(

    float(y_test.max()),

    float(np.max(test_predictions))

)


axes[0].plot(

    [low, high],

    [low, high],

    "r--"

)


axes[0].set_xlabel(
    "Actual"
)


axes[0].set_ylabel(
    "Predicted"
)


axes[0].set_title(
    "Actual vs Predicted (Test Set)"
)


# RESIDUALS

residuals = (

    y_test.to_numpy()

    - test_predictions

)


sns.histplot(

    residuals,

    bins=40,

    kde=True,

    ax=axes[1]

)


axes[1].set_title(
    "Test residual distribution"
)


save_plot(
    "04_test_actual_vs_predicted.png"
)


# =========================================================
# 11. SAVE MODEL & APP METADATA
# =========================================================

heading("11. SAVE MODEL & METADATA")


model_path = os.path.join(

    OUT,

    "surge_model.joblib"

)


metadata_path = os.path.join(

    OUT,

    "model_meta.json"

)


joblib.dump(

    best_pipe,

    model_path

)


metadata = {

    "best_model": best_validation_name,

    "numeric": NUM,

    "categorical": CAT,

    "outlier_method": "IQR Capping",

    "outlier_columns": OUTLIER_COLS,

    "levels": [

        float(value)

        for value in sorted(y.unique())

    ],

    "choices": {

        col: sorted(

            df[col]

            .dropna()

            .astype(str)

            .unique()

            .tolist()

        )

        for col in CAT

    },

    "defaults": {

        col: float(

            pd.to_numeric(

                df[col],

                errors="coerce"

            ).median()

        )

        for col in NUM

    },

    "metrics": {

        key: float(value)

        for key, value in test_metrics.items()

    }

}


with open(

    metadata_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        metadata,

        file,

        indent=2

    )


# =========================================================
# FINISHED
# =========================================================

print("\nTraining completed.")

print(
    "Model saved to:",
    model_path
)

print(
    "Metadata saved to:",
    metadata_path
)

print(
    "Outlier report saved to:",
    os.path.join(OUT, "outlier_report.csv")
)

print(
    "Output folder:",
    os.path.abspath(OUT)
)

print(
    "\nRun GUI using:"
)

print(
    "streamlit run app.py"
)