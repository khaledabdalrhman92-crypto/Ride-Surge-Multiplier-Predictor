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




# ===== app.py =====

# =========================================================
# 11. AUTOMATIC FEATURE ENGINEERING
# =========================================================

trip_datetime = datetime.combine(
    trip_date,
    trip_time
)

hour = trip_datetime.hour

dayofweek = trip_datetime.weekday()

day = trip_datetime.day

month = trip_datetime.month

is_weekend = int(
    dayofweek >= 5
)

is_rush = int(
    hour in [7, 8, 9, 16, 17, 18, 19]
)

is_raining = int(
    rain > 0
)


# =========================================================
# 12. BUILD MODEL INPUT
# =========================================================

feature_values = {

    "distance": distance,

    "hour": hour,

    "dayofweek": dayofweek,

    "day": day,

    "month": month,

    "is_weekend": is_weekend,

    "is_rush": is_rush,

    "is_raining": is_raining,

    "temp": temp,

    "clouds": clouds,

    "pressure": pressure,

    "rain": rain,

    "humidity": humidity,

    "wind": wind,

    "source": source,

    "destination": destination,

    "name": ride_type

}


# Support optional numeric features such as price
# if they were used during training.

for feature in NUM:

    if feature not in feature_values:

        feature_values[feature] = get_default_number(
            feature,
            0.0
        )


# Create DataFrame in exact training feature order

input_data = pd.DataFrame(
    [[
        feature_values[feature]
        for feature in NUM + CAT
    ]],
    columns=NUM + CAT
)


# =========================================================
# 13. DISPLAY INPUT SUMMARY
# =========================================================

with st.expander("View Model Input Features"):

    st.dataframe(
        input_data,
        use_container_width=True,
        hide_index=True
    )


