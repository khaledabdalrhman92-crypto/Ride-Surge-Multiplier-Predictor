# ============================================================
# RIDE SURGE MULTIPLIER PREDICTOR
# STREAMLIT APPLICATION
# ============================================================

# ============================================================
# 1. ABD ELRAHMAN KHALED
# APPLICATION SETUP + MODEL LOADING
# ============================================================

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "surge_output"

MODEL_PATH = OUTPUT_DIR / "surge_model.joblib"

INFO_PATH = OUTPUT_DIR / "model_meta.json"


st.set_page_config(
    page_title="Ride Surge Multiplier Predictor",
    page_icon="🚕",
    layout="centered"
)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None

    if not INFO_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)

    with open(
        INFO_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()


if model is None or metadata is None:

    st.error(
        "Model files were not found. "
        "Please run train_model.py first."
    )

    st.stop()


numeric_features = metadata.get("numeric", [])

categorical_features = metadata.get("categorical", [])

defaults = metadata.get("defaults", {})

choices = metadata.get("choices", {})

metrics = metadata.get("metrics", {})

best_model = metadata.get("best_model", "Unknown")

surge_levels = metadata.get("levels", [1.0, 1.25, 1.5, 1.75, 2.0])


# ============================================================
# APPLICATION DESIGN
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 32px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: gray;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 22px;
        font-weight: bold;
        margin-top: 15px;
        margin-bottom: 10px;
    }

    div.stButton > button {
        width: 100%;
        height: 48px;
        font-size: 17px;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 2. ZIAD ASHRAF
# APPLICATION HEADER + MODEL INFORMATION
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🚕 Ride Surge Multiplier Predictor'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Lyft Surge Prediction'
    '</div>',
    unsafe_allow_html=True
)


with st.expander("Model Information"):

    st.write("**Best Model:**", best_model)

    st.write(
        "**Numeric Features:**",
        len(numeric_features)
    )

    st.write(
        "**Categorical Features:**",
        len(categorical_features)
    )


st.divider()


# ============================================================
# 3. OMAR AHMED GOMAA
# HELPER FUNCTIONS
# ============================================================

def get_options(column, fallback):

    values = choices.get(column, [])

    values = [
        str(value)
        for value in values
        if value is not None
    ]

    if not values:
        return fallback

    return sorted(set(values))


def get_default(column, fallback):

    value = defaults.get(column, fallback)

    try:
        value = float(value)

        if pd.isna(value):
            return fallback

        return value

    except (TypeError, ValueError):

        return fallback


def get_metric(metric_name):

    value = metrics.get(metric_name)

    if value is None:
        return None

    try:
        return float(value)

    except (TypeError, ValueError):

        return None


# ============================================================
# 4. MAHMOUD
# TRIP INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">📍 Trip Information</div>',
    unsafe_allow_html=True
)


source_options = get_options(
    "source",
    ["Haymarket Square"]
)

destination_options = get_options(
    "destination",
    ["North Station"]
)

ride_options = get_options(
    "name",
    ["Lyft", "Lyft XL", "Lux", "Lux Black", "Lux Black XL"]
)


col1, col2 = st.columns(2)


with col1:

    source = st.selectbox(
        "Pickup Location",
        source_options
    )


with col2:

    destination = st.selectbox(
        "Drop-off Location",
        destination_options
    )


col1, col2 = st.columns(2)


with col1:

    ride_type = st.selectbox(
        "Ride Type",
        ride_options
    )


with col2:

    distance = st.number_input(
        "Distance (miles)",
        min_value=0.1,
        max_value=100.0,
        value=float(
            get_default("distance", 2.5)
        ),
        step=0.1
    )


# ============================================================
# 5. AHMED HAMDY
# TIME INFORMATION
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">🕒 Time Information</div>',
    unsafe_allow_html=True
)


weekdays = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


col1, col2 = st.columns(2)


with col1:

    hour = st.slider(
        "Hour",
        min_value=0,
        max_value=23,
        value=int(
            get_default("hour", 14)
        )
    )


with col2:

    weekday = st.selectbox(
        "Weekday",
        weekdays
    )


col1, col2 = st.columns(2)


with col1:

    month = st.number_input(
        "Month",
        min_value=1,
        max_value=12,
        value=int(
            get_default("month", 6)
        )
    )


with col2:

    day = st.number_input(
        "Day",
        min_value=1,
        max_value=31,
        value=int(
            get_default("day", 15)
        )
    )


dayofweek = weekdays.index(weekday)

is_weekend = int(dayofweek >= 5)

is_rush = int(
    hour in [7, 8, 9, 16, 17, 18, 19]
)


# ============================================================
# WEATHER INFORMATION
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">🌦️ Weather Information</div>',
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)


with col1:

    temp = st.number_input(
        "Temperature",
        value=float(
            get_default("temp", 15.0)
        )
    )

    clouds = st.number_input(
        "Clouds (%)",
        min_value=0.0,
        max_value=100.0,
        value=float(
            get_default("clouds", 30.0)
        )
    )

    pressure = st.number_input(
        "Pressure",
        min_value=0.0,
        value=float(
            get_default("pressure", 1010.0)
        )
    )


with col2:

    rain = st.number_input(
        "Rain",
        min_value=0.0,
        value=float(
            get_default("rain", 0.0)
        )
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=float(
            get_default("humidity", 60.0)
        )
    )

    wind = st.number_input(
        "Wind",
        min_value=0.0,
        value=float(
            get_default("wind", 5.0)
        )
    )


is_raining = int(rain > 0)


# ============================================================
# 6. MOSTAFA
# FEATURE ENGINEERING + CREATE INPUT DATAFRAME
# ============================================================

def create_input_dataframe():

    input_values = {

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


    # Handle optional categorical features.

    if "cab_type" in categorical_features:

        input_values["cab_type"] = "Lyft"


    # Handle optional numeric features.

    for feature in numeric_features:

        if feature not in input_values:

            input_values[feature] = get_default(
                feature,
                0.0
            )


    # Create DataFrame using model feature order.

    all_features = (
        numeric_features
        + categorical_features
    )

    input_data = {
        feature: input_values[feature]
        for feature in all_features
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=all_features
    )

    return input_df


# ============================================================
# 7. ZIAD ASHRAF
# PREDICTION + RESULT INTERPRETATION
# ============================================================

st.divider()

predict_button = st.button(
    "🚀 Predict Surge Multiplier",
    use_container_width=True
)


if predict_button:

    try:

        input_df = create_input_dataframe()


        # Make prediction.

        prediction = float(
            model.predict(input_df)[0]
        )


        # Surge multiplier cannot be below 1.0.

        prediction = max(
            1.0,
            prediction
        )


        # Find closest real surge level.

        closest_level = min(
            surge_levels,
            key=lambda level: abs(
                float(level) - prediction
            )
        )


        st.divider()

        st.subheader(
            "Prediction Result"
        )


        st.success(
            f"Predicted Surge Multiplier: "
            f"{prediction:.2f}x"
        )


        st.info(
            f"Closest Surge Level: "
            f"{float(closest_level):.2f}x"
        )


        # Surge interpretation.

        if prediction <= 1.05:

            st.success(
                "Normal pricing. No significant surge detected."
            )

        elif prediction <= 1.50:

            st.warning(
                "Moderate surge pricing is expected."
            )

        else:

            st.error(
                "High surge pricing is expected."
            )


        # ====================================================
        # TRIP SUMMARY
        # ====================================================

        st.subheader(
            "Trip Summary"
        )


        summary = pd.DataFrame({

            "Information": [

                "Pickup Location",

                "Drop-off Location",

                "Ride Type",

                "Distance",

                "Hour",

                "Weekday",

                "Temperature",

                "Rain"

            ],

            "Value": [

                source,

                destination,

                ride_type,

                f"{distance:.2f} miles",

                f"{hour}:00",

                weekday,

                f"{temp:.2f}",

                f"{rain:.2f}"

            ]

        })


        st.dataframe(
            summary,
            hide_index=True,
            width="stretch"
        )


        # ====================================================
        # MODEL EVALUATION
        # ====================================================

        st.subheader(
            "Model Evaluation"
        )


        metric_columns = st.columns(4)


        metric_names = [
            "RMSE",
            "MAE",
            "R2",
            "MSE"
        ]


        for index, metric_name in enumerate(
            metric_names
        ):

            metric_value = get_metric(
                metric_name
            )

            if metric_value is not None:

                metric_columns[index].metric(
                    metric_name,
                    f"{metric_value:.4f}"
                )

            else:

                metric_columns[index].metric(
                    metric_name,
                    "N/A"
                )


    except Exception as error:

        st.error(
            f"Prediction Error: {error}"
        )


# ============================================================
# 8. OMAR AHMED GOMAA
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    Ride Surge Multiplier Predictor

    <br>

    Machine Learning Project

    <br>

    Powered by Streamlit

    </div>
    """,
    unsafe_allow_html=True
)