from pathlib import Path
import json
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st

from datetime import date, time
from sklearn.base import BaseEstimator, TransformerMixin


# =====================================================
# 1. IQR CLIPPER
# =====================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None, factor=1.5):
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):

        self.bounds_ = {}

        for column in self.columns or []:

            if column not in X.columns:
                continue

            q1 = X[column].quantile(0.25)
            q3 = X[column].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - self.factor * iqr
            upper = q3 + self.factor * iqr

            self.bounds_[column] = (lower, upper)

        return self

    def transform(self, X):

        X = X.copy()

        for column, (lower, upper) in self.bounds_.items():

            if column in X.columns:

                X[column] = X[column].clip(
                    lower=lower,
                    upper=upper
                )

        return X


# حل مشكلة تحميل IQRClipper من joblib
sys.modules["__main__"].IQRClipper = IQRClipper


# =====================================================
# 2. PROJECT PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "surge_output"

MODEL_PATH = OUTPUT_DIR / "surge_model.joblib"

INFO_PATH = OUTPUT_DIR / "model_meta.json"


# =====================================================
# 3. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Lyft Surge Predictor",
    page_icon="🚕",
    layout="wide"
)


# =====================================================
# 4. LOAD MODEL AND METADATA
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(INFO_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


try:

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    if not INFO_PATH.exists():
        st.error(f"Metadata file not found: {INFO_PATH}")
        st.stop()

    model, metadata = load_model()

except Exception as error:

    st.error("Model Loading Error")
    st.exception(error)
    st.stop()


# =====================================================
# 5. METADATA
# =====================================================

NUMERIC_FEATURES = metadata.get("numeric", [])

CATEGORICAL_FEATURES = metadata.get("categorical", [])

DEFAULTS = metadata.get("defaults", {})

CHOICES = metadata.get("choices", {})

METRICS = metadata.get("metrics", {})

BEST_MODEL = metadata.get("best_model", "Random Forest")

LEVELS = metadata.get(
    "levels",
    [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
)


# =====================================================
# 6. HELPER FUNCTIONS
# =====================================================

def get_default(feature, fallback):

    value = DEFAULTS.get(feature, fallback)

    if value is None:
        return fallback

    return value


def get_choices(feature, fallback):

    values = CHOICES.get(feature, fallback)

    if not isinstance(values, list) or len(values) == 0:
        return fallback

    return values


def get_metric(name):

    value = METRICS.get(name)

    if isinstance(value, dict):

        for key in ["test", "Test", "value"]:
            if key in value:
                return value[key]

        return None

    return value


# =====================================================
# 7. APP HEADER
# =====================================================

st.title("🚕 Lyft Surge Multiplier Predictor")

st.markdown(
    """
    ### Predict ride surge pricing using Machine Learning.

    Enter your trip information and weather conditions
    to estimate the expected surge multiplier.
    """
)

st.divider()


# =====================================================
# 8. SIDEBAR
# =====================================================

st.sidebar.title("🚕 Trip Information")

st.sidebar.markdown(
    "Enter the information about your trip."
)


# =====================================================
# 9. TRIP INPUTS
# =====================================================

sources = get_choices(
    "source",
    [
        "Haymarket Square",
        "Back Bay",
        "North End",
        "North Station",
        "Beacon Hill",
        "Boston University",
        "Fenway",
        "South Station",
        "Theatre District",
        "West End",
        "Financial District"
    ]
)

destinations = get_choices(
    "destination",
    sources
)

ride_names = get_choices(
    "name",
    [
        "Lyft",
        "Lyft XL",
        "Lux",
        "Lux Black",
        "Lux Black XL",
        "Shared"
    ]
)


col1, col2 = st.columns(2)


with col1:

    st.subheader("📍 Trip Details")

    source = st.selectbox(
        "Pickup Location",
        sources
    )

    destination = st.selectbox(
        "Destination",
        destinations
    )

    ride_name = st.selectbox(
        "Ride Type",
        ride_names
    )

    distance = st.number_input(
        "Distance (miles)",
        min_value=0.1,
        max_value=100.0,
        value=float(get_default("distance", 2.0)),
        step=0.1
    )


with col2:

    st.subheader("🕒 Date and Time")

    selected_date = st.date_input(
        "Trip Date",
        value=date.today()
    )

    selected_time = st.time_input(
        "Trip Time",
        value=time(12, 0)
    )

    hour = selected_time.hour

    day = selected_date.day

    month = selected_date.month

    dayofweek = selected_date.weekday()

    is_weekend = int(dayofweek >= 5)

    is_rush = int(
        hour in [7, 8, 9, 16, 17, 18, 19]
    )


st.divider()


# =====================================================
# 10. WEATHER INPUTS
# =====================================================

st.subheader("🌦️ Weather Information")

weather_col1, weather_col2, weather_col3, weather_col4 = st.columns(4)


with weather_col1:

    temp = st.number_input(
        "Temperature",
        value=float(get_default("temp", 15.0))
    )

    humidity = st.number_input(
        "Humidity",
        min_value=0.0,
        max_value=100.0,
        value=float(get_default("humidity", 60.0))
    )


with weather_col2:

    clouds = st.number_input(
        "Clouds",
        min_value=0.0,
        max_value=100.0,
        value=float(get_default("clouds", 40.0))
    )

    pressure = st.number_input(
        "Pressure",
        value=float(get_default("pressure", 1010.0))
    )


with weather_col3:

    rain = st.number_input(
        "Rain",
        min_value=0.0,
        value=float(get_default("rain", 0.0))
    )

    wind = st.number_input(
        "Wind Speed",
        min_value=0.0,
        value=float(get_default("wind", 5.0))
    )


with weather_col4:

    st.metric(
        "Weekend",
        "Yes" if is_weekend else "No"
    )

    st.metric(
        "Rush Hour",
        "Yes" if is_rush else "No"
    )


is_raining = int(rain > 0)


st.divider()


# =====================================================
# 11. CREATE INPUT DATA
# =====================================================

if st.button(
    "🚀 Predict Surge Multiplier",
    use_container_width=True
):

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

        "name": ride_name,

        "cab_type": "Lyft"
    }


    # إضافة أي خصائص أخرى موجودة في Metadata

    for feature in NUMERIC_FEATURES:

        if feature not in input_values:

            input_values[feature] = get_default(
                feature,
                0
            )


    for feature in CATEGORICAL_FEATURES:

        if feature not in input_values:

            input_values[feature] = get_default(
                feature,
                "Unknown"
            )


    # ترتيب الأعمدة بنفس ترتيب التدريب

    all_features = (
        NUMERIC_FEATURES +
        CATEGORICAL_FEATURES
    )

    if not all_features:

        st.error(
            "No features found in model metadata."
        )

        st.stop()


    input_df = pd.DataFrame(
        [input_values],
        columns=all_features
    )


    # =================================================
    # 12. MODEL PREDICTION
    # =================================================

    try:

        prediction = model.predict(input_df)

        surge_prediction = float(prediction[0])

        surge_prediction = max(
            1.0,
            surge_prediction
        )


        # =============================================
        # 13. FIND CLOSEST SURGE LEVEL
        # =============================================

        closest_level = min(
            LEVELS,
            key=lambda x: abs(float(x) - surge_prediction)
        )


        # =============================================
        # 14. DISPLAY RESULTS
        # =============================================

        st.success("Prediction Completed Successfully!")

        st.divider()

        result_col1, result_col2 = st.columns(2)


        with result_col1:

            st.metric(
                "Predicted Surge Multiplier",
                f"{surge_prediction:.2f}x"
            )


        with result_col2:

            st.metric(
                "Closest Surge Level",
                f"{float(closest_level):.2f}x"
            )


        # =============================================
        # 15. INTERPRETATION
        # =============================================

        st.subheader("📊 Prediction Interpretation")

        if surge_prediction <= 1.0:

            st.info(
                "Normal pricing. No significant surge detected."
            )

        elif surge_prediction <= 1.25:

            st.success(
                "Low surge pricing."
            )

        elif surge_prediction <= 1.5:

            st.warning(
                "Moderate surge pricing."
            )

        else:

            st.error(
                "High surge pricing."
            )


        # =============================================
        # 16. TRIP SUMMARY
        # =============================================

        st.subheader("📋 Trip Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.write(f"**Pickup:** {source}")

            st.write(f"**Destination:** {destination}")

            st.write(f"**Ride Type:** {ride_name}")

            st.write(f"**Distance:** {distance} miles")


        with summary_col2:

            st.write(f"**Date:** {selected_date}")

            st.write(f"**Time:** {selected_time}")

            st.write(f"**Temperature:** {temp}")

            st.write(f"**Rain:** {rain}")


        # =============================================
        # 17. MODEL PERFORMANCE
        # =============================================

        st.divider()

        st.subheader("🤖 Model Performance")

        st.write(f"**Best Model:** {BEST_MODEL}")


        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

        rmse = get_metric("RMSE")

        mae = get_metric("MAE")

        r2 = get_metric("R2")

        mse = get_metric("MSE")


        with metric_col1:

            st.metric(
                "RMSE",
                f"{float(rmse):.4f}" if rmse is not None else "N/A"
            )


        with metric_col2:

            st.metric(
                "MAE",
                f"{float(mae):.4f}" if mae is not None else "N/A"
            )


        with metric_col3:

            st.metric(
                "R²",
                f"{float(r2):.4f}" if r2 is not None else "N/A"
            )


        with metric_col4:

            st.metric(
                "MSE",
                f"{float(mse):.4f}" if mse is not None else "N/A"
            )


        # =============================================
        # 18. INPUT DATA
        # =============================================

        with st.expander("View Model Input Data"):

            st.dataframe(
                input_df,
                use_container_width=True
            )


    except Exception as error:

        st.error("Prediction Error")

        st.exception(error)


# =====================================================
# 19. FOOTER
# =====================================================

st.divider()

st.caption(
    "Lyft Surge Multiplier Prediction | Machine Learning Project"
)

st.caption(
    "Developed using Python, Scikit-learn and Streamlit."
)