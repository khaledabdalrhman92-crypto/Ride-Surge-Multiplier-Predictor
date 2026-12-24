import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from datetime import datetime
from sklearn.base import BaseEstimator, TransformerMixin


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Lyft Surge Prediction",
    page_icon="🚕",
    layout="wide"
)


# =========================================================
# 3. PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "surge_output"
)

MODEL_PATH = os.path.join(
    OUT_DIR,
    "surge_model.joblib"
)

META_PATH = os.path.join(
    OUT_DIR,
    "model_meta.json"
)


