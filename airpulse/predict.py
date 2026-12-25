"""python -m airpulse.predict Lahore"""
import json, sys
import joblib
import numpy as np
import pandas as pd
from .data import fetch
from .features import origin_features, add_horizon, HORIZONS
from .train import MODEL, METRICS

def forecast(df, city, model=None, columns=None):
    model = model or joblib.load(MODEL)
    columns = columns or json.loads(METRICS.read_text())["columns"]
    base = origin_features(df[df.city == city])