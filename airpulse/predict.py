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
    if base.empty:
        raise ValueError(f"No valid readings for {city}.")
    last = base.sort_values("origin").tail(1)
    x = pd.concat([add_horizon(last, h) for h in HORIZONS], ignore_index=True)
    x["prediction"] = np.clip(model.predict(x[columns]), 0, 500).round()
    return x[["city", "origin", "target_time", "horizon", "prediction"]]

if __name__ == "__main__":
    city = sys.argv[1] if len(sys.argv) > 1 else "Lahore"
    print(forecast(fetch(), city).to_string(index=False))