import numpy as np
import pandas as pd
from .data import POLLUTANTS

HORIZONS = range(1, 25)
LAGGED = ["us_aqi_calc", "pm2_5", "pm10"]

def origin_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features known at time T. Only current and earlier hours are used."""
    out = []
    for city, g in df.groupby("city"):
        g = g.set_index("time").sort_index().asfreq("h")  # gaps stay NaN
        f = g[["us_aqi_calc", *POLLUTANTS]].astype(float)
        for col in LAGGED:
            for lag in (1, 3, 6, 12, 23):
                f[f"{col}_lag{lag}"] = f[col].shift(lag)
            for window in (6, 24):
                f[f"{col}_mean{window}"] = f[col].rolling(window, min_periods=window // 2).mean()
        f["city"] = city
        out.append(f[g["us_aqi_calc"].notna()].rename_axis("origin").reset_index())
    return pd.concat(out, ignore_index=True)