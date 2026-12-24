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

def add_horizon(base: pd.DataFrame, h: int) -> pd.DataFrame:
    x = base.copy()
    x["horizon"] = h
    x["target_time"] = x["origin"] + pd.Timedelta(hours=h)
    hour = (x["target_time"].dt.hour + 5) % 24  # Pakistan time, known in advance
    x["hour_sin"], x["hour_cos"] = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
    x["weekday"] = x["target_time"].dt.dayofweek
    return x

def supervised(df: pd.DataFrame) -> pd.DataFrame:
    base = origin_features(df)
    x = pd.concat([add_horizon(base, h) for h in HORIZONS], ignore_index=True)
    truth = df[["city", "time", "us_aqi_calc"]].rename(columns={"time": "target_time", "us_aqi_calc": "target"})
    return (x.merge(truth, on=["city", "target_time"], how="inner")
             .dropna(subset=["target"]).sort_values(["origin", "city", "horizon"]).reset_index(drop=True))

def feature_columns(x: pd.DataFrame) -> list[str]:
    return [c for c in x.columns if c not in ("origin", "target_time", "target")]