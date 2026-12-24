"""python -m airpulse.train   (the test period is scored once)"""
import json, sys
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data import ROOT, fetch
from .features import supervised, feature_columns

SEED, GAP = 42, 24
TEST_START, TEST_END = pd.Timestamp("2026-12-14"), pd.Timestamp("2026-12-24 02:00")
MODEL, METRICS = ROOT/"models/airpulse_pipeline.joblib", ROOT/"models/metrics.json"

def split(x):
    train = x[x.target_time < TEST_START - pd.Timedelta(hours=GAP)]
    test = x[(x.origin >= TEST_START) & (x.target_time <= TEST_END)]
    return train, test

def time_folds(origins: pd.Series, n=4):
    """TimeSeriesSplit on unique hours, so cities never straddle a boundary."""
    hours = np.sort(origins.unique())
    for tr, va in TimeSeriesSplit(n_splits=n, gap=GAP).split(hours):
        yield (np.flatnonzero(origins.isin(hours[tr])), np.flatnonzero(origins.isin(hours[va])))

def pipeline(model, columns):
    numeric = [c for c in columns if c != "city"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])])
    return Pipeline([("prep", prep), ("model", model)])

def scores(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}
