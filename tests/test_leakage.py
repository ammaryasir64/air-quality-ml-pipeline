"""Uses made-up numbers only to test the code. They are never used for training or display."""
import numpy as np
import pandas as pd
from airpulse.data import clean
from airpulse.features import origin_features, supervised
from airpulse.train import time_folds, split, GAP, TEST_START

def fake(n=300):
    t = pd.date_range("2026-12-05", periods=n, freq="h")
    return clean([{"city": "Lahore", "time": x, "fetched_at": x.tz_localize("UTC") + pd.Timedelta("1h"),
                   "us_aqi_calc": i % 200, "pm2_5": i, "pm10": i} for i, x in enumerate(t)])

def test_forecast_rows_removed():
    row = {"city": "Lahore", "time": "2026-12-25T00:00:00", "fetched_at": "2026-12-24T00:00:00+00:00"}
    ok = dict(row, time="2026-12-23T00:00:00")
    assert len(clean([row, ok])) == 1

def test_future_cannot_change_features():
    df = fake()
    cut = df.time.iloc[150]
    changed = df.copy()
    changed.loc[changed.time > cut, ["us_aqi_calc", "pm2_5", "pm10"]] = 499
    a, b = origin_features(df), origin_features(changed)
    pd.testing.assert_frame_equal(a[a.origin <= cut], b[b.origin <= cut])

def test_target_alignment_and_gaps():
    x = supervised(fake())
    assert ((x.target_time - x.origin) == pd.to_timedelta(x.horizon, unit="h")).all()
    train, test = split(x)
    assert train.target_time.max() < TEST_START - pd.Timedelta(hours=GAP)
    assert test.origin.min() >= TEST_START
    for tr, va in time_folds(train.origin):
        assert train.iloc[tr].target_time.max() < train.iloc[va].origin.min()
