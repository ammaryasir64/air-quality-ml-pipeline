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

def main():
    if METRICS.exists() and "--force" not in sys.argv:
        sys.exit("metrics.json exists: the test set was already scored. Use --force only for a real reason.")
    snap = ROOT/"data/snapshot.csv"
    if snap.exists():
        df = pd.read_csv(snap, parse_dates=["time", "fetched_at"])
    else:
        df = fetch()
        df.to_csv(snap, index=False)
    train, test = split(supervised(df))
    if train.empty or test.empty:
        sys.exit("Not enough data around TEST_START.")
    cols = feature_columns(train)
    X, y = train[cols], train["target"]
    cv = list(time_folds(train["origin"]))
    linear = pipeline(LinearRegression(), cols)
    linear_cv = -cross_val_score(linear, X, y, cv=cv, scoring="neg_mean_absolute_error").mean()
    grid = {"model__max_depth": [8, 12], "model__min_samples_leaf": [20, 50]}
    forest = RandomForestRegressor(n_estimators=100, max_features=0.5, max_samples=0.5,
                                   random_state=SEED, n_jobs=-1)
    search = GridSearchCV(pipeline(forest, cols), grid, cv=cv,
                          scoring="neg_mean_absolute_error", verbose=1)
    search.fit(X, y)
    naive_cv = float(np.mean([mean_absolute_error(y.iloc[v], X.iloc[v]["us_aqi_calc"]) for _, v in cv]))
    linear.fit(X, y)
    models = {"Linear Regression": linear, "Random Forest": search.best_estimator_}
    cv_mae = {"No change": naive_cv, "Linear Regression": float(linear_cv),
              "Random Forest": float(-search.best_score_)}
    selected = min(models, key=cv_mae.get)  # chosen on CV only, before testing

    preds = {"No change": test["us_aqi_calc"].to_numpy(),
             **{n: np.clip(m.predict(test[cols]), 0, 500) for n, m in models.items()}}
    out = test[["city", "origin", "target_time", "horizon", "target"]].copy()
    out["prediction"] = preds[selected]
    out["no_change"] = preds["No change"]
    out.to_csv(ROOT/"models/test_predictions.csv", index=False)
    by_h = [{"horizon": int(h), "model": float(mean_absolute_error(g.target, g.prediction)),
             "no_change": float(mean_absolute_error(g.target, g.no_change))} for h, g in out.groupby("horizon")]
    joblib.dump(models[selected], MODEL, compress=3)
    report = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "selected": selected, "columns": cols, "best_params": search.best_params_,
              "total_fits": len(search.cv_results_["params"]) * len(cv) + 1,
              "cv_mae": cv_mae, "test": {n: scores(test.target, p) for n, p in preds.items()},
              "train_mae_selected": float(mean_absolute_error(y, models[selected].predict(X))),
              "by_horizon": by_h, "rows": {"train": len(train), "test": len(test)},
              "sklearn": sklearn.__version__}
    METRICS.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("selected", "best_params", "total_fits", "cv_mae", "test")}, indent=2))

if __name__ == "__main__":
    main()
