# AIRPULSE: 24-Hour AQI Forecasting

Forecasts US-scale AQI 1 to 24 hours ahead for Faisalabad, Islamabad, Karachi, Lahore, Multan, Peshawar, Quetta and Rawalpindi.

Live app: https://airpulse7.streamlit.app

## Problem
- Task: regression. Target: AQI at time T+h (h = 1 to 24), using information available at time T.
- Data: hourly OpenWeather air pollution values stored in Supabase (`openweather_air_quality`), from 30 October 2026.
- AQI: the higher of the PM2.5 and PM10 sub-indices for that hour, using EPA breakpoint tables. It is an approximation from modelled data, not an official AQI.
- Category balance before 13 December: Good 4.5%, Moderate 20.2%, Unhealthy for sensitive groups 14.4%, Unhealthy 35.6%, Very unhealthy 16.3%, Hazardous 9.0%.

## Pipeline
1. Extract from Supabase with keyset pagination.
2. Validate each row with Pydantic.
3. Keep only hours at or before the fetch time (later hours were forecasts). Times are Pakistan time.
4. Recalculate AQI with one formula, because older stored rows used a 24-hour average.
5. Features: current AQI and pollutants; AQI, PM2.5 and PM10 lags (1, 3, 6, 12, 23 hours) and rolling means (6, 24 hours); city; hours ahead; target hour and weekday.
6. Preprocessing inside the Pipeline: median imputer, StandardScaler and OneHotEncoder in a ColumnTransformer.

## Split and search
- Chronological split. Test origins start on 14 December; training targets end more than 24 hours earlier.
- No random split or `stratify`: shuffling would train on the future, and the target is continuous.
- `TimeSeriesSplit` with 4 folds on unique hours and a 24-hour gap.
- `GridSearchCV`, scored by MAE:
  - Ridge: `model__alpha` = 0.1, 1, 10, 100, 1000 (21 fits with refit). Best: 1000.
  - Random Forest: `model__max_depth` = 8, 12 and `model__min_samples_leaf` = 20, 50 (17 fits with refit). Best: 8 and 50.
- Linear Regression is the baseline model; "No change" repeats the current AQI.

## Results
| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| No change | 29.71 | 30.76 | 45.52 | 0.655 |
| Linear Regression | 31.67 | 26.84 | 39.13 | 0.745 |
| **Ridge (selected)** | **30.99** | **26.43** | **38.89** | **0.748** |
| Random Forest | 45.37 | 26.79 | 40.03 | 0.733 |

- Ridge was selected because it had the lowest CV MAE of the three trained models.
- On the test period its MAE is about 14% lower than "No change". In cross-validation it did **not** beat "No change", so the improvement is not consistent across time.
- The test set has been scored three times (first run, after adding Ridge, after fixing the data), so the test figures may be optimistic.
- `alpha` = 1000 is at the edge of the grid; larger values were not tried.

## Run (PowerShell, Python 3.12 or newer)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:SUPABASE_URL="your-project-url"
$env:SUPABASE_KEY="your-publishable-key"
python -m pytest -q
python -m airpulse.predict Lahore
python viva_demo.py
python plots.py
streamlit run app.py
```
Training is separate from the dashboard: `python -m airpulse.train --force`. It reuses `data/snapshot.csv` if that file exists.

## Files
| File | Purpose |
|---|---|
| `airpulse/data.py` | Extraction, validation, cleaning, AQI |
| `airpulse/features.py` | Features and targets |
| `airpulse/train.py` | Split, search, evaluation, model saving |
| `airpulse/predict.py` | 24-hour forecast |
| `app.py` | Streamlit dashboard |
| `viva_demo.py` | Reload the saved Pipeline and predict one row |
| `plots.py` | Residual and actual-vs-predicted plots |
| `models/` | Saved model, metrics, plots |

Seed: `random_state=42` for the Random Forest.

## Limits
- Less than two months of late autumn and winter data.
- No weather features.
- OpenWeather values are not ground-station measurements.
