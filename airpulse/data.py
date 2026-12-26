# Made by Member Two
"""Load, validate and clean readings. Forecast rows are removed here."""
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
ROOT = Path(__file__).resolve().parents[1]
TABLE = "openweather_air_quality"
CITIES = ["Faisalabad", "Islamabad", "Karachi", "Lahore", "Multan", "Peshawar", "Quetta", "Rawalpindi"]
POLLUTANTS = ["pm2_5", "pm10", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", "ozone"]

class Reading(BaseModel):
    city: str
    time: datetime
    fetched_at: datetime
    us_aqi_calc: int | None = Field(None, ge=0, le=500)
    pm2_5: float | None = Field(None, ge=0)
    pm10: float | None = Field(None, ge=0)
    carbon_monoxide: float | None = Field(None, ge=0)
    sulphur_dioxide: float | None = Field(None, ge=0)
    nitrogen_dioxide: float | None = Field(None, ge=0)
    ozone: float | None = Field(None, ge=0)

def fetch(url: str | None = None, key: str | None = None) -> pd.DataFrame:
    from supabase import create_client
    url, key = url or os.getenv("SUPABASE_URL"), key or os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_KEY.")
    client, rows, last_id = create_client(url, key), [], 0
    cols = ",".join(["id", *Reading.model_fields])
    while True:  # keyset pagination: the API caps each response
        page = (client.table(TABLE).select(cols).in_("city", CITIES)
                .gt("id", last_id).order("id").limit(1000).execute().data)
        if not page:
            break
        rows += page
        last_id = page[-1]["id"]
    if not rows:
        raise RuntimeError("No rows returned. Check the key and the table's read policy.")
    return clean(rows)

def clean(rows: list[dict]) -> pd.DataFrame:
    good, bad = [], 0
    for row in rows:
        try:
            good.append(Reading.model_validate(row).model_dump())
        except ValidationError:
            bad += 1
    if bad:
        print(f"Skipped {bad} invalid rows")
    df = pd.DataFrame(good)
    df["time"] = pd.to_datetime(df["time"])  # stored without zone, it is Pakistan time
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True).dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    df["us_aqi_calc"] = us_aqi(df)
    df = df[df["time"] <= df["fetched_at"]]  # later hours were forecasts when saved
    return (df.sort_values(["city", "time", "fetched_at"])
              .drop_duplicates(["city", "time"], keep="last").reset_index(drop=True))


# Wahi formula jo pehle project ke transform.py mein hai (har ghante ka PM2.5 / PM10)
PM25_BP = [(0, 9, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
           (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
PM10_BP = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
           (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)]


def sub_index(conc, breakpoints):
    if pd.isna(conc):
        return float("nan")
    for c_low, c_high, i_low, i_high in breakpoints:
        if conc <= c_high:
            conc = max(conc, c_low)
            return round((i_high - i_low) / (c_high - c_low) * (conc - c_low) + i_low)
    return 500


def us_aqi(df):
    return pd.concat([df["pm2_5"].apply(sub_index, breakpoints=PM25_BP),
                      df["pm10"].apply(sub_index, breakpoints=PM10_BP)], axis=1).max(axis=1)
