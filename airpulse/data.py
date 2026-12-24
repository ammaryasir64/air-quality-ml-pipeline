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
    df["time"] = pd.to_datetime(df["time"])  # stored without zone, treated as UTC
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True).dt.tz_localize(None)
    df = df[df["time"] <= df["fetched_at"]]  # later hours were forecasts when saved
    return (df.sort_values(["city", "time", "fetched_at"])
              .drop_duplicates(["city", "time"], keep="last").reset_index(drop=True))
