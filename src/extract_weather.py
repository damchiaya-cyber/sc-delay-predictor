"""Step 0 (optional, needs internet) - Download hourly weather from Open-Meteo.

A snapshot of the result is already committed in data/raw/weather_observations.csv,
so the pipeline runs offline. Only run this script to refresh that snapshot:

    python -m src.extract_weather

The date window is fixed (see common.py) so the data is reproducible.
"""
import argparse
import logging
import sqlite3
from contextlib import closing

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.common import SQL_DIR, WEATHER_CSV, WEATHER_END, WEATHER_START

log = logging.getLogger(__name__)

API_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARIABLES = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "weather_code"]
CSV_COLUMNS = [
    "observation_id", "hub_id", "observation_time", "temperature_c",
    "precipitation_mm", "snowfall_cm", "wind_speed_kmh", "weather_code",
]


def load_hubs() -> pd.DataFrame:
    """Read hub coordinates from sql/seed.sql (single source of truth)."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
        conn.executescript((SQL_DIR / "seed.sql").read_text(encoding="utf-8"))
        return pd.read_sql_query("SELECT hub_id, latitude, longitude FROM hubs", conn)


def parse_hourly(hub_id: str, payload: dict) -> pd.DataFrame:
    """Turn one Open-Meteo JSON response into rows of the weather table.

    Raises ValueError if the response is empty or contains missing values:
    the archive API publishes with a delay of a few days, so very recent
    dates come back as null. Silent gaps would corrupt the dataset.
    """
    hourly = payload.get("hourly")
    if not hourly or not hourly.get("time"):
        raise ValueError(f"No hourly data returned for hub {hub_id}")

    df = pd.DataFrame({
        "hub_id": hub_id,
        "observation_time": pd.to_datetime(hourly["time"]),
        "temperature_c": hourly["temperature_2m"],
        "precipitation_mm": hourly["precipitation"],
        "snowfall_cm": hourly["snowfall"],
        "wind_speed_kmh": hourly["wind_speed_10m"],
        "weather_code": hourly["weather_code"],
    })
    if df.isna().any().any():
        n_missing = int(df.isna().any(axis=1).sum())
        raise ValueError(
            f"Hub {hub_id}: {n_missing} hourly rows contain missing values. "
            "Choose an earlier end date (the archive lags a few days)."
        )

    stamp = df["observation_time"].dt.strftime("%Y%m%d%H%M")
    df["observation_id"] = hub_id + "_" + stamp
    df["observation_time"] = df["observation_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[CSV_COLUMNS]


def fetch_hub_weather(session: requests.Session, hub: pd.Series, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": hub["latitude"],
        "longitude": hub["longitude"],
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "Europe/Berlin",
    }
    response = session.get(API_URL, params=params, timeout=30)
    response.raise_for_status()  # network/HTTP errors are raised, not hidden
    return parse_hourly(hub["hub_id"], response.json())


def main(start: str = WEATHER_START, end: str = WEATHER_END) -> None:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))

    frames = []
    for _, hub in load_hubs().iterrows():
        log.info("Fetching weather for %s (%s to %s)", hub["hub_id"], start, end)
        frames.append(fetch_hub_weather(session, hub, start, end))

    weather = pd.concat(frames, ignore_index=True)
    WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(WEATHER_CSV, index=False)
    log.info("Saved %d weather rows to %s", len(weather), WEATHER_CSV)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Download hourly weather for all hubs.")
    parser.add_argument("--start", default=WEATHER_START)
    parser.add_argument("--end", default=WEATHER_END)
    args = parser.parse_args()
    main(args.start, args.end)
