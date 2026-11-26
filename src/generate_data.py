"""Step 1 - Build the SQLite database.

    python -m src.generate_data

What it does
  1. (Re)creates the tables from sql/schema.sql and loads hubs/routes from sql/seed.sql.
  2. Loads the hourly weather snapshot (real Open-Meteo data) from data/raw/.
  3. Simulates SYNTHETIC shipments and stores them in the `shipments` table.

The database is rebuilt from scratch on every run and the simulation is
seeded, so running it twice gives the identical database (no duplicates).

---------------------------------------------------------------------------
The rules of the simulated world (these are ASSUMPTIONS, not real findings)
---------------------------------------------------------------------------
  * Travel time = expected duration x traffic factor x carrier factor
                  x small random noise + weather delay + incident delay
  * Traffic: on weekdays, dispatches between 07-09h and 16-18h (actual
    dispatch time) are 15-45% slower; otherwise -5% to +8%.
  * Carrier: each carrier has a small, fixed slowdown/speed-up (CARRIER_EFFECT).
  * Weather at the origin hub in the dispatch hour: +0.25 h per mm of rain
    (capped at 8 mm) and +0.04 h per km/h of wind above 20 km/h.
  * Incidents (breakdown, accident): 4% of shipments lose 0.5-2 h.
  * Dispatch is 10 +/- 20 minutes late on average (clipped to -15..+60 min).
  * Volume is lower at night and on weekends.
A model trained on this data can only rediscover these rules. Its scores say
nothing about real-world performance.
"""
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import DB_PATH, N_SHIPMENTS, SEED, SQL_DIR, WEATHER_CSV

log = logging.getLogger(__name__)

CARRIER_EFFECT = {  # relative change of travel time
    "DHL Supply Chain": 0.00,
    "DB Schenker": 0.02,
    "GLS Express": 0.06,
    "DACHSER FMCG": -0.02,
    "Kuehne+Nagel": 0.01,
}
PEAK_HOURS = [7, 8, 9, 16, 17, 18]
INCIDENT_PROBABILITY = 0.04
RAIN_HOURS_PER_MM, RAIN_CAP_MM = 0.25, 8.0
WIND_HOURS_PER_KMH, WIND_FREE_KMH = 0.04, 20.0
NIGHT_VOLUME, WEEKEND_VOLUME = 0.3, 0.4  # relative shipment volume

WEATHER_COLUMNS = [
    "observation_id", "hub_id", "observation_time", "temperature_c",
    "precipitation_mm", "snowfall_cm", "wind_speed_kmh", "weather_code",
]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def load_weather(path: Path = WEATHER_CSV) -> pd.DataFrame:
    """Read and validate the weather snapshot."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Restore it from git or run `python -m src.extract_weather` "
            "(needs internet)."
        )
    weather = pd.read_csv(path)
    missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    weather = weather[WEATHER_COLUMNS].copy()
    weather["observation_time"] = pd.to_datetime(weather["observation_time"])

    if weather[["precipitation_mm", "wind_speed_kmh"]].isna().any().any():
        raise ValueError("Weather data contains missing precipitation/wind values.")
    if weather.duplicated(["hub_id", "observation_time"]).any():
        raise ValueError("Weather data contains duplicate (hub, time) observations.")
    hours_per_hub = weather.groupby("hub_id")["observation_time"].agg(["min", "max", "count"])
    expected = ((hours_per_hub["max"] - hours_per_hub["min"]) / pd.Timedelta(hours=1) + 1).astype(int)
    if not (hours_per_hub["count"] == expected).all():
        raise ValueError("Weather data has gaps in the hourly series for at least one hub.")

    weather["observation_time"] = weather["observation_time"].dt.strftime(TIME_FORMAT)
    return weather


def simulate_shipments(routes: pd.DataFrame, weather: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Simulate `n` completed shipments inside the weather window."""
    rng = np.random.default_rng(seed)
    obs = weather.assign(observation_time=pd.to_datetime(weather["observation_time"]))

    # --- when: hourly slots inside the weather window (last hour excluded so that
    #     the actual dispatch always has a matching weather observation) ---------
    slots = pd.date_range(obs["observation_time"].min(), obs["observation_time"].max() - pd.Timedelta(hours=1), freq="h")
    hour_weight = np.where((slots.hour < 5) | (slots.hour >= 22), NIGHT_VOLUME, 1.0)
    weight = hour_weight * np.where(slots.day_of_week >= 5, WEEKEND_VOLUME, 1.0)
    slot = rng.choice(len(slots), size=n, p=weight / weight.sum())
    planned_dispatch = pd.Series(slots[slot] + pd.to_timedelta(rng.integers(0, 60, n), unit="m"))

    # --- what: route and carrier ---------------------------------------------------
    route = routes.iloc[rng.integers(0, len(routes), n)].reset_index(drop=True)
    carrier = pd.Series(rng.choice(list(CARRIER_EFFECT), n))

    # --- dispatch delay ----------------------------------------------------------------
    dispatch_delay_min = np.clip(rng.normal(10, 20, n), -15, 60)
    actual_dispatch = planned_dispatch + pd.to_timedelta(dispatch_delay_min, unit="m")

    # --- travel time ---------------------------------------------------------------------
    is_peak = actual_dispatch.dt.hour.isin(PEAK_HOURS) & (actual_dispatch.dt.day_of_week < 5)
    traffic_factor = np.where(is_peak, rng.uniform(1.15, 1.45, n), rng.uniform(0.95, 1.08, n))
    carrier_factor = 1.0 + carrier.map(CARRIER_EFFECT).to_numpy()
    noise = rng.lognormal(0.0, 0.03, n)

    lookup = pd.DataFrame({
        "hub_id": route["origin_hub_id"],
        "observation_time": actual_dispatch.dt.floor("h"),
    }).merge(
        obs[["hub_id", "observation_time", "precipitation_mm", "wind_speed_kmh"]],
        on=["hub_id", "observation_time"], how="left", validate="many_to_one",
    )
    if lookup[["precipitation_mm", "wind_speed_kmh"]].isna().any().any():
        raise ValueError("Some shipments have no matching weather observation.")
    weather_delay_h = (
        RAIN_HOURS_PER_MM * np.minimum(lookup["precipitation_mm"], RAIN_CAP_MM)
        + WIND_HOURS_PER_KMH * np.maximum(lookup["wind_speed_kmh"] - WIND_FREE_KMH, 0.0)
    ).to_numpy()
    incident_delay_h = (rng.random(n) < INCIDENT_PROBABILITY) * rng.uniform(0.5, 2.0, n)

    duration_h = route["expected_duration_hours"].to_numpy() * traffic_factor * carrier_factor * noise
    duration_h = duration_h + weather_delay_h + incident_delay_h
    actual_delivery = actual_dispatch + pd.to_timedelta(duration_h, unit="h")

    # --- outcomes (the target is defined here, once) ----------------------------------
    planned_delivery = planned_dispatch + pd.to_timedelta(route["expected_duration_hours"], unit="h")
    sla_deadline = planned_dispatch + pd.to_timedelta(route["sla_max_hours"], unit="h")
    delay_minutes = ((actual_delivery - planned_delivery).dt.total_seconds() / 60).round().astype(int)

    return pd.DataFrame({
        "shipment_id": [f"SHIP_{100001 + i}" for i in range(n)],
        "route_id": route["route_id"],
        "carrier_name": carrier,
        "planned_dispatch": planned_dispatch.dt.strftime(TIME_FORMAT),
        "actual_dispatch": actual_dispatch.dt.strftime(TIME_FORMAT),
        "planned_delivery": planned_delivery.dt.strftime(TIME_FORMAT),
        "actual_delivery": actual_delivery.dt.strftime(TIME_FORMAT),
        "delay_minutes": delay_minutes,
        "is_sla_violated": (actual_delivery > sla_deadline).astype(int),
    })


def build_database(db_path: Path = DB_PATH, n_shipments: int = N_SHIPMENTS, seed: int = SEED) -> None:
    weather = load_weather()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")  # SQLite does not enforce FKs by default
        conn.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
        conn.executescript((SQL_DIR / "seed.sql").read_text(encoding="utf-8"))
        routes = pd.read_sql_query("SELECT * FROM routes", conn)

        shipments = simulate_shipments(routes, weather, n_shipments, seed)
        with conn:  # single transaction: either everything is stored or nothing
            weather.to_sql("weather_observations", conn, if_exists="append", index=False)
            shipments.to_sql("shipments", conn, if_exists="append", index=False)

        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"Foreign key violations found: {violations[:5]}")

    log.info(
        "Database ready at %s: %d weather rows, %d shipments (%.1f%% SLA violations)",
        db_path, len(weather), len(shipments), 100 * shipments["is_sla_violated"].mean(),
    )


def main() -> None:
    build_database()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
