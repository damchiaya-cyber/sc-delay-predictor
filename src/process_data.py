"""Step 2 - Build the model dataset.

    python -m src.process_data

Joins each shipment with its route and with the weather at the ORIGIN hub in
the hour of PLANNED dispatch, then adds the model features (common.add_features).

Only information available when the shipment is planned is used as a feature.
Outcome columns (actual times, delay_minutes) never become features.
"""
import logging
import sqlite3
from contextlib import closing

import pandas as pd

from src.common import (
    DB_PATH, FEATURES_CSV, MODEL_FEATURES, TARGET, WEATHER_FEATURES, add_features,
)

log = logging.getLogger(__name__)

QUERY = """
SELECT s.shipment_id,
       s.route_id,
       s.carrier_name,
       s.planned_dispatch,
       s.delay_minutes,
       s.is_sla_violated,
       r.origin_hub_id,
       r.destination_hub_id,
       r.distance_km,
       r.expected_duration_hours,
       r.sla_max_hours,
       w.precipitation_mm,
       w.wind_speed_kmh
FROM shipments AS s
JOIN routes AS r ON r.route_id = s.route_id
LEFT JOIN weather_observations AS w
       ON w.hub_id = r.origin_hub_id
      AND w.observation_time = strftime('%Y-%m-%d %H:00:00', s.planned_dispatch)
ORDER BY s.planned_dispatch, s.shipment_id
"""


def validate(df: pd.DataFrame, n_shipments: int) -> None:
    """Fail loudly if the dataset is not what we expect."""
    if len(df) != n_shipments:
        raise ValueError(f"Join changed the number of rows: {n_shipments} shipments -> {len(df)} rows.")
    if not df["shipment_id"].is_unique:
        raise ValueError("Duplicate shipment_id values in the processed data.")
    missing_weather = df[WEATHER_FEATURES].isna().any(axis=1).sum()
    if missing_weather:
        raise ValueError(f"{missing_weather} shipments have no weather observation.")
    if df[MODEL_FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values in model features or target.")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be 0/1.")


def main() -> pd.DataFrame:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found. Run `python -m src.generate_data` first.")

    with closing(sqlite3.connect(DB_PATH)) as conn:
        n_shipments = conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
        df = pd.read_sql_query(QUERY, conn)

    df = add_features(df)
    validate(df, n_shipments)

    columns = [
        "shipment_id", "route_id", "origin_hub_id", "destination_hub_id", "planned_dispatch",
        "sla_max_hours",  # used to rebuild the route table; sla_buffer_hours is the model feature
        "delay_minutes",  # outcome, kept only for exploration; not a model feature
    ] + MODEL_FEATURES + [TARGET]
    df = df[columns]

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False)
    log.info("Saved %d rows x %d columns to %s", len(df), len(df.columns), FEATURES_CSV)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
