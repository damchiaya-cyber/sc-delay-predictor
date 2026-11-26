"""Shared paths, constants and feature logic.

This is the single source of truth used by data processing, training,
prediction and the dashboard. If a feature or a risk threshold changes,
it changes here and nowhere else.
"""
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths (absolute, so scripts work from any working directory)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
DB_PATH = ROOT / "data" / "sc_logistics.db"
WEATHER_CSV = ROOT / "data" / "raw" / "weather_observations.csv"
FEATURES_CSV = ROOT / "data" / "processed" / "shipments_features.csv"
MODEL_PATH = ROOT / "models" / "delay_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
SEED = 42
N_SHIPMENTS = 5000
TEST_FRACTION = 0.2  # the most recent 20% of shipments are held out for testing

# Fixed weather window (reproducible; the API archive does not change)
WEATHER_START = "2026-08-25"
WEATHER_END = "2026-09-08"

# --------------------------------------------------------------------------
# Target and features
# --------------------------------------------------------------------------
# Target: 1 if the shipment arrived later than planned_dispatch + sla_max_hours.
TARGET = "is_sla_violated"

# Only information that is known at (planned) dispatch time may be used.
# Nothing from actual_dispatch / actual_delivery / delay_minutes / status.
CATEGORICAL_FEATURES = ["carrier_name"]
NUMERIC_FEATURES = [
    "distance_km",
    "expected_duration_hours",
    "sla_buffer_hours",
    "dispatch_hour",
    "dispatch_dayofweek",
    "precipitation_mm",
    "wind_speed_kmh",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
WEATHER_FEATURES = ["precipitation_mm", "wind_speed_kmh"]

# Columns that describe the outcome and must never be used as features.
OUTCOME_COLUMNS = [
    "actual_dispatch",
    "actual_delivery",
    "planned_delivery",
    "delay_minutes",
    "is_sla_violated",
]

# --------------------------------------------------------------------------
# Risk levels (one definition, used by predict.py and the dashboard)
# --------------------------------------------------------------------------
MEDIUM_RISK_THRESHOLD = 0.25
HIGH_RISK_THRESHOLD = 0.50  # also the cut-off for the yes/no "delay_prediction"


def risk_level(probability: float) -> str:
    """Map a violation probability to LOW / MEDIUM / HIGH."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "HIGH"
    if probability >= MEDIUM_RISK_THRESHOLD:
        return "MEDIUM"
    return "LOW"


# --------------------------------------------------------------------------
# Feature engineering (used for training data AND for new predictions)
# --------------------------------------------------------------------------
RAW_INPUT_COLUMNS = [
    "planned_dispatch",
    "carrier_name",
    "distance_km",
    "expected_duration_hours",
    "sla_max_hours",
    "precipitation_mm",
    "wind_speed_kmh",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the derived model features added.

    Required input columns: see RAW_INPUT_COLUMNS. The same function is
    applied when building the training set and when scoring a new shipment,
    so both always see identical features.
    """
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input columns for feature engineering: {missing}")

    out = df.copy()
    planned = pd.to_datetime(out["planned_dispatch"])
    out["dispatch_hour"] = planned.dt.hour
    out["dispatch_dayofweek"] = planned.dt.day_of_week  # Monday = 0
    out["sla_buffer_hours"] = out["sla_max_hours"] - out["expected_duration_hours"]
    return out
