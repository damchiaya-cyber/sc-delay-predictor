"""Step 5 - Predict SLA-violation risk for new shipments.

    python -m src.predict          # prints a few example predictions

This module is the ONLY place that turns shipment details into a risk score.
The dashboard imports it, so probabilities, predictions and risk levels are
identical everywhere. Features are built with common.add_features(), the same
function that built the training data.
"""
import functools

import joblib
import pandas as pd

from src.common import (
    HIGH_RISK_THRESHOLD, MODEL_PATH, RAW_INPUT_COLUMNS, WEATHER_FEATURES, add_features, risk_level,
)

INPUT_COLUMNS = ["route_id", "carrier_name", "planned_dispatch", "precipitation_mm", "wind_speed_kmh"]


@functools.lru_cache(maxsize=1)
def load_artifact() -> dict:
    """Load the trained model (cached). Raises a clear error if it has not been trained yet."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Train it first with `python run_pipeline.py`."
        )
    return joblib.load(MODEL_PATH)


def known_routes() -> pd.DataFrame:
    return pd.DataFrame(load_artifact()["routes"]).set_index("route_id", drop=False)


def predict_batch(shipments: pd.DataFrame) -> pd.DataFrame:
    """Score many shipments. Required columns: route_id, carrier_name, planned_dispatch,
    precipitation_mm, wind_speed_kmh. Returns the input plus delay_probability,
    delay_prediction (0/1) and risk_level."""
    artifact = load_artifact()
    missing = [c for c in INPUT_COLUMNS if c not in shipments.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    if shipments[INPUT_COLUMNS].isna().any().any():
        raise ValueError("Input contains missing values.")

    routes = known_routes()
    unknown_routes = sorted(set(shipments["route_id"]) - set(routes.index))
    if unknown_routes:
        raise ValueError(f"Unknown route_id {unknown_routes}. Known routes: {list(routes.index)}")
    unknown_carriers = sorted(set(shipments["carrier_name"]) - set(artifact["carriers"]))
    if unknown_carriers:
        raise ValueError(f"Unknown carrier {unknown_carriers}. Known carriers: {artifact['carriers']}")
    if (shipments[WEATHER_FEATURES] < 0).any().any():
        raise ValueError("precipitation_mm and wind_speed_kmh cannot be negative.")

    route_info = routes.loc[shipments["route_id"], ["distance_km", "expected_duration_hours", "sla_max_hours"]]
    route_info.index = shipments.index
    raw = shipments.join(route_info)
    features = add_features(raw[RAW_INPUT_COLUMNS])[artifact["features"]]

    result = shipments.copy()
    result["delay_probability"] = artifact["model"].predict_proba(features)[:, 1]
    result["risk_level"] = result["delay_probability"].map(risk_level)
    result["delay_prediction"] = (result["delay_probability"] >= HIGH_RISK_THRESHOLD).astype(int)
    return result


def input_warnings(precipitation_mm: float, wind_speed_kmh: float) -> list:
    """Warn when weather inputs lie outside what the model saw during training."""
    ranges = load_artifact()["training_ranges"]
    values = {"precipitation_mm": precipitation_mm, "wind_speed_kmh": wind_speed_kmh}
    return [
        f"{name} = {value:g} is outside the training range "
        f"({ranges[name][0]:g}-{ranges[name][1]:g}); the prediction is an extrapolation."
        for name, value in values.items() if not ranges[name][0] <= value <= ranges[name][1]
    ]


def predict_delay_risk(route_id: str, carrier_name: str, planned_dispatch,
                       precipitation_mm: float = 0.0, wind_speed_kmh: float = 0.0) -> dict:
    """Score one shipment.

    planned_dispatch: datetime or 'YYYY-MM-DD HH:MM' string.
    Returns delay_probability (0-1), delay_prediction (1 = HIGH risk), risk_level and warnings.
    """
    row = pd.DataFrame([{
        "route_id": route_id,
        "carrier_name": carrier_name,
        "planned_dispatch": pd.Timestamp(planned_dispatch),
        "precipitation_mm": float(precipitation_mm),
        "wind_speed_kmh": float(wind_speed_kmh),
    }])
    scored = predict_batch(row).iloc[0]
    return {
        "delay_probability": float(scored["delay_probability"]),
        "delay_prediction": int(scored["delay_prediction"]),
        "risk_level": scored["risk_level"],
        "warnings": input_warnings(float(precipitation_mm), float(wind_speed_kmh)),
    }


if __name__ == "__main__":
    examples = [
        ("Friday rush hour, rain", dict(route_id="R_FRA_HAM", carrier_name="GLS Express",
                                        planned_dispatch="2026-09-04 17:00", precipitation_mm=3.0, wind_speed_kmh=18)),
        ("Wednesday midday, dry", dict(route_id="R_FRA_HAM", carrier_name="GLS Express",
                                       planned_dispatch="2026-09-02 12:00")),
        ("Sunday morning, dry", dict(route_id="R_CGN_FRA", carrier_name="DHL Supply Chain",
                                     planned_dispatch="2026-09-06 08:00")),
    ]
    for label, kwargs in examples:
        result = predict_delay_risk(**kwargs)
        print(f"{label:26s} -> {result['risk_level']:6s} p = {result['delay_probability']:.3f} "
              f"(predicted violation: {result['delay_prediction']})")
