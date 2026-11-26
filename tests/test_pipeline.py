"""Automated checks for the whole workflow.   Run:  python -m pytest -q

The fixture below runs the pipeline once if its outputs do not exist yet.
"""
import datetime
import json
import sqlite3
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
import pytest

from src import explore_data, generate_data, process_data, train_model
from src.common import (
    DB_PATH, FEATURES_CSV, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, METRICS_PATH, MODEL_FEATURES, ROOT,
    MODEL_PATH, OUTCOME_COLUMNS, TARGET, risk_level,
)
from src.extract_weather import parse_hourly
from src.predict import load_artifact, predict_batch, predict_delay_risk


@pytest.fixture(scope="session", autouse=True)
def pipeline_outputs():
    if not (DB_PATH.exists() and FEATURES_CSV.exists() and MODEL_PATH.exists() and METRICS_PATH.exists()):
        generate_data.main()
        process_data.main()
        explore_data.main()
        train_model.main()


def query(sql: str, db_path=DB_PATH) -> pd.DataFrame:
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


# ---------------------------------------------------------------- database / data
def test_database_has_constraints_and_no_orphans():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        for table in ["routes", "weather_observations", "shipments"]:
            ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
            assert "PRIMARY KEY" in ddl and "REFERENCES" in ddl, f"{table} lost its constraints"
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert {"idx_shipments_route", "idx_shipments_dispatch", "idx_weather_hub_time"} <= indexes


def test_rebuilding_database_does_not_duplicate_and_is_reproducible(tmp_path):
    db = tmp_path / "test.db"
    generate_data.build_database(db_path=db, n_shipments=300, seed=7)
    first = query("SELECT * FROM shipments ORDER BY shipment_id", db)
    generate_data.build_database(db_path=db, n_shipments=300, seed=7)  # run again on the same file
    second = query("SELECT * FROM shipments ORDER BY shipment_id", db)
    assert len(second) == 300
    pd.testing.assert_frame_equal(first, second)
    assert query("SELECT COUNT(*) AS n FROM weather_observations", db)["n"][0] == 1800
    assert query("SELECT COUNT(*) AS n FROM hubs", db)["n"][0] == 5


def test_shipment_data_is_logically_valid():
    s = query(
        "SELECT s.*, r.sla_max_hours, r.expected_duration_hours FROM shipments s JOIN routes r USING (route_id)"
    )
    for col in ["planned_dispatch", "actual_dispatch", "planned_delivery", "actual_delivery"]:
        s[col] = pd.to_datetime(s[col])
    assert s["shipment_id"].is_unique
    assert (s["actual_delivery"] > s["actual_dispatch"]).all()
    deadline = s["planned_dispatch"] + pd.to_timedelta(s["sla_max_hours"], unit="h")
    assert ((s["actual_delivery"] > deadline).astype(int) == s[TARGET]).all(), "target is not what the docs say"
    minutes = (s["actual_delivery"] - s["planned_delivery"]).dt.total_seconds() / 60
    assert (abs(minutes - s["delay_minutes"]) <= 0.5).all()
    weather = query("SELECT MIN(observation_time) AS a, MAX(observation_time) AS b FROM weather_observations")
    assert s["actual_dispatch"].dt.floor("h").between(pd.Timestamp(weather["a"][0]), pd.Timestamp(weather["b"][0])).all()
    assert 0.05 < s[TARGET].mean() < 0.5, "violation rate should be neither ~0 nor ~1"


# ---------------------------------------------------------------- processing
def test_processing_keeps_one_row_per_shipment_with_weather():
    features = pd.read_csv(FEATURES_CSV)
    n_shipments = query("SELECT COUNT(*) AS n FROM shipments")["n"][0]
    assert len(features) == n_shipments
    assert features["shipment_id"].is_unique
    assert not features[MODEL_FEATURES + [TARGET]].isna().any().any()


def test_weather_is_joined_from_the_origin_hub_at_the_dispatch_hour():
    features = pd.read_csv(FEATURES_CSV, parse_dates=["planned_dispatch"]).sample(50, random_state=1)
    weather = query("SELECT * FROM weather_observations")
    weather["observation_time"] = pd.to_datetime(weather["observation_time"])
    merged = features.assign(hour=features["planned_dispatch"].dt.floor("h")).merge(
        weather, left_on=["origin_hub_id", "hour"], right_on=["hub_id", "observation_time"]
    )
    assert len(merged) == 50
    assert np.allclose(merged["precipitation_mm_x"], merged["precipitation_mm_y"])
    assert np.allclose(merged["wind_speed_kmh_x"], merged["wind_speed_kmh_y"])


# ---------------------------------------------------------------- leakage / evaluation
def test_no_outcome_columns_are_used_as_features():
    assert not set(MODEL_FEATURES) & set(OUTCOME_COLUMNS)
    assert TARGET not in MODEL_FEATURES
    assert set(load_artifact()["features"]) == set(MODEL_FEATURES)


def test_split_is_chronological_and_disjoint():
    df = pd.read_csv(FEATURES_CSV, parse_dates=["planned_dispatch"])
    train, test = train_model.chronological_split(df)
    assert set(train["shipment_id"]).isdisjoint(test["shipment_id"])
    assert train["planned_dispatch"].max() <= test["planned_dispatch"].min()
    assert len(train) + len(test) == len(df)


def test_metrics_are_reported_honestly():
    m = json.loads(METRICS_PATH.read_text())
    assert 0.5 < m["xgboost"]["roc_auc"] < 1.0
    assert "SYNTHETIC" in m["note"]
    assert {"logistic_regression", "prevalence_baseline", "weather_ablation", "risk_levels"} <= set(m)
    # probabilities should be roughly calibrated: observed rate rises with risk level
    rates = [r["observed_violation_rate"] for r in m["risk_levels"]]
    assert rates == sorted(rates)


# ---------------------------------------------------------------- prediction
def test_prediction_uses_exactly_the_training_features():
    """Scoring raw inputs through predict.py must equal scoring the processed training row."""
    df = pd.read_csv(FEATURES_CSV).sample(100, random_state=3)
    model = joblib.load(MODEL_PATH)["model"]
    expected = model.predict_proba(df[MODEL_FEATURES])[:, 1]

    weather = query("SELECT hub_id, observation_time, precipitation_mm, wind_speed_kmh FROM weather_observations")
    inputs = df[["route_id", "carrier_name", "planned_dispatch", "origin_hub_id"]].copy()
    inputs["hour"] = pd.to_datetime(inputs["planned_dispatch"]).dt.floor("h").dt.strftime("%Y-%m-%d %H:%M:%S")
    inputs = inputs.merge(weather, left_on=["origin_hub_id", "hour"], right_on=["hub_id", "observation_time"], how="left")
    scored = predict_batch(inputs[["route_id", "carrier_name", "planned_dispatch", "precipitation_mm", "wind_speed_kmh"]])
    assert np.allclose(scored["delay_probability"].to_numpy(), expected)


def test_probability_level_and_prediction_are_consistent():
    for p, level in [(0.0, "LOW"), (MEDIUM_RISK_THRESHOLD - 1e-9, "LOW"), (MEDIUM_RISK_THRESHOLD, "MEDIUM"),
                     (HIGH_RISK_THRESHOLD - 1e-9, "MEDIUM"), (HIGH_RISK_THRESHOLD, "HIGH"), (1.0, "HIGH")]:
        assert risk_level(p) == level
    grid = pd.DataFrame({
        "route_id": "R_FRA_HAM", "carrier_name": "GLS Express",
        "planned_dispatch": pd.date_range("2026-09-01", periods=96, freq="h"),
        "precipitation_mm": 0.0, "wind_speed_kmh": 10.0,
    })
    out = predict_batch(grid)
    assert out["delay_probability"].between(0, 1).all()
    assert (out["delay_prediction"] == (out["risk_level"] == "HIGH").astype(int)).all()
    assert (out["risk_level"] == out["delay_probability"].map(risk_level)).all()


def test_rush_hour_is_riskier_than_midday():
    rush = predict_delay_risk("R_FRA_HAM", "GLS Express", "2026-09-02 17:00")
    midday = predict_delay_risk("R_FRA_HAM", "GLS Express", "2026-09-02 12:00")
    assert rush["delay_probability"] > midday["delay_probability"] + 0.3


@pytest.mark.parametrize("kwargs", [
    dict(route_id="R_NOPE", carrier_name="GLS Express", planned_dispatch="2026-09-02 12:00"),
    dict(route_id="R_FRA_HAM", carrier_name="Nobody", planned_dispatch="2026-09-02 12:00"),
    dict(route_id="R_FRA_HAM", carrier_name="GLS Express", planned_dispatch="2026-09-02 12:00", precipitation_mm=-1),
])
def test_bad_inputs_raise_clear_errors(kwargs):
    with pytest.raises(ValueError):
        predict_delay_risk(**kwargs)


def test_out_of_range_weather_triggers_a_warning():
    result = predict_delay_risk("R_FRA_HAM", "GLS Express", "2026-09-02 12:00", precipitation_mm=50)
    assert any("outside the training range" in w for w in result["warnings"])


# ---------------------------------------------------------------- weather parsing (offline)
def _payload(**overrides):
    hourly = {"time": ["2026-09-01T00:00", "2026-09-01T01:00"], "temperature_2m": [15.0, 14.5],
              "precipitation": [0.0, 0.2], "snowfall": [0.0, 0.0], "wind_speed_10m": [8.0, 9.5], "weather_code": [1, 3]}
    hourly.update(overrides)
    return {"hourly": hourly}


def test_weather_parsing_and_missing_value_detection():
    df = parse_hourly("HUB_FRA", _payload())
    assert list(df["observation_id"]) == ["HUB_FRA_202609010000", "HUB_FRA_202609010100"]
    assert df["observation_time"].iloc[0] == "2026-09-01 00:00:00"
    with pytest.raises(ValueError, match="missing values"):
        parse_hourly("HUB_FRA", _payload(precipitation=[0.0, None]))
    with pytest.raises(ValueError, match="No hourly data"):
        parse_hourly("HUB_FRA", {})


# ---------------------------------------------------------------- dashboard
def test_dashboard_runs_and_agrees_with_predict_module():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.sidebar.selectbox[0].select("R_FRA_HAM")
    at.sidebar.selectbox[1].select("GLS Express")
    at.sidebar.date_input[0].set_value(datetime.date(2026, 9, 4))
    at.sidebar.slider[0].set_value(17)
    at.run()
    assert not at.exception and not at.error
    html = " ".join(m.value for m in at.markdown)
    expected = predict_delay_risk("R_FRA_HAM", "GLS Express", "2026-09-04 17:00", 0.0, 10.0)["risk_level"]
    assert f'verdict-level">{expected.capitalize()} risk' in html
