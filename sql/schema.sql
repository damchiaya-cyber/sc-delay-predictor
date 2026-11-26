-- sql/schema.sql
-- Tables for the SC Delay Predictor. Timestamps are stored as ISO text
-- ('YYYY-MM-DD HH:MM:SS'), which SQLite sorts and compares correctly.
--
-- The DROP statements make this script safe to re-run: the database is
-- always rebuilt from scratch, so running the pipeline twice never
-- duplicates rows.

DROP TABLE IF EXISTS shipments;
DROP TABLE IF EXISTS weather_observations;
DROP TABLE IF EXISTS routes;
DROP TABLE IF EXISTS hubs;

CREATE TABLE hubs (
    hub_id     TEXT PRIMARY KEY,
    hub_name   TEXT NOT NULL,
    city       TEXT NOT NULL,
    country    TEXT NOT NULL DEFAULT 'DE',
    latitude   REAL NOT NULL,
    longitude  REAL NOT NULL
);

CREATE TABLE routes (
    route_id                TEXT PRIMARY KEY,
    origin_hub_id           TEXT NOT NULL REFERENCES hubs(hub_id),
    destination_hub_id      TEXT NOT NULL REFERENCES hubs(hub_id),
    distance_km             REAL NOT NULL CHECK (distance_km > 0),
    expected_duration_hours REAL NOT NULL CHECK (expected_duration_hours > 0),
    sla_max_hours           REAL NOT NULL,
    CHECK (sla_max_hours >= expected_duration_hours)
);

-- Hourly weather observation at a hub (real data from Open-Meteo).
CREATE TABLE weather_observations (
    observation_id   TEXT PRIMARY KEY,
    hub_id           TEXT NOT NULL REFERENCES hubs(hub_id),
    observation_time TEXT NOT NULL,
    temperature_c    REAL,
    precipitation_mm REAL NOT NULL,
    snowfall_cm      REAL,
    wind_speed_kmh   REAL NOT NULL,
    weather_code     INTEGER,
    UNIQUE (hub_id, observation_time)
);

-- Synthetic shipments (one row = one completed delivery).
--   delay_minutes   = actual_delivery - planned_delivery (negative = early)
--   is_sla_violated = 1 if actual_delivery is later than
--                     planned_dispatch + the route's sla_max_hours
CREATE TABLE shipments (
    shipment_id      TEXT PRIMARY KEY,
    route_id         TEXT NOT NULL REFERENCES routes(route_id),
    carrier_name     TEXT NOT NULL,
    planned_dispatch TEXT NOT NULL,
    actual_dispatch  TEXT NOT NULL,
    planned_delivery TEXT NOT NULL,
    actual_delivery  TEXT NOT NULL,
    delay_minutes    INTEGER NOT NULL,
    is_sla_violated  INTEGER NOT NULL CHECK (is_sla_violated IN (0, 1))
);

CREATE INDEX idx_shipments_route    ON shipments(route_id);
CREATE INDEX idx_shipments_dispatch ON shipments(planned_dispatch);
CREATE INDEX idx_weather_hub_time   ON weather_observations(hub_id, observation_time);
