"""Step 4 - Train and evaluate the SLA-violation model.

    python -m src.train_model

Evaluation design (kept deliberately simple and honest)
  * Chronological split: the model is trained on the first 80% of shipments
    and tested on the most recent 20%, like real use (predict the future).
  * No class re-weighting, so predicted probabilities stay real probabilities
    and the risk levels in common.py mean what they say.
  * Hyperparameters are fixed in advance (no tuning on the test set).
  * Compared against a prevalence-only baseline and a logistic regression.
  * Weather ablation: the same model trained without weather features.

The data is SYNTHETIC, so these scores describe how well the model recovers
the simulator's rules, not real-world performance.

Outputs: models/delay_model.joblib, reports/metrics.json, reports/figures/model_evaluation.png
"""
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.common import (
    CATEGORICAL_FEATURES, FEATURES_CSV, FIGURES_DIR, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD,
    METRICS_PATH, MODEL_FEATURES, MODEL_PATH, NUMERIC_FEATURES, SEED, TARGET, TEST_FRACTION,
    WEATHER_FEATURES, risk_level,
)

log = logging.getLogger(__name__)

NAVY, ACCENT, MUTED = "#0B1F3A", "#FF2E88", "#5A6577"


def chronological_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    """Oldest shipments -> train, newest -> test. No row is in both."""
    df = df.sort_values(["planned_dispatch", "shipment_id"]).reset_index(drop=True)
    cut = int(len(df) * (1 - test_fraction))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def make_xgboost(features: list) -> Pipeline:
    categorical = [c for c in CATEGORICAL_FEATURES if c in features]
    prep = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough",
    )
    model = XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=3, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=SEED, n_jobs=1,
    )
    return Pipeline([("prep", prep), ("model", model)])


def make_logistic_regression() -> Pipeline:
    # Hour and weekday are one-hot encoded so the linear model can represent rush hours.
    categorical = CATEGORICAL_FEATURES + ["dispatch_hour", "dispatch_dayofweek"]
    numeric = [c for c in NUMERIC_FEATURES if c not in ("dispatch_hour", "dispatch_dayofweek")]
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", StandardScaler(), numeric),
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])


def score(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def at_threshold(y, p, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold, "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn), "true_negatives": int(tn),
    }


def bootstrap_roc_auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 500) -> list:
    rng = np.random.default_rng(SEED)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def risk_level_table(y: np.ndarray, p: np.ndarray) -> list:
    levels = pd.Series(p).map(risk_level)
    rows = []
    for level in ["LOW", "MEDIUM", "HIGH"]:
        mask = (levels == level).to_numpy()
        rows.append({
            "risk_level": level,
            "n_shipments": int(mask.sum()),
            "observed_violation_rate": float(y[mask].mean()) if mask.any() else None,
            "mean_predicted_probability": float(p[mask].mean()) if mask.any() else None,
        })
    return rows


def plot_evaluation(y, p_xgb, p_lr, path) -> None:
    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(10, 4.2))

    for p, label, color in [(p_xgb, "XGBoost", ACCENT), (p_lr, "Logistic regression", MUTED)]:
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC {roc_auc_score(y, p):.2f})")
    ax_roc.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="Random guess")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    ax_roc.legend(loc="lower right", frameon=False)

    frac_pos, mean_pred = calibration_curve(y, p_xgb, n_bins=8, strategy="quantile")
    ax_cal.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="Perfectly calibrated")
    ax_cal.plot(mean_pred, frac_pos, "o-", color=ACCENT, lw=2, label="XGBoost")
    ax_cal.set(xlabel="Predicted probability", ylabel="Observed violation rate", title="Calibration (test set)")
    ax_cal.legend(loc="upper left", frameon=False)

    for ax in (ax_roc, ax_cal):
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_color(NAVY)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> dict:
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"{FEATURES_CSV} not found. Run `python -m src.process_data` first.")
    df = pd.read_csv(FEATURES_CSV, parse_dates=["planned_dispatch"])

    train, test = chronological_split(df)
    if train[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
        raise ValueError("Train and test sets must both contain violations and non-violations.")
    X_train, y_train = train[MODEL_FEATURES], train[TARGET].to_numpy()
    X_test, y_test = test[MODEL_FEATURES], test[TARGET].to_numpy()
    log.info("Train: %d shipments (%s -> %s) | Test: %d shipments (%s -> %s)",
             len(train), train["planned_dispatch"].min().date(), train["planned_dispatch"].max().date(),
             len(test), test["planned_dispatch"].min().date(), test["planned_dispatch"].max().date())

    # --- fit -------------------------------------------------------------------------
    model = make_xgboost(MODEL_FEATURES).fit(X_train, y_train)
    baseline = make_logistic_regression().fit(X_train, y_train)
    no_weather_features = [f for f in MODEL_FEATURES if f not in WEATHER_FEATURES]
    no_weather = make_xgboost(no_weather_features).fit(X_train[no_weather_features], y_train)

    p_xgb = model.predict_proba(X_test)[:, 1]
    p_lr = baseline.predict_proba(X_test)[:, 1]
    p_no_weather = no_weather.predict_proba(X_test[no_weather_features])[:, 1]
    prevalence = float(y_train.mean())

    importance = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1
    )

    metrics = {
        "note": "Trained and tested on SYNTHETIC data. Scores show how well the model recovers the "
                "simulator's rules, not real-world performance.",
        "data": {
            "n_train": int(len(train)), "n_test": int(len(test)),
            "train_period": [str(train["planned_dispatch"].min()), str(train["planned_dispatch"].max())],
            "test_period": [str(test["planned_dispatch"].min()), str(test["planned_dispatch"].max())],
            "violation_rate_train": prevalence, "violation_rate_test": float(y_test.mean()),
        },
        "xgboost": {
            **score(y_test, p_xgb),
            "roc_auc_ci95_bootstrap": bootstrap_roc_auc_ci(y_test, p_xgb),
            "at_high_risk_threshold": at_threshold(y_test, p_xgb, HIGH_RISK_THRESHOLD),
            "at_medium_risk_threshold": at_threshold(y_test, p_xgb, MEDIUM_RISK_THRESHOLD),
        },
        "logistic_regression": score(y_test, p_lr),
        "prevalence_baseline": score(y_test, np.full(len(y_test), prevalence)),
        "risk_levels": risk_level_table(y_test, p_xgb),
        "weather_ablation": {
            "roc_auc_with_weather": float(roc_auc_score(y_test, p_xgb)),
            "roc_auc_without_weather": float(roc_auc_score(y_test, p_no_weather)),
        },
        "permutation_importance_roc_auc": {
            feature: {"mean": float(m), "std": float(s)}
            for feature, m, s in zip(MODEL_FEATURES, importance.importances_mean, importance.importances_std)
        },
        "thresholds": {"medium": MEDIUM_RISK_THRESHOLD, "high": HIGH_RISK_THRESHOLD},
    }

    # --- save report files -------------------------------------------------------------
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_evaluation(y_test, p_xgb, p_lr, FIGURES_DIR / "model_evaluation.png")

    # --- save the model (the same one that was evaluated) -------------------------------
    route_cols = ["route_id", "origin_hub_id", "destination_hub_id",
                  "distance_km", "expected_duration_hours", "sla_max_hours"]
    artifact = {
        "model": model,
        "features": MODEL_FEATURES,
        "routes": df[route_cols].drop_duplicates().sort_values("route_id").to_dict("records"),
        "carriers": sorted(df["carrier_name"].unique()),
        "training_ranges": {c: [float(train[c].min()), float(train[c].max())] for c in WEATHER_FEATURES},
        "library_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    # --- console summary -----------------------------------------------------------------
    x, lr, hi = metrics["xgboost"], metrics["logistic_regression"], metrics["xgboost"]["at_high_risk_threshold"]
    lo = x["roc_auc_ci95_bootstrap"]
    log.info("Test violation rate: %.1f%% | prevalence-only PR-AUC: %.3f",
             100 * y_test.mean(), metrics["prevalence_baseline"]["pr_auc"])
    log.info("XGBoost            ROC-AUC %.3f (95%% CI %.3f-%.3f) | PR-AUC %.3f | Brier %.3f",
             x["roc_auc"], lo[0], lo[1], x["pr_auc"], x["brier"])
    log.info("Logistic regr.     ROC-AUC %.3f | PR-AUC %.3f | Brier %.3f", lr["roc_auc"], lr["pr_auc"], lr["brier"])
    log.info("At HIGH (>=%.2f)   precision %.2f | recall %.2f | F1 %.2f",
             HIGH_RISK_THRESHOLD, hi["precision"], hi["recall"], hi["f1"])
    log.info("Without weather    ROC-AUC %.3f", metrics["weather_ablation"]["roc_auc_without_weather"])
    log.info("Saved model to %s", MODEL_PATH)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
