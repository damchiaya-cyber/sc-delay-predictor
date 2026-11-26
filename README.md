# 📦 SC Delay Predictor

![SC Delay Predictor](assets/sc-delay-predictor-banner.png)

**An end-to-end machine learning project for predicting SLA violations in German FMCG logistics.**

SC Delay Predictor estimates the risk of a shipment missing its delivery deadline using information available at dispatch time, including route, carrier, planned departure, and weather conditions.

The project combines SQL, Python, data processing, machine learning, model evaluation, and an interactive Streamlit dashboard.

> **Important — Synthetic Data**
>
> Shipment records are simulated, not real logistics data. Weather observations come from an Open-Meteo snapshot. The model learns patterns created by the simulator, so its evaluation scores do not represent real-world predictive performance.

---

## Dashboard Preview

The Streamlit application provides shipment risk predictions, data exploration, and model evaluation.

### 1. Delay Risk Prediction

![Delay Risk Prediction](assets/sc-delayrisk-2.png)

### 2. Data Explorer

![Data Explorer](assets/sc-data-explorer-3.png)

### 3. Model Evaluation & Limitations

![Model Evaluation and Limitations](assets/sc-model-limitation-4.png)

---

## Project Workflow

![Project Workflow](assets/sc-delay-predictor-workflow.png)

1. **Data generation:** Creates simulated shipments and stores logistics data in SQLite.
2. **Data processing:** Cleans data and builds model features.
3. **Exploratory analysis:** Examines SLA violations and operational patterns.
4. **Model training:** Trains and evaluates classification models.
5. **Prediction:** Estimates shipment delay risk.
6. **Dashboard:** Presents predictions and analytical results.

---

## Tech Stack

- **Programming:** Python, Pandas, NumPy
- **Database:** SQLite, SQL
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Plotly
- **Application:** Streamlit
- **Testing:** Pytest
- **Weather data:** Open-Meteo API

---

## Getting Started

### Requirements

- Python 3.10+
- Git

Successfully run and tested with Python 3.13.3.

### Installation

```bash
git clone https://github.com/damchiaya-cyber/sc-delay-predictor.git
cd sc-delay-predictor

py -m venv .venv
source .venv/Scripts/activate

py -m pip install -r requirements.txt
```

### Run the pipeline

```bash
py run_pipeline.py
```

This generates the database, simulated shipments, processed features, analysis figures, trained model, and evaluation reports.

### Launch the dashboard

```bash
py -m streamlit run app.py
```

### Run tests

```bash
py -m pytest -q
```

**Latest verified result: 17 tests passed.**

The pipeline can be safely rerun. It rebuilds the database and overwrites generated outputs rather than appending duplicate shipments.

---

## Prediction & Risk Classification

The target variable is `is_sla_violated`, indicating whether a shipment exceeded its delivery deadline.

The model uses information available at planning time:

- Carrier and route distance
- Expected travel duration and SLA buffer
- Planned dispatch hour and weekday
- Rainfall and wind speed at the origin

Actual arrival times and `delay_minutes` are not used as prediction features.

Predicted probabilities are grouped into three risk levels:

| Risk Level | Probability |
|---|---:|
| LOW | Below 25% |
| MEDIUM | 25% to below 50% |
| HIGH | 50% or above |

A shipment is classified as a predicted delay (`delay_prediction = 1`) only when its risk level is HIGH.

---

## Model Performance

The dataset contains **5,000 simulated shipments**, evaluated using a chronological split:

- **Training:** First 4,000 shipments
- **Testing:** Most recent 1,000 shipments
- **Test-set SLA violation rate:** 17.2%

### Model Comparison

| Model | ROC-AUC | PR-AUC | Brier Score |
|---|---:|---:|---:|
| XGBoost | 0.906 | 0.679 | 0.082 |
| Logistic Regression | 0.899 | 0.686 | 0.081 |
| Prevalence baseline | 0.500 | 0.172 | 0.145 |

XGBoost achieved a ROC-AUC of **0.906** (95% CI: 0.881–0.933). Logistic Regression performed similarly, with slightly better PR-AUC and Brier Score.

### Risk-Level Evaluation

| Risk | Shipments | Observed Violation Rate | Mean Predicted Probability |
|---|---:|---:|---:|
| LOW | 762 | 4.5% | 6.5% |
| MEDIUM | 74 | 36.5% | 39.8% |
| HIGH | 164 | 67.7% | 63.9% |

These results describe the simulated dataset, not real logistics performance.

---

## Key Findings

- **Dispatch time:** Rush-hour dispatches have a noticeable impact on simulated travel duration.
- **Carrier differences:** Carrier-specific effects are smaller than dispatch-time effects.
- **Weather:** Adding weather features barely changed ROC-AUC (0.906 with weather versus 0.905 without).
- **Weekend patterns:** The test period includes weekends, contributing to a lower violation rate than the training period.

These findings reflect the simulation assumptions, not measured real-world behavior.

---

## Limitations & Future Improvements

- **Synthetic data:** No validation on real shipment records.
- **Limited coverage:** Four routes, five carriers, and 15 days of observations.
- **Weather:** Historical observations at the origin rather than forecasts along the full route.
- **Seasonality:** Limited representation of snow, ice, storms, and seasonal changes.
- **Simulation assumptions:** Travel speeds and delay factors are illustrative.

Future improvements include real logistics data, route-wide weather forecasts, more routes and carriers, additional operational features, and ongoing model monitoring.

---

## Project Structure

```text
sc-delay-predictor/
├── app.py
├── run_pipeline.py
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── sql/
│   ├── schema.sql
│   └── seed.sql
├── src/
│   ├── common.py
│   ├── extract_weather.py
│   ├── generate_data.py
│   ├── process_data.py
│   ├── explore_data.py
│   ├── train_model.py
│   └── predict.py
├── data/
│   └── raw/
│       └── weather_observations.csv
├── reports/
│   ├── metrics.json
│   └── figures/
├── tests/
│   └── test_pipeline.py
└── assets/
    ├── sc-delay-predictor-banner.png
    ├── sc-delay-predictor-workflow.png
    ├── sc-delayrisk-2.png
    ├── sc-data-explorer-3.png
    └── sc-model-limitation-4.png
```

Generated database files, processed datasets, and trained models are excluded from Git and recreated by the pipeline.

---

## Skills Demonstrated

- End-to-end data pipeline development
- SQL and database management
- Data cleaning and feature engineering
- Exploratory data analysis
- Machine learning and model evaluation
- Interactive dashboard development
- Automated testing

---

## Author

**Aya Addamchi**  
Computer Science & Artificial Intelligence Student

Interested in Data Science, Machine Learning, and Business Intelligence.

[GitHub – damchiaya-cyber](https://github.com/damchiaya-cyber)

*Building intelligent solutions for real-world decisions.*