
# UncertaintyX AI

### Research-Driven Uncertainty-Aware Machine Learning

UncertaintyX AI is an applied machine learning research
project that investigates reliable prediction intervals
for hourly electricity-demand forecasting.

The system combines traditional regression models,
conformal prediction, adaptive uncertainty calibration,
statistical analysis, MLflow experiment tracking,
and an interactive Streamlit dashboard.

## Research Objective

Can adaptive conformal prediction improve prediction
interval coverage compared with fixed conformal
prediction in time-series forecasting?

## Key Results

| Metric                 |      Fixed |   Adaptive |
| ---------------------- | ---------: | ---------: |
| Target Coverage        |        90% |        90% |
| Test Coverage          |     85.24% |     89.98% |
| Average Interval Width | 1110.40 MW | 1342.80 MW |
| MAE                    |  294.34 MW |  294.34 MW |

Adaptive conformal prediction improved empirical
test coverage by approximately 4.74 percentage
points while increasing interval width by 20.9%.

## Technology Stack

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- XGBoost
- Statsmodels
- MLflow
- Streamlit
- Plotly
- Matplotlib

## Dataset

PJM Hourly Energy Consumption

Region: PJM East

Target: PJME_MW

Source:
https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption

## Methodology

1. Data ingestion and validation
2. Time-series preprocessing
3. Mathematical feature engineering
4. Baseline regression model training
5. Fixed conformal prediction
6. Adaptive conformal prediction
7. Distribution-shift analysis
8. MLflow experiment tracking
9. Interactive research dashboard
10. Final retrospective evaluation

## Project Structure

UncertaintyX-AI/
    data/
    src/
    experiments/
    models/
    notebooks/
    reports/
    tests/
    app.py
    requirements.txt
    README.md

## Installation

Create a Python 3.12 virtual environment:

    py -3.12 -m venv .venv

Activate:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Download PJME_hourly.csv from Kaggle and place it
inside data/raw/.

## Run the Project

Preprocessing:

    python -m src.preprocessing

Feature engineering:

    python -m src.feature_engineering

Train baseline models:

    python -m src.train

Fixed conformal prediction:

    python -m src.conformal

Adaptive conformal prediction:

    python -m src.adaptive_conformal

Research comparison:

    python -m experiments.compare_conformal

Distribution-shift analysis:

    python -m experiments.distribution_shift

Final evaluation:

    python -m experiments.final_evaluation

MLflow tracking:

    python -m experiments.mlflow_tracking

Launch MLflow:

    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

Launch Streamlit:

    python -m streamlit run app.py

## Research Limitations

Results are specific to the evaluated dataset and
experimental setup.

Adaptive prediction intervals are updated sequentially
using observed outcomes.

Classical conformal coverage guarantees do not
automatically apply to temporally dependent data.

The test evaluation is retrospective because test
results were inspected during development.

## Research Report

See reports/RESEARCH_REPORT.md for methodology,
mathematical foundations, experiments, results,
limitations, and future research directions.
