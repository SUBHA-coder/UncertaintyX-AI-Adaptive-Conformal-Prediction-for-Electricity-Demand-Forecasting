
# UncertaintyX AI

## Adaptive Conformal Prediction for Electricity Demand Forecasting

### Abstract

This project investigates uncertainty quantification for
hourly electricity-demand forecasting using fixed split
conformal prediction and adaptive conformal prediction.

A Random Forest regression model was trained using
historical electricity-demand data from the PJM East region.

Fixed conformal prediction achieved 85.24% empirical
coverage on the test period against a 90% target.

Adaptive conformal prediction achieved 89.98% empirical
coverage through sequential interval updates.

The adaptive approach improved coverage by approximately
4.74 percentage points, while increasing average interval
width by approximately 20.9%.

These findings demonstrate the coverage-width tradeoff
in uncertainty-aware time-series forecasting.

### 1. Problem Statement

Traditional regression models generate point predictions
without directly quantifying prediction uncertainty.

For applications such as electricity-demand forecasting,
reliable prediction intervals can support better
operational decision-making.

This project investigates whether adaptive conformal
prediction improves empirical interval coverage compared
with fixed conformal prediction.

### 2. Dataset

Dataset: PJM Hourly Energy Consumption

Region: PJM East

Target: PJME_MW

Historical period: 2002–2018

Original observations: 145,366

Unique observations: 145,362

Missing hourly timestamps: 30

Missing timestamps were interpolated for feature
continuity. Interpolated target observations were
excluded from model training and evaluation.

### 3. Methodology

#### Feature Engineering

Features included:

- Hour and weekday
- Month and day of year
- Cyclical sine/cosine features
- Historical demand lags
- Rolling means
- Rolling standard deviations

Chronological data splitting was used to reduce
the risk of temporal leakage.

#### Baseline Models

Three regression models were evaluated:

1. Linear Regression
2. Random Forest
3. XGBoost

Random Forest achieved the lowest validation MAE
and was selected for uncertainty experiments.

#### Fixed Conformal Prediction

Calibration residuals were calculated as:

s_i = |y_i - y_hat_i|

A conformal quantile was estimated from the
calibration residuals.

Prediction intervals were constructed as:

[y_hat - q, y_hat + q]

#### Adaptive Conformal Prediction

The adaptive miscoverage level was updated using:

alpha_(t+1) = alpha_t + gamma * (alpha - error_t)

Parameters:

Target miscoverage: 0.10

Learning rate: 0.01

Rolling calibration window: 1000 observations

The algorithm sequentially updated its intervals
after observing each actual electricity-demand value.

### 4. Experimental Results

#### Validation Results

| Metric        |      Fixed |   Adaptive |
| ------------- | ---------: | ---------: |
| Coverage      |     87.71% |     90.03% |
| Average width | 1110.40 MW | 1237.40 MW |

#### Test Results

| Metric        |      Fixed |   Adaptive |
| ------------- | ---------: | ---------: |
| Coverage      |     85.24% |     89.98% |
| Average width | 1110.40 MW | 1342.80 MW |
| MAE           |  294.34 MW |  294.34 MW |

Adaptive conformal prediction improved empirical
test coverage by approximately 4.74 percentage
points.

However, interval width increased by approximately
20.9%.

### 5. Distribution Shift Analysis

A two-sample Kolmogorov-Smirnov test compared
absolute prediction errors across two halves
of the validation period.

KS statistic: 0.0184

KS p-value: 0.166161

Wasserstein distance: 11.1 MW

The test did not detect a statistically significant
difference at the 5% level.

However, the standard KS test assumes independent
observations, which is not fully appropriate for
temporally dependent prediction errors.

These findings are exploratory.

### 6. Research Findings

1. Fixed conformal prediction experienced undercoverage.
2. Adaptive conformal prediction achieved coverage
   closer to the target.
3. Adaptive intervals were wider on average.
4. Point prediction accuracy remained unchanged.
5. Coverage varied across time periods.

### 7. Limitations

- Electricity-demand observations are temporally dependent.
- Classical split conformal guarantees do not automatically
  apply under arbitrary distribution shifts.
- The adaptive method assumes sequential observation
  of actual outcomes.
- Interpolated values may influence historical features.
- Adaptive hyperparameters were not extensively optimized.
- Test results were inspected during development, so the
  final test analysis is retrospective rather than a
  completely untouched holdout evaluation.
- Results from one regional dataset may not generalize
  to other electricity systems.

### 8. Future Research

Potential extensions include:

- Conformalized quantile regression
- Adaptive learning-rate optimization
- Conditional coverage analysis
- Change-point detection
- Evaluation across multiple electricity regions
- Statistical testing with time-series-aware methods

### 9. Conclusion

Adaptive conformal prediction improved empirical
prediction interval coverage compared with fixed
conformal prediction on the evaluated electricity
demand time series.

The improvement came at the cost of wider intervals.

The project demonstrates the practical importance
of uncertainty quantification, adaptive calibration,
and careful evaluation in applied machine learning.
