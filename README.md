# bike-demand-honest-forecasting
# Bike-Rental Demand Forecasting, Without Fooling Yourself

A two-week data science project on a synthetic dataset (180 days, seed 42)
where the true generating rule is known. The goal is not a fancy model but
an honest method: split in time order, use only information available
before the day starts, and always beat a naive baseline.

## What this project shows
- **Reproducible data:** seeded generator, run twice with a SHA-256 check
  that the output is identical.
- **Sequential split:** train days 1-120, validation 121-150, test 151-180
  (locked and never used).
- **No leakage:** same-day temperature and rain are excluded; only the
  weekday calendar and lagged values (lag1, lag7, 7-day mean, yesterday's
  weather) are used. Scalers are fitted on training data only.
- **Baselines first:** training mean, yesterday's demand, same weekday last
  week.
- **Noise floor:** the generator's uniform(-8, 8) noise puts a floor of
  4.0 MAE on any model.

## Results (validation MAE, days 121-150)
| Forecast | MAE |
|---|---|
| Training mean | 23.81 |
| Yesterday's demand | 12.33 |
| Same weekday last week (best baseline) | 9.60 |
| **Ridge, leakage-safe features** | **7.31** |
| Gradient boosting | 10.34 |
| Same-day weather model (leaky, unusable) | 3.67 |
| Theoretical noise floor | 4.00 |

## Key findings
- Demand drops from about 78 to about 55 between training and validation
  (the temperature curve turns cold), so the training mean fails badly and
  tree models cannot extrapolate.
- The model's gap to the noise floor is the price of not knowing today's
  weather, not a modelling flaw.
- Shuffling the split did not visibly inflate a simple linear model here.
  It is still invalid in principle, and I report that null result as is.

## Limitations
Validation covers only 30 days. The test set is unscored. The data is
synthetic, so no real-world forecasting claim is made.

## Run it
pip install pandas numpy scikit-learn matplotlib
python generate_data.py
python analysis.py

See REPORT.md for the full write-up, data dictionary and evidence log.
