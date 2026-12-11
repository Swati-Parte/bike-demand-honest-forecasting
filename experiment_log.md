# Experiment log (all scores are MAE on VALIDATION, days 121-150; test never touched)

| # | Change | Features | Val MAE | Kept? | Note |
|---|--------|----------|---------|-------|------|
| 1 | Baseline A: training mean | none | 23.81 | bar | Fails: validation is colder, demand level fell 78 -> 55 |
| 2 | Baseline B: yesterday's demand | lag1 | 12.33 | bar | Noisy: inherits yesterday's noise AND rain luck |
| 3 | Baseline C: same weekday last week | lag7 | 9.60 | **best baseline** | Hardest naive bar to beat |
| 4 | Weekday means from train | is_weekday | 23.93 | no | Weekday effect is small next to the level shift |
| 5 | Linear regression, scaler fit on train | 6 safe features | 7.35 | yes | Beats best baseline by 2.25 |
| 6 | Ridge alpha=10 | 6 safe features | 7.31 | **final** | Only 0.04 better than #5: indistinguishable |
| 7 | Gradient boosting, depth 2 | 6 safe features | 10.34 | no | Trees cannot extrapolate to a level not seen in training |
| 8 | (NOT A RESULT) same-day temp+rain+weekday | leaky | 3.67 | never reported as a model | Demonstrates the leak / ceiling |
