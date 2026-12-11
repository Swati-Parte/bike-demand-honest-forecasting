# Project 1 — Predict bike-rental demand without fooling yourself

**Author:** _your name here_  |  **Track:** Data Science & Machine Learning
**All data is synthetic. No real-world forecasting claim is made anywhere in this report.**

---

## 1. Brief — question, user, decision

- **Question:** Given only what is known before a day begins, how many bikes will be rented that day?
- **User:** A (fictional) bike-share operations manager.
- **Decision it informs:** how many bikes to rebalance to stations each morning.
- **Cost of error:** under-forecasting leaves riders without bikes; over-forecasting wastes truck trips. Mean absolute error (MAE, in bikes/day) is used because it is in the same units as the decision and is not dominated by outliers.

## 2. Generation (reproducible)

`generate_data.py`, seed **42**, 180 days, one `random.Random(42)` stream.

**Generation order (recorded, fixed):** for each day 1..180, three draws in this order: (1) temperature noise `uniform(-2,2)`, (2) rain `random() < 0.25`, (3) demand noise `uniform(-8,8)`.

Rule: `temp = 15 + 10·sin(day/28) + noise`; `demand = max(0, round(40 + 2·temp − 18·rain + 10·(weekday<5) + noise))`, `weekday = day mod 7`.

**Reproducibility check:** the script generates the data twice, asserts the two frames are equal, and writes a SHA-256 of the CSV. Re-running gives the same hash both times:
`c800bf69d1a63319faa77e9ba3d0d5b02f537e44ebee1d8d9c380260f9ac6546`

## 3. Data dictionary — including *when* each value is known

| Column | Meaning | Known when | Available at prediction time? |
|---|---|---|---|
| day | day index 1–180 | calendar | yes (used only for splitting) |
| weekday / is_weekday | day mod 7 / 1 if <5 | calendar | **yes** |
| temp | mean temperature °C | end of the day | **NO (same day)** — only yesterday's is usable |
| rain | 1 if rained | end of the day | **NO (same day)** — only yesterday's is usable |
| demand | rentals (target) | end of the day | **NO (same day)** — history up to yesterday only |

**Decision (written down, as required):** same-day `temp` and `rain` are marked *not available*. They are in the file because they generated demand, but at 6 a.m. the operator does not have them. A weather forecast could be a legitimate input in real life, but the brief supplies none, so I do not invent one. Allowed features are: `is_weekday` (calendar) and lagged values `lag1`, `lag7`, `roll7`, `rain_lag1`, `temp_lag1`. Full table: `data_dictionary.csv`.

## 4. Exploratory analysis (training days 1–120 only)

![EDA](figures/01_eda.png)

| Finding (train) | Value | Expected from the rule |
|---|---|---|
| Mean demand | 78.4 (sd 15.0, range 39–105) | – |
| Weekday vs weekend | 80.4 vs 73.4 (+7.1) | +10 |
| Dry vs rain | 83.1 vs 68.2 (−14.9) | −18 |
| Temp–demand correlation | 0.73 | strong positive |
| Share of rainy days | 31.7% | 25% |

The effects point the right way but are not exactly the coded values (+10, −18): with only 120 days and ±8 noise (and rain/temperature overlapping), estimates wobble. Rain days are also over-represented (31.7% vs 25%), which is plain sampling variation.

**The most important thing the exploration revealed — a level shift.**
Temperature follows `sin(day/28)`, which turns negative after day ≈ 88. Mean demand falls from 78.4 (train) to **54.6** (validation); mean temperature from 18.4 °C to 5.6 °C. The data is *non-stationary*, and a model fitted to training must cope with a regime it barely saw.

## 5. Split

![Split](figures/02_split_diagram.png)

| Set | Days | Use |
|---|---|---|
| Train | 1–120 | fit parameters, fit scalers |
| Validation | 121–150 | compare models; report MAE here |
| Test | 151–180 | **locked** — never loaded, scored or looked at in this work |

Sequential, never shuffled. Scalers are fitted inside a scikit-learn `Pipeline` on training rows only. The analysis script drops all rows beyond day 150 before computing any lag feature, so the test period cannot leak in by construction.

## 6. Baselines — the bar (validation MAE, days 121–150)

| Baseline | Rule | MAE |
|---|---|---|
| A | training mean for every day | **23.81** |
| B | yesterday's demand | **12.33** |
| C (extra) | same weekday last week | **9.60** |

A fails because of the level shift (§4). B is far better because it tracks the current level, but it copies yesterday's noise *and* yesterday's rain luck. C averages out the weekday difference and is the hardest naive bar. **Every model below is judged against 9.60, not against the easy 23.81.**

## 7. A model that respects the rules

Features: `is_weekday, lag1, lag7, roll7, rain_lag1, temp_lag1`. Trained on days 8–120 (first rows lack lags).

![Validation](figures/03_validation.png)
![MAE comparison](figures/04_mae_comparison.png)

| Model | Val MAE | vs best baseline (9.60) |
|---|---|---|
| Weekday means | 23.93 | worse than the naive bars |
| Linear regression (scaled) | 7.35 | −2.25 |
| **Ridge α=10 (scaled)** | **7.31** | **−2.29 (≈24% lower)** |
| Gradient boosting (depth 2) | 10.34 | worse than C |

Linear and Ridge differ by 0.04 on 30 days, so I treat them as the same. Boosted trees do worse because they cannot predict outside the demand range seen in training, and validation demand (≈55) is lower than most of training (≈78).

## 8. What the leaky versions teach (not results)

| Experiment | MAE | Verdict |
|---|---|---|
| Same-day temp + rain + weekday | 3.67 | superb and **unusable** — needs information from the future |
| True formula with same-day inputs (oracle) | 3.58 | what "knowing the weather" would buy |
| Theoretical noise floor | **4.00** | uniform(−8, 8) has mean absolute value 8/2 = 4 |

- **Noise floor:** no model can reliably go below ≈ 4 bikes/day, because the ±8 term is unpredictable by construction. The oracle's 3.58 sits slightly under 4.0 only through luck in a 30-day sample.
- **Where the honest model sits:** 7.31 versus a floor of 4.0. The ≈3.3 gap is the price of not knowing today's rain and temperature. It is a consequence of the information rule, not a modelling failure.
- **Shuffle check (honest null result):** on days 8–150 with the safe features, a sequential 80/20 split gave MAE 7.45; a random 80/20 split (mean of 20 seeds) gave 7.86. Shuffling did **not** flatter this simple linear model here. Shuffling is still invalid in principle — a flexible model or a feature that encodes neighbouring days would exploit it — but this dataset did not demonstrate the inflation, and I do not claim it did.

## 9. What these numbers do *not* establish

- **Test performance is unknown.** Only validation (30 days) was used; test is locked for the final evaluation. A 30-day block is small; a different block (e.g. spring, warming trend) could rank models differently.
- **Model selection was done on validation**, so 7.31 is slightly optimistic as a forecast of the test score.
- **Not a real-world claim.** The data comes from a formula I know. A model that works here says nothing about real bike demand, real weather forecasts or real seasonality.
- **Gap-to-floor reasoning relies on the generator.** The 4.0 floor is exact only for this synthetic noise; real data has no known floor.
- **Dataset identity:** I wrote my own generator from the rule in the brief. The way the "next seeded random" values are consumed (order above) is my choice; the CareerSwami starter kit's `generate_data.py` / `bike_demand.csv` may use a different random stream and so give different numbers. Swapping in the starter-kit CSV only requires replacing `data/bike_demand.csv`; the conclusions about method should hold but the exact MAEs would change.
- **Rule-following, not tuned:** no hyper-parameter search was run; Ridge α=10 and the boosting settings were chosen once, not optimised.

## 10. Judgement calls (written down)

1. Same-day temp/rain treated as unavailable (§3).
2. `day` not used as a feature: with a sinusoidal driver a linear trend in `day` cannot extrapolate.
3. Added baseline C beyond the two required; reported all three.
4. Noise floor taken analytically from the generator, not estimated from data.
5. Test set never read into any computation.

## 11. Optional stretch (labelled)

Noise-floor estimate: **4.0 MAE** (theory) vs 3.58 (oracle, validation). The best naive baseline (9.60) is 5.6 above the floor; the honest model (7.31) is 3.3 above it. A rolling-origin scheme was not done.

## 12. Disclosure

AI assistance (Claude) was used to write the code and draft this report. All numbers above were produced by running the included scripts (`generate_data.py`, `analysis.py`); the reader should re-run them. Understand and check each section before submitting it as your own, and put your name in the header.
