# Project 1 — Bike-rental demand, honest forecasting

**Open first:** `REPORT.md` (everything, with figures).

| Deliverable | File |
|---|---|
| Brief + data dictionary + EDA + split + baselines + findings | `REPORT.md` |
| Seeded generator (runs twice, asserts identical, prints SHA-256) | `generate_data.py` |
| Analysis: EDA, split diagram, baselines, models (validation only) | `analysis.py` |
| Data dictionary | `data_dictionary.csv` |
| Experiment log / evidence log | `experiment_log.md`, `evidence_log.md` |
| Data | `data/bike_demand.csv` |
| Figures | `figures/01..04_*.png` |
| All numbers | `outputs/results.json` |

## Reproduce
```
pip install pandas numpy scikit-learn matplotlib
python generate_data.py   # prints identical hash twice
python analysis.py        # writes figures/ and outputs/results.json
```
The test set (days 151–180) is never used.
