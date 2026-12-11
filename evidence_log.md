# Evidence log (expected -> actual -> source -> conclusion)

1. Reproducibility: expected identical data on re-run -> sha256 identical (c800bf69...6ac6546) -> `python generate_data.py` (prints hash twice), `outputs/data_hash.txt` -> generator is deterministic. Does NOT establish identity with the CareerSwami starter-kit CSV (see report section 9).
2. Baseline bar: expected naive forecasts to be hard to beat -> A=23.81, B=12.33, C=9.60 -> `outputs/results.json` -> best naive bar is C (9.60).
3. Model vs bar: expected safe-feature model to beat C -> Ridge 7.31 < 9.60 -> `figures/04_mae_comparison.png` -> beat by ~24% on this validation block. Does NOT establish it generalises to test or to real data.
4. Leakage: expected same-day features to look excellent -> 3.67 -> `results.json` key LEAKY_same_day_features_MAE -> good score, unusable model.
5. Noise floor: expected ~4.0 (U(-8,8) has mean absolute value 4) -> oracle using the true formula scores 3.58 on validation (30 days, sampling noise) -> consistent with theory.
6. Shuffle test: expected shuffling to flatter a linear model -> sequential 7.45 vs shuffled 7.86 (mean of 20 seeds) -> NO inflation observed here. Honest conclusion: shuffling is invalid on principle; this particular check did not show it flattering this simple model.
