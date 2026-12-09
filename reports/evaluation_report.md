# Evaluation report (SYNTHETIC DATA)

> **All numbers below come from deterministic SYNTHETIC data.** They validate the pipeline, not real-world accuracy.

## Task and data

- Task: unseen-property monthly revenue estimate. One record = one property in one calendar month; the prediction is made on the first day of the month (`period_start`) from listing attributes known then.
- Target: `observed_revenue`, realized revenue for that property-month, currency **USD**, period **month**.
- Source: synthetic (`data/synthetic_train.jsonl`); seed 42.
- Excluded from model inputs: IDs, dates (only calendar month is used), target-derived fields (`nights_booked`, `occupancy_rate`) and post-date fields (`review_count_end_of_period`).

| Split | Records | Properties |
|---|---:|---:|
| all | 2415 | 300 |
| train | 1939 | 240 |
| test | 476 | 60 |

CV folds (GroupKFold on property ID, inside the training split):

| Fold | Train records / properties | Validation records / properties |
|---:|---:|---:|
| 1 | 1551 / 192 | 388 / 48 |
| 2 | 1551 / 192 | 388 / 48 |
| 3 | 1551 / 192 | 388 / 48 |
| 4 | 1551 / 192 | 388 / 48 |
| 5 | 1552 / 192 | 387 / 48 |

## Cross-validation (training split only)

MAE is mean of per-fold MAEs (positive error magnitude, in USD). The baseline is re-fit on each training fold and scored on the same validation folds as the learned models.

| Estimator | CV MAE | Per-fold MAE | Best params |
|---|---:|---|---|
| DummyRegressor(median) | 1,793.98 | 1,792, 1,608, 1,741, 1,853, 1,976 | `{"strategy": "median"}` |
| Ridge | 1,156.50 | 1,147, 1,165, 1,073, 1,230, 1,167 | `{"alpha": 0.1}` |
| RandomForestRegressor | 1,105.64 | 885, 1,179, 983, 1,142, 1,339 | `{"max_depth": null, "min_samples_leaf": 1}` |

Selected (lowest CV MAE among learned models): **RandomForestRegressor**, refit on the full training split.

## Held-out results

| Estimator | Held-out MAE |
|---|---:|
| DummyRegressor(median) | 2,040.64 USD |
| RandomForestRegressor | 1,223.87 USD |

- Signed MAE reduction (baseline − model): **+816.77 USD**
- Percentage improvement: **+40.03%**
- Held-out records: 476; properties: 60.

Both rows are scored on the identical held-out records. A negative reduction would mean the baseline won; it is reported as-is.

**Weighting:** each *record* (property-month) has equal weight in every MAE here; properties with more months contribute more. Properties are not equally weighted.

**In plain words:** On properties it had never seen, the RandomForestRegressor estimate of one property's monthly revenue was off by 1,223.87 USD on average, versus 2,040.64 USD for always guessing the training median (synthetic data, so this says nothing about real rental income).

## Held-out MAE by property type

| Property type | Records | Properties | Baseline MAE | Model MAE |
|---|---:|---:|---:|---:|
| Apartment | 118 | 14 | 1,734.85 | 623.99 |
| House | 102 | 11 | 2,060.39 | 1,839.64 |
| Condo | 87 | 12 | 2,688.43 | 1,298.99 |
| Cabin | 55 | 7 | 1,243.00 | 900.06 |
| Loft | 46 | 5 | 1,909.07 | 1,559.05 |
| Studio | 28 | 5 | 2,442.91 | 342.48 |
| Villa | 23 | 3 | 2,927.67 | 2,711.52 |
| (missing) | 12 | 2 | 1,227.26 | 576.45 |
| Treehouse | 5 | 1 | 3,186.41 | 1,637.11 |

Small segments (few records/properties) are noisy; do not over-read them.
