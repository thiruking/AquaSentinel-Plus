# AquaSentinel+ evaluation summary

Generated 2026-12-03T18:21:00+00:00 from `evaluate.py` (Python 3.10.11, seed(s) [42, 43, 44]).

Dataset source: `synthetic`, 5400 rows, train 4320 / test 1080.

## Class distribution

| class | rows | share % |
|---|---:|---:|
| Critical | 281 | 5.2 |
| Moderate | 1042 | 19.3 |
| Safe | 4077 | 75.5 |

## Models (mean ± std over seeds)

Selected by stratified 5-fold CV macro-F1 on the training split only; the scaler is refit inside every fold.

| model | accuracy | macro F1 | weighted F1 |
|---|---:|---:|---:|
| Random Forest | 82.47 ± 0.88 | 53.24 ± 0.97 | 80.7 ± 0.78 |
| XGBoost | 83.49 ± 0.29 | 57.56 ± 0.62 | 82.62 ± 0.13 |
| SVM | 81.94 ± 0.35 | 59.0 ± 1.06 | 82.8 ± 0.4 |
| KNN | 83.64 ± 0.43 | 51.02 ± 0.75 | 80.23 ± 0.68 |
| Decision Tree | 76.39 ± 3.11 | 52.58 ± 0.72 | 77.75 ± 1.74 |

## Selected model at seed 42: XGBoost

`XGBoost` is what cross-validation picked at seed 42 — the model the API serves for that seed. Ranked by mean macro-F1 across seeds, the strongest model is **SVM** (59.0 ± 1.06).

| class | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| Critical | 17.39 | 7.14 | 10.13 | 56 |
| Moderate | 67.26 | 72.12 | 69.61 | 208 |
| Safe | 90.17 | 92.16 | 91.15 | 816 |

Confusion matrix, rows = actual, columns = predicted, order ['Critical', 'Moderate', 'Safe']:

```
[4, 17, 35]
[11, 150, 47]
[8, 56, 752]
```

## Label-noise ceiling

Label noise: 0.06. Generous bound on any class: **94.0%**. A perfect model is capped by how many rows of a class still carry the true label after random flipping. per_class_max_recall_pct is computed from the noise-free class counts for the same seed, so it is exact for this generator; spurious_label_share_pct is the share of each label that the flip created.

| class | max reachable recall % | share of the label created by flipping % |
|---|---:|---:|
| Safe | 99.42 | 0.0 |
| Moderate | 86.42 | 8.06 |
| Critical | 43.49 | 53.74 |


## What these numbers do not prove

The labels are derived from the same species ranges used to build the features, so the classifiers largely relearn the Pollution Index rule plus noise. This is internal consistency, not field validation: no real pond dataset was used (source: `synthetic`).
