# AquaSentinel+ evaluation summary

Generated 2026-12-13T12:22:29+00:00 from `evaluate.py` (Python 3.10.11, seed(s) [42, 43, 44]).

Dataset source: `real`, 4300 rows, train 3440 / test 860.

## Class distribution

| class | rows | share % |
|---|---:|---:|
| Critical | 360 | 8.37 |
| Moderate | 1272 | 29.58 |
| Safe | 2668 | 62.05 |

## Models (mean ± std over seeds)

Selected by stratified 5-fold CV macro-F1 on the training split only; the scaler is refit inside every fold.

| model | accuracy | macro F1 | weighted F1 |
|---|---:|---:|---:|
| Random Forest | 92.37 ± 1.03 | 92.46 ± 1.21 | 92.39 ± 1.03 |
| XGBoost | 97.17 ± 0.38 | 96.11 ± 0.69 | 97.18 ± 0.38 |
| SVM | 95.16 ± 0.15 | 94.6 ± 0.18 | 95.2 ± 0.15 |
| KNN | 94.3 ± 0.66 | 92.64 ± 0.56 | 94.28 ± 0.68 |
| Decision Tree | 88.14 ± 1.85 | 87.33 ± 2.07 | 88.0 ± 1.99 |

## Selected model at seed 42: XGBoost

`XGBoost` is what cross-validation picked at seed 42 — the model the API serves for that seed. Ranked by mean macro-F1 across seeds, the strongest model is **XGBoost** (96.11 ± 0.69).

| class | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| Critical | 98.48 | 90.28 | 94.2 | 72 |
| Moderate | 94.27 | 97.24 | 95.74 | 254 |
| Safe | 98.87 | 98.5 | 98.69 | 534 |

Confusion matrix, rows = actual, columns = predicted, order ['Critical', 'Moderate', 'Safe']:

```
[65, 7, 0]
[1, 247, 6]
[0, 8, 526]
```


## Label-noise ceiling

Not applicable to this run. External data: no synthetic label noise was added, so the generator ceiling does not apply. Read the per-class table instead. A public dataset can still contain leaky labels - see docs/DATA_NOTES.md section 4.2 for the Kaggle dataset whose label is a single dissolved-oxygen threshold.


## What these numbers do not prove

Source: `data/raw/WQD.csv` - an external dataset, not a survey of this project's ponds. Scoring `ph, do, ammonia, temperature`.

The labels are still produced by the species ranges in `species_config`, applied to external feature values. The classifiers therefore relearn the same rule; what changed is that the features now come from outside this repository. That is stronger than a purely synthetic run, and it is still **not** field validation.

Read `docs/DATA_NOTES.md` before quoting any number: the public datasets available to this project are threshold-derived or carry leaky labels, and one of them labels readings by a dissolved-oxygen threshold alone.
