# Paper claims: what the repository supports

Every number below is copied from a code-generated file. If a sentence is not in this table, do not
put it in the paper, the report or the slides.

Sources:

- `backend/results/metrics.json` — multi-seed evaluation (`evaluate.py`, seeds 42/43/44)
- `backend/results/summary.md` — rendered tables, per-class metrics, label-noise ceiling
- `backend/models/leaderboard.json` — the model the API actually serves (seed 42)
- `docs/RUN_REPORT.md` — recorded end-to-end browser run

## Experimental setup (supported)

| Claim | Value | Source |
|---|---|---|
| Dataset | synthetic, 5 400 rows, 1 800 per species | `metrics.json` → `dataset_size` |
| Split | stratified 80/20, 4 320 train / 1 080 test | `metrics.json` → `n_train`, `n_test` |
| Label noise | 6 % | `metrics.json` → `ceiling.label_noise` |
| Class balance | Critical 5.2 %, Moderate 19.3 %, Safe 75.5 % | `metrics.json` → `class_distribution` |
| Seeds | 42, 43, 44 | `metrics.json` → `seeds` |
| Model selection | stratified 5-fold CV **macro-F1 on the training split only**, scaler refit per fold | `metrics.json` → `cv_method` |
| Leakage guard | any model at ≥ 99.5 % accuracy fails the suite | `metrics.json` → `accuracy_guard`, `test_no_model_reaches_the_accuracy_guard` |

## Accuracy and F1 (mean ± std over 3 seeds)

| Model | Accuracy % | Macro F1 % |
|---|---|---|
| Random Forest | 82.47 ± 0.88 | 53.24 ± 0.97 |
| XGBoost | 83.49 ± 0.29 | 57.56 ± 0.62 |
| SVM | 81.94 ± 0.35 | **59.0 ± 1.06** |
| k-NN | 83.64 ± 0.43 | 51.02 ± 0.75 |
| Decision Tree | 76.39 ± 3.11 | 52.58 ± 0.72 |

Source: `backend/results/summary.md`, "Models (mean ± std over seeds)".

## The model the API serves (seed 42)

| Claim | Value | Source |
|---|---|---|
| Selected model | XGBoost | `leaderboard.json` → `best_model` |
| Accuracy | 83.89 % | `leaderboard.json` → `leaderboard[XGBoost].accuracy` |
| Weighted F1 | 82.80 % | `leaderboard.json` → `f1` |
| CV macro-F1 | 59.83 ± 3.52 | `leaderboard.json` → `cv_mean`, `cv_std` |
| Critical P / R / F1 | 17.39 / 7.14 / 10.13 (support 56) | `leaderboard.json` → `per_class_metrics` |
| Moderate P / R / F1 | 67.26 / 72.12 / 69.61 (support 208) | same |
| Safe P / R / F1 | 90.17 / 92.16 / 91.15 (support 816) | same |

## The honest result you must also report

| Claim | Value | Source |
|---|---|---|
| Max reachable Critical recall on this generator | 43.49 % | `metrics.json` → `ceiling.per_class_max_recall_pct.Critical` |
| Share of Critical labels invented by the 6 % flip | 53.74 % | `metrics.json` → `ceiling.spurious_label_share_pct.Critical` |
| Max reachable recall, Moderate / Safe | 86.42 % / 99.42 % | same block |
| Best observed accuracy | 83.89 % — the 99.5 % guard is never approached | `leaderboard.json` |

**Why this matters:** more than half of the rows labelled Critical are not Critical. A perfect
classifier is capped at 43.49 % recall on that class, so any claim of "70 % Critical recall" is false
for this dataset. Report the per-class table and the ceiling together.

## Supported qualitative claims

- The final verdict is driven by the Pollution Index band; anomaly or trend can escalate it exactly
  one level and never down (`backend/classifier.py`, pinned by tests).
- The pipeline is leakage-free by construction: `pollution_index` is excluded from features, the
  split happens before fitting, and scaling is fit on the training split only (`backend/preprocessing.py`).
- Five classifiers are compared on the same split and seed; selection uses CV, not the test set.
- The dashboard exposes the verdict, the index contributions, the ML advisory, the anomaly flag and
  the drift warnings in one response, with technical and farmer wording for the actions.
- Three demo scenarios (healthy, ammonia spike, pond crash) are computed from the species ranges
  served by the API, not from a duplicated table in JavaScript.

## Pond assistant (feature, not an evaluated result)

| Claim | Support |
|---|---|
| The dashboard includes a chat panel that answers questions about the latest stored reading | `frontend/index.html` (`#assistant`), `backend/assistant.py` |
| With no provider key, answers come from a deterministic rule engine over the stored verdict, contributions and recommendations | `assistant.rules_answer`, `backend/tests/test_assistant.py` |
| With a key, the provider receives a grounded context block and is not asked to compute the verdict | `assistant.build_context`, `assistant.SYSTEM_PROMPT` |
| The prompt forbids medicine, antibiotic, pesticide and dosage advice and defers to a local extension officer | `assistant.SYSTEM_PROMPT` |
| The provider key is never returned or logged | `test_the_key_never_appears_in_the_answer_or_the_logs`, `test_assistant_chat_does_not_echo_the_provider_key` |
| The assistant is limited to 20 messages per minute per signed-in user | `test_assistant_chat_is_rate_limited` |

Do **not** claim assistant accuracy, a usability score, or that it improves decisions: no such study
was run. Do not describe the assistant as part of the classification pipeline.

## Claims that are NOT supported — do not write them

1. Real-field or real-pond accuracy. No real dataset is integrated.
2. Any accuracy at or above 99 %, or "near-perfect" detection.
3. Critical recall at or above 43.49 % on this dataset.
4. IoT hardware, sensor ingestion, or edge deployment.
5. SHAP / feature-attribution analysis (the dashboard shows index contributions, not SHAP values).
6. PDF report export.
7. Detection of specific pathogens, diseases, or chemical concentrations.
8. That the model is validated by aquaculture domain experts.
9. Assistant answer accuracy, usability, or a measured improvement in decisions. The panel is a
   convenience layer over the stored result; no user study or answer ground truth exists.
