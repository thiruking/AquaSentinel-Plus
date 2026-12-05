# Architecture

One reading in, one explained verdict out. This document describes what each module owns, the
contract between them, and why the decision is structured the way it is.

## 1. Layers

```
                 ┌──────────────────────────── frontend/index.html ────────────────────────────┐
                 │ 8 sections · Chart.js 4.4.0 (SRI) · JWT in a JS variable · fetch to :8000    │
                 └───────────────────────────────────┬─────────────────────────────────────────┘
                                                     │ HTTPS/JSON + Bearer token
                 ┌───────────────────────────────────▼─────────────────────────────────────────┐
                 │ main.py  — FastAPI: auth, validation, rate limit, CORS, CSV, in-memory state │
                 └───────────────────────────────────┬─────────────────────────────────────────┘
                                                     │
                 ┌───────────────────────────────────▼─────────────────────────────────────────┐
                 │ classifier.py — fusion: PI band + ML + anomaly + trend -> final class        │
                 └───┬──────────────┬────────────────┬──────────────────┬─────────────────────┘
                     │              │                │                  │
        pollution_index.py   model_training.py   anomaly_detector.py   trend_analysis.py
        (rule, 0-100)        (5 classifiers)     (IsolationForest)     (least-squares slope)
                     │              │                │                  │
                     └──────────────┴────────┬───────┴──────────────────┘
                                             │
                     species_config.py (ranges, weights, SEED) · preprocessing.py (split, scale)
                     data_generator.py / data_loader.py (synthetic or CSV) · evaluate.py (report)
```

Dependencies point **downward only**. `pollution_index` knows nothing about ML; `classifier` is the
only module that combines signals; `main` never computes a verdict itself.

## 2. Module contracts

| module | owns | key functions | must not |
|---|---|---|---|
| `species_config.py` | SEED, parameter list, weights, per-species safe ranges, real-CSV column map | `get_species_range`, `list_species` | contain logic |
| `pollution_index.py` | weighted deviation score and band | `calculate_pollution_index`, `score_to_band` | read files or models |
| `data_generator.py` | synthetic dataset | `generate_dataset` | touch global RNG state |
| `data_loader.py` | one entry point for data | `load_dataset`, `load_real_dataset` | guess units or columns |
| `preprocessing.py` | leakage-free split + scaling | `prepare_data`, `build_features` | fit on the test split |
| `model_training.py` | 5 models, CV selection, artifacts | `train_and_evaluate`, `build_models` | select on the hold-out set |
| `estimators.py` | estimator subclasses used by CV and the served model | `BalancedXGBClassifier` | live under `__main__` (pickle portability) |
| `anomaly_detector.py` | per-species Isolation Forest | `train_anomaly_detectors`, `detect_anomaly` | fail when an artifact is missing |
| `trend_analysis.py` | gradual drift | `analyze_trend` | warn without ≥3 readings |
| `recommendations.py` | corrective actions | `get_recommendations` | invent a cause not in the contributions |
| `assistant.py` | grounded Q&A over the latest stored result | `answer`, `build_context`, `rules_answer` | compute or override the verdict; leak the provider key |
| `classifier.py` | fusion + explanation | `classify_reading` | let ML override the index band |
| `evaluate.py` | reproducible report | `run_evaluation`, `refresh_ceiling` | hand-type a number |
| `main.py` | HTTP surface + state | endpoints, `lifespan` | duplicate decision logic |

## 3. Request path for `POST /api/predict`

1. **Validate** — Pydantic bounds per parameter (`ge`/`le`, `allow_inf_nan=False`); `mode` is a
   `Literal`. Bad input is 422, never 500.
2. **Resolve species** — from the pond record, never from the body.
3. **Pollution Index** — per parameter: 0 inside the species range, else
   `distance_to_bound / range_width` (capped at 3), weighted, ×100, capped at 100.
   Bands: `<30` Safe, `30–<60` Moderate, `>=60` Critical.
4. **ML advisory** — 7 parameters + 3 species one-hot → scaler (train-fitted) → best model →
   label + `predict_proba` confidence. Advisory only.
5. **Anomaly** — the species' Isolation Forest scores the raw 7-vector.
6. **Trend** — the last 6 readings **including the current one**; per parameter the least-squares
   slope must exceed 3% of the range width per step *and* the current value must sit inside the
   outer quarter of the safe range, i.e. genuinely approaching the bound it moves towards. A value
   near the middle of the band is never reported as a drift (that zone was half a width and flagged
   ordinary readings as trends).
7. **Fusion** — start from the PI band; if an anomaly **or** any trend warning fires, escalate
   exactly one level. Never downgrade, never skip a level.
8. **Explain + act** — top contributors by share drive the explanation text and at most three
   species-aware actions (technical or farmer wording).
9. **Persist** — append to history; create an alert for any non-Safe result.

## 4. Why the index drives the class

The ML label is trained on labels that were themselves produced by the index, so letting it overrule
the index would be circular *and* would hide the reasoning from the user. Keeping the index in charge
gives a deterministic, explainable verdict; the ML label is reported beside it, with a
`consistency_note` when the two disagree. Anomaly and trend can only make the verdict more cautious.

## 5. State and failure modes

- **State**: `PONDS`, `HISTORY`, `ALERTS` are process-local. A restart reseeds 12 readings per pond
  from a seeded random walk (a stable shrimp pond, a tilapia pond with rising ammonia, a carp pond
  with rising nitrate).
- **Missing artifacts**: `lifespan` trains classifiers and anomaly models on startup
  (`AQUASENTINEL_SKIP_TRAIN=1` disables it, used by tests). A missing anomaly model degrades to
  `is_anomaly: False` with an explicit reason instead of an error.
- **Missing model for ML**: `ml_prediction` becomes `"unknown"`, `ml_confidence` `null`; the verdict
  still works because it never depended on the model.
- **Auth**: HS256 JWT, 24 h, secret from `AQUASENTINEL_SECRET` (insecure default logs a warning).
  Login is limited to 5 attempts/minute/IP; the demo password is a salted PBKDF2 hash.

## 6. Extension points

| goal | where to change |
|---|---|
| new parameter | `PARAMETERS`, `PARAMETER_WEIGHTS`, per-species ranges, `REAL_COLUMN_MAPPING`, `PredictRequest`, frontend `PARAMS` |
| new species | `SPECIES_PROFILES` (one-hot columns and anomaly models follow automatically) |
| real sensor feed | implement a `load_dataset` source or POST to `/api/predict` from an ingest worker |
| different band cuts | `score_to_band` only |
| persistence | replace the three module-level containers in `main.py`; nothing else reads them |

## 7. Invariants enforced by tests

1. `pollution_index` is never a feature; the split happens before any fitting.
2. The scaler is fitted on the training split only.
3. No model may report ≥ 99.5% accuracy on this dataset (leakage guard).
4. Escalation is exactly one level and never downward.
5. Trend needs ≥ 3 readings and only warns while the value is still inside its range.
6. Recommendations are never empty.
7. Every endpoint that touches pond data requires a valid token.
