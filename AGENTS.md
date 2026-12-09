# AGENTS.md : AquaSentinel+ (full project context)

> Place at the repo root (next to `backend/` and `frontend/`). Verified against the delivered code
> (`AquaSentinel_Plus_FullProject.zip`) on 2026-12-03. **If this file and the code disagree, the code wins.
> Tell the user about the mismatch instead of silently picking one.**

## 1. What this project is
**AquaSentinel+** is a software-first, AI-based smart water-quality monitoring and decision-support system for
coastal aquaculture (fish / shrimp ponds). No IoT hardware is used; the data layer is built so a real sensor feed
could replace manual / simulated input later without touching downstream logic.

It combines 7 water parameters into one interpretable **Pollution Index (0-100)**, compares 5 ML classifiers,
runs **Isolation Forest** anomaly detection per species, detects **gradual drift** (trend), and fuses everything
into **Safe / Moderate / Critical** with a plain-language explanation and species-aware corrective actions.

Problem it targets (from the literature review): existing IoT systems (a) judge each parameter against a fixed
threshold with no combined score, (b) do not separate sudden spikes from slow deterioration, (c) ignore species
differences, (d) report unvalidated or leakage-prone accuracy, (e) offer little interpretability.

Parameters (key, unit): `ph`, `do` (mg/L), `ammonia` (mg/L), `nitrate` (mg/L), `turbidity` (NTU),
`temperature` (C), `salinity` (ppt). Species ids: `shrimp` (P. vannamei), `tilapia` (O. niloticus), `carp` (C. carpio).

## 2. Academic context (so deliverables stay consistent)
- College mini-project, Saveetha Engineering College, Dept. of AI & ML, 3rd year. Team no. 231.
  Student lead: Thirumalai K (Thiru). Mentor / faculty: Dr. P. Vijayan. Contribution type entered: Research Path (RE).
- Review 1 is done: PPT (`AquaSentinel_Plus_Miniproject_Review1.pptx`, 29 slides) and report (`..._Review1_Report.docx`, 19 pages).
- Current goal: Review 2 + IEEE conference paper (`AquaSentinel_Plus_IEEE_Conference_Paper_v3.docx`, 3 pages,
  authors: Dr. P. Vijayan, Thirumalai K, Harineesha, Saran). College rule: **plagiarism report < 10%**
  (references excluded) was required before 31/10/26.
- Mentor also asked to cite earlier **Saveetha Engineering College** papers on similar projects. None were
  confirmed yet; the user will download candidates and upload them. Never invent such a reference.
- Reference papers on file: [1] Srinivas et al. 2024 (ESP32 dynamic monitoring), [2] Akshaya et al. 2026
  (KNN ML-IoT shrimp, 91.5%), [3] Shareef & Reddy 2019 (WSN / RSSI), [4] Qin et al. (ML review for aquaculture
  water-quality prediction), [5] Kumar et al. (Naive Bayes / Decision Tree), [6] Vinoth Kumar et al. (SAS-MI, ~99% F1, no leakage check described).
- The user writes to the assistant in Thunglish (Tamil in English script). Keep code, comments and docs in English.

## 3. Repository layout
```
backend/
  species_config.py     SPECIES_PROFILES (safe ranges), PARAMETERS, PARAMETER_WEIGHTS, get_species_range(), list_species()
  data_generator.py     synthetic dataset: generate_dataset(n_per_species=1800, label_noise=0.035), _sample_parameter()
  preprocessing.py      prepare_data(df): leakage-free split + scaling -> dict
  model_training.py     train_and_evaluate(): trains 5 models, writes models/*.pkl + leaderboard.json
  pollution_index.py    calculate_pollution_index(reading, species), score_to_band(score)
  anomaly_detector.py   train_anomaly_detectors(), detect_anomaly(reading, species)
  trend_analysis.py     analyze_trend(history, species)
  classifier.py         classify_reading(reading, species, history=None)  <- fusion engine
  recommendations.py    get_recommendations(contributions, band, mode="technical"|"farmer")
  main.py               FastAPI app, JWT auth, in-memory ponds/history/alerts
  requirements.txt      fastapi 0.115.0, uvicorn 0.30.6, scikit-learn 1.5.1, xgboost 2.1.1, pandas 2.2.2,
                        numpy 1.26.4, joblib 1.4.2, pyjwt 2.9.0, python-multipart 0.0.9
  tests/test_core.py    10 pytest functions
  models/               best_model.pkl scaler.pkl label_encoder.pkl feature_columns.pkl
                        anomaly_{shrimp,tilapia,carp}.pkl leaderboard.json   (generated artifacts)
frontend/index.html     single-file dashboard (vanilla JS + Chart.js 4.4.0 from cdnjs)
README.md
```
**All backend code uses relative paths (`models/...`). Run every backend command from inside `backend/`.**

## 4. Data flow (one reading)
```
reading (7 params) + species
  -> ML: one-hot species -> StandardScaler (train-fitted) -> best model -> label + confidence
  -> Pollution Index: per-parameter deviation vs species range, weighted -> score 0-100 -> band
  -> Anomaly: Isolation Forest (per species) -> is_anomaly
  -> Trend: slope over recent history (needs >= 3 readings) -> warnings
  -> Fusion: final = Pollution Index band; anomaly OR any trend warning => escalate ONE level (never down)
  -> Explanation text + recommendations (top <= 3 contributors) -> API response -> dashboard / alerts
```
IMPORTANT TRUTH: the **final classification is driven by the Pollution Index band** (+ anomaly/trend escalation),
not by the ML prediction. The ML label is reported alongside, with a `consistency_note` when it disagrees.

## 5. Exact algorithms and constants
**Safe ranges (min, max)** : (these are literature-informed approximations; document them as assumptions)
| param | shrimp | tilapia | carp |
|---|---|---|---|
| ph | 7.5-8.5 | 6.5-9.0 | 6.5-8.5 |
| do | 5.0-8.0 | 4.0-8.0 | 5.0-9.0 |
| ammonia | 0-0.05 | 0-0.10 | 0-0.08 |
| nitrate | 0-20 | 0-30 | 0-25 |
| turbidity | 25-45 | 20-50 | 15-40 |
| temperature | 26-33 | 25-32 | 20-30 |
| salinity | 10-30 | 0-10 | 0-5 |

**Weights** (sum 1.0): ph 0.15, do 0.25, ammonia 0.25, nitrate 0.10, turbidity 0.08, temperature 0.10, salinity 0.07.

**Pollution Index**: `dev = 0` inside range, else `distance_to_nearest_bound / (max-min)` (width floored at 1e-6);
`dev` capped at 3.0; `score = min(100, 100 * sum(weight*dev))`, rounded to 1 decimal. Per-parameter output:
`value, safe_range, deviation_pct (=capped dev*100), contribution_share_pct (deviation_pct / sum of deviation_pct)`.
**Bands**: `<30` Safe, `30-<60` Moderate, `>=60` Critical.

**Dataset (synthetic)**: per species 1800 rows (total 5400). Each parameter: 80% `Normal(center, 0.28*width)`,
20% pushed beyond a bound by `U(0.3,1.8)*width`; values floored at 0. Label = Pollution Index band, then a fraction of
labels flipped to a different class (training uses `label_noise=0.06`; function default is 0.035). `RNG = default_rng(42)` is a
module-global, so the data depends on call order. `pollution_index` column is kept in the dataframe but excluded from features.

**Preprocessing**: `drop_duplicates`; species one-hot (`species_shrimp/tilapia/carp`); features = 7 params + 3 one-hot;
median impute; LabelEncoder (classes sorted: Critical, Moderate, Safe); stratified 80/20 split, `random_state=42`;
StandardScaler fit on TRAIN only.

**Models** (all `random_state=42` where applicable): RandomForest(200 trees, depth 10), XGBoost(200, depth 5, lr 0.1),
SVC(rbf, C=2.0, probability=True), KNN(k=9), DecisionTree(depth 8). Metrics: accuracy, weighted precision/recall/F1,
5-fold CV accuracy on pooled train+test (scaler fitted on train only, not per fold). Leaderboard sorted by **weighted F1 on the test set**;
best = first row. `flagged_suspicious = accuracy >= 99.5`.

**Anomaly**: `IsolationForest(n_estimators=150, contamination=0.05, random_state=42)` per species, trained on that species' rows labelled Safe
(from a separately generated dataset). Untrained model file => returns `is_anomaly False` + reason "Anomaly model not trained yet."

**Trend**: needs `len(history) >= 3`. For each parameter: `slope = polyfit(x, values, 1)[0]`, `rate_threshold = 0.03*range_width`.
Warn upward if `slope > thr` and `0 < safe_max-current < 0.5*width`; warn downward if `slope < -thr` and `0 < current-safe_min < 0.5*width`.
The API passes the last 6 stored readings of the pond as history.

**Recommendations**: top 3 parameters by `contribution_share_pct` with `deviation_pct > 0`; Safe returns one "maintain routine monitoring" line.
Two texts per parameter: technical and farmer mode.

## 6. API contract (`backend/main.py`, run `uvicorn main:app --reload --port 8000`, docs at `/docs`)
Auth = `Authorization: Bearer <JWT>` (HS256, 24 h). Demo user: `admin@aquasentinel.demo` / `demo1234` (name "Thirumalai K", role admin).
| method + path | auth | notes |
|---|---|---|
| POST `/api/auth/login` | no | body `{email,password}` -> `{access_token, token_type, name, role}`; 401 on bad creds |
| GET `/api/auth/me` | yes | `{email,name,role}` |
| GET `/api/health` | no | static dict (`model_version`, `dataset_size` 5400, `trained_models` 5 are hard-coded) |
| GET `/api/species` | no | `[{id,label}]` |
| GET `/api/ponds` | yes | 3 ponds: pond_a=shrimp, pond_b=tilapia, pond_c=carp, each with `latest_reading`, `latest_result` |
| POST `/api/predict` | yes | body `{pond_id, ph, do, ammonia, nitrate, turbidity, temperature, salinity, mode?}`. **Species comes from the pond, not the body.** 404 unknown pond. Stores history, auto-creates alert if not Safe |
| GET `/api/history/{pond_id}` | yes | list of `{timestamp, reading, result}` |
| GET `/api/alerts` | yes | newest first |
| PATCH `/api/alerts/{id}/read` | yes | marks read |
| GET `/api/model/metrics` | no | contents of `models/leaderboard.json` |
| GET `/api/report/csv/{pond_id}` | yes | CSV: timestamp, 7 params, pollution_index, classification |
| POST `/api/simulate/{pond_id}` | yes | random realistic reading; **the frontend does not call this** |

`classify_reading` result keys: `final_classification, pollution_index, pollution_index_band, contributions, ml_prediction,
ml_confidence (percent), anomaly {is_anomaly, anomaly_score, reason}, trend_warnings, consistency_note, explanation`;
`/api/predict` adds `recommendations`, `pond`, `reading`.
Startup: if classifier artifacts or anomaly models are missing, `main.py` trains them on import, then seeds 12 readings per pond
(`_seed_demo_history`, with generated alerts). Storage is in-memory and resets on restart.

## 7. Frontend (`frontend/index.html`)
Single page, sections: `home, guide, ponds, whatif, trends, leaderboard, alerts, pipeline`. `API_BASE = window.AQUASENTINEL_API_BASE || "http://localhost:8000"`.
JWT kept in a JS variable (not localStorage). Sliders per parameter (pH 0-14, DO 0-12, ammonia 0-1, nitrate 0-40, turbidity 0-80,
temperature 0-40, salinity 0-40) post `{pond_id, ...7 params}` to `/api/predict`. Calls used: login, ponds, predict, model/metrics, alerts, history, report/csv.
Serve with `cd frontend && python3 -m http.server 3000`.

## 8. Current measured results (regenerate, do not trust blindly)
From `models/leaderboard.json` (dataset 5400, test split 1080):
| model | acc | prec | rec | F1 | CV mean |
|---|---|---|---|---|---|
| SVM (best) | 87.96 | 86.46 | 87.96 | 86.46 | 88.37 |
| XGBoost | 86.57 | 84.73 | 86.57 | 84.97 | 86.39 |
| Random Forest | 86.02 | 84.32 | 86.02 | 83.95 | 86.26 |
| KNN | 84.63 | 83.06 | 84.63 | 82.00 | 84.44 |
| Decision Tree | 83.52 | 81.90 | 83.52 | 82.04 | 83.76 |

SVM confusion matrix, rows = true, cols = predicted, order [Critical, Moderate, Safe]: `[[7,26,25],[6,166,44],[0,29,777]]`.
Class support Critical 58 / Moderate 216 / Safe 806 (heavily imbalanced). **Critical recall is only ~12% (7/58)**; accuracy is dominated by the Safe class.

## 9. Known issues and honest limitations (do not hide these in reports)
1. **Labels are generated from the same ranges used to build the features** (label = Pollution Index band + noise), so the ML models learn that rule; ~88% mostly reflects the injected noise. Real-data validation is still pending.
2. **Class imbalance + very low Critical recall** for the best model (see section 8). Candidate fixes: class weights, stratified resampling, report per-class metrics, optimise recall for Critical.
3. Best model chosen by test-set F1, and CV is pooled over train+test with a train-fitted scaler: mild optimism. Prefer selection by CV on train only.
4. `data_generator.py` docstring mentions sensor noise and boundary oversampling; the code does **not** implement them. The README says 6% label noise, the function default is 3.5% (training passes 6%).
5. Anomaly detectors are trained on a separately generated dataset (different RNG state) and "Safe" rows include flipped-label noise.
6. Security (demo-grade): hard-coded `SECRET_KEY`, plaintext demo password, `CORS allow_origins=["*"]` with credentials, no rate limiting, no pydantic bounds (any float accepted), in-memory state, `/api/health` values hard-coded.
7. `/api/predict` ignores any species in the body; species is the pond's. A new pond cannot be created through the API.
8. Tests are thin: `test_core.py` covers Pollution Index, a safe/critical classifier case, the 99.5% leakage guard, recommendations, and anomaly training. No API tests, no trend tests, no fusion-escalation tests. Tests import `main`, which trains models if missing, so run from `backend/`.
9. IEEE paper v3 **Table I and Fig. 2 do not match** `leaderboard.json` (only SVM ~88% is close; RF/XGB/KNN/DT/precision/F1 differ). They must be regenerated from real output.
10. `Aquaculture Water Quality Dataset (Mendeley y78ty2g293)` and Kaggle `apgopi/pondsdata` are the intended real datasets; neither is integrated yet.

## 10. Commands (run from `backend/`)
```bash
python3 -m venv ../.venv && source ../.venv/bin/activate   # Windows: ..\.venv\Scripts\activate
pip install -r requirements.txt pytest httpx
python3 model_training.py            # train + write models/ and leaderboard.json
python3 -m pytest tests -v           # all tests must pass
uvicorn main:app --reload --port 8000
# frontend (another terminal): cd ../frontend && python3 -m http.server 3000
```

## 11. Hard rules for agents
1. **No data leakage.** `pollution_index` is never an ML feature; split before any fitting; scaler/encoder fit on train only.
2. Keep `test_no_model_reports_100_percent_accuracy` (>= 99.5% fails). Never weaken or delete a test to get green.
3. **Never hard-code metrics.** Every number in docs, README, report or paper must come from code output (`leaderboard.json` / `results/metrics.json`).
4. Do not claim anything the code does not do (no SHAP, no PDF export, no IoT hardware, no real dataset yet unless added).
5. Keep the demo login working unless the user says otherwise. Do not break endpoint response shapes the frontend uses.
6. Small diffs. Touch only files needed for the current task. Ask before adding a dependency or deleting files.
7. After any backend change run `python3 -m pytest tests -v` from `backend/` and show the real output.
8. Do not put secrets, keys or credentials into the repo or into chat.
9. Never invent references, datasets, authors or results. If a source is unknown, say so.
10. Show a short plan first for any change that touches more than one file.

## 12. Backlog (suggested order)
1. Baseline run + endpoint table (read-only). 2. Audit report (`AUDIT.md`). 3. Real dataset loader (`load_dataset(source)`), keep synthetic fallback.
4. `evaluate.py`: seeds, per-class metrics, class-imbalance handling, `results/metrics.json`, 300-dpi figures for the paper.
5. Test expansion: API (401, validation, 404), trend, fusion escalation, CSV. 6. Security hardening (env secret, hashed password, CORS, bounds, login rate limit).
7. SQLite persistence (optional). 8. Frontend smoke script. 9. README refresh + clean-room verification. 10. Sync paper Table I / Fig. 2 and report numbers to the generated results.

---

## 13. Build context: what is actually in this repo now

The sections above are the project's original framing. This section records what the delivered code
does where the two disagree. Where they conflict, **this section and the code win.**

### 13.1 Layout deltas
- Added: `backend/data_loader.py` (`load_dataset(source="synthetic"|"real", path=...)`, CSV cleaning
  with `df.attrs["cleaning_log"]`), `backend/evaluate.py`, `backend/estimators.py`
  (`BalancedXGBClassifier`, kept out of `model_training.py` so its pickles name a stable module),
  `backend/tests/*` (11 files),
  `backend/pytest.ini`, `docs/DATA_NOTES.md`, `scripts/check_frontend.py`, `README.md`, `.gitignore`.
- `backend/requirements.txt` is pinned to: fastapi 0.115.6, uvicorn 0.32.1, scikit-learn **1.5.2**,
  xgboost 2.1.3, pandas 2.2.3, numpy 2.1.3, joblib 1.4.2, PyJWT 2.10.1, python-multipart 0.0.20,
  matplotlib 3.9.3, pytest 8.3.4, pytest-cov 6.0.0, httpx 0.28.1.
  `scikit-learn` is pinned to **1.5.2, not 1.6.x**: with xgboost 2.1.3 on sklearn 1.6.1,
  `cross_val_score` silently returned `nan` for the XGBoost pipeline, which would have corrupted
  model selection. `model_training` now raises if CV scores are not all finite.
- Python: the venv used here is **3.10.11**. The machine's default `python` (3.13) has no `venv`
  module; run everything as `..\.venv\Scripts\python.exe` from `backend/`.

### 13.2 Data
- `data_generator.py` uses a **local** `numpy.random.default_rng(seed)` (SEED=42 inside the
  function), so the dataset no longer depends on call order. That fixes old issue 4 partially;
  there is still **no** sensor noise and **no** boundary oversampling in code.
- Label noise default is 0.06 (the training path and the generator default now agree).
- `pollution_index` is kept in the frame but excluded from features.

### 13.3 Modelling changes
- Model selection is **stratified 5-fold CV macro-F1 on the training split only**, using a
  `Pipeline(StandardScaler, model)` so the scaler refits inside every fold. The old "best by test
  F1" rule (old issue 3) is gone.
- Random Forest, XGBoost, SVM and Decision Tree use balanced class weights. XGBoost's weighting
  lives in `BalancedXGBClassifier.fit` (it injects `compute_sample_weight("balanced", y)`), so the
  CV pipeline and the served model are trained the same way. Before that class the CV pipeline
  fitted an *unweighted* XGBoost while the final fit was weighted: selection compared a weaker
  model than it shipped. Measured effect at seed 42: CV macro-F1 59.23 (unweighted) vs 59.83
  (weighted), pick unchanged but the margin over SVM (58.82) widened.
- The subclass lives in `estimators.py`, not `model_training.py`, because training is documented as
  `python model_training.py`: a class defined there is pickled under `__main__`, and the API
  (running under uvicorn) then failed to start with `Can't get attribute 'BalancedXGBClassifier'
  on <module 'uvicorn.__main__'>`. A test pins the module name and does a joblib round-trip.
- `leaderboard.json` now also stores `macro_f1`, `cv_std`, `per_class_metrics`, `confusion_matrix`,
  `class_labels`, `n_train`, `n_test`, `cv_method`, `accuracy_guard`.
- `evaluate.py` re-runs training over several seeds and writes `results/metrics.json`,
  `results/summary.md` and 300-dpi `fig_confusion_matrix.png` / `fig_leaderboard.png`.
  `_measure` now actually honours its `label_noise` argument (it used to ignore it and rely on the
  generator default), and the ceiling is measured on the same seed as the printed per-class table.

### 13.4 Honest finding: Critical recall cannot reach 60-70% here
This is measured, not guessed. `evaluate.py` writes, per class, `per_class_max_recall_pct` and
`spurious_label_share_pct` into `results/metrics.json` (and renders them in `results/summary.md`).
The second number is the share of that label that the 6% random flipping *invented*: for Critical it
is over half, so more than half of the rows labelled Critical are not Critical at all. A perfect
classifier is therefore capped well below 100% recall on Critical, and the measured model lands
below that cap. Supporting evidence from the same investigation: a **noiseless** run already
under-performs on Critical relative to Safe/Moderate, oversampling Critical to 10/20/33% did not
help, and a probability-threshold sweep only traded recall for precision with no macro-F1 gain.

So any paper/report claim like "Critical recall 70%" is false for this dataset. Report per-class
precision/recall from `results/metrics.json` and cite the ceiling. Fixing this properly needs a real
dataset and a resampling/pruning study, not a threshold hack.

Refresh the ceiling section without retraining: `python evaluate.py --ceiling-only`.

### 13.5 API deltas (shape-compatible with the old frontend)
- `GET /api/ponds` now **requires auth** (it was public in the old build).
- `PredictRequest` has `ge`/`le` bounds per parameter and rejects non-finite values -> 422, never 500.
- `mode` (`technical`|`farmer`) is validated by `Literal`.
- Login is rate limited (5 attempts / 60 s / IP -> 429) and the demo password is stored as a salted
  PBKDF2-SHA256 hash compared with `hmac.compare_digest` (200k rounds).
- JWT secret comes from `AQUASENTINEL_SECRET`; the insecure default is used only as a fallback and
  logs a warning. CORS defaults to `http://localhost:3000` / `127.0.0.1:3000` and is overridable
  with `AQUASENTINEL_CORS_ORIGINS`.
- `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` added; unhandled exceptions return
  a generic 500 body.
- `/api/health` is **derived from `leaderboard.json`** instead of hard-coded values.
- Env switches: `AQUASENTINEL_MODEL_DIR`, `AQUASENTINEL_SKIP_TRAIN=1` (used by the API tests).
- Recommendations never return an empty list: a non-Safe band with no parameter deviation (i.e.
  escalated by anomaly/trend only) returns one "re-measure before acting" message.
- Trend analysis receives the last five stored readings **plus the reading being judged**
  (`_history_with_current`), so the current reading counts towards the slope. Before this fix the
  drift check lagged one reading: a pond could only be flagged once a *later* reading arrived.
- Startup uses a `lifespan` handler (the deprecated `@app.on_event("startup")` is gone).
- `ensure_artifacts` checks the classifier artifacts and the three `anomaly_*.pkl` files
  **separately**. Previously a present `best_model.pkl` made it return early, so an install that ran
  `model_training.py` (or `evaluate.py --models`) never got Isolation Forests and served
  `is_anomaly: false` / "Anomaly model not trained yet." for every reading.
- The demo history is a seeded random walk (`_seed_history`), not 12 independent draws: pond_a is a
  stable shrimp pond, pond_b a tilapia pond with ammonia creeping up, pond_c a carp pond with rising
  nitrate. Independent draws gave noisy slopes that could open every pond in Moderate with a
  Pollution Index of 0.

### 13.6 Frontend
Single file, eight sections, Chart.js 4.4.0 from cdnjs with an SRI hash computed from the actual
downloaded file (`sha384-DhxhYObIMeMNGyAG7iK11OHzBIKyEIeRL0ad1iFPAOwZB8iirUlTT0O/WJJUk8+o`).
JWT stays in a JS variable; no `localStorage`. `scripts/check_frontend.py` runs `node --check` on the
inline script and asserts the structural invariants (SRI, no simulate call, section ids, ...).
With `--render` it also loads the page in headless Edge/Chrome and checks the *rendered* DOM: the
seven sliders built by JS, the eight sections, and the API health badge having resolved through a
real cross-origin fetch. What it does **not** do is click through sign-in, prediction and the CSV
download in a browser; that path is covered by `scripts/smoke_api.py` (the endpoints the dashboard
calls) rather than by a browser driver.
A `401` from any call clears the token, re-opens the sign-in dialog and disables Predict/CSV until
the next successful login. The page carries a data-URI favicon (no extra request).

### 13.10 Browser pass: what the dashboard does before sign-in (fixed)
A judge usually scrolls before signing in. Three panels used to render as empty boxes because the
data behind them either needs a token or was only loaded inside the signed-in path:
- The **Models** table now loads on page load. `/api/model/metrics` is public, so waiting for a
  login was pointless; the section showed only its caption.
- The **pond picker** now shows one disabled `Sign in to choose a pond` option instead of an empty
  white select, and `loadPonds()` re-enables it after login.
- The **Trends** chart shows a centred `Sign in to see the Pollution Index history.` placeholder
  inside the chart box (it is still a 340 px box, so nothing jumps when the chart appears).
- Opening `frontend/index.html` straight from disk (`file://`) now shows a red banner explaining that
  the browser blocks the API calls and how to serve the folder. Before, the page just said
  "API offline" and the console filled with CORS errors.
- The chart uses `HH:MM` ticks (`maxRotation: 0`, auto-skipped) because full date-time labels rotated
  and were clipped at the left edge; the exact date and span are printed under the chart.
- After a prediction the verdict block is scrolled into view *only if* it is below the fold, so the
  sliders do not jump on a tall screen.
- Seeded history raises **one alert per state** instead of one per reading: the demo used to open on
  six near-identical "Moderate, Pollution Index 0.0" entries for Pond C. `test_seeded_alerts_do_not_repeat_the_same_state`
  pins it. Runtime predictions still alert on every non-Safe reading.
- `classifier._explanation` now says when the verdict was escalated: "The index band alone is Safe;
  the drift check escalated the verdict to Moderate." Without it, a Moderate heading over an index
  line reading "(Safe)" looked like a contradiction. `test_explanation_names_the_escalation` pins it.

### 13.7 Test suite
Run from `backend/`: `..\.venv\Scripts\python.exe -m pytest -q`. Tests span the rule engine, the
generator/loader, preprocessing leakage, model training, anomaly, trend, recommendations, fusion and
the API (auth 401/429/expired, validation 422, 404, CSV, alerts). The guard
`test_no_model_reaches_the_accuracy_guard` (>= 99.5% accuracy fails) is kept and must never be
weakened. API tests train a small model in a temp dir; they never touch the network.

### 13.8 Post-delivery additions
- `docs/ARCHITECTURE.md` (layers, module contracts, request path, invariants) and `docs/API.md`
  (endpoint reference, payloads, error codes, curl walkthrough) — the API table in section 6 above
  is still accurate but less complete.
- `evaluate.py` now fits in a **throwaway temp directory** unless `--models DIR` is passed. Before
  this, `python evaluate.py` left the last seed's pickles in `models/`, so re-running a report
  silently changed the model `/api/health` advertised. Report numbers are unaffected.
- `results/summary.md` labels its table "Selected model at seed N" (the CV pick for that seed) and
  names the model with the best mean macro-F1 separately, instead of calling both "best".
- `docs/RUN_REPORT.md` is a recorded end-to-end run (15 steps: signed-out shell, sign-in, three pond
  verdicts, critical/healthy readings in both wordings, 422, trends, alerts, leaderboard, pipeline,
  CSV download, session reload, console/network probe) with `docs/samples/pond_b_report.csv` as the
  downloaded evidence. Regenerate the CSV from the dashboard; do not hand-edit it.

### 13.9 Judge-demo additions
- `GET /api/species/{species_id}/ranges` (public, `404` for unknown ids) returns the safe ranges so
  the dashboard can build demo scenarios from `species_config` instead of a second copy of the table.
  `tests/test_api.py::test_species_ranges_match_the_configuration` pins it to the config.
- The What-if panel has three one-click scenarios — **Healthy water**, **Ammonia spike**, **Pond
  crash** — computed in the browser as fractions of the species range (midpoint; one parameter 1.2
  widths past its limit; every parameter one width past, DO below its minimum). Measured against the
  seeded ponds they give Safe / Moderate / Critical on all three species. Buttons stay disabled until
  sign-in, like Predict and CSV.
- **Trend boundary tightened from 0.5 to 0.25 of the range width** (`BOUNDARY_FRACTION`). At 0.5 a
  reading in the *middle* of the safe band could be reported as "rising towards its upper limit"
  whenever the fitted slope was positive, because "within half a width" covers the whole lower half
  for upward motion. That made a healthy reading on a drifting pond show Moderate. The outer quarter
  still catches the seeded stories (Pond B ammonia, Pond C nitrate) and the tests for a real drift
  pass unchanged; `test_mid_range_reading_is_not_flagged_after_a_spike` covers the false positive.
  The slope test itself is unchanged (3% of width per step, least squares, last 6 readings).
- `docs/DEMO_SCRIPT.md` is the six-minute judge walkthrough plus the Q&A defence, and
  `docs/JUDGE_ONE_PAGER.md` is the printable handout. Both quote `results/summary.md`; regenerate the
  numbers there before reusing either document for a later review.
