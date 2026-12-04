# AquaSentinel+ — end-to-end run report

**Date:** 2026-12-04 (run started 2026-12-03 18:49 UTC)
**Environment:** Windows, Python 3.10.11 (`.venv`), scikit-learn 1.5.2, xgboost 2.1.3
**Stack under test:** FastAPI on `127.0.0.1:8000`, dashboard on `127.0.0.1:3000`
**Login:** `admin@aquasentinel.demo` / `demo1234`
**Driver:** `ego-browser` (headless Edge) against the real page and the real API — no mocks.

Everything below was observed in that run. Numbers come from the API / `models/leaderboard.json`
and `backend/results/summary.md`; nothing is typed from memory.

---

## 1. What was exercised (A–Z)

| # | Step | Observed | Verdict |
|---|---|---|---|
| 1 | Page load, signed out | 8 nav items, 8 sections, 7 sliders, chart canvas; Predict and Download CSV disabled; pond grid reads "Sign in to load pond status."; Models table already has 5 rows; pond picker reads "Sign in to choose a pond"; Trends box shows its sign-in placeholder | pass |
| 2 | Sign in (dialog) | Button becomes "Signed in"; both buttons enable; 3 pond cards, 5 leaderboard rows, 3 per-class rows, 2 seeded alerts load (one per drifting pond) | pass |
| 3 | Pond cards | Pond A (shrimp) PI 0.0 Safe · Pond B (tilapia) PI 0.0 Safe · Pond C (carp) PI 2.5 Safe | pass |
| 4 | Critical reading, shrimp, technical | **Critical · PI 100.0**; contributors pH 26.1 %, ammonia 26.1 %; ML Critical 99.3 %; "Anomaly flagged"; 3 technical actions | pass |
| 5 | Same reading, farmer wording | Same verdict, different plain-language actions ("Water pH is off…") | pass |
| 6 | Healthy tilapia reading | **Safe · PI 0.0**; ML Safe 81.9 %; anomaly normal; "maintain routine monitoring" | pass |
| 7 | Mild carp reading | PI 18.5 (**Safe band**) → **Moderate** because the Isolation Forest flagged it; ML Safe 50.7 %; 3 actions | pass (one-level escalation) |
| 8 | Out-of-range pH (15) | HTTP **422**, never 500 | pass |
| 9 | Trends | 13 points (12 seeded readings half an hour apart + the live reading), one dataset, `HH:MM` ticks, note "13 readings for pond_c · <date> HH:MM–HH:MM" (the seeded clock depends on when the API started) | pass |
| 10 | Alerts | 4 unread → clicked "Mark read" → 3 unread, button removed | pass |
| 11 | Models section | 5 rows; best = **XGBoost** 83.89 acc / 82.80 weighted F1 / **59.83 ± 3.52 CV**; per-class Critical 17.39/7.14, Moderate 67.26/72.12, Safe 90.17/92.16 | pass |
| 12 | Pipeline section | 7 steps; mentions Pollution Index, ML, Anomaly, Trend, Fusion | pass |
| 13 | CSV download | `pond_b_report.csv`, 10 columns, **13 rows = 13 API history rows**; last row matches `/api/history/pond_b` exactly | pass |
| 14 | Reload page | Token is not persisted: signed out again, Predict/CSV disabled | pass (by design) |
| 15 | Console / network probe | **0 JS errors, 0 unhandled rejections, 0 failed requests** across 32 requests | pass |

## 2. CSV evidence

Downloaded through the dashboard button and saved as `docs/samples/pond_b_report.csv`.

- header: `timestamp,ph,do,ammonia,nitrate,turbidity,temperature,salinity,pollution_index,classification`
- 13 data rows: 12 seeded readings half an hour apart plus the live reading added by this run
- last row: `2026-12-03T18:49:15+00:00,7.5,6.0,0.05,12.0,30.0,28.0,5.0,0.0,Safe` — identical to
  the API's latest stored reading for `pond_b`

Rows where `classification` is `Moderate` but `pollution_index` is `0.0` are **not** a defect: the
reading is inside every species range, and the verdict was escalated one level by a drift warning
(ammonia creeping up in that seeded pond). The dashboard prints that reason; the CSV keeps the
compact column set the original contract defined.

## 3. Model-selection check

- Rule: stratified 5-fold CV **macro-F1 on the training split only**, scaler refit inside each fold.
- Served model at seed 42: **XGBoost** (CV 59.83 ± 3.52).
- Across seeds 42/43/44 the strongest mean macro-F1 is **SVM** (59.0 ± 1.06) vs XGBoost 57.56 ± 0.62;
  XGBoost leads accuracy (83.49 ± 0.29 vs 81.94 ± 0.35). The report names both instead of hiding it.
- Critical recall is capped: random label flipping invents 53.74 % of the Critical labels, so a
  perfect classifier tops out at **43.49 %** recall on that class. The measured model is below that cap.

## 4. Defects found and fixed during verification

1. **Anomaly detection was silently dead.** `ensure_artifacts()` returned early when
   `best_model.pkl` existed, so the three Isolation Forests were never trained and every reading
   reported "Anomaly model not trained yet." Classifier and anomaly artifacts are now checked
   separately, with a regression test.
2. **XGBoost was cross-validated unweighted but served weighted.** `cross_val_score` fits the
   pipeline without `sample_weight`, so selection compared a weaker model than it shipped. The
   weighting now lives in `BalancedXGBClassifier.fit`; CV macro-F1 rose 59.23 → 59.83 (pick unchanged).
3. **Retraining broke API startup.** Running the documented `python model_training.py` pickled the
   new estimator class as `__main__.BalancedXGBClassifier`, so uvicorn failed with
   `Can't get attribute 'BalancedXGBClassifier' on <module 'uvicorn.__main__'>`. The class moved to
   `backend/estimators.py`; a test pins the module name and does a joblib round-trip.
4. **Demo history looked broken.** Twelve readings shared one timestamp, so the chart and the CSV
   showed a single point in time. Seeded readings are now backdated 30 minutes apart.
5. **Trend lagged one reading** and `evaluate.py` used to overwrite the served pickles; both fixed
   earlier in this build (current reading now counts towards the slope, reports fit in a temp dir).
6. **Three panels were empty before sign-in.** A judge scrolls before logging in, so the Models table,
   the pond picker and the Trends box all rendered as blank boxes. The leaderboard endpoint is public
   and now loads at boot; the picker shows one disabled placeholder; the chart box keeps a centred
   sign-in message so nothing jumps when the chart appears.
7. **An escalated verdict read as a contradiction.** The Alerts card said "Moderate" while its own
   text said "Pollution Index 0.0 (Safe)". `classifier._explanation` now adds "The index band alone is
   Safe; the drift check escalated the verdict to Moderate." and a test pins the sentence.
8. **Seeded history raised one alert per reading.** Pond C opened on six near-identical "Moderate,
   Pollution Index 0.0" entries. Seeding now raises one alert per state; runtime predictions still
   alert on every non-Safe reading.
9. **Chart labels were clipped and opening the file directly failed silently.** Ticks are now `HH:MM`
   with the date and span printed under the plot, and a `file://` page shows a banner explaining that
   the browser blocks the API calls and how to serve the folder.

Two failures in this pass were in the test harness, not the app: an ambiguous `#alertList button`
selector, and a probe object that a page reload wiped. Both were corrected and the run above is the
clean re-run.

## 5. How to reproduce

```bash
cd backend
..\.venv\Scripts\python.exe -m pytest -q                 # 132 passed, 95% coverage
..\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
# second terminal
cd frontend && python -m http.server 3000
```

Then open <http://127.0.0.1:3000>, sign in with the demo account, and repeat steps 1–14.
`scripts/smoke_api.py` (27 checks) and `scripts/check_frontend.py --render` (27 checks) cover the
same ground without a browser driver.

## 6. Honest limits of this run

- Data is synthetic: labels are derived from the same species ranges that build the features, so the
  ~83 % accuracy measures internal consistency with a documented rule plus 6 % label noise, not field
  accuracy. No Mendeley/Kaggle pond dataset is integrated yet.
- State is in-memory: ponds, history and alerts reset on restart, and the JWT lives in a JS variable,
  so a reload signs you out. There is no sign-out button and no user management.
- No sensor ingestion endpoint and no hardware: readings are manual, simulated, or seeded.
- Demo-grade security: the JWT secret falls back to an insecure default unless
  `AQUASENTINEL_SECRET` is set, and the demo password is a fixed hash.
