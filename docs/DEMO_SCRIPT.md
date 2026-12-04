# AquaSentinel+ — judge demo script

A six-minute walkthrough for Review 2 / viva, plus the answers to the questions that follow.
Every number below was read from the running app or from `backend/results/summary.md`; nothing is
typed from memory. If a number here disagrees with the app, the app is right — say so.

---

## 0. Before the judges arrive (5 minutes)

```bash
# terminal 1 — API (start it early: the first cold start trains models, ~60 s)
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --port 8000

# terminal 2 — dashboard
cd frontend
python -m http.server 3000
```

1. Open <http://127.0.0.1:3000> in Chrome/Edge. Press **F11** (full screen) and **Ctrl + +** twice
   so the sliders are readable on a projector.
2. Confirm the badge in the top-right reads **`XGBoost · 5 models`**. If it says "API offline",
   the backend is not up — fix that before you start.
3. Sign in once to warm the page, then **reload**. You should be back at the signed-out state with
   three ponds reading **Safe**. That is the state you want the judges to see first.
4. Keep this file open on your phone or a second screen — not on the projected display.

If port 8000 is busy: `netstat -ano | findstr :8000`, then `taskkill /PID <pid> /F`.

---

## 1. The six minutes

| time | do this | say this |
|---|---|---|
| 0:00 | Signed-out page | "No login, no data: the pond cards are empty and Predict / CSV are disabled. Everything is behind a token." |
| 0:20 | Click **Sign in**, use `admin@aquasentinel.demo` / `demo1234` | "Three ponds, three species: shrimp, tilapia, carp. Each has twelve seeded readings from the last six hours." |
| 0:45 | Scroll to **Ponds** | "All three open Safe. Pond B's ammonia has been creeping up and Pond C's nitrate is rising — that history is what the drift detector watches." |
| 1:05 | **What-if** → pond A → click **Healthy water** | "One click loads a scenario built from that species' safe ranges and runs it. All seven values sit mid-range, so the Pollution Index is 0.0 — Safe." |
| 1:35 | Click **Ammonia spike** | "Now only ammonia moves: 1.2 range-widths past the shrimp limit. Ammonia carries weight 0.25, so 0.25 × 1.2 = 30.0 → Moderate. The ML classifier agrees at 72 %." |
| 2:05 | Click **Pond crash** | "Everything past the limit at once: pH 9.5, oxygen 2.0, ammonia 0.10… Index 96.5 → Critical, and the Isolation Forest flags the combination as atypical. ML says Critical at 91 %." |
| 2:35 | Switch **Wording → Farmer**, click **Predict** | "Same verdict, different words: 'the water is not safe for the shrimp — act now' instead of pH units and ranges." |
| 3:00 | **Trends** | "Thirteen points, half an hour apart. The chart is the Pollution Index over time, so a slow rise is visible before any single reading is dangerous." |
| 3:30 | **Alerts** | "Anything not Safe opens an alert automatically. This is the list a farm worker would see; Mark read clears it." |
| 4:00 | **Models** | "Five classifiers, same split, same seed. XGBoost is what cross-validation picked. Honest numbers: 83.9 % accuracy, macro-F1 57.0 — and Critical recall is only 7.1 %." |
| 4:35 | Point at the per-class table | "That is not hidden. Critical is 5 % of the data, and 54 % of those labels are noise we injected, so no model can exceed 43.5 % recall on it. We report the ceiling next to the result." |
| 5:00 | **Pipeline** | "Ingest → index → ML check → anomaly → drift → fusion → explanation. The index decides the band; anomaly and drift can only escalate one level, never downgrade." |
| 5:20 | **What-if → Download CSV** | "The farm gets a CSV: timestamp, seven parameters, index, classification. It matches `/api/history` row for row." |
| 5:40 | Reload the page | "The token lives in memory, so a reload signs you out. State is in-memory too: restarting the API reseeds the demo." |

---

## 2. Questions you will be asked

**"Is this real pond data?"**
No. The data is synthetic: 5,400 rows, 1,800 per species, with 6 % label noise. The labels are
derived from the same species ranges that build the features, so the accuracy measures internal
consistency with that rule, not field accuracy. Integrating a real dataset is the next step
(Mendeley `y78ty2g293` and Kaggle `apgopi/pondsdata` are the two candidates).

**"Paper [2]/[6] reports 91–99 %. Why is yours only 83 %?"**
Two reasons, both deliberate. We inject 6 % label noise, so a perfect model cannot score 100 %; and
we select and report with **macro-F1 on the training split only**, not test accuracy. A 99 % score
on a rule-derived dataset usually means the label leaked into the features. We keep a guard test
that fails any model reaching 99.5 % accuracy, so that mistake cannot ship.

**"Critical recall is 7 %. Isn't that useless?"**
For a real farm, yes — and we say so. Two things are true: Critical is 5 % of the data, and random
label flipping invented 53.7 % of the Critical labels, so the theoretical maximum recall is 43.5 %.
The model lands below that cap. Fixing it needs a real dataset and a resampling/threshold study —
oversampling Critical to 10/20/33 % was tried and did not help.

**"Then why trust the app at all?"**
The app's verdict does not come from the classifier. The Pollution Index (a transparent weighted
rule) decides the band; the ML label is advisory and shown with a consistency note when it
disagrees. So a weak Critical recall affects the advisory badge, not the safety decision.

**"Why XGBoost when SVM has the better mean macro-F1?"**
Selection is per seed: stratified 5-fold CV macro-F1 on the training split. At seed 42 XGBoost wins
(59.83 vs 58.82). Across seeds 42/43/44, SVM has the best mean macro-F1 (59.0 vs 57.56) while
XGBoost has the best accuracy (83.49 vs 81.94). Both are reported; we did not pick the model that
looked best on the test set.

**"What is new compared with existing IoT water-quality systems?"**
Five things the literature review found missing: one combined 0–100 index instead of seven separate
threshold checks; drift (slow trend) separated from spikes; species-specific safe ranges; a
leakage-free evaluation with the ceiling stated; and a plain-language explanation with corrective
actions. And it runs with no hardware — a sensor feed can replace manual input without touching the
decision logic.

**"Why did a healthy reading show Moderate once?"**
That is the drift detector: the pond had been moving towards a limit, so the system escalates one
level as an early warning even though today's snapshot is inside every range. The explanation line
names the parameter and the direction. With the current seed all three ponds open Safe.

**"What happens if a sensor sends garbage?"**
Input bounds reject out-of-range or non-finite values with HTTP 422 (never a 500). Inside the
bounds, the Isolation Forest flags unusual combinations and the trend check flags drift; both only
escalate, never downgrade.

**"Is it secure?"**
Demo-grade, and we say so: JWT with a 24-hour expiry, login rate-limited to 5 attempts per minute,
PBKDF2-SHA256 password hash, CORS locked to localhost, parameter bounds, security headers. Not
production: state is in memory, the secret falls back to a development value unless
`AQUASENTINEL_SECRET` is set, and there is no user management.

**"What did you actually test?"**
128 automated tests at 95 % coverage, run from `backend/`; plus 25 live API checks
(`scripts/smoke_api.py`) and 20 frontend checks including a headless render (`scripts/check_frontend.py`).
A recorded end-to-end browser run is in `docs/RUN_REPORT.md`.

**"How would this scale to a real farm?"**
Replace the in-memory store with SQLite/Postgres, add a sensor ingestion endpoint with
authentication, train on the farm's own history for the anomaly model, and keep the index and fusion
rules unchanged — they are the interpretable part.

---

## 3. If something goes wrong

| symptom | fix |
|---|---|
| Badge says "API offline" | backend not running, or on another port. Restart it, reload. |
| First page load hangs ~60 s | cold start is training the models. Wait; it only happens once per clean checkout. |
| A scenario gives a different band than the table | the pond's history has drifted during the session (each prediction is stored). Restart the API to reseed, then reload. |
| CSV button does nothing | you are signed out (401 clears the token and re-opens the dialog). Sign in again. |
| Charts empty | Chart.js is loaded from cdnjs — no internet, no chart. The rest of the page still works. |

---

## 4. Do not claim

- IoT hardware, sensors, or a deployed farm pilot — there is none.
- A real dataset — the evaluation is synthetic.
- 70 %+ Critical recall — the measured ceiling is 43.5 %.
- SHAP, PDF export, or a mobile app — not implemented.
- Production security — it is a demo-grade build.
