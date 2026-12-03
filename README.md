# AquaSentinel+

Software-first water-quality decision support for coastal aquaculture (fish and shrimp ponds).
No IoT hardware is assumed: the data layer takes seven manual or simulated readings and can be
swapped for a real sensor feed without touching the decision logic.

Seven parameters — `ph`, `do` (mg/L), `ammonia` (mg/L), `nitrate` (mg/L), `turbidity` (NTU),
`temperature` (C), `salinity` (ppt) — for three species: **shrimp** (*P. vannamei*), **tilapia**
(*O. niloticus*) and **carp** (*C. carpio*).

> **Read this before quoting any result.** The training labels are derived from the same species
> ranges that generate the features, so accuracy here measures internal consistency with a
> documented rule plus injected label noise — not field accuracy on real ponds. The Critical class
> is rare and its recall is low; `results/summary.md` prints the real per-class numbers and the
> label-noise ceiling that makes a high Critical recall unreachable on this dataset.

## How a reading is judged

```
reading (7 params) + species
  -> Pollution Index   weighted deviation from that species' safe range -> 0..100 -> Safe/Moderate/Critical
  -> ML advisory       5 classifiers, scaler fitted on train only -> label + confidence
  -> Anomaly           per-species Isolation Forest -> is_anomaly
  -> Trend             slope over recent readings (needs >= 3) -> warnings
  -> Fusion            final = Pollution Index band; anomaly or trend escalates ONE level, never down
  -> Explanation + species-aware corrective actions (technical or farmer wording)
```

The final class is driven by the **Pollution Index band**. The ML label is reported next to it with
a `consistency_note` when the two disagree, because the index is the interpretable rule the project
argues for and the model is evidence, not authority.

Constants live in `backend/species_config.py` and `backend/pollution_index.py`:
weights sum to 1.0, bands cut at 30 and 60, deviations capped at 3 range-widths.

## Layout

```
backend/                see docs/ARCHITECTURE.md for the module contracts
  species_config.py     SEED, PARAMETERS, PARAMETER_WEIGHTS, per-species safe ranges, real-CSV column map
  pollution_index.py    calculate_pollution_index(), score_to_band()
  data_generator.py     synthetic dataset (1800 rows/species, seeded local RNG, label noise)
  data_loader.py        load_dataset(source="synthetic"|"real") + CSV cleaning log
  preprocessing.py      leakage-free split and scaling
  model_training.py     5 models, CV selection, artifacts + leaderboard.json
  anomaly_detector.py   per-species Isolation Forest
  trend_analysis.py     gradual-drift detection
  recommendations.py    technical / farmer corrective actions
  classifier.py         decision fusion
  main.py               FastAPI app (JWT auth, rate-limited login, CORS allow-list, validation)
  evaluate.py           writes results/metrics.json, results/summary.md, 300-dpi figures
  tests/                pytest suite
frontend/index.html     single-file dashboard (vanilla JS + Chart.js from cdnjs, SRI-pinned)
docs/ARCHITECTURE.md    layers, module contracts, request path, invariants
docs/API.md             endpoint reference, payloads, error codes, curl walkthrough
docs/DATA_NOTES.md      data provenance, label circularity, real-data cleaning contract
docs/DEMO_SCRIPT.md     six-minute judge walkthrough + the Q&A defence
docs/JUDGE_ONE_PAGER.md printable one-page summary (problem, method, results, limits)
docs/RUN_REPORT.md      recorded end-to-end browser run, with the downloaded CSV in docs/samples/
scripts/                frontend checks and live API smoke test
results/                generated evaluation output (git-ignored)
```

All backend paths are relative (`models/...`), so run every backend command **from `backend/`**.

## Run it

```bash
# from the repository root, once
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r backend/requirements.txt

# backend (terminal 1)
cd backend
python model_training.py          # optional: writes models/ if missing
uvicorn main:app --port 8000      # docs at http://localhost:8000/docs

# frontend (terminal 2)
cd frontend
python -m http.server 3000        # open http://localhost:3000
```

Demo account: `admin@aquasentinel.demo` / `demo1234`. Storage is in memory, so a restart resets
history and alerts.

Evaluate and test:

```bash
cd backend
python evaluate.py                # results/metrics.json + results/summary.md + figures
python evaluate.py --ceiling-only # refresh the class distribution and noise ceiling only
python -m pytest -q               # full suite
python -m pytest --cov=. --cov-report=term-missing
```

`evaluate.py` fits models in a temporary directory, so running a report never swaps the artifacts
`uvicorn` is serving. Pass `--models models` if you explicitly want the report run to write them.

Frontend checks (from the repository root; `--render` needs the API and static server running):

```bash
python scripts/check_frontend.py            # node --check + structural invariants
python scripts/check_frontend.py --render   # also inspects the DOM in headless Edge/Chrome
python scripts/smoke_api.py                 # 25 live endpoint checks against :8000
```

## API

Auth is `Authorization: Bearer <JWT>` (HS256, 24 h). Interactive docs: `/docs`.

| method + path | auth | notes |
|---|---|---|
| `POST /api/auth/login` | no | `{email, password}` -> token; 5 attempts per minute per IP, then 429 |
| `GET /api/auth/me` | yes | `{email, name, role}` |
| `GET /api/health` | no | model version and dataset size read from `models/leaderboard.json` |
| `GET /api/species` | no | `[{id, label}]` |
| `GET /api/ponds` | yes | three demo ponds with their latest reading and result |
| `POST /api/predict` | yes | `{pond_id, 7 params, mode?}`; species comes from the pond, not the body |
| `GET /api/history/{pond_id}` | yes | readings oldest first |
| `GET /api/alerts` | yes | newest first; created automatically for any non-Safe result |
| `PATCH /api/alerts/{id}/read` | yes | marks an alert read |
| `GET /api/model/metrics` | no | `models/leaderboard.json` |
| `GET /api/report/csv/{pond_id}` | yes | CSV download of one pond's history |
| `POST /api/simulate/{pond_id}` | yes | random realistic reading (not used by the dashboard) |

## Using real data

`data_loader.load_real_dataset()` accepts a CSV, maps columns through
`species_config.REAL_COLUMN_MAPPING`, drops duplicates, median-imputes up to half the parameters,
clips impossible values, and records every step in `df.attrs["cleaning_log"]`. If `label` and
`pollution_index` are absent they are derived from the species ranges.

Then:

```bash
python evaluate.py --source real --path data/raw/your.csv
```

Real datasets named in the project notes (Mendeley, Kaggle) are **not** bundled or integrated;
check each licence before adding one.

## Known limitations

1. Labels are generated from the same ranges used to build the features, so the ML models largely
   relearn the Pollution Index rule. Real-field validation is still pending.
2. Severe class imbalance: Critical is a thin, rare region. Per-class recall is reported in
   `results/summary.md`, together with the measured ceiling: random label flipping invents more than
   half of the Critical labels, so even a perfect model is capped well below 100% recall there.
   Refresh that section with `python evaluate.py --ceiling-only` (seconds, no retraining).
3. The synthetic generator implements **no** sensor noise and **no** boundary oversampling; the
   docstring says what the code does, not what the project would like.
4. Anomaly detectors are trained on the same simulated source, so they learn simulated normality.
5. Demo-grade security by design: environment-supplied JWT secret (an insecure default is used and
   warned about when unset), one in-memory user with a salted PBKDF2 hash, in-memory state, no
   database, no per-user data isolation, no refresh tokens.
6. `pytest` covers the rule engine, fusion, trend, anomaly, recommendations, the CSV loader and the
   API. The browser UI is not driven by a test framework: `scripts/check_frontend.py --render`
   inspects the rendered DOM in headless Edge/Chrome and `scripts/smoke_api.py` exercises every
   endpoint the dashboard calls, but sign-in → predict → CSV download is not clicked through
   automatically.
7. No SHAP, no PDF export, no IoT ingest endpoint. Do not claim them.

## Licence and data provenance

Code written for the AquaSentinel+ mini-project (Saveetha Engineering College, Dept. of AI & ML).
All evaluation data in this repository is synthetic and generated by `backend/data_generator.py`.
