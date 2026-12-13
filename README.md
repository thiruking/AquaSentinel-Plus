# AquaSentinel+

[![CI](https://github.com/thiruking/AquaSentinel-Plus/actions/workflows/ci.yml/badge.svg)](https://github.com/thiruking/AquaSentinel-Plus/actions/workflows/ci.yml)
[![Pages](https://github.com/thiruking/AquaSentinel-Plus/actions/workflows/pages.yml/badge.svg)](https://thiruking.github.io/AquaSentinel-Plus/)
![Python](https://img.shields.io/badge/python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**Live 3D Demo:** https://thiruking.github.io/AquaSentinel-Plus/ *(runs client-side in Demo mode on GitHub Pages, or connects to FastAPI locally)*

Software-first water-quality decision support for coastal aquaculture (fish and shrimp ponds).
No IoT hardware is assumed: the data layer takes seven manual or simulated readings and can be
swapped for a real sensor feed without touching the decision logic.

Seven parameters — `ph`, `do` (mg/L), `ammonia` (mg/L), `nitrate` (mg/L), `turbidity` (NTU),
`temperature` (C), `salinity` (ppt) — for three species: **shrimp** (*P. vannamei*), **tilapia**
(*O. niloticus*) and **carp** (*C. carpio*).

> **Read this before quoting any result.** The training labels are derived from the same species
> ranges that generate the features, so accuracy here measures internal consistency with a
> documented rule plus injected label noise — not field accuracy on real ponds. The Critical class
> is rare and its recall is low; `backend/results/summary.md` prints the real per-class numbers and
> the label-noise ceiling that makes a high Critical recall unreachable on this dataset.

| 3D Ocean Hero | 3D Glass Aquarium & What-if |
|---|---|
| ![Dashboard home](docs/assets/dashboard-home.png) | ![3D Glass Aquarium](docs/assets/dashboard-ponds.png) |

## What it does

- **One interpretable score.** Seven parameters become a species-weighted Pollution Index (0–100)
  with a per-parameter contribution breakdown, instead of seven independent threshold checks.
- **Two kinds of bad news, separated.** A per-species Isolation Forest catches sudden spikes; trend
  analysis catches slow drift from the last six readings. Either escalates the verdict one level.
- **Species-aware advice.** Shrimp, tilapia and carp have different safe ranges, so the same water is
  judged differently and the corrective actions are written twice: technical and farmer wording.
- **Honest model comparison.** Five classifiers on one leakage-free split, selected by cross-validated
  macro-F1 — with per-class metrics and a measured label-noise ceiling published, not hidden.
- **Grounded assistant.** A chat panel answers "what can I do about this?" from the current verdict,
  its contributions and the rule engine's actions. With a provider key it uses an OpenAI-compatible
  model; without one it answers deterministically from the same data, so the demo never dead-ends.
- **3D Glass Aquarium & Ocean UI/UX.** Interactive Three.js 3D glass tank (`FishTank.glb`, CC-BY 3.0)
  with bounded 3D `BarramundiFish.glb` (CC0) swimmers that react live to **Safe**, **Moderate**, and
  **Critical** water states, paired with a responsive deep-ocean glassmorphism dashboard.

## Results at a glance

Synthetic data, 5 400 rows (1 800 per species), 6 % label noise, stratified 80/20 split, seeds
42/43/44. Model selection is stratified 5-fold CV macro-F1 on the **training split only**.

| Model | Accuracy % (mean ± std) | Macro F1 % (mean ± std) |
|---|---:|---:|
| **XGBoost (served at seed 42)** | **83.49 ± 0.29** | 57.56 ± 0.62 |
| SVM | 81.94 ± 0.35 | **59.0 ± 1.06** |
| k-NN | 83.64 ± 0.43 | 51.02 ± 0.75 |
| Random Forest | 82.47 ± 0.88 | 53.24 ± 0.97 |
| Decision Tree | 76.39 ± 3.11 | 52.58 ± 0.72 |

Served model at seed 42, per class: Critical P 17.39 / R 7.14, Moderate P 67.26 / R 72.12,
Safe P 90.17 / R 92.16. The Critical class is capped at **43.49 % recall** because random label
flipping invented 53.74 % of its labels — full tables and the ceiling are in
`backend/results/summary.md`, machine-readable values in `backend/results/metrics.json`, and the
figures in `backend/results/fig_*.png`.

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
  assistant.py          grounded pond Q&A (OpenAI-compatible LLM, deterministic rules fallback)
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
docs/PAPER_CLAIMS.md    every number the paper may quote, with its source file
docs/RUN_REPORT.md      recorded end-to-end browser run, with the downloaded CSV in docs/samples/
docs/SECURITY.md        security model, demo-grade limits, deployment checklist
docs/POND_DATA_COLLECTION.md  how to measure a real pond (14 days, dawn + dusk) and what to claim
docs/assets/            dashboard screenshots used by this README
scripts/                frontend checks, live API smoke test, pond-data checker, OGD fetcher,
                        Word-deliverable section inserter
backend/data/templates/ pond_readings_template.csv (raw data under backend/data/raw/ is git-ignored)
backend/results/        committed evaluation output: metrics.json, summary.md, 300-dpi figures
.github/workflows/ci.yml  tests + frontend checks on every push and pull request
CITATION.cff, .zenodo.json  citation metadata for the paper and a DOI deposit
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

The assistant works without a key: it answers from the rule engine. To let it use an
OpenAI-compatible model (Groq by default; OpenRouter and a local Ollama server also work), copy the
template and fill in the key. `.env.local` is git-ignored and is read at startup:

```bash
cp .env.example .env.local        # then set AQUASENTINEL_LLM_API_KEY
```

Check the provider without printing the key (from `backend/`):

```bash
python assistant.py --check
```

Demo account: `admin@aquasentinel.demo` / `demo1234`. Storage is in memory, so a restart resets
history and alerts.

Evaluate and test:

```bash
cd backend
python evaluate.py                # results/metrics.json + results/summary.md + figures
python evaluate.py --ceiling-only # refresh the class distribution and noise ceiling only
python -m pytest -q               # 165 passed
python -m pytest --cov=. --cov-report=term-missing
```

`evaluate.py` fits models in a temporary directory, so running a report never swaps the artifacts
`uvicorn` is serving. Pass `--models models` if you explicitly want the report run to write them.

Frontend checks (from the repository root; `--render` needs the API and static server running):

```bash
python scripts/check_frontend.py            # 24 static checks: node --check + structural invariants
python scripts/check_frontend.py --render   # 35 checks, also inspects the DOM in headless Edge/Chrome
python scripts/smoke_api.py                 # 36 live endpoint checks against :8000
python scripts/security_check.py            # 27 live security checks: auth, CORS, headers, bounds, limits
```

`scripts/check_frontend.py` and `scripts/smoke_api.py` are what CI runs without a browser driver;
the sign-in → predict → CSV path was clicked through by hand and is recorded in `docs/RUN_REPORT.md`.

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
| `GET /api/assistant/status` | yes | whether a provider key is configured (never the key) |
| `POST /api/assistant/chat` | yes | grounded answer about the latest reading; 20/min per user |
| `POST /api/simulate/{pond_id}` | yes | random realistic reading (not used by the dashboard) |

## Using real data

`data_loader.load_real_dataset()` accepts a CSV, maps columns through
`species_config.REAL_COLUMN_MAPPING` (including unit-suffixed headers such as `AMMONIA(mg/l)`),
drops duplicates, median-imputes up to half the *scored* parameters, clips impossible values, and
records every step in `df.attrs["cleaning_log"]`. If `label` and `pollution_index` are absent they
are derived from the species ranges.

A public file rarely carries all seven parameters. Name the ones it does have and the Pollution
Index renormalises its weights over that subset:

```bash
python evaluate.py --source real --path data/raw/your.csv \
    --parameters ph,do,ammonia,temperature
```

A parameter you list but the file does not contain still raises. The loader never invents a
column, because a median-filled whole column would be scored as if it had been measured.

### What the two public datasets actually are

Both were downloaded and checked on 2026-12-13. They are **not** bundled (the Mendeley file is
CC BY 4.0; the Kaggle archive publishes no licence) and `backend/data/raw/` is git-ignored.
`docs/DATA_NOTES.md` sections 4-5 carry the full audit; the headlines:

- **Neither carries measured pond samples.** The Mendeley authors state their rows were prepared
  from threshold values, and the Kaggle labels do not follow the Kaggle parameters.
- **The Kaggle `label_3class` is a pure dissolved-oxygen threshold rule.** The per-class DO ranges
  are disjoint and thresholding DO at the two midpoints reproduces the published label for
  **100.00%** of 50,000 readings; every other parameter manages 36-42%. Random Forest and Decision
  Tree therefore score 100% and are caught by the 99.5% accuracy guard. That is a dataset leak,
  not a result.
- Salinity is in neither file, so it is never imputed; six of seven parameters are used for Kaggle
  and four for Mendeley (its turbidity is a Secchi depth in cm, and its nitrate-family column is
  nitrite, so both are excluded).

Reproduce with `python experiments/real_data_study.py` (four experiments, writes
`backend/results/real/`) or `python evaluate.py --source real ...` (the standard report path, whose
external run is committed at `backend/results/real_eval/`).

### Collecting your own pond readings

The only route to a field claim is to measure a pond. `docs/POND_DATA_COLLECTION.md` is the
procedure (twice a day at dawn and dusk, 14 days, one species, same spot); the template is
`backend/data/templates/pond_readings_template.csv`.

```bash
cd backend
python ../scripts/check_pond_data.py data/raw/my_pond.csv   # 0 usable, 1 fix rows, 2 unreadable
python evaluate.py --source real --path data/raw/my_pond.csv \
    --parameters ph,do,ammonia,nitrate,turbidity,temperature,salinity
```

The checker reads the raw CSV before the loader clips anything, so a pH of 20 or an ammonia of -1
is reported as a unit error instead of being quietly clamped into a valid-looking row.

`scripts/fetch_water_data.py` pulls a government surface-water table from `data.gov.in` when
`DATA_GOV_IN_API_KEY` is set (registration is free). Such tables are station chemistry, usually
without salinity and never with an aquaculture label, so they suit the unlabelled anomaly path,
not a pond result. Without a key the script exits 2 and writes nothing.

The audit can be spliced into the Word deliverables with `scripts/add_paper_section.py`, which
builds the section from `results/*/metrics.json` so the documents cannot drift from the code.

## Known limitations

1. Labels are generated from the same ranges used to build the features, so the ML models largely
   relearn the Pollution Index rule. Real-field validation is still pending.
2. Severe class imbalance: Critical is a thin, rare region. Per-class recall is reported in
   `backend/results/summary.md`, together with the measured ceiling: random label flipping invents more than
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
8. The assistant is a convenience layer over the stored result, not part of the classifier. Its
   answer quality is **not** evaluated: there is no user study and no ground-truth answer set. With a
   provider key the wording comes from an external model, the reading and question are sent to that
   provider, and the answer can be wrong; the grounded context and the safety prompt reduce that risk
   but do not remove it. The rule-based fallback is deterministic and makes no network call.

## Project and paper

Mini-project, Saveetha Engineering College, Department of AI & ML (team 231). Mentor: Dr. P. Vijayan.
Authors on the conference paper: Dr. P. Vijayan, Thirumalai K, Harineesha, Saran.

`docs/PAPER_CLAIMS.md` lists every number the paper, report or slides may quote, with the file it
comes from, plus the claims that are **not** supported. `docs/DEMO_SCRIPT.md` is the six-minute
judge walkthrough and `docs/JUDGE_ONE_PAGER.md` is the printable handout.

## Citation

If you use this code or its results, cite the repository (and the conference paper once published).
Metadata lives in `CITATION.cff`, and `.zenodo.json` is ready for a Zenodo DOI deposit.

```bibtex
@misc{aquasentinelplus2026,
  author  = {Vijayan, P. and Thirumalai, K. and Harineesha and Saran},
  title   = {AquaSentinel+: software-first water-quality decision support for coastal aquaculture},
  year    = {2026},
  version = {1.0.0},
  note    = {MIT License},
  url     = {https://github.com/thiruking/AquaSentinel-Plus}
}
```

## Licence and data provenance

MIT — see [`LICENSE`](LICENSE). Code written for the AquaSentinel+ mini-project (Saveetha Engineering
College, Dept. of AI & ML). All evaluation data committed in this repository is synthetic and
generated by `backend/data_generator.py`; no real pond dataset is bundled, and no personal data is
processed. The external-data study's *results* are committed, but its source files are not: the
Kaggle archive publishes no licence and both archives are git-ignored under `backend/data/raw/`.
See `docs/DATA_NOTES.md` section 4 for the provenance and the one verified checksum.

3D frontend assets:
- `BarramundiFish.glb` — KhronosGroup `glTF-Sample-Assets` (**CC0 1.0 Public Domain**).
- `FishTank.glb` — *Fish Tank* by Chris Ross via Poly Pizza (**CC-BY 3.0**).
