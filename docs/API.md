# API reference

Base URL: `http://localhost:8000`. Interactive docs: `/docs` (OpenAPI: `/openapi.json`).

All responses are JSON except the CSV export. Authentication is a JWT bearer token
(HS256, 24 h), sent as `Authorization: Bearer <token>`.

Demo account: `admin@aquasentinel.demo` / `demo1234`.

## Conventions

- `401` — missing, malformed or expired token; login rate limit exceeded is `429`.
- `404` — unknown pond or alert id.
- `422` — validation failure (out-of-range value, wrong type, unknown `mode`, missing field).
- `500` — never expected for user input; the body is a generic `{"detail": "Internal server error"}`.
- Every response carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`.

## Authentication

### `POST /api/auth/login` — no auth

```json
{ "email": "admin@aquasentinel.demo", "password": "demo1234" }
```

`200`:

```json
{ "access_token": "eyJ...", "token_type": "bearer", "name": "Thirumalai K", "role": "admin" }
```

`401` on bad credentials (the message never distinguishes unknown email from wrong password).
Limited to 5 attempts per 60 s per client IP, then `429`.

### `GET /api/auth/me` — auth

```json
{ "email": "admin@aquasentinel.demo", "name": "Thirumalai K", "role": "admin" }
```

## Public metadata

### `GET /api/health`

Derived from `models/leaderboard.json`, never hard-coded:

```json
{ "status": "ok", "model_version": "XGBoost", "dataset_size": 5400, "trained_models": 5 }
```

`status` is `"degraded"` with zeroed fields when no leaderboard exists.

### `GET /api/species`

```json
[ { "id": "shrimp", "label": "Shrimp (P. vannamei)" }, ... ]
```

### `GET /api/species/{species_id}/ranges` - no auth

The species' safe ranges, used by the dashboard to build the one-click demo scenarios so the seven
numbers are not copied into JavaScript. `404` for an unknown species.

```json
{
  "id": "shrimp",
  "label": "Shrimp (P. vannamei)",
  "ranges": {
    "ph": { "min": 7.5, "max": 8.5 },
    "do": { "min": 5.0, "max": 8.0 },
    "ammonia": { "min": 0.0, "max": 0.05 },
    "nitrate": { "min": 0.0, "max": 20.0 },
    "turbidity": { "min": 25.0, "max": 45.0 },
    "temperature": { "min": 26.0, "max": 33.0 },
    "salinity": { "min": 10.0, "max": 30.0 }
  }
}
```

### `GET /api/model/metrics`

The full `leaderboard.json`: `best_model`, `dataset_size`, `n_train`, `n_test`, `cv_method`,
`class_labels`, `confusion_matrix`, `per_class_metrics`, `leaderboard[]`, `seed`, `accuracy_guard`.
`503` when the model has not been trained yet.

## Pond data (all require auth)

### `GET /api/ponds`

```json
[ { "id": "pond_a", "name": "Pond A", "species": "shrimp", "location": "Demo farm - north",
    "latest_reading": { "ph": 7.9, "...": 0 }, "latest_result": { "...": "..." } } ]
```

`latest_reading` / `latest_result` are `null` before the first reading.

### `POST /api/predict`

```json
{ "pond_id": "pond_a", "ph": 7.9, "do": 6.2, "ammonia": 0.03, "nitrate": 9.0,
  "turbidity": 33.0, "temperature": 28.5, "salinity": 18.0, "mode": "technical" }
```

| field | range |
|---|---|
| `ph` | 0–14 |
| `do` | 0–20 mg/L |
| `ammonia` | 0–10 mg/L |
| `nitrate` | 0–500 mg/L |
| `turbidity` | 0–1000 NTU |
| `temperature` | 0–50 °C |
| `salinity` | 0–60 ppt |
| `mode` | `technical` \| `farmer` (default `technical`) |

Species comes from the pond; any `species` in the body is ignored. `404` for an unknown pond.

`200` (shape the dashboard depends on):

```json
{
  "pond": { "id": "pond_a", "name": "Pond A", "species": "shrimp", "...": "..." },
  "reading": { "ph": 7.9, "...": 0 },
  "timestamp": "2026-12-03T13:20:11+00:00",
  "final_classification": "Moderate",
  "pollution_index": 34.2,
  "pollution_index_band": "Moderate",
  "contributions": {
    "ammonia": { "value": 0.11, "safe_range": [0.0, 0.05],
                 "deviation_pct": 120.0, "contribution_share_pct": 61.5 }
  },
  "ml_prediction": "Safe",
  "ml_confidence": 74.31,
  "anomaly": { "is_anomaly": false, "anomaly_score": -0.42, "reason": "..." },
  "trend_warnings": ["ammonia is rising towards its upper limit (0.11, safe 0-0.05)."],
  "consistency_note": "The ML model predicts Safe but the Pollution Index band is Moderate; the index band drives the final class.",
  "explanation": "Pollution Index 34.2 (Moderate); main contributors: ammonia (61.5%), do (22.0%).",
  "recommendations": [ { "parameter": "ammonia", "mode": "technical", "message": "..." } ]
}
```

`recommendations` always has at least one entry. `ml_prediction` may be `"unknown"` and
`ml_confidence` `null` when artifacts are absent — the verdict does not depend on them.

### `GET /api/history/{pond_id}`

```json
[ { "id": 1, "timestamp": "...", "reading": { "...": 0 }, "result": { "...": "..." } } ]
```

Oldest first. `404` for an unknown pond.

### `GET /api/alerts`

Newest first. An alert is created automatically for every non-Safe result.

```json
[ { "id": 7, "pond_id": "pond_a", "pond_name": "Pond A", "classification": "Moderate",
    "pollution_index": 34.2, "message": "...", "timestamp": "...", "read": false } ]
```

### `PATCH /api/alerts/{alert_id}/read`

Returns the updated alert with `"read": true`. `404` for an unknown id.

### `GET /api/report/csv/{pond_id}`

`text/csv` attachment named `{pond_id}_report.csv`, columns:

```
timestamp,ph,do,ammonia,nitrate,turbidity,temperature,salinity,pollution_index,classification
```

### `POST /api/simulate/{pond_id}`

Generates a random realistic reading for the pond's species, classifies it and stores it. Same body
as `/api/predict` minus the input fields, plus no `recommendations`. The dashboard does not call it.

## Pond assistant (all require auth)

### `GET /api/assistant/status`

```json
{ "configured": true, "model": "llama-3.3-70b-versatile", "provider": "api.groq.com" }
```

`configured` is `false` with `null` model/provider when no provider key is set. The key itself is
never returned.

### `POST /api/assistant/chat`

```json
{ "pond_id": "pond_a", "message": "What can I do to solve this problem?",
  "mode": "farmer", "history": [ { "role": "user", "content": "..." } ] }
```

| field | notes |
|---|---|
| `pond_id` | must exist and have at least one stored reading (`409` otherwise) |
| `message` | 1–1200 characters after trimming; blank is `422` |
| `mode` | `technical` \| `farmer` (default `farmer`); changes the wording on both the provider and the rule-based path |
| `history` | optional, at most 6 turns, roles restricted to `user` \| `assistant` |

`200`:

```json
{
  "reply": "Right now Pond A — Shrimp (P. vannamei) — is Critical at Pollution Index 100.0/100. ...",
  "source": "llm",
  "model": "llama-3.3-70b-versatile",
  "pond_id": "pond_a",
  "classification": "Critical",
  "pollution_index": 100.0,
  "disclaimer": "Advisory only. Re-measure before acting, and follow local aquaculture extension guidance for any treatment or dosage."
}
```

`source` is `llm` when an OpenAI-compatible provider answered, `rules` when no key is configured, and
`rules-fallback` when the provider was configured but the call failed. In the last two cases `model` is
`null` and the reply is built deterministically from the stored classification result and the same
recommendations the dashboard shows. Limited to 20 messages per 60 s per signed-in user, then `429`.

## Environment variables

| variable | default | purpose |
|---|---|---|
| `AQUASENTINEL_SECRET` | insecure dev value + warning | JWT signing key |
| `AQUASENTINEL_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | comma-separated allow-list |
| `AQUASENTINEL_MODEL_DIR` | `models` | where artifacts are read/written |
| `AQUASENTINEL_SKIP_TRAIN` | unset | `1` disables startup training (tests) |
| `AQUASENTINEL_LLM_API_KEY` | unset | provider key; enables the LLM answer path |
| `AQUASENTINEL_LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL |
| `AQUASENTINEL_LLM_MODEL` | `llama-3.3-70b-versatile` | model id sent to the provider |
| `AQUASENTINEL_LLM_TIMEOUT` | `20` | provider timeout in seconds |
| `AQUASENTINEL_LLM_MAX_TOKENS` | `420` | reply token cap |
| `AQUASENTINEL_SKIP_ENV_FILE` | unset | `1` disables `.env.local` loading (tests) |

## Curl walkthrough

```bash
TOKEN=$(curl -s -X POST localhost:8000/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"admin@aquasentinel.demo","password":"demo1234"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

curl -s localhost:8000/api/ponds -H "Authorization: Bearer $TOKEN"

curl -s -X POST localhost:8000/api/predict -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"pond_id":"pond_a","ph":7.9,"do":6.2,"ammonia":0.03,"nitrate":9,"turbidity":33,"temperature":28.5,"salinity":18}'

curl -s -o pond_a.csv localhost:8000/api/report/csv/pond_a -H "Authorization: Bearer $TOKEN"

curl -s -X POST localhost:8000/api/assistant/chat -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"pond_id":"pond_a","message":"What can I do to solve this problem?","mode":"farmer"}'
```
