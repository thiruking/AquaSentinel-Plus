"""AquaSentinel+ FastAPI application.

Run from ``backend/`` so the relative ``models/`` paths resolve:

    uvicorn main:app --reload --port 8000

Storage is in-memory (PONDS / HISTORY / ALERTS) and resets on restart. The demo
account is ``admin@aquasentinel.demo`` / ``demo1234``; its password is stored as
a salted PBKDF2 hash and compared in constant time.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import logging
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import jwt
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

from anomaly_detector import train_anomaly_detectors
from assistant import answer as assistant_answer
from assistant import get_config as assistant_config
from classifier import classify_reading
from data_loader import load_for_training
from model_training import train_and_evaluate
from recommendations import get_recommendations
from species_config import PARAMETERS, SEED, SPECIES_PROFILES

logger = logging.getLogger("aquasentinel")
logging.basicConfig(level=logging.INFO)

DEV_SECRET = "dev-only-secret-change-me"
SECRET_KEY = os.environ.get("AQUASENTINEL_SECRET", DEV_SECRET)
if SECRET_KEY == DEV_SECRET:
    logger.warning(
        "AQUASENTINEL_SECRET is not set - using an insecure development secret. "
        "Set it before exposing this API."
    )

ALGORITHM = "HS256"
TOKEN_HOURS = 24

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "AQUASENTINEL_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

LOGIN_WINDOW_SECONDS = 60
LOGIN_MAX_ATTEMPTS = 5
_login_attempts: dict[str, list[float]] = defaultdict(list)

# The assistant calls a paid/free-tier provider, so it is rate limited per user
# rather than per IP: one shared demo login should not exhaust the quota.
ASSISTANT_WINDOW_SECONDS = 60
ASSISTANT_MAX_REQUESTS = 20
_assistant_attempts: dict[str, list[float]] = defaultdict(list)

_bearer = HTTPBearer(auto_error=False)

PBKDF2_ROUNDS = 200_000


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split("$", 1)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return hmac.compare_digest(candidate.hex(), digest_hex)


USERS = {
    "admin@aquasentinel.demo": {
        "password_hash": _hash_password("demo1234"),
        "name": "Thirumalai K",
        "role": "admin",
    }
}

PONDS = {
    "pond_a": {"id": "pond_a", "name": "Pond A", "species": "shrimp", "location": "Demo farm - north"},
    "pond_b": {"id": "pond_b", "name": "Pond B", "species": "tilapia", "location": "Demo farm - middle"},
    "pond_c": {"id": "pond_c", "name": "Pond C", "species": "carp", "location": "Demo farm - south"},
}

HISTORY: dict[str, list[dict]] = {pond_id: [] for pond_id in PONDS}
ALERTS: list[dict] = []
_alert_sequence = 0

# Twelve seeded readings per pond, half an hour apart, so the demo chart and the
# CSV export show a plausible time series instead of twelve identical timestamps.
SEED_HISTORY_COUNT = 12


class LoginRequest(BaseModel):
    email: str
    password: str


class PredictRequest(BaseModel):
    pond_id: str
    ph: float = Field(ge=0.0, le=14.0, allow_inf_nan=False)
    do: float = Field(ge=0.0, le=20.0, allow_inf_nan=False)
    ammonia: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)
    nitrate: float = Field(ge=0.0, le=500.0, allow_inf_nan=False)
    turbidity: float = Field(ge=0.0, le=1000.0, allow_inf_nan=False)
    temperature: float = Field(ge=0.0, le=50.0, allow_inf_nan=False)
    salinity: float = Field(ge=0.0, le=60.0, allow_inf_nan=False)
    mode: Literal["technical", "farmer"] = "technical"

    def reading(self) -> dict:
        return {parameter: getattr(self, parameter) for parameter in PARAMETERS}


class AssistantMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1200)


class AssistantRequest(BaseModel):
    pond_id: str
    message: str = Field(min_length=1, max_length=1200)
    mode: Literal["technical", "farmer"] = "farmer"
    history: list[AssistantMessage] = Field(default_factory=list, max_length=6)

    @field_validator("message")
    @classmethod
    def _message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Train missing artifacts and seed demo history before serving requests."""
    ensure_artifacts()
    seed_demo_state()
    yield


app = FastAPI(
    title="AquaSentinel+",
    description="Water-quality decision support for coastal aquaculture.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    # Verdicts and tokens must not sit in a shared cache.
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


def model_dir() -> Path:
    return Path(os.environ.get("AQUASENTINEL_MODEL_DIR", "models"))


def _load_leaderboard() -> dict | None:
    path = model_dir() / "leaderboard.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_artifacts() -> None:
    """Train classifiers and anomaly models if artifacts are missing.

    The checks are independent: training the classifiers (``model_training.py`` or
    ``evaluate.py --models``) used to satisfy the old early return, so the per-species
    Isolation Forests were never built and every reading reported
    "Anomaly model not trained yet." without anyone noticing.
    """
    if os.environ.get("AQUASENTINEL_SKIP_TRAIN") == "1":
        return
    directory = model_dir()
    have_classifier = (directory / "best_model.pkl").is_file() and (
        directory / "leaderboard.json"
    ).is_file()
    have_anomaly = all(
        (directory / f"anomaly_{species}.pkl").is_file() for species in SPECIES_PROFILES
    )
    if have_classifier and have_anomaly:
        return
    frame = load_for_training("synthetic", seed=SEED)
    logger.info("Training missing model artifacts in %s ...", directory)
    if not have_classifier:
        train_and_evaluate(frame, output_dir=directory, seed=SEED)
    if not have_anomaly:
        train_anomaly_detectors(frame, output_dir=directory, seed=SEED)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _create_alert(pond: dict, result: dict, timestamp: str | None = None) -> None:
    global _alert_sequence
    _alert_sequence += 1
    ALERTS.insert(
        0,
        {
            "id": _alert_sequence,
            "pond_id": pond["id"],
            "pond_name": pond["name"],
            "classification": result["final_classification"],
            "pollution_index": result["pollution_index"],
            "message": result["explanation"],
            "timestamp": timestamp or _now(),
            "read": False,
        },
    )


def _store(
    pond_id: str, reading: dict, result: dict, timestamp: str | None = None, notify: bool = True
) -> dict:
    entry = {
        "id": len(HISTORY[pond_id]) + 1,
        "timestamp": timestamp or _now(),
        "reading": reading,
        "result": result,
    }
    HISTORY[pond_id].append(entry)
    if notify and result["final_classification"] != "Safe":
        _create_alert(PONDS[pond_id], result, timestamp)
    return entry


def _recent_history(pond_id: str, limit: int = 6) -> list[dict]:
    return [entry["reading"] for entry in HISTORY[pond_id][-limit:]]


def _history_with_current(pond_id: str, reading: dict, limit: int = 6) -> list[dict]:
    """Return the last ``limit - 1`` stored readings followed by ``reading``.

    Trend detection must see the reading being judged. Passing only the stored
    history made every drift check lag one reading behind, so a pond could only
    be flagged once a *later* reading arrived.
    """
    return _recent_history(pond_id, max(limit - 1, 0)) + [reading]


def _sample_reading(species: str, rng: np.random.Generator) -> dict:
    from species_config import get_species_range

    reading = {}
    for parameter in PARAMETERS:
        low, high = get_species_range(species, parameter)
        center = (low + high) / 2.0
        width = max(high - low, 1e-6)
        value = rng.normal(center, 0.30 * width)
        if rng.random() < 0.12:
            value = high + rng.uniform(0.1, 0.6) * width
        reading[parameter] = round(max(0.0, float(value)), 3)
    return reading


def _seed_history(
    species: str, rng: np.random.Generator, count: int = 12, drift: dict | None = None
) -> list[dict]:
    """A gentle random walk around the species centre, used to seed the demo ponds.

    Independent draws (the earlier behaviour) gave the demo noisy four-point slopes, so
    a pond could open in Moderate with a Pollution Index of 0 just because a noisy slope
    happened to point at a bound. A walk keeps the opening state readable, and ``drift``
    lets one pond deteriorate on purpose so the trend section has something real to show.
    """
    from species_config import get_species_range

    values = {}
    for parameter in PARAMETERS:
        low, high = get_species_range(species, parameter)
        width = max(high - low, 1e-6)
        values[parameter] = (low + high) / 2.0 + rng.normal(0.0, 0.10 * width)

    history = []
    for _ in range(count):
        reading = {}
        for parameter in PARAMETERS:
            low, high = get_species_range(species, parameter)
            width = max(high - low, 1e-6)
            values[parameter] += rng.normal(0.0, 0.04 * width)
            if drift and parameter in drift:
                values[parameter] += drift[parameter] * width
            reading[parameter] = round(max(0.0, float(values[parameter])), 3)
        history.append(reading)
    return history


def seed_demo_state() -> None:
    """Seed 12 readings per demo pond once per process."""
    if any(HISTORY.values()):
        return
    rng = np.random.default_rng(SEED)
    # One pond per story: stable shrimp, tilapia with rising ammonia, carp with rising nitrate.
    plans = [None, {"ammonia": 0.04}, {"nitrate": 0.04}]
    started = datetime.now(timezone.utc) - timedelta(minutes=30 * (SEED_HISTORY_COUNT - 1))
    for pond, drift in zip(PONDS.values(), plans):
        readings = _seed_history(pond["species"], rng, count=SEED_HISTORY_COUNT, drift=drift)
        alerted = set()
        for step, reading in enumerate(readings):
            stamp = (started + timedelta(minutes=30 * step)).isoformat(timespec="seconds")
            result = classify_reading(
                reading,
                pond["species"],
                _history_with_current(pond["id"], reading),
                model_dir(),
            )
            # One alert per state, not one per reading: the seeded drift otherwise
            # fills the demo with near-identical "Moderate" alerts.
            classification = result["final_classification"]
            notify = classification != "Safe" and classification not in alerted
            if notify:
                alerted.add(classification)
            _store(pond["id"], reading, result, timestamp=stamp, notify=notify)


# ---------------------------------------------------------------- auth helpers


def _check_login_rate(ip: str) -> None:
    now = time.time()
    attempts = [stamp for stamp in _login_attempts[ip] if now - stamp < LOGIN_WINDOW_SECONDS]
    if len(attempts) >= LOGIN_MAX_ATTEMPTS:
        _login_attempts[ip] = attempts
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Try again in a minute.",
            headers={"Retry-After": str(LOGIN_WINDOW_SECONDS)},
        )
    attempts.append(now)
    _login_attempts[ip] = attempts


def _check_assistant_rate(who: str) -> None:
    now = time.time()
    attempts = [stamp for stamp in _assistant_attempts[who] if now - stamp < ASSISTANT_WINDOW_SECONDS]
    if len(attempts) >= ASSISTANT_MAX_REQUESTS:
        _assistant_attempts[who] = attempts
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many assistant messages. Wait a minute and try again.",
            headers={"Retry-After": str(ASSISTANT_WINDOW_SECONDS)},
        )
    attempts.append(now)
    _assistant_attempts[who] = attempts


def _issue_token(user: dict, email: str) -> str:
    payload = {
        "sub": email,
        "name": user["name"],
        "role": user["role"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> dict:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"email": payload.get("sub"), "name": payload.get("name"), "role": payload.get("role")}


# --------------------------------------------------------------------- routes


@app.post("/api/auth/login")
def login(request: LoginRequest, http_request: Request):
    client_ip = http_request.client.host if http_request.client else "unknown"
    _check_login_rate(client_ip)

    user = USERS.get(request.email.strip().lower())
    if user is None or not _verify_password(request.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    return {
        "access_token": _issue_token(user, request.email.strip().lower()),
        "token_type": "bearer",
        "name": user["name"],
        "role": user["role"],
    }


@app.get("/api/auth/me")
def me(user: dict = Depends(current_user)):
    return user


@app.get("/api/health")
def health():
    board = _load_leaderboard()
    if board is None:
        return {"status": "degraded", "model_version": None, "dataset_size": 0, "trained_models": 0}
    return {
        "status": "ok",
        "model_version": board["best_model"],
        "dataset_size": board["dataset_size"],
        "trained_models": len(board["leaderboard"]),
    }


@app.get("/api/species")
def species():
    from species_config import list_species

    return list_species()


@app.get("/api/species/{species_id}/ranges")
def species_ranges(species_id: str):
    """Safe ranges for one species, so the dashboard can build demo scenarios.

    Public like ``/api/species``: these are the documented assumptions in
    ``species_config`` and carry no user data. Returning them keeps the seven
    numbers in one place instead of copying the table into the JavaScript.
    """
    profile = SPECIES_PROFILES.get(species_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Unknown species")
    return {
        "id": species_id,
        "label": profile["label"],
        "ranges": {
            parameter: {"min": low, "max": high}
            for parameter, (low, high) in profile["ranges"].items()
        },
    }


@app.get("/api/ponds")
def ponds(user: dict = Depends(current_user)):
    items = []
    for pond in PONDS.values():
        entries = HISTORY[pond["id"]]
        items.append(
            {
                **pond,
                "latest_reading": entries[-1]["reading"] if entries else None,
                "latest_result": entries[-1]["result"] if entries else None,
            }
        )
    return items


@app.post("/api/predict")
def predict(request: PredictRequest, user: dict = Depends(current_user)):
    pond = PONDS.get(request.pond_id)
    if pond is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown pond")

    reading = request.reading()
    result = classify_reading(reading, pond["species"], _history_with_current(pond["id"], reading), model_dir())
    entry = _store(pond["id"], reading, result)

    return {
        "pond": pond,
        "reading": reading,
        "timestamp": entry["timestamp"],
        **result,
        "recommendations": get_recommendations(result["contributions"], result["final_classification"], request.mode),
    }


@app.get("/api/assistant/status")
def assistant_status(user: dict = Depends(current_user)):
    """Report whether the optional LLM provider is configured. Never returns the key."""
    config = assistant_config()
    return {
        "configured": config.configured,
        "model": config.model if config.configured else None,
        "provider": config.provider if config.configured else None,
    }


@app.post("/api/assistant/chat")
def assistant_chat(request: AssistantRequest, user: dict = Depends(current_user)):
    """Answer a question about the latest stored reading of one pond.

    The answer is grounded in the same classification result the dashboard
    shows. Without a provider key, or when the provider call fails, the
    response falls back to the deterministic rule-based answer instead of an
    error, so the panel still helps during a demo.
    """
    pond = PONDS.get(request.pond_id)
    if pond is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown pond")

    entries = HISTORY[pond["id"]]
    if not entries:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No readings for this pond yet. Run a prediction first.",
        )

    _check_assistant_rate(user.get("email") or "anonymous")

    latest = entries[-1]
    result = latest["result"]
    recommendations = get_recommendations(
        result["contributions"], result["final_classification"], request.mode
    )
    recent = [entry["result"]["pollution_index"] for entry in entries[-6:]]

    return assistant_answer(
        pond=pond,
        reading=latest["reading"],
        result=result,
        recommendations=recommendations,
        question=request.message,
        mode=request.mode,
        history=[message.model_dump() for message in request.history],
        recent_indices=recent,
    )


@app.get("/api/history/{pond_id}")
def history(pond_id: str, user: dict = Depends(current_user)):
    if pond_id not in PONDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown pond")
    return HISTORY[pond_id]


@app.get("/api/alerts")
def alerts(user: dict = Depends(current_user)):
    return ALERTS


@app.patch("/api/alerts/{alert_id}/read")
def mark_alert_read(alert_id: int, user: dict = Depends(current_user)):
    for alert in ALERTS:
        if alert["id"] == alert_id:
            alert["read"] = True
            return alert
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown alert")


@app.get("/api/model/metrics")
def model_metrics():
    board = _load_leaderboard()
    if board is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Metrics not available")
    return board


@app.get("/api/report/csv/{pond_id}")
def report_csv(pond_id: str, user: dict = Depends(current_user)):
    if pond_id not in PONDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown pond")

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["timestamp", "ph", "do", "ammonia", "nitrate", "turbidity", "temperature", "salinity",
         "pollution_index", "classification"]
    )
    for entry in HISTORY[pond_id]:
        reading = entry["reading"]
        writer.writerow(
            [entry["timestamp"]]
            + [reading[parameter] for parameter in PARAMETERS]
            + [entry["result"]["pollution_index"], entry["result"]["final_classification"]]
        )

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{pond_id}_report.csv"'},
    )


@app.post("/api/simulate/{pond_id}")
def simulate(pond_id: str, user: dict = Depends(current_user)):
    pond = PONDS.get(pond_id)
    if pond is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown pond")

    reading = _sample_reading(pond["species"], np.random.default_rng())
    result = classify_reading(reading, pond["species"], _history_with_current(pond_id, reading), model_dir())
    entry = _store(pond_id, reading, result)
    return {"pond": pond, "reading": reading, "timestamp": entry["timestamp"], **result}
