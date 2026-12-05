"""API tests for AquaSentinel+ (TestClient, no running server, no network)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Must be set before ``main`` is imported by the fixtures below.
os.environ["AQUASENTINEL_SKIP_TRAIN"] = "1"
os.environ["AQUASENTINEL_SECRET"] = "test-secret"
# A developer's real provider key or local .env.local must never reach a test.
os.environ["AQUASENTINEL_SKIP_ENV_FILE"] = "1"
os.environ.pop("AQUASENTINEL_LLM_API_KEY", None)

DEMO_EMAIL = "admin@aquasentinel.demo"
DEMO_PASSWORD = "demo1234"

VALID = {
    "ph": 7.9,
    "do": 6.2,
    "ammonia": 0.03,
    "nitrate": 9.0,
    "turbidity": 33.0,
    "temperature": 28.5,
    "salinity": 18.0,
}


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    from data_generator import generate_dataset
    from anomaly_detector import train_anomaly_detectors
    from model_training import train_and_evaluate

    directory = tmp_path_factory.mktemp("models")
    os.environ["AQUASENTINEL_MODEL_DIR"] = str(directory)
    frame = generate_dataset(n_per_species=250)
    train_and_evaluate(frame, output_dir=directory, cv_folds=3)
    train_anomaly_detectors(frame, output_dir=directory)
    return directory


@pytest.fixture(scope="session")
def client(models_dir):
    from main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _reset_rate_limit(client):
    import main

    main._login_attempts.clear()
    main._assistant_attempts.clear()
    yield
    main._login_attempts.clear()
    main._assistant_attempts.clear()


@pytest.fixture
def token(client):
    response = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
    assert response.status_code == 200
    return response.json()["access_token"]


@pytest.fixture
def auth(token):
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------------------ auth


def test_login_success_shape(client):
    body = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD}).json()
    assert body["token_type"] == "bearer"
    assert body["name"] == "Thirumalai K"
    assert body["role"] == "admin"
    assert body["access_token"]


def test_login_failure_is_401_without_leaking_details(client):
    response = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": "wrong"})
    assert response.status_code == 401
    assert "wrong" not in response.text.lower()


def test_sixth_login_attempt_is_rate_limited(client):
    for _ in range(5):
        client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": "wrong"})
    response = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
    assert response.status_code == 429
    # A throttled client needs to know when to come back.
    assert response.headers["Retry-After"] == "60"


def test_me_requires_a_token(client):
    assert client.get("/api/auth/me").status_code == 401


def test_invalid_token_is_rejected(client):
    response = client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-token"})
    assert response.status_code == 401


def test_expired_token_is_rejected(client):
    import main

    expired = {
        "sub": DEMO_EMAIL,
        "name": "x",
        "role": "admin",
        "exp": datetime.now(timezone.utc) - timedelta(hours=1),
    }
    token = __import__("jwt").encode(expired, main.SECRET_KEY, algorithm="HS256")
    response = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


@pytest.mark.parametrize(
    "path",
    ["/api/ponds", "/api/alerts", "/api/history/pond_a", "/api/report/csv/pond_a"],
)
def test_protected_routes_need_auth(client, path):
    assert client.get(path).status_code == 401


# --------------------------------------------------------------- public data


def test_health_is_derived_from_the_leaderboard(client, models_dir):
    board = json.loads((models_dir / "leaderboard.json").read_text(encoding="utf-8"))
    body = client.get("/api/health").json()
    assert body["model_version"] == board["best_model"]
    assert body["dataset_size"] == board["dataset_size"]
    assert body["trained_models"] == len(board["leaderboard"])


def test_species_and_metrics_endpoints(client):
    species = client.get("/api/species").json()
    assert [item["id"] for item in species] == ["shrimp", "tilapia", "carp"]
    metrics = client.get("/api/model/metrics").json()
    assert "leaderboard" in metrics and "best_model" in metrics


def test_species_ranges_match_the_configuration(client):
    """The dashboard builds its demo scenarios from this endpoint, so it must
    agree with species_config exactly (no second copy of the table)."""
    from species_config import PARAMETERS, SPECIES_PROFILES

    for species_id, profile in SPECIES_PROFILES.items():
        body = client.get(f"/api/species/{species_id}/ranges").json()
        assert body["id"] == species_id
        assert body["label"] == profile["label"]
        assert set(body["ranges"]) == set(PARAMETERS)
        for parameter, (low, high) in profile["ranges"].items():
            assert body["ranges"][parameter] == {"min": low, "max": high}

    assert client.get("/api/species/unknown/ranges").status_code == 404


def test_security_headers_present(client):
    response = client.get("/api/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    # Verdicts and tokens must not be stored by a shared cache.
    assert response.headers["Cache-Control"] == "no-store"


# ------------------------------------------------------------------ predict


@pytest.mark.parametrize("pond_id", ["pond_a", "pond_b", "pond_c"])
def test_predict_each_pond(client, auth, pond_id):
    response = client.post("/api/predict", json={"pond_id": pond_id, **VALID}, headers=auth)
    assert response.status_code == 200
    body = response.json()
    assert body["pond"]["id"] == pond_id
    assert body["final_classification"] in {"Safe", "Moderate", "Critical"}
    assert body["recommendations"]
    assert "consistency_note" in body


def test_predict_boundary_values_are_accepted(client, auth):
    payload = {"pond_id": "pond_a", "ph": 0.0, "do": 0.0, "ammonia": 0.0, "nitrate": 0.0,
               "turbidity": 0.0, "temperature": 0.0, "salinity": 0.0}
    assert client.post("/api/predict", json=payload, headers=auth).status_code == 200
    payload = {"pond_id": "pond_a", "ph": 14.0, "do": 20.0, "ammonia": 10.0, "nitrate": 500.0,
               "turbidity": 1000.0, "temperature": 50.0, "salinity": 60.0}
    assert client.post("/api/predict", json=payload, headers=auth).status_code == 200


@pytest.mark.parametrize(
    "override",
    [
        {"ph": -1},
        {"do": 21},
        {"ammonia": 11},
        {"nitrate": -5},
        {"temperature": 51},
        {"ph": "not-a-number"},
        {"salinity": "nan"},
    ],
)
def test_invalid_predict_payloads_are_422_not_500(client, auth, override):
    payload = {"pond_id": "pond_a", **VALID, **override}
    response = client.post("/api/predict", json=payload, headers=auth)
    assert response.status_code == 422
    assert response.status_code != 500


def test_missing_field_is_422(client, auth):
    payload = {"pond_id": "pond_a", "ph": 7.5}
    assert client.post("/api/predict", json=payload, headers=auth).status_code == 422


def test_unknown_pond_is_404(client, auth):
    payload = {"pond_id": "pond_z", **VALID}
    assert client.post("/api/predict", json=payload, headers=auth).status_code == 404


def test_invalid_mode_is_422(client, auth):
    payload = {"pond_id": "pond_a", **VALID, "mode": "pirate"}
    assert client.post("/api/predict", json=payload, headers=auth).status_code == 422


def test_species_comes_from_the_pond_not_the_body(client, auth):
    payload = {"pond_id": "pond_a", "species": "carp", **VALID}
    body = client.post("/api/predict", json=payload, headers=auth).json()
    assert body["pond"]["species"] == "shrimp"


# ------------------------------------------------------------------- trend


def test_missing_anomaly_models_are_trained_even_when_the_classifier_exists(monkeypatch, tmp_path):
    """A present ``best_model.pkl`` used to skip the Isolation Forests entirely."""
    import main

    calls = {"classifier": 0, "anomaly": 0}

    def fake_train_classifier(frame, output_dir="models", seed=42, **kwargs):
        calls["classifier"] += 1

    def fake_train_anomaly(frame, output_dir="models", seed=42, **kwargs):
        calls["anomaly"] += 1
        for species in ("shrimp", "tilapia", "carp"):
            (Path(output_dir) / f"anomaly_{species}.pkl").write_bytes(b"stub")

    (tmp_path / "best_model.pkl").write_bytes(b"stub")
    (tmp_path / "leaderboard.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AQUASENTINEL_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("AQUASENTINEL_SKIP_TRAIN", raising=False)
    monkeypatch.setattr(main, "load_for_training", lambda source, seed: object())
    monkeypatch.setattr(main, "train_and_evaluate", fake_train_classifier)
    monkeypatch.setattr(main, "train_anomaly_detectors", fake_train_anomaly)

    main.ensure_artifacts()
    assert calls == {"classifier": 0, "anomaly": 1}

    main.ensure_artifacts()
    assert calls == {"classifier": 0, "anomaly": 1}, "complete artifacts must not retrain"


def test_trend_sees_the_reading_being_judged(client, auth):
    """Three readings must be enough: the current one counts towards the slope."""
    import main

    main.HISTORY["pond_b"].clear()
    base = {"ph": 8.0, "do": 6.5, "nitrate": 10.0, "turbidity": 30.0,
            "temperature": 28.0, "salinity": 5.0}
    # Tilapia ammonia range is 0-0.10; rise steadily towards the upper bound,
    # ending inside the outer quarter where the drift warning applies.
    for ammonia in (0.010, 0.045, 0.080):
        response = client.post(
            "/api/predict",
            json={"pond_id": "pond_b", **base, "ammonia": ammonia},
            headers=auth,
        )
        assert response.status_code == 200
        body = response.json()
        if ammonia == 0.080:
            assert body["trend_warnings"], body
            assert any("ammonia" in warning for warning in body["trend_warnings"])
            assert body["final_classification"] != "Safe"
        else:
            assert body["trend_warnings"] == []


def test_history_never_exceeds_the_window(client, auth):
    import main

    main.HISTORY["pond_c"].clear()
    for _ in range(9):
        client.post("/api/predict", json={"pond_id": "pond_c", **VALID}, headers=auth)
    history = main._history_with_current("pond_c", VALID, limit=6)
    assert len(history) == 6
    assert history[-1] is VALID


# ------------------------------------------------------------------- alerts


def test_alerts_are_created_only_for_non_safe(client, auth):
    before = len(client.get("/api/alerts", headers=auth).json())
    bad = {"pond_id": "pond_a", "ph": 14.0, "do": 0.0, "ammonia": 9.0, "nitrate": 490.0,
           "turbidity": 990.0, "temperature": 49.0, "salinity": 59.0}
    body = client.post("/api/predict", json=bad, headers=auth).json()
    assert body["final_classification"] != "Safe"
    after = client.get("/api/alerts", headers=auth).json()
    assert len(after) == before + 1
    assert after[0]["classification"] != "Safe"


def test_mark_alert_read_and_unknown_alert(client, auth):
    alert = client.get("/api/alerts", headers=auth).json()[0]
    response = client.patch(f"/api/alerts/{alert['id']}/read", headers=auth)
    assert response.status_code == 200
    assert response.json()["read"] is True
    assert client.patch("/api/alerts/999999/read", headers=auth).status_code == 404


# --------------------------------------------------------------------- CSV


def test_csv_header_and_row_count(client, auth):
    history = client.get("/api/history/pond_a", headers=auth).json()
    response = client.get("/api/report/csv/pond_a", headers=auth)
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    lines = [line for line in response.text.splitlines() if line.strip()]
    assert lines[0] == (
        "timestamp,ph,do,ammonia,nitrate,turbidity,temperature,salinity,pollution_index,classification"
    )
    assert len(lines) - 1 == len(history)


def test_csv_unknown_pond_is_404(client, auth):
    assert client.get("/api/report/csv/pond_z", headers=auth).status_code == 404


# ----------------------------------------------------------------- seeding


def test_seeded_history_is_backdated_half_an_hour_apart():
    """Twelve identical timestamps made the demo chart look broken."""
    import main

    for entries in main.HISTORY.values():
        entries.clear()
    main.seed_demo_state()

    for pond_id, entries in main.HISTORY.items():
        stamps = [datetime.fromisoformat(entry["timestamp"]) for entry in entries]
        assert len(stamps) == main.SEED_HISTORY_COUNT, pond_id
        assert stamps == sorted(stamps), pond_id
        span = stamps[-1] - stamps[0]
        assert span == timedelta(minutes=30 * (main.SEED_HISTORY_COUNT - 1))
    assert main.ALERTS, "the drifting ponds must raise alerts"
    assert all(alert["timestamp"] for alert in main.ALERTS)


def test_seeded_alerts_do_not_repeat_the_same_state():
    """A seeded drift used to raise one near-identical alert per reading, so the
    demo opened on a wall of six "Moderate, Pollution Index 0.0" entries."""
    import main

    for entries in main.HISTORY.values():
        entries.clear()
    main.ALERTS.clear()
    main.seed_demo_state()

    for pond_id in main.PONDS:
        states = [
            alert["classification"]
            for alert in reversed(main.ALERTS)
            if alert["pond_id"] == pond_id
        ]
        assert len(states) == len(set(states)), (pond_id, states)
    assert len(main.ALERTS) <= 2 * len(main.PONDS)


# --------------------------------------------------------------- assistant


@pytest.fixture
def rules_only(monkeypatch):
    """Force the assistant onto the deterministic rules path."""
    import assistant

    monkeypatch.delenv("AQUASENTINEL_LLM_API_KEY", raising=False)
    monkeypatch.setattr(assistant, "_env_file_loaded", True)
    return assistant


@pytest.fixture
def stubbed_provider(monkeypatch):
    """Configure a fake OpenAI-compatible provider and capture its prompt."""
    import assistant

    monkeypatch.setenv("AQUASENTINEL_LLM_API_KEY", "gsk_test_key_not_a_real_secret")
    monkeypatch.setenv("AQUASENTINEL_LLM_MODEL", "test-model")
    monkeypatch.setattr(assistant, "_env_file_loaded", True)
    captured: dict = {}

    def fake_post(url, payload, headers, timeout):
        captured["payload"] = payload
        captured["url"] = url
        return {"choices": [{"message": {"content": "Stubbed provider reply."}}]}

    monkeypatch.setattr(assistant, "_post_json", fake_post)
    return captured


def test_assistant_endpoints_require_auth(client):
    assert client.get("/api/assistant/status").status_code == 401
    assert client.post("/api/assistant/chat", json={"pond_id": "pond_a", "message": "hi"}).status_code == 401


def test_assistant_status_reports_an_unconfigured_provider(client, auth, rules_only):
    body = client.get("/api/assistant/status", headers=auth).json()
    assert body == {"configured": False, "model": None, "provider": None}


def test_assistant_status_never_returns_the_key(client, auth, stubbed_provider):
    response = client.get("/api/assistant/status", headers=auth)
    assert response.status_code == 200
    assert response.json()["configured"] is True
    assert response.json()["model"] == "test-model"
    assert "gsk_test_key" not in response.text


def test_assistant_chat_answers_from_rules_without_a_key(client, auth, rules_only):
    response = client.post(
        "/api/assistant/chat",
        json={"pond_id": "pond_a", "message": "What can I do to solve this problem?"},
        headers=auth,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "rules"
    assert body["model"] is None
    assert body["pond_id"] == "pond_a"
    assert body["classification"] in {"Safe", "Moderate", "Critical"}
    assert body["reply"].strip()
    assert body["disclaimer"] in body["reply"]


def test_assistant_chat_uses_the_provider_and_grounds_the_prompt(client, auth, stubbed_provider):
    response = client.post(
        "/api/assistant/chat",
        json={
            "pond_id": "pond_b",
            "message": "Ammonia looks high, what now?",
            "mode": "farmer",
            "history": [{"role": "user", "content": "hello"}],
        },
        headers=auth,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "llm"
    assert body["model"] == "test-model"
    assert body["reply"] == "Stubbed provider reply."
    system = stubbed_provider["payload"]["messages"][0]["content"]
    assert "Pond B" in system
    assert "tilapia" in system.lower()
    assert "Recommended actions" in system


def test_assistant_chat_unknown_pond_is_404(client, auth, rules_only):
    response = client.post(
        "/api/assistant/chat", json={"pond_id": "pond_z", "message": "hi"}, headers=auth
    )
    assert response.status_code == 404


def test_assistant_chat_without_history_is_409(client, auth, rules_only):
    import main

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setitem(main.HISTORY, "pond_c", [])
        response = client.post(
            "/api/assistant/chat", json={"pond_id": "pond_c", "message": "hi"}, headers=auth
        )
    assert response.status_code == 409


@pytest.mark.parametrize(
    "payload",
    [
        {"pond_id": "pond_a", "message": ""},
        {"pond_id": "pond_a", "message": "   "},
        {"pond_id": "pond_a", "message": "x" * 1201},
        {"pond_id": "pond_a", "message": "hi", "mode": "pirate"},
        {"pond_id": "pond_a", "message": "hi", "history": [{"role": "system", "content": "x"}]},
        {
            "pond_id": "pond_a",
            "message": "hi",
            "history": [{"role": "user", "content": "x"}] * 7,
        },
    ],
)
def test_assistant_chat_rejects_bad_payloads_with_422(client, auth, rules_only, payload):
    response = client.post("/api/assistant/chat", json=payload, headers=auth)
    assert response.status_code == 422


def test_assistant_chat_is_rate_limited(client, auth, rules_only):
    import main

    for _ in range(main.ASSISTANT_MAX_REQUESTS):
        response = client.post(
            "/api/assistant/chat", json={"pond_id": "pond_a", "message": "status"}, headers=auth
        )
        assert response.status_code == 200
    blocked = client.post(
        "/api/assistant/chat", json={"pond_id": "pond_a", "message": "status"}, headers=auth
    )
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == str(main.ASSISTANT_WINDOW_SECONDS)


def test_assistant_chat_does_not_echo_the_provider_key(client, auth, stubbed_provider):
    response = client.post(
        "/api/assistant/chat", json={"pond_id": "pond_a", "message": "status"}, headers=auth
    )
    assert "gsk_test_key_not_a_real_secret" not in response.text

