"""End-to-end API smoke test against a running server.

The dashboard talks to exactly these endpoints, so this is the functional check
that the UI's data path works (the browser itself is only checked statically by
``scripts/check_frontend.py``).

Usage (server must already be running on :8000)::

    python scripts/smoke_api.py --base http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys

import httpx

READING = {
    "ph": 7.9,
    "do": 6.2,
    "ammonia": 0.03,
    "nitrate": 9.0,
    "turbidity": 33.0,
    "temperature": 28.5,
    "salinity": 18.0,
}
BAD_READING = {
    "ph": 14.0,
    "do": 0.2,
    "ammonia": 6.0,
    "nitrate": 300.0,
    "turbidity": 600.0,
    "temperature": 44.0,
    "salinity": 55.0,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base, timeout=30.0)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))

    health = client.get("/api/health").json()
    check("health reports a trained model", health.get("status") == "ok", str(health))
    check("health dataset size is the real dataset", health.get("dataset_size") == 5400, str(health))
    check("health counts five models", health.get("trained_models") == 5, str(health))

    check("protected route without token is 401", client.get("/api/ponds").status_code == 401)

    login = client.post(
        "/api/auth/login",
        json={"email": "admin@aquasentinel.demo", "password": "demo1234"},
    )
    check("demo login works", login.status_code == 200, login.text[:120])
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    check("me returns the demo user", client.get("/api/auth/me", headers=headers).json()["name"] == "Thirumalai K")

    ponds = client.get("/api/ponds", headers=headers).json()
    check("three ponds", [pond["id"] for pond in ponds] == ["pond_a", "pond_b", "pond_c"])
    check("ponds carry latest results", all(pond["latest_result"] for pond in ponds))

    safe = client.post("/api/predict", json={"pond_id": "pond_a", **READING}, headers=headers)
    check("predict returns 200", safe.status_code == 200, safe.text[:200])
    body = safe.json()
    check("predict has every dashboard field", {
        "final_classification", "pollution_index", "explanation", "ml_prediction",
        "ml_confidence", "anomaly", "trend_warnings", "consistency_note", "recommendations",
    }.issubset(body))
    check("shrimp pond overrides any body species", body["pond"]["species"] == "shrimp")

    bad = client.post("/api/predict", json={"pond_id": "pond_a", **BAD_READING}, headers=headers).json()
    check("a ruined pond is not Safe", bad["final_classification"] != "Safe", bad["final_classification"])
    check("a ruined pond gets actions", bool(bad["recommendations"]))
    check("farmer mode is accepted",
          client.post("/api/predict", json={"pond_id": "pond_a", **READING, "mode": "farmer"},
                      headers=headers).status_code == 200)
    check("out-of-range payload is 422",
          client.post("/api/predict", json={"pond_id": "pond_a", **READING, "ph": 99},
                      headers=headers).status_code == 422)
    check("unknown pond is 404",
          client.post("/api/predict", json={"pond_id": "pond_z", **READING},
                      headers=headers).status_code == 404)

    alerts = client.get("/api/alerts", headers=headers).json()
    check("alerts were raised", len(alerts) > 0, f"{len(alerts)} alerts")
    unread = next((alert for alert in alerts if not alert["read"]), None)
    if unread:
        marked = client.patch(f"/api/alerts/{unread['id']}/read", headers=headers)
        check("marking an alert read works", marked.json()["read"] is True)

    csv = client.get("/api/report/csv/pond_a", headers=headers)
    lines = [line for line in csv.text.splitlines() if line.strip()]
    check("csv content type", "text/csv" in csv.headers["content-type"])
    check("csv header matches the dashboard export",
          lines[0] == "timestamp,ph,do,ammonia,nitrate,turbidity,temperature,salinity,pollution_index,classification",
          lines[0])
    history = client.get("/api/history/pond_a", headers=headers).json()
    check("csv row count matches history", len(lines) - 1 == len(history), f"{len(lines) - 1} vs {len(history)}")

    metrics = client.get("/api/model/metrics").json()
    check("metrics expose a leaderboard", len(metrics["leaderboard"]) == 5)
    check("best model is named", bool(metrics["best_model"]))
    check("no model is flagged as suspicious",
          not any(row["flagged_suspicious"] for row in metrics["leaderboard"]))

    species = client.get("/api/species").json()
    check("species endpoint lists three", [item["id"] for item in species] == ["shrimp", "tilapia", "carp"])

    ranges = client.get("/api/species/shrimp/ranges")
    check("species ranges are served for the demo scenarios",
          ranges.status_code == 200 and set(ranges.json()["ranges"]) == {
              "ph", "do", "ammonia", "nitrate", "turbidity", "temperature", "salinity"},
          ranges.text[:120])
    check("unknown species ranges are 404", client.get("/api/species/nope/ranges").status_code == 404)

    check("assistant status needs auth", client.get("/api/assistant/status").status_code == 401)
    status = client.get("/api/assistant/status", headers=headers)
    check("assistant status is reported",
          status.status_code == 200 and "configured" in status.json(), status.text[:120])
    chat = client.post(
        "/api/assistant/chat",
        json={"pond_id": "pond_a", "message": "What can I do to solve this problem?", "mode": "farmer"},
        headers=headers,
    )
    check("assistant answers a question", chat.status_code == 200, chat.text[:160])
    chat_body = chat.json()
    latest = next(
        pond for pond in client.get("/api/ponds", headers=headers).json() if pond["id"] == "pond_a"
    )["latest_result"]
    check("assistant reply is grounded in the stored verdict",
          chat_body.get("classification") == latest["final_classification"],
          f"{chat_body.get('classification')} vs {latest['final_classification']}")
    check("assistant returns a non-empty reply", bool(chat_body.get("reply", "").strip()))
    check("assistant names its source",
          chat_body.get("source") in {"llm", "rules", "rules-fallback"}, str(chat_body.get("source")))
    check("assistant response never contains a provider key", "gsk_" not in chat.text)
    check("assistant unknown pond is 404",
          client.post("/api/assistant/chat", json={"pond_id": "pond_z", "message": "hi"},
                      headers=headers).status_code == 404)
    check("assistant rejects a blank message",
          client.post("/api/assistant/chat", json={"pond_id": "pond_a", "message": "  "},
                      headers=headers).status_code == 422)

    failures = [item for item in checks if not item[1]]
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    print(f"\n{len(checks) - len(failures)}/{len(checks)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
