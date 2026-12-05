"""Decision fusion for AquaSentinel+.

The final classification is driven by the Pollution Index band. The ML label is
reported alongside it as advisory evidence. An anomaly or any trend warning
escalates the class by exactly one level (Safe -> Moderate -> Critical) and
never downgrades it.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from anomaly_detector import detect_anomaly
from pollution_index import calculate_pollution_index
from species_config import PARAMETERS, SPECIES_PROFILES
from trend_analysis import analyze_trend

ESCALATION = {"Safe": "Moderate", "Moderate": "Critical", "Critical": "Critical"}

_ARTIFACTS: dict[str, object] = {}


def _load_artifacts(model_dir: str | Path):
    key = str(Path(model_dir).resolve())
    if key in _ARTIFACTS:
        return _ARTIFACTS[key]
    directory = Path(model_dir)
    required = {
        "model": directory / "best_model.pkl",
        "scaler": directory / "scaler.pkl",
        "encoder": directory / "label_encoder.pkl",
        "columns": directory / "feature_columns.pkl",
    }
    if not all(path.is_file() for path in required.values()):
        _ARTIFACTS[key] = None
        return None
    loaded = {
        name: joblib.load(path)
        for name, path in required.items()
    }
    _ARTIFACTS[key] = loaded
    return loaded


def _feature_vector(reading: dict, species: str, columns: list[str]) -> np.ndarray:
    values = [float(reading[parameter]) for parameter in PARAMETERS]
    values.extend(1.0 if column == f"species_{species}" else 0.0 for column in columns[len(PARAMETERS):])
    return np.array([values], dtype=float)


def _predict_ml(reading: dict, species: str, model_dir: str | Path):
    artifacts = _load_artifacts(model_dir)
    if artifacts is None:
        return "unknown", None

    columns = artifacts["columns"]
    vector = pd.DataFrame([_feature_vector(reading, species, columns)[0]], columns=columns)
    scaled = artifacts["scaler"].transform(vector)
    # Keep the column names: estimators fitted on a DataFrame warn (and can be
    # strict about feature order) when handed a bare ndarray at predict time.
    scaled = pd.DataFrame(scaled, columns=columns)
    encoded = artifacts["model"].predict(scaled)[0]
    label = str(artifacts["encoder"].inverse_transform([encoded])[0])

    confidence = None
    if hasattr(artifacts["model"], "predict_proba"):
        probabilities = artifacts["model"].predict_proba(scaled)[0]
        confidence = round(float(np.max(probabilities)) * 100.0, 2)

    return label, confidence


def _explanation(index: dict, species: str, anomaly: dict, trend: dict, final: str) -> str:
    score = index["pollution_index"]
    band = index["band"]
    ranked = sorted(
        (
            (parameter, item)
            for parameter, item in index["contributions"].items()
            if item["deviation_pct"] > 0.0
        ),
        key=lambda pair: pair[1]["contribution_share_pct"],
        reverse=True,
    )[:2]

    if band == "Safe" and not ranked:
        text = (
            f"Pollution Index {score} (Safe): every parameter is inside the "
            f"{species} safe range."
        )
    elif band == "Safe":
        drivers = ", ".join(
            f"{parameter} ({item['contribution_share_pct']:.1f}%)"
            for parameter, item in ranked
        )
        text = (
            f"Pollution Index {score} (Safe): minor deviation in {drivers}, "
            f"still within the {species} Safe band."
        )
    else:
        drivers = ", ".join(
            f"{parameter} ({item['contribution_share_pct']:.1f}%)"
            for parameter, item in ranked
        )
        text = f"Pollution Index {score} ({band}); main contributors: {drivers}."

    if anomaly.get("is_anomaly"):
        text += " An Isolation Forest flagged this reading as atypical."
    if trend.get("warnings"):
        text += f" {len(trend['warnings'])} trend warning(s) indicate gradual drift."
    if final != band:
        # The verdict can be one level above the index band. Say so in the same
        # sentence the dashboard shows, otherwise a Moderate heading next to a
        # "(Safe)" index line reads like a contradiction.
        reason = []
        if anomaly.get("is_anomaly"):
            reason.append("the anomaly check")
        if trend.get("warnings"):
            reason.append("the drift check")
        text += (
            f" The index band alone is {band}; "
            f"{' and '.join(reason)} escalated the verdict to {final}."
        )

    return text


def classify_reading(
    reading: dict,
    species: str,
    history: list | None = None,
    model_dir: str | Path = "models",
) -> dict:
    """Fuse the Pollution Index, ML label, anomaly flag and trend warnings."""
    if species not in SPECIES_PROFILES:
        raise KeyError(f"Unknown species: {species!r}")

    index = calculate_pollution_index(reading, species)
    band = index["band"]
    anomaly = detect_anomaly(reading, species, model_dir=model_dir)
    trend = analyze_trend(history or [], species)
    ml_prediction, ml_confidence = _predict_ml(reading, species, model_dir)

    escalated = anomaly["is_anomaly"] or bool(trend["warnings"])
    final = ESCALATION[band] if escalated else band

    consistency_note = None
    if ml_prediction != "unknown" and ml_prediction != band:
        consistency_note = (
            f"The ML model predicts {ml_prediction} but the Pollution Index band is {band}; "
            "the index band drives the final class."
        )

    return {
        "final_classification": final,
        "pollution_index": index["pollution_index"],
        "pollution_index_band": band,
        "contributions": index["contributions"],
        "ml_prediction": ml_prediction,
        "ml_confidence": ml_confidence,
        "anomaly": anomaly,
        "trend_warnings": trend["warnings"],
        "consistency_note": consistency_note,
        "explanation": _explanation(index, species, anomaly, trend, final),
    }
