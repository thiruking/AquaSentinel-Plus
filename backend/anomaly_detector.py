"""Per-species Isolation Forest anomaly detection.

Each species gets its own model trained on that species' *Safe* rows from the
same dataset used for the classifiers. A missing artifact is not an error: the
detector reports ``is_anomaly: False`` plus an explicit reason.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from species_config import PARAMETERS, SEED, SPECIES_PROFILES


def model_filename(species: str) -> str:
    return f"anomaly_{species}.pkl"


def train_anomaly_detectors(
    frame: pd.DataFrame,
    output_dir: str | Path = "models",
    seed: int = SEED,
) -> dict[str, int]:
    """Fit one Isolation Forest per species; return rows used per species."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    used: dict[str, int] = {}

    for species in SPECIES_PROFILES:
        subset = frame.loc[(frame["species"] == species) & (frame["label"] == "Safe")]
        values = subset[list(PARAMETERS)].to_numpy(dtype=float)
        model = IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=seed,
        )
        model.fit(values)
        joblib.dump(model, output / model_filename(species))
        used[species] = int(len(values))

    return used


def detect_anomaly(
    reading: dict,
    species: str,
    model_dir: str | Path = "models",
) -> dict:
    """Return ``{is_anomaly, anomaly_score, reason}`` for one reading."""
    path = Path(model_dir) / model_filename(species)
    if not path.is_file():
        return {
            "is_anomaly": False,
            "anomaly_score": None,
            "reason": "Anomaly model not trained yet.",
        }

    model = joblib.load(path)
    vector = np.array([[float(reading[parameter]) for parameter in PARAMETERS]])
    score = float(model.score_samples(vector)[0])
    decision = int(model.predict(vector)[0])

    if decision == -1:
        reason = f"Reading is atypical for {species} (anomaly score {score:.3f})."
    else:
        reason = f"Reading is within normal behaviour for {species} (score {score:.3f})."

    return {
        "is_anomaly": decision == -1,
        "anomaly_score": round(score, 4),
        "reason": reason,
    }
