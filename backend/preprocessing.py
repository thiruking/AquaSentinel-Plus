"""Leakage-free preprocessing for AquaSentinel+.

Order of operations is deliberate and enforced by tests:

1. drop exact duplicates,
2. one-hot encode ``species`` (three fixed columns, always all present),
3. features = the 7 parameters + 3 species columns (never ``pollution_index``),
4. stratified train/test split *before* any fitting,
5. ``StandardScaler`` fitted on the training split only,
6. ``LabelEncoder`` for the three class labels (sorted: Critical, Moderate, Safe).

The unscaled training matrix is returned as well, so cross-validation can refit
the scaler inside each fold instead of reusing the outer fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from species_config import (
    SEED,
    SPECIES_PROFILES,
    resolve_parameters,
)

SPECIES_COLUMNS = [f"species_{species}" for species in sorted(SPECIES_PROFILES)]


def build_features(
    frame: pd.DataFrame,
    parameters=None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return the feature matrix (parameters + one-hot species) and its columns.

    ``parameters`` defaults to all seven. Pass an explicit subset for an external
    dataset that does not carry every parameter; the species one-hot block is
    unchanged, so the model still knows which species a reading belongs to.
    """
    names = resolve_parameters(parameters)
    missing = [parameter for parameter in names if parameter not in frame.columns]
    if missing:
        raise ValueError(f"DataFrame is missing parameters: {missing}")
    if "species" not in frame.columns:
        raise ValueError("DataFrame is missing the 'species' column")

    dummies = pd.get_dummies(frame["species"].astype(str), prefix="species")
    dummies = dummies.reindex(columns=SPECIES_COLUMNS, fill_value=0).astype(float)

    features = pd.concat(
        [frame[list(names)].astype(float).reset_index(drop=True),
         dummies.reset_index(drop=True)],
        axis=1,
    )
    return features, list(features.columns)


def prepare_data(
    frame: pd.DataFrame,
    seed: int = SEED,
    test_size: float = 0.2,
    parameters=None,
) -> dict:
    """Clean, split and scale ``frame``; return everything a trainer needs."""
    if "label" not in frame.columns:
        raise ValueError("DataFrame is missing the 'label' column")

    cleaned = frame.drop_duplicates().reset_index(drop=True)

    features, feature_columns = build_features(cleaned, parameters=parameters)
    labels = cleaned["label"].astype(str).reset_index(drop=True)

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded,
        test_size=test_size,
        random_state=seed,
        stratify=encoded,
        shuffle=True,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    return {
        "X_train": pd.DataFrame(x_train_scaled, columns=feature_columns),
        "X_test": pd.DataFrame(x_test_scaled, columns=feature_columns),
        "X_train_unscaled": x_train.reset_index(drop=True),
        "X_test_unscaled": x_test.reset_index(drop=True),
        "y_train": np.asarray(y_train),
        "y_test": np.asarray(y_test),
        "scaler": scaler,
        "label_encoder": encoder,
        "feature_columns": feature_columns,
        "species_columns": list(SPECIES_COLUMNS),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
    }
