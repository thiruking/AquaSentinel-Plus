"""Train, cross-validate and save the five AquaSentinel+ classifiers.

Model selection uses stratified 5-fold cross-validation **on the training split
only** (macro-F1). A ``Pipeline`` refits the scaler inside each fold, so no
information from a validation fold or from the hold-out set leaks into scaling.
The hold-out test split is then evaluated exactly once for every model.

Artifacts written to ``models/``:
    best_model.pkl, scaler.pkl, label_encoder.pkl, feature_columns.pkl,
    leaderboard.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_loader import load_for_training
from estimators import BalancedXGBClassifier
from preprocessing import prepare_data
from species_config import SEED

ACCURACY_GUARD = 99.5


def build_models(seed: int = SEED) -> dict:
    """Return the five untrained estimators, keyed by display name."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost": BalancedXGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=seed,
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
        ),
        "SVM": SVC(
            C=2.0,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=9),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=seed,
        ),
    }


def _fit(model, x, y):
    """Fit an estimator; class weighting lives in the estimator itself.

    ``BalancedXGBClassifier`` injects balanced sample weights in ``fit``, so the
    CV pipeline and the final fit train the same model.
    """
    return model.fit(x, y)


def train_and_evaluate(
    frame: pd.DataFrame | None = None,
    output_dir: str | Path = "models",
    seed: int = SEED,
    cv_folds: int = 5,
    verbose: bool = False,
    parameters=None,
    save_artifacts: bool = True,
) -> dict:
    """Train all models, select by CV macro-F1, evaluate once, save artifacts.

    ``parameters`` defaults to all seven. The external-data study passes an
    explicit subset for datasets that do not carry every parameter; weights and
    features are then restricted to that subset.

    ``save_artifacts=False`` skips the ``models/`` pickles. The study uses it so a
    research run can never overwrite the model the API serves.
    """
    if frame is None:
        frame = load_for_training("synthetic", seed=seed)

    prepared = prepare_data(frame, seed=seed, parameters=parameters)
    x_train_raw = prepared["X_train_unscaled"]
    x_train = prepared["X_train"]
    x_test = prepared["X_test"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]
    encoder = prepared["label_encoder"]

    class_labels = list(encoder.classes_)
    models = build_models(seed)
    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    leaderboard: list[dict] = []
    fitted: dict[str, object] = {}

    for name, model in models.items():
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", clone(model)),
        ])
        cv_scores = cross_val_score(
            pipeline,
            x_train_raw,
            y_train,
            cv=splitter,
            scoring="f1_macro",
            n_jobs=1,
        )
        if not np.isfinite(cv_scores).all():
            raise RuntimeError(
                f"Cross-validation produced non-finite scores for {name}: {cv_scores}"
            )

        estimator = _fit(clone(model), x_train, y_train)
        predictions = estimator.predict(x_test)

        accuracy = float(accuracy_score(y_test, predictions))
        row = {
            "model": name,
            "accuracy": round(accuracy * 100.0, 2),
            "precision": round(
                float(precision_score(y_test, predictions, average="weighted", zero_division=0)) * 100.0, 2
            ),
            "recall": round(
                float(recall_score(y_test, predictions, average="weighted", zero_division=0)) * 100.0, 2
            ),
            "f1": round(
                float(f1_score(y_test, predictions, average="weighted", zero_division=0)) * 100.0, 2
            ),
            "macro_f1": round(
                float(f1_score(y_test, predictions, average="macro", zero_division=0)) * 100.0, 2
            ),
            "cv_mean": round(float(np.mean(cv_scores)) * 100.0, 2),
            "cv_std": round(float(np.std(cv_scores)) * 100.0, 2),
            "flagged_suspicious": accuracy * 100.0 >= ACCURACY_GUARD,
        }
        leaderboard.append(row)
        fitted[name] = estimator
        if verbose:
            print(
                f"{name:<15} acc={row['accuracy']:.2f} f1={row['f1']:.2f} "
                f"macroF1={row['macro_f1']:.2f} cv={row['cv_mean']:.2f}+/-{row['cv_std']:.2f}"
            )

    best_row = max(leaderboard, key=lambda item: item["cv_mean"])
    best_name = best_row["model"]
    best_model = fitted[best_name]
    best_predictions = best_model.predict(x_test)

    matrix = confusion_matrix(y_test, best_predictions, labels=list(range(len(class_labels))))
    per_class = precision_recall_fscore_support(
        y_test,
        best_predictions,
        labels=list(range(len(class_labels))),
        average=None,
        zero_division=0,
    )

    per_class_metrics = {
        label: {
            "precision": round(float(per_class[0][index]) * 100.0, 2),
            "recall": round(float(per_class[1][index]) * 100.0, 2),
            "f1": round(float(per_class[2][index]) * 100.0, 2),
            "support": int(per_class[3][index]),
        }
        for index, label in enumerate(class_labels)
    }

    output = Path(output_dir)
    if save_artifacts:
        output.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, output / "best_model.pkl")
        joblib.dump(prepared["scaler"], output / "scaler.pkl")
        joblib.dump(encoder, output / "label_encoder.pkl")
        joblib.dump(prepared["feature_columns"], output / "feature_columns.pkl")

    result = {
        "best_model": best_name,
        "dataset_size": int(len(frame)),
        "n_train": prepared["n_train"],
        "n_test": prepared["n_test"],
        "cv_method": f"Stratified {cv_folds}-fold CV macro-F1 on the training split only",
        "class_labels": class_labels,
        "confusion_matrix": matrix.tolist(),
        "per_class_metrics": per_class_metrics,
        "leaderboard": leaderboard,
        "seed": seed,
        "accuracy_guard": ACCURACY_GUARD,
    }

    if save_artifacts:
        (output / "leaderboard.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


if __name__ == "__main__":
    summary = train_and_evaluate(verbose=True)
    print(f"\nBest model by CV macro-F1: {summary['best_model']}")
