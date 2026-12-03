"""Tests for model training: selection rule, artifacts and the leakage guard."""

import json

import pytest

from data_generator import generate_dataset
from model_training import ACCURACY_GUARD, train_and_evaluate


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    output = tmp_path_factory.mktemp("models")
    frame = generate_dataset(n_per_species=250)
    return train_and_evaluate(frame, output_dir=output, cv_folds=3), output


def test_all_five_models_are_reported(trained):
    summary, _ = trained
    names = {row["model"] for row in summary["leaderboard"]}
    assert names == {"Random Forest", "XGBoost", "SVM", "KNN", "Decision Tree"}


def test_no_model_reaches_the_accuracy_guard(trained):
    summary, _ = trained
    for row in summary["leaderboard"]:
        assert row["accuracy"] < ACCURACY_GUARD, row


def test_best_model_is_the_highest_cv_macro_f1(trained):
    summary, _ = trained
    best = max(summary["leaderboard"], key=lambda row: row["cv_mean"])
    assert summary["best_model"] == best["model"]


def test_confusion_matrix_matches_class_count(trained):
    summary, _ = trained
    size = len(summary["class_labels"])
    assert len(summary["confusion_matrix"]) == size
    assert all(len(row) == size for row in summary["confusion_matrix"])


def test_artifacts_are_written(trained):
    summary, output = trained
    for name in (
        "best_model.pkl",
        "scaler.pkl",
        "label_encoder.pkl",
        "feature_columns.pkl",
        "leaderboard.json",
    ):
        assert (output / name).is_file(), name
    stored = json.loads((output / "leaderboard.json").read_text(encoding="utf-8"))
    assert stored["best_model"] == summary["best_model"]
    assert stored["dataset_size"] == summary["dataset_size"]


def test_per_class_metrics_are_present(trained):
    summary, _ = trained
    assert set(summary["per_class_metrics"]) == {"Critical", "Moderate", "Safe"}
    for metrics in summary["per_class_metrics"].values():
        assert {"precision", "recall", "f1", "support"}.issubset(metrics)
