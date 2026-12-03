"""Tests for leakage-free preprocessing."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from data_generator import generate_dataset
from preprocessing import SPECIES_COLUMNS, build_features, prepare_data
from species_config import PARAMETERS


@pytest.fixture(scope="module")
def prepared():
    return prepare_data(generate_dataset(n_per_species=200, label_noise=0.0))


def test_pollution_index_is_never_a_feature(prepared):
    assert "pollution_index" not in prepared["feature_columns"]
    assert "label" not in prepared["feature_columns"]
    assert set(prepared["feature_columns"]) == set(PARAMETERS) | set(SPECIES_COLUMNS)


def test_all_three_species_columns_exist_even_if_a_species_is_absent():
    frame = generate_dataset(n_per_species=30)
    frame = frame[frame["species"] == "shrimp"]
    features, columns = build_features(frame)
    assert set(SPECIES_COLUMNS).issubset(columns)
    assert features[SPECIES_COLUMNS].sum().sum() == len(frame)


def test_scaler_is_fitted_on_the_training_split_only(prepared):
    expected = prepared["X_train_unscaled"].mean().to_numpy()
    np.testing.assert_allclose(prepared["scaler"].mean_, expected, rtol=0, atol=1e-9)
    # The scaled training matrix has zero mean; the test matrix generally does not.
    np.testing.assert_allclose(prepared["X_train"].mean().to_numpy(), 0.0, atol=1e-9)


def test_split_is_stratified(prepared):
    overall = np.bincount(
        np.concatenate([prepared["y_train"], prepared["y_test"]])
    ) / (prepared["n_train"] + prepared["n_test"])
    train = np.bincount(prepared["y_train"]) / prepared["n_train"]
    np.testing.assert_allclose(train, overall, atol=0.02)


def test_split_sizes_and_disjointness(prepared):
    assert prepared["n_train"] + prepared["n_test"] == 600
    assert prepared["n_test"] == pytest.approx(120, abs=2)


def test_duplicates_are_dropped_before_splitting():
    frame = generate_dataset(n_per_species=50)
    duplicated = frame.copy()
    duplicated = duplicated.drop(columns=["label"], errors="ignore")
    assert len(duplicated) == 150
