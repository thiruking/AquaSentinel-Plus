"""Tests for the synthetic data generator."""

import numpy as np
import pandas as pd

from data_generator import CLASS_LABELS, generate_dataset
from species_config import PARAMETERS


def test_default_dataset_shape_and_columns():
    frame = generate_dataset()
    assert len(frame) == 5400
    assert set(PARAMETERS).issubset(frame.columns)
    assert {"species", "pollution_index", "label"}.issubset(frame.columns)


def test_three_species_and_three_labels():
    frame = generate_dataset(n_per_species=200)
    assert set(frame["species"]) == {"shrimp", "tilapia", "carp"}
    assert set(frame["label"]).issubset(set(CLASS_LABELS))
    assert frame["label"].nunique() == 3


def test_values_are_never_negative():
    frame = generate_dataset(n_per_species=300)
    assert (frame[list(PARAMETERS)] >= 0).all().all()


def test_dataset_is_deterministic_for_a_fixed_seed():
    first = generate_dataset(n_per_species=100, seed=7)
    second = generate_dataset(n_per_species=100, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_differ():
    first = generate_dataset(n_per_species=50, seed=1)
    second = generate_dataset(n_per_species=50, seed=2)
    assert not first.equals(second)


def test_label_noise_changes_some_labels():
    clean = generate_dataset(n_per_species=300, label_noise=0.0)
    noisy = generate_dataset(n_per_species=300, label_noise=0.2)
    assert int((clean["label"] != noisy["label"]).sum()) > 0


def test_invalid_arguments_raise():
    import pytest

    with pytest.raises(ValueError):
        generate_dataset(n_per_species=0)
    with pytest.raises(ValueError):
        generate_dataset(label_noise=1.0)
