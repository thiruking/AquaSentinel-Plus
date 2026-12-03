"""Tests for the domain constants in ``species_config``."""

import pytest

from species_config import (
    PARAMETER_WEIGHTS,
    PARAMETERS,
    SEED,
    SPECIES_PROFILES,
    get_species_range,
    list_species,
)

EXPECTED_PARAMETERS = {
    "ph",
    "do",
    "ammonia",
    "nitrate",
    "turbidity",
    "temperature",
    "salinity",
}


def test_parameters_are_exactly_the_seven_expected():
    assert set(PARAMETERS) == EXPECTED_PARAMETERS
    assert len(PARAMETERS) == len(EXPECTED_PARAMETERS)


def test_weights_cover_every_parameter():
    assert set(PARAMETER_WEIGHTS) == EXPECTED_PARAMETERS


def test_weights_sum_to_one():
    assert sum(PARAMETER_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-9)


def test_every_species_has_all_seven_ranges():
    assert set(SPECIES_PROFILES) == {"shrimp", "tilapia", "carp"}
    for species, profile in SPECIES_PROFILES.items():
        assert set(profile["ranges"]) == EXPECTED_PARAMETERS, species


def test_every_range_is_ordered_and_finite():
    for species, profile in SPECIES_PROFILES.items():
        for parameter, (low, high) in profile["ranges"].items():
            assert low < high, f"{species}.{parameter} has low >= high"
            assert low >= 0.0, f"{species}.{parameter} has a negative lower bound"


def test_get_species_range_returns_copy_of_full_mapping():
    ranges = get_species_range("shrimp")
    assert set(ranges) == EXPECTED_PARAMETERS
    ranges["ph"] = (0.0, 0.0)  # must not mutate the profile
    assert get_species_range("shrimp", "ph") == (7.5, 8.5)


def test_get_species_range_single_parameter():
    assert get_species_range("carp", "ammonia") == (0.0, 0.08)


def test_unknown_species_and_parameter_raise_key_error():
    with pytest.raises(KeyError):
        get_species_range("octopus")
    with pytest.raises(KeyError):
        get_species_range("shrimp", "uranium")


def test_list_species_shape_and_order():
    species = list_species()
    assert [item["id"] for item in species] == ["shrimp", "tilapia", "carp"]
    assert all(item["label"] for item in species)


def test_seed_is_fixed():
    assert SEED == 42
