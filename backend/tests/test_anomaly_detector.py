"""Tests for the Isolation Forest anomaly detector."""

import pytest

from anomaly_detector import detect_anomaly, train_anomaly_detectors
from data_generator import generate_dataset
from species_config import PARAMETERS


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    output = tmp_path_factory.mktemp("models")
    used = train_anomaly_detectors(generate_dataset(n_per_species=400), output_dir=output)
    return output, used


def test_one_model_per_species_with_safe_rows(trained):
    _, used = trained
    assert set(used) == {"shrimp", "tilapia", "carp"}
    assert all(count > 0 for count in used.values())


def test_extreme_reading_is_flagged(trained):
    output, _ = trained
    extreme = {parameter: 1e6 for parameter in PARAMETERS}
    result = detect_anomaly(extreme, "shrimp", model_dir=output)
    assert result["is_anomaly"] is True
    assert result["anomaly_score"] is not None
    assert "atypical" in result["reason"]


def test_central_safe_reading_is_not_flagged(trained):
    output, _ = trained
    central = {
        "ph": 8.0,
        "do": 6.5,
        "ammonia": 0.02,
        "nitrate": 10.0,
        "turbidity": 35.0,
        "temperature": 29.0,
        "salinity": 20.0,
    }
    result = detect_anomaly(central, "shrimp", model_dir=output)
    assert result["is_anomaly"] is False


def test_missing_model_returns_documented_fallback(tmp_path):
    result = detect_anomaly({parameter: 1.0 for parameter in PARAMETERS}, "carp", model_dir=tmp_path)
    assert result["is_anomaly"] is False
    assert result["anomaly_score"] is None
    assert result["reason"] == "Anomaly model not trained yet."
