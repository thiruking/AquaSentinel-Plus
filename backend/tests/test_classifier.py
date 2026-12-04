"""Tests for decision fusion in ``classifier``."""

import pytest

import classifier


OPTIMAL_SHRIMP = {
    "ph": 8.0,
    "do": 6.5,
    "ammonia": 0.02,
    "nitrate": 10.0,
    "turbidity": 35.0,
    "temperature": 29.0,
    "salinity": 20.0,
}

EXTREME_SHRIMP = {
    "ph": 14.0,
    "do": 0.0,
    "ammonia": 5.0,
    "nitrate": 400.0,
    "turbidity": 900.0,
    "temperature": 50.0,
    "salinity": 60.0,
}


@pytest.fixture(autouse=True)
def _stub_ml(monkeypatch):
    # No trained artifacts in unit tests: ML is advisory and may be "unknown".
    monkeypatch.setattr(classifier, "_predict_ml", lambda reading, species, model_dir: ("Safe", 71.0))


def _stub(monkeypatch, anomaly=False, warnings=None):
    monkeypatch.setattr(
        classifier,
        "detect_anomaly",
        lambda reading, species, model_dir=None: {
            "is_anomaly": anomaly,
            "anomaly_score": -0.5 if anomaly else 0.5,
            "reason": "stub",
        },
    )
    monkeypatch.setattr(
        classifier,
        "analyze_trend",
        lambda history, species: {"trending": bool(warnings), "warnings": warnings or []},
    )


def test_safe_without_signals_stays_safe(monkeypatch):
    _stub(monkeypatch)
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["final_classification"] == "Safe"
    assert result["pollution_index_band"] == "Safe"


def test_safe_with_anomaly_escalates_one_level(monkeypatch):
    _stub(monkeypatch, anomaly=True)
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["final_classification"] == "Moderate"


def test_safe_with_trend_escalates_one_level(monkeypatch):
    _stub(monkeypatch, warnings=["ammonia is rising"])
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["final_classification"] == "Moderate"
    assert result["trend_warnings"] == ["ammonia is rising"]


def test_critical_stays_critical_and_is_never_downgraded(monkeypatch):
    _stub(monkeypatch, anomaly=True, warnings=["do is falling"])
    result = classifier.classify_reading(EXTREME_SHRIMP, "shrimp")
    assert result["pollution_index_band"] == "Critical"
    assert result["final_classification"] == "Critical"


def test_escalation_never_skips_more_than_one_level(monkeypatch):
    _stub(monkeypatch, anomaly=True, warnings=["ammonia is rising", "do is falling"])
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["final_classification"] == "Moderate"


def test_explanation_names_the_escalation(monkeypatch):
    """A Moderate heading next to an index line that says "(Safe)" looks like a
    contradiction unless the sentence says which check raised the verdict."""
    _stub(monkeypatch, warnings=["ammonia is rising"])
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["pollution_index_band"] == "Safe"
    assert result["final_classification"] == "Moderate"
    assert "The index band alone is Safe" in result["explanation"]
    assert "escalated the verdict to Moderate" in result["explanation"]


def test_consistency_note_when_ml_disagrees(monkeypatch):
    _stub(monkeypatch)
    monkeypatch.setattr(classifier, "_predict_ml", lambda *args: ("Critical", 88.0))
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["ml_prediction"] == "Critical"
    assert result["consistency_note"] is not None
    assert "drives the final class" in result["consistency_note"]


def test_no_consistency_note_when_ml_agrees(monkeypatch):
    _stub(monkeypatch)
    monkeypatch.setattr(classifier, "_predict_ml", lambda *args: ("Safe", 70.0))
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    assert result["consistency_note"] is None


def test_explanation_names_dominant_contributors(monkeypatch):
    _stub(monkeypatch)
    result = classifier.classify_reading(EXTREME_SHRIMP, "shrimp")
    assert "ammonia" in result["explanation"]
    assert result["pollution_index"] > 60


def test_unknown_species_raises(monkeypatch):
    _stub(monkeypatch)
    with pytest.raises(KeyError):
        classifier.classify_reading(OPTIMAL_SHRIMP, "octopus")


def test_response_contains_every_documented_key(monkeypatch):
    _stub(monkeypatch)
    result = classifier.classify_reading(OPTIMAL_SHRIMP, "shrimp")
    expected = {
        "final_classification",
        "pollution_index",
        "pollution_index_band",
        "contributions",
        "ml_prediction",
        "ml_confidence",
        "anomaly",
        "trend_warnings",
        "consistency_note",
        "explanation",
    }
    assert expected.issubset(result)
