"""Tests for gradual-drift (trend) detection."""

from trend_analysis import analyze_trend


def _series(parameter_values):
    keys = ["ph", "do", "ammonia", "nitrate", "turbidity", "temperature", "salinity"]
    base = {
        "ph": 8.0,
        "do": 6.5,
        "ammonia": 0.01,
        "nitrate": 10.0,
        "turbidity": 35.0,
        "temperature": 29.0,
        "salinity": 20.0,
    }
    history = []
    for value in parameter_values:
        reading = dict(base)
        reading["ammonia"] = value
        assert set(reading) == set(keys)
        history.append(reading)
    return history


def test_worsening_series_warns():
    result = analyze_trend(_series([0.010, 0.020, 0.030, 0.040, 0.046]), "shrimp")
    assert result["trending"] is True
    assert any("ammonia" in warning for warning in result["warnings"])


def test_flat_series_does_not_warn():
    result = analyze_trend(_series([0.02, 0.02, 0.02, 0.02]), "shrimp")
    assert result["trending"] is False
    assert result["warnings"] == []


def test_fewer_than_three_readings_never_warns():
    assert analyze_trend(_series([0.01, 0.049]), "shrimp")["warnings"] == []
    assert analyze_trend([], "shrimp")["warnings"] == []
    assert analyze_trend(None, "shrimp")["warnings"] == []


def test_warning_requires_being_inside_the_range():
    # Ammonia is already above the shrimp maximum: no "rising" warning.
    result = analyze_trend(_series([0.010, 0.020, 0.060, 0.070]), "shrimp")
    assert not any("ammonia is rising" in warning for warning in result["warnings"])


def test_accepts_history_items_with_a_reading_key():
    history = [{"reading": reading} for reading in _series([0.010, 0.020, 0.030, 0.040, 0.046])]
    result = analyze_trend(history, "shrimp")
    assert any("ammonia" in warning for warning in result["warnings"])


def test_mid_range_reading_is_not_flagged_after_a_spike():
    """A crash reading followed by a healthy one is a steep slope, but the
    healthy value sits in the middle of the safe band: that is not a drift
    towards a limit, and calling it one would make every recovery look like a
    new problem."""
    result = analyze_trend(_series([0.010, 0.020, 0.090, 0.020, 0.025]), "shrimp")
    assert result["warnings"] == []


def test_downward_drift_towards_the_lower_bound():
    keys = {
        "ph": 8.0,
        "do": 6.5,
        "ammonia": 0.01,
        "nitrate": 10.0,
        "turbidity": 35.0,
        "temperature": 29.0,
        "salinity": 20.0,
    }
    history = []
    for do_value in (7.8, 7.0, 6.0, 5.4):
        reading = dict(keys)
        reading["do"] = do_value
        history.append(reading)
    result = analyze_trend(history, "shrimp")
    assert any("do is falling" in warning for warning in result["warnings"])
