"""Tests for corrective-action recommendations."""

import pytest

from recommendations import SAFE_MESSAGE, get_recommendations


def _contributions():
    return {
        "ammonia": {"value": 0.5, "safe_range": [0.0, 0.05], "deviation_pct": 300.0, "contribution_share_pct": 60.0},
        "do": {"value": 4.0, "safe_range": [5.0, 8.0], "deviation_pct": 100.0, "contribution_share_pct": 30.0},
        "ph": {"value": 8.0, "safe_range": [7.5, 8.5], "deviation_pct": 20.0, "contribution_share_pct": 8.0},
        "nitrate": {"value": 5.0, "safe_range": [0.0, 20.0], "deviation_pct": 10.0, "contribution_share_pct": 2.0},
    }


def test_safe_returns_one_routine_message():
    items = get_recommendations({}, "Safe")
    assert len(items) == 1
    assert items[0]["message"] == SAFE_MESSAGE
    assert items[0]["parameter"] is None


def test_at_most_three_items_ordered_by_share():
    items = get_recommendations(_contributions(), "Critical")
    assert len(items) == 3
    assert [item["parameter"] for item in items] == ["ammonia", "do", "ph"]


def test_farmer_and_technical_wording_differ():
    technical = get_recommendations(_contributions(), "Moderate", mode="technical")
    farmer = get_recommendations(_contributions(), "Moderate", mode="farmer")
    assert [item["parameter"] for item in technical] == [item["parameter"] for item in farmer]
    assert all(a["message"] != b["message"] for a, b in zip(technical, farmer))


def test_parameters_with_zero_deviation_are_skipped():
    contributions = {
        "ph": {"value": 8.0, "safe_range": [7.5, 8.5], "deviation_pct": 0.0, "contribution_share_pct": 0.0},
        "do": {"value": 4.0, "safe_range": [5.0, 8.0], "deviation_pct": 100.0, "contribution_share_pct": 100.0},
    }
    items = get_recommendations(contributions, "Critical")
    assert [item["parameter"] for item in items] == ["do"]


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        get_recommendations(_contributions(), "Critical", mode="pirate")


def test_non_safe_without_deviations_returns_a_fallback_message():
    contributions = {
        "ph": {"value": 8.0, "safe_range": [7.5, 8.5], "deviation_pct": 0.0, "contribution_share_pct": 0.0},
    }
    items = get_recommendations(contributions, "Moderate")
    assert len(items) == 1
    assert items[0]["parameter"] is None
    assert "anomaly or trend" in items[0]["message"]
