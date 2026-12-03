"""Tests for the Pollution Index and its band boundaries."""

import pytest

from pollution_index import calculate_pollution_index, score_to_band


def _optimal_shrimp():
    # Mid-point of every shrimp range -> zero deviation.
    return {
        "ph": 8.0,
        "do": 6.5,
        "ammonia": 0.025,
        "nitrate": 10.0,
        "turbidity": 35.0,
        "temperature": 29.5,
        "salinity": 20.0,
    }


def _extreme_shrimp():
    return {
        "ph": 14.0,
        "do": 0.0,
        "ammonia": 5.0,
        "nitrate": 400.0,
        "turbidity": 900.0,
        "temperature": 50.0,
        "salinity": 60.0,
    }


def test_optimal_reading_scores_near_zero():
    result = calculate_pollution_index(_optimal_shrimp(), "shrimp")
    assert result["pollution_index"] < 10.0
    assert result["band"] == "Safe"


def test_extreme_reading_scores_above_sixty():
    result = calculate_pollution_index(_extreme_shrimp(), "shrimp")
    assert result["pollution_index"] > 60.0
    assert result["band"] == "Critical"


def test_contributions_are_non_zero_and_shares_sum_to_100():
    result = calculate_pollution_index(_extreme_shrimp(), "shrimp")
    contributions = result["contributions"]
    assert any(item["deviation_pct"] > 0 for item in contributions.values())
    total_share = sum(item["contribution_share_pct"] for item in contributions.values())
    assert total_share == pytest.approx(100.0, abs=0.5)


def test_contributions_are_zero_for_an_optimal_reading():
    result = calculate_pollution_index(_optimal_shrimp(), "shrimp")
    for item in result["contributions"].values():
        assert item["deviation_pct"] == 0.0
        assert item["contribution_share_pct"] == 0.0


def test_contribution_payload_shape():
    result = calculate_pollution_index(_extreme_shrimp(), "shrimp")
    item = result["contributions"]["ammonia"]
    assert item["value"] == 5.0
    assert item["safe_range"] == [0.0, 0.05]
    assert item["deviation_pct"] == 300.0  # capped at 3.0 * 100
    assert 0.0 < item["contribution_share_pct"] <= 100.0


def test_deviation_is_capped_at_three_range_widths():
    reading = _optimal_shrimp()
    reading["ammonia"] = 1000.0
    result = calculate_pollution_index(reading, "shrimp")
    assert result["contributions"]["ammonia"]["deviation_pct"] == 300.0


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "Safe"),
        (29.9, "Safe"),
        (30.0, "Moderate"),
        (59.9, "Moderate"),
        (60.0, "Critical"),
        (100.0, "Critical"),
    ],
)
def test_band_boundaries(score, expected):
    assert score_to_band(score) == expected


def test_species_ranges_change_the_score():
    reading = {"ph": 7.0, "do": 6.0, "ammonia": 0.02, "nitrate": 5.0,
               "turbidity": 30.0, "temperature": 27.0, "salinity": 8.0}
    shrimp = calculate_pollution_index(reading, "shrimp")
    carp = calculate_pollution_index(reading, "carp")
    # pH 7.0 is below the shrimp range but inside the carp range.
    assert shrimp["contributions"]["ph"]["deviation_pct"] > 0
    assert carp["contributions"]["ph"]["deviation_pct"] == 0


def test_missing_parameter_raises():
    reading = _optimal_shrimp()
    del reading["nitrate"]
    with pytest.raises(KeyError):
        calculate_pollution_index(reading, "shrimp")
