"""Tests for the external-data study helpers.

These cover the pure functions only. The study itself needs the public datasets in
``data/raw/``, which are git-ignored, so no test here reads a real file.
"""

import numpy as np
import pandas as pd
import pytest

from experiments.real_data_study import (
    diagnose_single_feature_labels,
    majority_baseline,
    stratified_sample,
    with_our_label,
)


def _frame_with_threshold_label(rows: int = 300) -> pd.DataFrame:
    """Build a frame whose label is a pure threshold rule on ``do``."""
    rng = np.random.default_rng(7)
    do = rng.uniform(0.0, 15.0, rows)
    frame = pd.DataFrame(
        {
            "ph": rng.uniform(6.0, 9.0, rows),
            "do": do,
            "ammonia": rng.uniform(0.0, 1.0, rows),
            "nitrate": rng.uniform(0.0, 60.0, rows),
            "turbidity": rng.uniform(10.0, 50.0, rows),
            "temperature": rng.uniform(20.0, 34.0, rows),
        }
    )
    frame["label_raw"] = np.digitize(do, [5.0, 10.0]).astype(int)
    frame["label"] = frame["label_raw"].map(lambda value: f"class_{value}")
    frame["species"] = "carp"
    return frame


PARAMETERS = ("ph", "do", "ammonia", "nitrate", "turbidity", "temperature")


def test_diagnostic_finds_a_perfect_threshold_rule():
    frame = _frame_with_threshold_label()
    result = diagnose_single_feature_labels(frame, PARAMETERS)
    assert result["do"]["agreement_pct"] == 100.0
    assert result["do"]["classes_separable"] is True
    # Unrelated columns cannot reproduce the label.
    assert result["ph"]["agreement_pct"] < 90.0
    assert result["ph"]["classes_separable"] is False


def test_diagnostic_reports_nothing_without_the_raw_label():
    frame = _frame_with_threshold_label().drop(columns=["label_raw"])
    assert diagnose_single_feature_labels(frame, PARAMETERS) == {}


def test_stratified_sample_respects_the_cap_and_keeps_every_class():
    frame = _frame_with_threshold_label(rows=3000)
    sampled = stratified_sample(frame, 300, 42)
    assert len(sampled) == 300
    assert set(sampled["label"].unique()) == set(frame["label"].unique())


def test_stratified_sample_is_a_noop_when_under_the_cap():
    frame = _frame_with_threshold_label(rows=50)
    assert len(stratified_sample(frame, 0, 42)) == len(frame)


def test_majority_baseline_matches_the_largest_class_share():
    frame = pd.DataFrame({"label": ["a"] * 8 + ["b"] * 2})
    assert majority_baseline(frame) == pytest.approx(80.0)


def test_with_our_label_produces_the_three_bands_only():
    frame = _frame_with_threshold_label(rows=200)
    labelled = with_our_label(frame, PARAMETERS, "carp")
    assert set(labelled["label"].unique()) <= {"Safe", "Moderate", "Critical"}
    assert labelled["pollution_index"].between(0.0, 100.0).all()
