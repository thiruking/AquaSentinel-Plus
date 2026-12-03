"""Tests for the real/synthetic dataset loader."""

import numpy as np
import pandas as pd
import pytest

from data_loader import load_dataset, load_real_dataset


COLUMNS = ["ph", "DO", "Ammonia", "Nitrate", "Turbidity", "Temperature", "Salinity"]


def _write_csv(tmp_path, rows, name="ponds.csv"):
    path = tmp_path / name
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


def _row(**overrides):
    base = {
        "ph": 7.8,
        "DO": 6.0,
        "Ammonia": 0.02,
        "Nitrate": 5.0,
        "Turbidity": 30.0,
        "Temperature": 28.0,
        "Salinity": 15.0,
    }
    base.update(overrides)
    return [base[column] for column in COLUMNS]


def test_synthetic_source_matches_generator():
    frame = load_dataset("synthetic", n_per_species=50)
    assert len(frame) == 150


def test_real_source_requires_a_path():
    with pytest.raises(ValueError):
        load_dataset("real")


def test_unknown_source_raises():
    with pytest.raises(ValueError):
        load_dataset("mysql")


def test_missing_parameter_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"ph": [7.0], "DO": [6.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required parameter columns"):
        load_real_dataset(path)


def test_duplicates_are_removed_and_logged(tmp_path):
    path = _write_csv(tmp_path, [_row(), _row(), _row(ph=8.1)])
    frame = load_real_dataset(path)
    assert len(frame) == 2
    assert any("duplicate" in line for line in frame.attrs["cleaning_log"])


def test_rows_missing_most_parameters_are_dropped(tmp_path):
    row = _row()
    mostly_missing = [np.nan, np.nan, np.nan, 5.0, np.nan, np.nan, np.nan]
    path = _write_csv(tmp_path, [row, mostly_missing])
    frame = load_real_dataset(path)
    assert len(frame) == 1
    assert any("missing more than half" in line for line in frame.attrs["cleaning_log"])


def test_negative_values_are_clipped_and_labels_derived(tmp_path):
    path = _write_csv(tmp_path, [_row(Ammonia=-1.0, ph=20.0)])
    frame = load_real_dataset(path)
    assert frame.loc[0, "ammonia"] == 0.0
    assert frame.loc[0, "ph"] == 14.0
    assert frame.loc[0, "label"] in {"Safe", "Moderate", "Critical"}
    assert 0.0 <= frame.loc[0, "pollution_index"] <= 100.0


def test_species_column_is_validated(tmp_path):
    path = tmp_path / "species.csv"
    frame = pd.DataFrame([_row()], columns=COLUMNS)
    frame["species"] = "octopus"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unknown species"):
        load_real_dataset(path)
