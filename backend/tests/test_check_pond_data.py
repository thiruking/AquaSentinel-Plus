"""Tests for ``scripts/check_pond_data.py``.

The checker is the pre-flight gate for a hand-collected pond CSV, so the tests
cover the mistakes a real two-week collection actually produces: template rows
left in, a unit error, a species typo, one pond with two readings, and a file
that is simply fine.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.check_pond_data import audit, main, render  # noqa: E402

HEADER = [
    "timestamp", "pond_id", "species", "ph", "do", "ammonia",
    "nitrate", "turbidity", "temperature", "salinity", "note",
]


def _write(path: Path, rows: list[list], header: list[str] | None = None) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header or HEADER)
        writer.writerows(rows)
    return path


def _climbing_ammonia(count: int = 8, pond: str = "pond_1", species: str = "carp") -> list[list]:
    """Ammonia rising into the outer quarter of the carp safe band."""
    rows = []
    for index in range(count):
        rows.append([
            f"2026-11-{20 + index // 2:02d}T{6 if index % 2 == 0 else 18:02d}:30:00",
            pond,
            species,
            round(7.9 + 0.01 * index, 2),
            round(6.4 - 0.05 * index, 2),
            round(0.055 + 0.003 * index, 4),
            round(9.0 + 0.4 * index, 1),
            round(30.0 + 0.5 * index, 1),
            round(28.0 + 0.2 * index, 1),
            1.2,
            "",
        ])
    return rows


def test_a_clean_file_is_usable_and_the_drift_check_runs(tmp_path):
    path = _write(tmp_path / "clean.csv", _climbing_ammonia(8))
    report = audit(path)

    assert report["usable"] is True
    assert report["rows_loaded"] == 8
    assert report["problems"] == []
    assert sorted(report["ponds"]) == ["pond_1"]
    # Ammonia is climbing towards the carp upper limit, so the drift check must fire.
    assert report["ponds"]["pond_1"]["trend_warnings"] == 1


def test_columns_with_units_are_mapped(tmp_path):
    header = ["timestamp", "pond_id", "species", "pH`", "DO(mg/L)",
              "Ammonia (mg L-1 )", "Nitrate", "Turbidity (NTU)", "Temp", "Salinity"]
    row = ["2026-12-01T06:00:00", "pond_1", "carp", 7.9, 6.2, 0.02, 9.0, 30.0, 28.0, 1.2]
    path = _write(tmp_path / "units.csv", [row, row], header=header)

    report = audit(path)
    assert report["column_mapping"]["pH`"] == "ph"
    assert report["column_mapping"]["DO(mg/L)"] == "do"
    assert report["column_mapping"]["Ammonia (mg L-1 )"] == "ammonia"
    assert report["column_mapping"]["Temp"] == "temperature"
    assert report["usable"] is True


def test_template_rows_are_reported_as_a_problem(tmp_path):
    rows = _climbing_ammonia(4)
    for row in rows:
        row[-1] = "example row - delete this line"
    path = _write(tmp_path / "template.csv", rows)

    report = audit(path)
    assert report["usable"] is False
    assert any("example row" in problem for problem in report["problems"])


def test_impossible_values_are_caught_before_the_loader_clips_them(tmp_path):
    """pH 20 and DO 50 are unit errors; clipping them would hide that."""
    rows = [
        ["2026-12-01T06:00:00", "pond_1", "carp", 20.0, 6.0, 0.02, 9.0, 30.0, 28.0, 1.0, ""],
        ["2026-12-01T18:00:00", "pond_1", "carp", 7.9, 50.0, 0.02, 9.0, 30.0, 28.0, 1.0, ""],
        ["2026-12-02T06:00:00", "pond_1", "carp", 7.9, 6.0, -1.0, 9.0, 30.0, 28.0, 1.0, ""],
    ]
    report = audit(_write(tmp_path / "impossible.csv", rows))

    assert report["usable"] is False
    assert set(report["impossible_values"]) == {"ph", "do", "ammonia"}
    assert report["impossible_values"]["ph"]["observed_max"] == 20.0
    assert any("outside physical limits" in problem for problem in report["problems"])


def test_an_unknown_species_names_the_allowed_values(tmp_path):
    rows = _climbing_ammonia(4)
    for row in rows:
        row[2] = "praan"
    report = audit(_write(tmp_path / "species.csv", rows))

    assert report["usable"] is False
    problem = next(item for item in report["problems"] if "unknown species" in item)
    assert "shrimp" in problem and "tilapia" in problem and "carp" in problem


def test_a_missing_parameter_column_is_reported(tmp_path):
    header = ["timestamp", "pond_id", "species", "ph", "do", "ammonia"]
    rows = [["2026-12-01T06:00:00", "pond_1", "carp", 7.9, 6.2, 0.02]]
    report = audit(_write(tmp_path / "missing.csv", rows, header=header))

    assert report["usable"] is False
    assert any("missing required parameter columns" in problem for problem in report["problems"])


def test_a_thin_pond_is_a_warning_not_a_problem(tmp_path):
    rows = _climbing_ammonia(2)
    report = audit(_write(tmp_path / "thin.csv", rows))

    assert report["usable"] is True, "two readings are still loadable"
    assert any("fewer than 3 readings" in warning for warning in report["warnings"])


def test_a_subset_file_skips_the_drift_check_and_says_so(tmp_path):
    header = ["timestamp", "pond_id", "species", "ph", "do", "ammonia", "temperature"]
    rows = [
        [f"2026-12-0{day}T06:00:00", "pond_1", "carp", 7.9, 6.2, 0.02, 28.0]
        for day in range(1, 6)
    ]
    report = audit(
        _write(tmp_path / "subset.csv", rows, header=header),
        parameters=("ph", "do", "ammonia", "temperature"),
    )

    assert report["usable"] is True
    assert report["parameters"] == ["ph", "do", "ammonia", "temperature"]
    assert any("drift check skipped" in warning for warning in report["warnings"])
    assert "trend_warnings" not in report["ponds"]["pond_1"]


def test_a_bad_timestamp_is_a_problem(tmp_path):
    rows = _climbing_ammonia(3)
    rows[1][0] = "not-a-date"
    report = audit(_write(tmp_path / "stamp.csv", rows))
    assert report["usable"] is False
    assert any("unreadable timestamp" in problem for problem in report["problems"])


def test_render_names_the_next_command_when_usable(tmp_path):
    path = _write(tmp_path / "clean.csv", _climbing_ammonia(8))
    printed = render(audit(path))
    assert "verdict: USABLE" in printed
    assert "python evaluate.py --source real --path" in printed
    assert "--parameters ph,do,ammonia,nitrate,turbidity,temperature,salinity" in printed


def test_render_explains_an_unreadable_file(tmp_path):
    printed = render(audit(tmp_path / "nope.csv"))
    assert "UNUSABLE" in printed
    assert "file not found" in printed


def test_exit_codes(tmp_path, capsys):
    clean = _write(tmp_path / "clean.csv", _climbing_ammonia(8))
    assert main([str(clean)]) == 0

    broken = _write(tmp_path / "broken.csv", _climbing_ammonia(3)[:2] + [["x", "pond_1", "carp", 20.0, 6.0, 0.02, 9.0, 30.0, 28.0, 1.0, ""]])
    assert main([str(broken)]) == 1

    assert main([str(tmp_path / "absent.csv")]) == 2


def test_json_output_is_machine_readable(tmp_path, capsys):
    path = _write(tmp_path / "clean.csv", _climbing_ammonia(8))
    assert main([str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["usable"] is True
    assert payload["ponds"]["pond_1"]["rows"] == 8
