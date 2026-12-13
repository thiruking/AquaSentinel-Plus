"""Tests for ``scripts/add_paper_section.py``.

The point of that script is `AGENTS.md` rule 3: a document may not contain a
metric that the code did not produce. So the most important test here changes a
number in the metrics dict and asserts the generated sentence changes with it.

Nothing reads the real Word deliverables: the tests build their own minimal
package, so they run on a machine without the project's report files.
"""

from __future__ import annotations

import copy
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.add_paper_section import (  # noqa: E402
    TARGETS,
    build_blocks,
    insert_section,
    render_blocks,
)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _leaderboard(model: str, cv: float, accuracy: float, flagged: bool) -> list[dict]:
    return [{"model": model, "cv_mean": cv, "cv_std": 0.5, "accuracy": accuracy,
             "flagged_suspicious": flagged}]


def _experiment(parameters, model, cv, accuracy, flagged=False, ranges=None) -> dict:
    block = {
        "parameters": list(parameters),
        "rows_available": 1000,
        "rows_used": 1000,
        "subsampled": False,
        "majority_baseline_accuracy_pct": 33.0,
        "class_distribution": {},
        "cleaning_log": [],
        "training": {
            "best_model": model,
            "leaderboard": _leaderboard(model, cv, accuracy, flagged),
        },
    }
    if ranges:
        block["value_ranges"] = ranges
    return block


def _metrics() -> tuple[dict, dict, dict]:
    study = {
        "label_diagnostic": {
            "agreement_pct": {
                "do": {"agreement_pct": 87.65},
                "ph": {"agreement_pct": 11.11},
                "ammonia": {"agreement_pct": 22.22},
            }
        },
        "experiments": {
            "A_kaggle_our_pollution_index": _experiment(
                ("ph", "do", "ammonia", "nitrate", "turbidity", "temperature"),
                "Model A", 71.11, 72.22,
            ),
            "B_kaggle_source_label": _experiment(
                ("ph", "do", "ammonia", "nitrate", "turbidity", "temperature"),
                "Model B", 82.33, 83.44, flagged=True,
                ranges={
                    "do": {"min": 0.0, "median": 9.0, "max": 44.44},
                    "temperature": {"min": 14.5, "median": 26.7, "max": 55.55},
                },
            ),
            "C_mendeley_source_label": _experiment(
                ("ph", "do", "ammonia", "temperature"), "Model C", 93.55, 94.66,
            ),
        },
        "anomaly": {
            "parameters": ["ph", "do", "ammonia", "nitrate", "turbidity", "temperature"],
            "per_station": {
                "s1": {"anomaly_rate_pct": 5.55},
                "s2": {"anomaly_rate_pct": 6.66},
            },
        },
    }
    evaluation = {
        "accuracy_guard": 99.5,
        "best": {
            "model": "Model E",
            "per_class_metrics": {"Critical": {"recall": 66.77}},
        },
        "aggregated": {"Model E": {"macro_f1_mean": 55.88, "macro_f1_std": 0.99}},
    }
    baseline = {
        "best": {"model": "Model S", "per_class_metrics": {"Critical": {"recall": 17.13}}},
        "ceiling": {"per_class_max_recall_pct": {"Critical": 43.49}, "label_noise": 0.06},
    }
    return study, evaluation, baseline


def _make_docx(path: Path, paragraphs: list[str]) -> Path:
    body = "".join(
        f"<w:p><w:r><w:t xml:space=\"preserve\">{text}</w:t></w:r></w:p>" for text in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}<w:sectPr/></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
            'package/2006/content-types"/>',
        )
        package.writestr("word/document.xml", document)
    return path


def _document_text(path: Path) -> str:
    with zipfile.ZipFile(path) as package:
        xml = package.read("word/document.xml").decode("utf-8")
    return "".join(node.text or "" for node in ElementTree.fromstring(xml).iter(f"{W}t"))


# --------------------------------------------------------------------------- #
# the numbers come from the metrics, not from the source
# --------------------------------------------------------------------------- #
def test_every_reported_number_comes_from_the_metrics():
    study, evaluation, baseline = _metrics()
    text = " ".join(
        str(payload) if kind != "table" else " ".join(" ".join(row) for row in payload[0])
        for kind, payload in build_blocks(study, evaluation, baseline, "paper")
    )
    for expected in ("87.65", "22.22", "82.33", "93.55", "55.88", "66.77", "17.13", "43.49",
                     "44.44", "5.55", "99.5"):
        assert expected in text, expected


def test_changing_one_metric_changes_the_generated_text():
    study, evaluation, baseline = _metrics()
    before = render_blocks(build_blocks(study, evaluation, baseline, "paper"))

    study = copy.deepcopy(study)
    study["label_diagnostic"]["agreement_pct"]["do"]["agreement_pct"] = 12.34

    after = render_blocks(build_blocks(study, evaluation, baseline, "paper"))
    assert before != after
    assert "12.34%" in _plain(after)
    assert "87.65%" not in _plain(after)


def _plain(section_xml: str) -> str:
    wrapped = (
        '<root xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"{section_xml}</root>"
    )
    return "".join(node.text or "" for node in ElementTree.fromstring(wrapped).iter(f"{W}t"))


def test_missing_metric_raises_instead_of_printing_a_default():
    study, evaluation, baseline = _metrics()
    del study["label_diagnostic"]
    with pytest.raises(KeyError, match="label_diagnostic"):
        build_blocks(study, evaluation, baseline, "paper")


def test_missing_ceiling_entry_names_the_full_path():
    study, evaluation, baseline = _metrics()
    del baseline["ceiling"]["per_class_max_recall_pct"]
    with pytest.raises(KeyError, match="ceiling -> per_class_max_recall_pct"):
        build_blocks(study, evaluation, baseline, "paper")


# --------------------------------------------------------------------------- #
# the section is shaped for its target
# --------------------------------------------------------------------------- #
def test_paper_and_report_targets_differ_in_marker_and_heading():
    assert TARGETS["paper"]["marker"] != TARGETS["report"]["marker"]
    assert TARGETS["paper"]["heading"] != TARGETS["report"]["heading"]

    study, evaluation, baseline = _metrics()
    paper = render_blocks(build_blocks(study, evaluation, baseline, "paper"))
    report = render_blocks(build_blocks(study, evaluation, baseline, "report"))
    assert "D. External Dataset Audit" in _plain(paper)
    assert "5.4 EXTERNAL DATASET AUDIT" in _plain(report)


def test_table_has_one_row_per_experiment_and_a_header():
    study, evaluation, baseline = _metrics()
    blocks = build_blocks(study, evaluation, baseline, "paper")
    table = next(payload for kind, payload in blocks if kind == "table")
    rows, widths, size = table
    assert [row[0] for row in rows] == ["Exp.", "A", "B", "C", "D"]
    assert all(len(row) == len(widths) for row in rows)
    assert size < 24, "the table must be smaller than body text to fit an IEEE column"


# --------------------------------------------------------------------------- #
# the splice
# --------------------------------------------------------------------------- #
def test_insert_writes_a_copy_and_leaves_the_original_untouched(tmp_path):
    study, evaluation, baseline = _metrics()
    section = render_blocks(build_blocks(study, evaluation, baseline, "paper"))

    source = _make_docx(
        tmp_path / "paper.docx",
        ["AquaSentinel+", "VI. RESULTS AND DISCUSSION", "VII. CONCLUSION AND FUTURE SCOPE"],
    )
    original = source.read_bytes()
    out = tmp_path / "paper_with_section.docx"

    result = insert_section(source, out, "VI. RESULTS AND DISCUSSION", section)

    assert source.read_bytes() == original, "the source document must not change"
    assert result["marker_still_present"] is True
    assert result["paragraphs_after"] > result["paragraphs_before"]
    assert out.stat().st_size > 0

    text = _document_text(out)
    assert "D. External Dataset Audit" in text
    assert "87.65%" in text
    assert "VI. RESULTS AND DISCUSSION" in text
    assert "VII. CONCLUSION AND FUTURE SCOPE" in text


def test_inserted_section_lands_before_the_marker(tmp_path):
    study, evaluation, baseline = _metrics()
    section = render_blocks(build_blocks(study, evaluation, baseline, "paper"))
    source = _make_docx(tmp_path / "p.docx", ["Body", "VI. RESULTS AND DISCUSSION", "After"])
    out = tmp_path / "p2.docx"
    insert_section(source, out, "VI. RESULTS AND DISCUSSION", section)

    text = _document_text(out)
    assert text.index("D. External Dataset Audit") < text.index("VI. RESULTS AND DISCUSSION")
    assert text.index("VI. RESULTS AND DISCUSSION") < text.index("After")


def test_inserted_table_parses_as_a_word_table(tmp_path):
    study, evaluation, baseline = _metrics()
    section = render_blocks(build_blocks(study, evaluation, baseline, "paper"))
    source = _make_docx(tmp_path / "t.docx", ["VI. RESULTS AND DISCUSSION"])
    out = tmp_path / "t2.docx"
    insert_section(source, out, "VI. RESULTS AND DISCUSSION", section)

    with zipfile.ZipFile(out) as package:
        assert package.testzip() is None
        root = ElementTree.fromstring(package.read("word/document.xml"))
    tables = root.iter(f"{W}tbl")
    table = next(tables)
    rows = list(table.iter(f"{W}tr"))
    assert len(rows) == 5
    assert len(list(rows[0].iter(f"{W}tc"))) == 5


def test_a_missing_marker_raises_and_writes_nothing(tmp_path):
    source = _make_docx(tmp_path / "m.docx", ["Some other heading"])
    out = tmp_path / "never.docx"
    with pytest.raises(LookupError, match="not found"):
        insert_section(source, out, "VI. RESULTS AND DISCUSSION", "<w:p/>")
    assert not out.exists()


def test_insertion_is_refused_twice(tmp_path):
    study, evaluation, baseline = _metrics()
    section = render_blocks(build_blocks(study, evaluation, baseline, "paper"))
    source = _make_docx(tmp_path / "d.docx", ["VI. RESULTS AND DISCUSSION"])
    first = tmp_path / "d1.docx"
    insert_section(source, first, "VI. RESULTS AND DISCUSSION", section)

    with pytest.raises(ValueError, match="already in this document"):
        insert_section(first, tmp_path / "d2.docx", "VI. RESULTS AND DISCUSSION", section)


def test_out_must_differ_from_in(tmp_path):
    source = _make_docx(tmp_path / "same.docx", ["VI. RESULTS AND DISCUSSION"])
    with pytest.raises(ValueError, match="must differ"):
        insert_section(source, source, "VI. RESULTS AND DISCUSSION", "<w:p/>")


def test_written_package_keeps_every_other_part(tmp_path):
    source = _make_docx(tmp_path / "parts.docx", ["VI. RESULTS AND DISCUSSION"])
    out = tmp_path / "parts2.docx"
    insert_section(source, out, "VI. RESULTS AND DISCUSSION", "<w:p/>")

    with zipfile.ZipFile(source) as before, zipfile.ZipFile(out) as after:
        assert set(before.namelist()) == set(after.namelist())
        assert after.read("[Content_Types].xml") == before.read("[Content_Types].xml")


def test_cli_dry_run_prints_the_section(tmp_path, capsys):
    from scripts.add_paper_section import main

    study, evaluation, baseline = _metrics()
    paths = {}
    for name, payload in (("study", study), ("evaluation", evaluation), ("baseline", baseline)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = str(path)

    code = main([
        "--target", "paper", "--dry-run",
        "--study", paths["study"],
        "--evaluation", paths["evaluation"],
        "--baseline", paths["baseline"],
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "D. External Dataset Audit" in printed
    assert "87.65%" in printed


def test_cli_reports_a_missing_metrics_file_without_a_traceback(tmp_path, capsys):
    from scripts.add_paper_section import main

    code = main([
        "--target", "paper", "--dry-run",
        "--study", str(tmp_path / "nope.json"),
        "--evaluation", str(tmp_path / "nope2.json"),
        "--baseline", str(tmp_path / "nope3.json"),
    ])
    assert code == 2
    assert "Run the producer first" in capsys.readouterr().err
