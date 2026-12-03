"""Tests for the evaluation report (small dataset, single seed, no figures)."""

import json
from pathlib import Path

import pytest

from evaluate import _noise_ceiling, _write_figures, refresh_ceiling, run_evaluation


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    output = tmp_path_factory.mktemp("results")
    models = tmp_path_factory.mktemp("models")
    return run_evaluation(
        source="synthetic",
        seeds=(11,),
        output_dir=output,
        model_dir=models,
        figures=False,
        verbose=False,
    ), output


def test_metrics_json_is_written_and_matches_the_report(report):
    summary, output = report
    stored = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert stored["best"]["model"] == summary["best"]["model"]
    assert stored["dataset_size"] == summary["dataset_size"]
    assert (output / "summary.md").is_file()


def test_every_model_is_aggregated(report):
    summary, _ = report
    assert set(summary["aggregated"]) == {
        "Random Forest",
        "XGBoost",
        "SVM",
        "KNN",
        "Decision Tree",
    }


def test_report_contains_per_class_metrics_for_all_three_classes(report):
    summary, _ = report
    assert set(summary["best"]["per_class_metrics"]) == {"Critical", "Moderate", "Safe"}


def test_accuracy_guard_is_respected(report):
    summary, _ = report
    for stats in summary["aggregated"].values():
        assert stats["accuracy_mean"] < summary["accuracy_guard"]
        assert stats["flagged_suspicious"] is False


def test_class_distribution_shares_sum_to_100(report):
    summary, _ = report
    shares = summary["class_distribution"]["shares_pct"]
    assert sum(shares.values()) == pytest.approx(100.0, abs=0.05)


def test_noise_ceiling_is_documented_not_guessed():
    ceiling = _noise_ceiling({"shares_pct": {"Safe": 70.0}}, 0.06)
    assert ceiling["max_reachable_recall_pct"] == 94.0
    assert "cannot exceed" in ceiling["note"]
    assert "per_class_max_recall_pct" not in ceiling


def test_per_class_ceiling_is_computed_from_clean_counts():
    observed = {
        "counts": {"Critical": 200, "Safe": 800},
        "shares_pct": {"Critical": 20.0, "Safe": 80.0},
        "total": 1000,
    }
    clean = {
        "counts": {"Critical": 100, "Safe": 900},
        "shares_pct": {"Critical": 10.0, "Safe": 90.0},
        "total": 1000,
    }
    ceiling = _noise_ceiling(observed, 0.06, clean)
    # 100 true Critical rows survive flipping at 94%, but 200 rows are labelled Critical.
    assert ceiling["per_class_max_recall_pct"]["Critical"] == pytest.approx(47.0)
    assert ceiling["spurious_label_share_pct"]["Critical"] == pytest.approx(50.0)
    # A class can gain rows from flipping, so its raw bound exceeds 100 and is capped there.
    assert ceiling["per_class_max_recall_pct"]["Safe"] == 100.0
    assert "noise-free" in ceiling["note"]


def test_synthetic_report_measures_a_per_class_ceiling(report):
    summary, _ = report
    per_class = summary["ceiling"]["per_class_max_recall_pct"]
    assert set(per_class) == {"Critical", "Moderate", "Safe"}
    # The rare class must be capped harder than the common one.
    assert per_class["Critical"] < per_class["Safe"]
    assert all(0.0 < value <= 100.0 for value in per_class.values())


def test_figures_are_written(report):
    summary, output = report
    best_run = {
        "best_model": summary["best"]["model"],
        "class_labels": summary["best"]["class_labels"],
        "confusion_matrix": summary["best"]["confusion_matrix"],
        "leaderboard": summary["per_seed"][0]["leaderboard"],
    }
    names = _write_figures(best_run, output)
    assert names == ["fig_confusion_matrix.png", "fig_leaderboard.png"]
    for name in names:
        assert (output / name).stat().st_size > 5000, name


def test_evaluation_never_overwrites_the_served_artifacts(monkeypatch, tmp_path):
    """A report run must not change what ``models/`` serves (temp dir instead)."""
    import evaluate as ev

    seen = []
    fake_run = {
        "seed": 11,
        "dataset_size": 40,
        "n_train": 32,
        "n_test": 8,
        "cv_method": "stub",
        "best_model": "SVM",
        "class_labels": ["Critical", "Moderate", "Safe"],
        "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "per_class_metrics": {
            label: {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}
            for label in ("Critical", "Moderate", "Safe")
        },
        "leaderboard": [],
    }
    distribution = {
        "counts": {"Safe": 30, "Critical": 10},
        "shares_pct": {"Safe": 75.0, "Critical": 25.0},
        "total": 40,
    }

    def fake_train(frame, output_dir="models", seed=11, verbose=True):
        seen.append(Path(output_dir))
        assert Path(output_dir).is_dir(), "the run directory must exist before fitting"
        return dict(fake_run, seed=seed)

    monkeypatch.setattr(ev, "train_and_evaluate", fake_train)
    monkeypatch.setattr(ev, "load_dataset", lambda **kwargs: object())
    monkeypatch.setattr(ev, "_measure", lambda *args, **kwargs: (distribution, distribution))

    report = ev.run_evaluation(
        seeds=(11, 12), output_dir=tmp_path, figures=False, verbose=False
    )

    assert report["seeds"] == [11, 12]
    assert len(seen) == 2
    assert seen[0] == seen[1], "all seeds share one scratch directory"
    assert not seen[0].exists(), "the scratch directory is removed afterwards"
    assert seen[0].parent != tmp_path, "artifacts are never written beside the report"


def test_class_distribution_uses_the_requested_label_noise():
    """``_measure`` used to ignore its ``label_noise`` argument."""
    from evaluate import _measure

    noisy, clean = _measure("synthetic", None, 42, 0.06)
    assert noisy["counts"] != clean["counts"], "6% flipping must change the label counts"

    plain, _ = _measure("synthetic", None, 42, 0.0)
    assert plain["counts"] == clean["counts"], "0% noise must reproduce the clean counts"


def test_ceiling_only_refresh_rewrites_the_report(report):
    summary, output = report
    refreshed = refresh_ceiling(seed=summary["seeds"][0], output_dir=output)
    assert refreshed["best"]["model"] == summary["best"]["model"]
    assert "per_class_max_recall_pct" in refreshed["ceiling"]
    stored = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert stored["ceiling"]["per_class_max_recall_pct"] == refreshed["ceiling"]["per_class_max_recall_pct"]
    assert (output / "summary.md").read_text(encoding="utf-8").count("max reachable recall") == 1
