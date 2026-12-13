"""Reproducible evaluation report for AquaSentinel+.

Everything in ``results/`` is produced by this script. Nothing is typed by hand.

Run from ``backend/``::

    python evaluate.py                        # synthetic data, 3 seeds
    python evaluate.py --seeds 1 --no-figures # fast smoke run
    python evaluate.py --source real --path data/raw/ponds.csv
    python evaluate.py --source real --path data/raw/ponds.csv \
        --parameters ph,do,ammonia,nitrate,turbidity,temperature \
        --output results/real_eval

What it does:
1. loads the dataset through :func:`data_loader.load_dataset`,
2. trains and evaluates all five classifiers once per seed
   (:func:`model_training.train_and_evaluate`),
3. aggregates accuracy / macro-F1 per model as mean +/- std over the seeds,
4. records the class distribution *before* label noise, so the label-noise
   ceiling on the minority class is documented rather than discovered later,
5. writes ``results/metrics.json``, ``results/summary.md`` and (optionally)
   300-dpi figures ``results/fig_confusion_matrix.png`` and
   ``results/fig_leaderboard.png``.

The ceiling section is the honest part: with ``label_noise`` of the rows
relabelled at random, a fraction of the held-out "Critical" labels are not
Critical at all, so recall on that class has a hard upper bound below 100%.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data_loader import load_dataset
from model_training import ACCURACY_GUARD, train_and_evaluate
from species_config import SEED

RESULTS_DIR = Path("results")

#: Label noise used by the generator and by the ceiling calculation below. Kept
#: in one place so the report cannot describe a different noise level from the
#: one the models were trained on.
LABEL_NOISE = 0.06


def _class_distribution(frame, label_column: str = "label") -> dict:
    counts = frame[label_column].value_counts().to_dict()
    total = int(len(frame))
    return {
        "counts": {str(key): int(value) for key, value in counts.items()},
        "shares_pct": {
            str(key): round(float(value) * 100.0 / total, 2)
            for key, value in counts.items()
        },
        "total": total,
    }


def _noise_ceiling(distribution: dict, label_noise: float, clean: dict | None = None) -> dict:
    """Upper bound on recall once a fraction of labels is flipped at random.

    A row keeps its label with probability ``1 - label_noise``; a flipped row
    lands on a *different* class and can never be a true positive for its
    original class. So a perfect model cannot score above ``1 - label_noise``
    recall on any class.

    That bound is generous, because flipped rows also *inflate* the apparent
    size of a rare class. When the clean (noise-free) distribution is available
    — which it is for synthetic data, since the generator is deterministic per
    seed — the per-class bound is exact for the flipping model used:

        max_recall(c) = clean_count(c) * (1 - label_noise) / observed_count(c)

    i.e. of the rows now labelled ``c``, only those that truly are ``c`` can be
    recalled. For a rare class this is far below ``1 - label_noise``.
    """
    ceiling = {
        "label_noise": label_noise,
        "max_reachable_recall_pct": round((1.0 - label_noise) * 100.0, 2),
        "note": (
            "A classifier cannot exceed this recall on any class when this share "
            "of labels is randomised, even with a perfect model."
        ),
        "class_shares_pct": distribution["shares_pct"],
    }

    if clean is not None:
        observed = distribution["counts"]
        per_class = {}
        spurious = {}
        for label, clean_count in clean["counts"].items():
            observed_count = observed.get(label, 0)
            if observed_count:
                per_class[label] = round(
                    min(1.0, clean_count * (1.0 - label_noise) / observed_count) * 100.0, 2
                )
                spurious[label] = round(
                    max(0.0, 1.0 - clean_count / observed_count) * 100.0, 2
                )
        ceiling["per_class_max_recall_pct"] = per_class
        ceiling["spurious_label_share_pct"] = spurious
        ceiling["note"] = (
            "A perfect model is capped by how many rows of a class still carry the true "
            "label after random flipping. per_class_max_recall_pct is computed from the "
            "noise-free class counts for the same seed, so it is exact for this generator; "
            "spurious_label_share_pct is the share of each label that the flip created."
        )
    return ceiling


def _measure(
    source: str,
    path: str | None,
    seed: int,
    label_noise: float,
    parameters=None,
) -> tuple[dict, dict | None]:
    """Return the observed class distribution and, for synthetic data, the clean one."""
    if source == "synthetic":
        observed_frame = load_dataset(source=source, path=path, seed=seed, label_noise=label_noise)
    else:
        observed_frame = load_dataset(source=source, path=path, parameters=parameters)
    observed = _class_distribution(observed_frame)
    if source != "synthetic":
        return observed, None
    clean_frame = load_dataset(source=source, path=path, seed=seed, label_noise=0.0)
    return observed, _class_distribution(clean_frame)


def _external_data_ceiling(distribution: dict) -> dict:
    """Stand-in for the noise ceiling when the source carries no synthetic noise.

    External files are not generated with a known flip rate, so there is no
    numerical bound to compute. Saying that plainly is better than reusing the
    synthetic 6% figure, which would describe data the models never saw.
    """
    return {
        "label_noise": 0.0,
        "max_reachable_recall_pct": None,
        "note": (
            "External data: no synthetic label noise was added, so the generator ceiling does "
            "not apply. Read the per-class table instead. A public dataset can still contain "
            "leaky labels - see docs/DATA_NOTES.md section 4.2 for the Kaggle dataset whose "
            "label is a single dissolved-oxygen threshold."
        ),
        "class_shares_pct": distribution["shares_pct"],
    }


def _aggregate(runs: list[dict]) -> dict:
    names = [row["model"] for row in runs[0]["leaderboard"]]
    aggregated = {}
    for name in names:
        accuracies = []
        macro_f1 = []
        weighted_f1 = []
        for run in runs:
            row = next(item for item in run["leaderboard"] if item["model"] == name)
            accuracies.append(row["accuracy"])
            macro_f1.append(row["macro_f1"])
            weighted_f1.append(row["f1"])
        aggregated[name] = {
            "accuracy_mean": round(float(np.mean(accuracies)), 2),
            "accuracy_std": round(float(np.std(accuracies)), 2),
            "macro_f1_mean": round(float(np.mean(macro_f1)), 2),
            "macro_f1_std": round(float(np.std(macro_f1)), 2),
            "weighted_f1_mean": round(float(np.mean(weighted_f1)), 2),
            "weighted_f1_std": round(float(np.std(weighted_f1)), 2),
            "flagged_suspicious": any(
                row["flagged_suspicious"]
                for run in runs
                for row in run["leaderboard"]
                if row["model"] == name
            ),
        }
    return aggregated


def _write_figures(best_run: dict, output_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib is pinned in requirements
        return []

    written: list[str] = []

    matrix = np.array(best_run["confusion_matrix"], dtype=float)
    labels = best_run["class_labels"]
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=300)
    image = ax.imshow(matrix, cmap="BuGn")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{best_run['best_model']} hold-out confusion matrix")
    threshold = matrix.max() / 2.0
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(
                column,
                row,
                int(matrix[row][column]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if matrix[row][column] > threshold else "#0a1f24",
            )
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = output_dir / "fig_confusion_matrix.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    written.append(path.name)

    rows = best_run["leaderboard"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=300)
    positions = np.arange(len(rows))
    ax.bar(positions - 0.2, [row["accuracy"] for row in rows], width=0.4, label="Accuracy")
    ax.bar(positions + 0.2, [row["macro_f1"] for row in rows], width=0.4, label="Macro F1")
    ax.set_xticks(positions, [row["model"] for row in rows], rotation=20)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent")
    ax.legend(frameon=False)
    ax.set_title("Hold-out performance")
    fig.tight_layout()
    path = output_dir / "fig_leaderboard.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    written.append(path.name)

    return written


def _summary_markdown(report: dict) -> str:
    lines = [
        "# AquaSentinel+ evaluation summary",
        "",
        f"Generated {report['generated_at']} from `evaluate.py` "
        f"(Python {report['python']}, seed(s) {report['seeds']}).",
        "",
        f"Dataset source: `{report['source']}`, {report['dataset_size']} rows, "
        f"train {report['n_train']} / test {report['n_test']}.",
        "",
        "## Class distribution",
        "",
        "| class | rows | share % |",
        "|---|---:|---:|",
    ]
    for label, count in sorted(report["class_distribution"]["counts"].items()):
        share = report["class_distribution"]["shares_pct"][label]
        lines.append(f"| {label} | {count} | {share} |")

    lines += [
        "",
        "## Models (mean ± std over seeds)",
        "",
        "Selected by stratified 5-fold CV macro-F1 on the training split only; "
        "the scaler is refit inside every fold.",
        "",
        "| model | accuracy | macro F1 | weighted F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in report["aggregated"].items():
        lines.append(
            f"| {name} | {stats['accuracy_mean']} ± {stats['accuracy_std']} "
            f"| {stats['macro_f1_mean']} ± {stats['macro_f1_std']} "
            f"| {stats['weighted_f1_mean']} ± {stats['weighted_f1_std']} |"
        )

    best = report["best"]
    pick_seed = report["per_seed"][0]["seed"] if report.get("per_seed") else None
    seed_note = f" at seed {pick_seed}" if pick_seed is not None else ""
    ranking = sorted(
        report["aggregated"].items(), key=lambda item: item[1]["macro_f1_mean"], reverse=True
    )
    if ranking:
        top_name, top_stats = ranking[0]
        pick_note = (
            f"`{best['model']}` is what cross-validation picked{seed_note} — the model the API "
            f"serves for that seed. Ranked by mean macro-F1 across seeds, the strongest model is "
            f"**{top_name}** ({top_stats['macro_f1_mean']} ± {top_stats['macro_f1_std']})."
        )
    else:
        pick_note = f"`{best['model']}` is what cross-validation picked{seed_note}."

    lines += [
        "",
        f"## Selected model{seed_note}: {best['model']}",
        "",
        pick_note,
        "",
        "| class | precision | recall | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, metrics in best["per_class_metrics"].items():
        lines.append(
            f"| {label} | {metrics['precision']} | {metrics['recall']} "
            f"| {metrics['f1']} | {metrics['support']} |"
        )

    lines += [
        "",
        "Confusion matrix, rows = actual, columns = predicted, "
        f"order {best['class_labels']}:",
        "",
        "```",
        *[str(row) for row in best["confusion_matrix"]],
        "```",
        "",
    ]

    ceiling = report["ceiling"]
    if ceiling.get("max_reachable_recall_pct") is None:
        lines += [
            "",
            "## Label-noise ceiling",
            "",
            "Not applicable to this run. " + ceiling["note"],
            "",
        ]
    else:
        lines += [
            "",
            "## Label-noise ceiling",
            "",
            f"Label noise: {ceiling['label_noise']}. "
            f"Generous bound on any class: **{ceiling['max_reachable_recall_pct']}%**. "
            f"{ceiling['note']}",
            "",
        ]
    per_class_max = ceiling.get("per_class_max_recall_pct")
    if per_class_max:
        spurious = report["ceiling"].get("spurious_label_share_pct", {})
        lines += [
            "| class | max reachable recall % | share of the label created by flipping % |",
            "|---|---:|---:|",
        ]
        for label, value in per_class_max.items():
            lines.append(f"| {label} | {value} | {spurious.get(label, 0.0)} |")
        lines.append("")

    if report["source"] == "synthetic":
        lines += [
            "",
            "## What these numbers do not prove",
            "",
            "The labels are derived from the same species ranges used to build the features, "
            "so the classifiers largely relearn the Pollution Index rule plus noise. "
            "This is internal consistency, not field validation: no real pond dataset was used "
            f"(source: `{report['source']}`).",
            "",
        ]
    else:
        scored = report.get("parameters")
        scored_text = (
            f"`{', '.join(scored)}`" if scored else "all seven parameters"
        )
        lines += [
            "",
            "## What these numbers do not prove",
            "",
            f"Source: `{report.get('path') or 'external file'}` - an external dataset, not a "
            f"survey of this project's ponds. Scoring {scored_text}.",
            "",
            "The labels are still produced by the species ranges in `species_config`, applied to "
            "external feature values. The classifiers therefore relearn the same rule; what "
            "changed is that the features now come from outside this repository. That is stronger "
            "than a purely synthetic run, and it is still **not** field validation.",
            "",
            "Read `docs/DATA_NOTES.md` before quoting any number: the public datasets available "
            "to this project are threshold-derived or carry leaky labels, and one of them labels "
            "readings by a dissolved-oxygen threshold alone.",
            "",
        ]
    return "\n".join(lines)


def run_evaluation(
    source: str = "synthetic",
    path: str | None = None,
    seeds: tuple[int, ...] = (SEED, SEED + 1, SEED + 2),
    output_dir: str | Path = "results",
    model_dir: str | Path | None = None,
    figures: bool = True,
    verbose: bool = True,
    parameters=None,
) -> dict:
    """Train over several seeds and write the evaluation artifacts.

    Model artifacts are written to a throwaway directory unless ``model_dir``
    is given. Evaluating must never silently swap the artifacts the API is
    serving (an earlier version left the last seed's pickles behind, so the
    dashboard reported a different "best model" after every report run).
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    scratch = tempfile.TemporaryDirectory() if model_dir is None else None
    target = Path(scratch.name) if scratch else Path(model_dir)
    # An external file does not change with the seed, so read it once.
    external_frame = None
    if source != "synthetic":
        external_frame = load_dataset(source=source, path=path, parameters=parameters)
    try:
        for seed in seeds:
            frame = (
                external_frame
                if external_frame is not None
                else load_dataset(source=source, path=path, seed=seed)
            )
            run = train_and_evaluate(
                frame,
                output_dir=target,
                seed=seed,
                verbose=verbose,
                parameters=parameters,
            )
            runs.append(run)
    finally:
        if scratch:
            scratch.cleanup()

    # Same seed as ``best_run`` so the ceiling describes the split whose
    # per-class metrics are printed below it.
    distribution, clean = _measure(source, path, seeds[0], LABEL_NOISE, parameters=parameters)
    ceiling = (
        _noise_ceiling(distribution, LABEL_NOISE, clean)
        if source == "synthetic"
        else _external_data_ceiling(distribution)
    )

    best_run = runs[0]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "source": source,
        "path": str(path) if path else None,
        "parameters": list(parameters) if parameters is not None else None,
        "dataset_size": best_run["dataset_size"],
        "n_train": best_run["n_train"],
        "n_test": best_run["n_test"],
        "seeds": list(seeds),
        "cv_method": best_run["cv_method"],
        "accuracy_guard": ACCURACY_GUARD,
        "class_distribution": distribution,
        "ceiling": ceiling,
        "aggregated": _aggregate(runs),
        "best": {
            "model": best_run["best_model"],
            "class_labels": best_run["class_labels"],
            "confusion_matrix": best_run["confusion_matrix"],
            "per_class_metrics": best_run["per_class_metrics"],
        },
        "per_seed": [
            {
                "seed": run["seed"],
                "best_model": run["best_model"],
                "leaderboard": run["leaderboard"],
            }
            for run in runs
        ],
        "figures": [],
    }

    if figures:
        report["figures"] = _write_figures(best_run, output)

    (output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "summary.md").write_text(_summary_markdown(report), encoding="utf-8")
    return report


def refresh_ceiling(
    source: str = "synthetic",
    path: str | None = None,
    seed: int = SEED,
    output_dir: str | Path = "results",
    parameters=None,
) -> dict:
    """Recompute the class distribution and noise ceiling in an existing report.

    Training is the expensive part; this only regenerates the datasets, so the
    honesty section can be refreshed in seconds without re-running 15 fits.
    """
    output = Path(output_dir)
    metrics_path = output / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"No report at {metrics_path}; run evaluate.py first")

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    distribution, clean = _measure(source, path, seed, LABEL_NOISE, parameters=parameters)
    report["class_distribution"] = distribution
    report["ceiling"] = (
        _noise_ceiling(distribution, LABEL_NOISE, clean)
        if source == "synthetic"
        else _external_data_ceiling(distribution)
    )
    report["ceiling_refreshed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["ceiling_seed"] = seed

    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(_summary_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaSentinel+ evaluation report")
    parser.add_argument("--source", default="synthetic", choices=["synthetic", "real"])
    parser.add_argument("--path", default=None, help="CSV path when --source real")
    parser.add_argument(
        "--parameters",
        default=None,
        help="comma-separated parameter subset for --source real, e.g. "
        "ph,do,ammonia,nitrate,turbidity,temperature (default: all seven)",
    )
    parser.add_argument("--seeds", default=f"{SEED},{SEED + 1},{SEED + 2}")
    parser.add_argument("--output", default=str(RESULTS_DIR))
    parser.add_argument(
        "--models",
        default=None,
        help="also write model artifacts to this directory (default: a temp dir, "
        "so the artifacts the API serves are never overwritten)",
    )
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--ceiling-only",
        action="store_true",
        help="only refresh the class distribution and noise ceiling in results/metrics.json",
    )
    args = parser.parse_args()

    seeds = tuple(int(item) for item in args.seeds.split(",") if item.strip())
    parameters = None
    if args.parameters:
        parameters = tuple(item.strip() for item in args.parameters.split(",") if item.strip())
    elif args.source == "synthetic":
        parameters = None

    if args.parameters and args.source == "synthetic":
        raise SystemExit(
            "--parameters only applies to --source real; synthetic data always carries all seven"
        )

    if args.ceiling_only:
        report = refresh_ceiling(
            source=args.source,
            path=args.path,
            seed=seeds[0],
            output_dir=args.output,
            parameters=parameters,
        )
        print(f"Refreshed class distribution and ceiling in {Path(args.output) / 'metrics.json'}")
        print(json.dumps(report["ceiling"], indent=2))
        return

    report = run_evaluation(
        source=args.source,
        path=args.path,
        seeds=seeds,
        output_dir=args.output,
        model_dir=args.models,
        figures=not args.no_figures,
        parameters=parameters,
    )

    print(f"\nWrote {Path(args.output) / 'metrics.json'} and summary.md")
    print(f"Selected at seed {report['per_seed'][0]['seed']}: {report['best']['model']}")
    for label, metrics in report["best"]["per_class_metrics"].items():
        print(
            f"  {label:<9} precision={metrics['precision']:>6} "
            f"recall={metrics['recall']:>6} f1={metrics['f1']:>6} "
            f"support={metrics['support']}"
        )


if __name__ == "__main__":
    main()
