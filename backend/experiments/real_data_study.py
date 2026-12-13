"""External-data study for AquaSentinel+ (experiments A-D).

Why this file exists
--------------------
The shipped dataset is synthetic and its label is a deterministic function of the
features (see ``docs/DATA_NOTES.md`` section 2). Every accuracy number measured on
it is a rule-relearning check, not evidence of field accuracy. This script runs the
project's own protocol on two public datasets so the limitation is measured instead
of argued.

Experiments
-----------
A  Kaggle ``apgopi/pondsdata``, six parameters, label = *our* Pollution Index band.
   Shows the pipeline runs unchanged on external feature distributions. The label is
   still derived from the species ranges, so this is NOT field accuracy.
B  Kaggle, same features, label = the dataset's own ``label_3class``. Independent
   label, so it is the only supervised run here that can disagree with our rule.
C  Mendeley ``y78ty2g293`` (CC BY 4.0), four parameters, label = the authors'
   ``Water Quality`` column.
D  Isolation Forest on the Kaggle readings. Unsupervised, so it needs no label; this
   is the one place the external data is used exactly as intended.

What the study cannot do
------------------------
Neither public dataset is a set of field measurements. The Mendeley authors state
their rows were prepared from threshold values, and the Kaggle labels do not follow
the Kaggle parameters (see ``results/real/summary.md``: class means disagree with
water-quality physics and the class counts are exactly balanced). A model trained on
them cannot claim real-pond accuracy, and this script never prints such a claim.

Usage (from ``backend/``)::

    python experiments/real_data_study.py
    python experiments/real_data_study.py --max-rows 8000 --no-svm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from model_training import train_and_evaluate  # noqa: E402
from pollution_index import calculate_pollution_index  # noqa: E402
from species_config import PARAMETER_UNITS, SEED  # noqa: E402

RAW = BACKEND / "data" / "raw"
RESULTS = BACKEND / "results" / "real"

KAGGLE_3CLASS = RAW / "pondsdata" / "Aquaponds Dataset.csv"
KAGGLE_SERIES = RAW / "pondsdata" / "Ponds data.csv"
MENDELEY_CSV = RAW / "WQD.csv"

KAGGLE_COLUMNS = {
    "NITRATE(PPM)": "nitrate",
    "PH": "ph",
    "AMMONIA(mg/l)": "ammonia",
    "TEMP": "temperature",
    "DO": "do",
    "TURBIDITY": "turbidity",
}
# Salinity is absent from every file in the Kaggle archive, so it is never imputed.
KAGGLE_PARAMETERS = ("ph", "do", "ammonia", "nitrate", "turbidity", "temperature")

# Mendeley has no salinity and no nitrate (it ships nitrite, a different ion), and
# its turbidity is a Secchi depth in cm, not NTU. Only these four are unit-compatible.
MENDELEY_COLUMNS = {
    "pH`": "ph",
    "DO(mg/L)": "do",
    "Ammonia (mg L-1 )": "ammonia",
    "Temp": "temperature",
}
MENDELEY_PARAMETERS = ("ph", "do", "ammonia", "temperature")

# Loose physical plausibility bounds; only impossible values are removed, and every
# removal is counted in the cleaning log. Tight bounds would hide inconvenient data.
PLAUSIBLE = {
    "ph": (3.0, 11.0),
    "do": (0.0, 25.0),
    "ammonia": (0.0, 25.0),
    "nitrate": (0.0, 500.0),
    "turbidity": (0.0, 500.0),
    "temperature": (5.0, 45.0),
    "salinity": (0.0, 60.0),
}

PROVENANCE = {
    "kaggle_pondsdata": {
        "title": "Pondsdata - water quality data for aquaculture",
        "author": "Arepalli Peda Gopi",
        "url": "https://www.kaggle.com/datasets/apgopi/pondsdata",
        "licence": "Unknown (Kaggle reports no licence)",
        "archive_sha256": "5e7202c4094bc0305224c5fe9de2cf885edaeb1a8915aef3563ef2c80a37edff",
        "note": "Archive hash measured here; Kaggle publishes no checksum to compare against.",
    },
    "mendeley_y78ty2g293": {
        "title": "Aquaculture - Water Quality Dataset, version 2",
        "authors": "Venkataramana Veeramsetty, Rajeshwarrao Arabelli, T. Bernatin",
        "doi": "10.17632/y78ty2g293.2",
        "url": "https://data.mendeley.com/datasets/y78ty2g293",
        "licence": "CC BY 4.0",
        "file_sha256": "5f50c56347c6314e1ac9bd3ce27e7edabd9a005eecd02713ad059cb388ece261",
        "note": "Hash matches the publisher's published sha256_hash for WQD.xlsx.",
    },
}


def _coerce_and_clean(
    frame: pd.DataFrame,
    columns: dict[str, str],
    parameters: tuple[str, ...],
    label_column: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Rename, coerce, drop unusable rows and record every step."""
    log: list[str] = [f"read {len(frame)} rows"]
    frame = frame.rename(columns=columns)

    for parameter in parameters:
        frame[parameter] = pd.to_numeric(frame[parameter], errors="coerce")
    frame["label"] = pd.to_numeric(frame[label_column], errors="coerce")

    before = len(frame)
    frame = frame.dropna(subset=list(parameters) + ["label"]).reset_index(drop=True)
    log.append(f"dropped {before - len(frame)} rows with a non-numeric or missing parameter/label")

    before = len(frame)
    frame = frame.drop_duplicates(subset=list(parameters) + ["label"]).reset_index(drop=True)
    log.append(f"dropped {before - len(frame)} duplicate readings")

    for parameter in parameters:
        low, high = PLAUSIBLE[parameter]
        before = len(frame)
        frame = frame[frame[parameter].between(low, high)].reset_index(drop=True)
        if before != len(frame):
            log.append(
                f"dropped {before - len(frame)} rows with {parameter} outside {low}-{high} {PARAMETER_UNITS[parameter]}"
            )
    return frame, log


def diagnose_single_feature_labels(
    frame: pd.DataFrame,
    parameters: tuple[str, ...],
) -> dict:
    """Test whether the source label is a pure threshold rule on one parameter.

    For each parameter the class ranges are compared. If every class occupies a
    disjoint interval of that parameter, the midpoints between neighbouring
    intervals become thresholds, the readings are re-labelled by thresholding,
    and the agreement with the published class is reported.

    A parameter reaching 100% with disjoint ranges means the published label is
    literally that parameter's threshold rule. Any classifier then scores ~100%
    on it, which is a dataset leak rather than a learnable water-quality signal.
    """
    if "label_raw" not in frame.columns:
        return {}
    actual = frame["label_raw"].astype(int).to_numpy()
    results: dict[str, dict] = {}
    for parameter in parameters:
        stats = (
            frame.groupby("label_raw")[parameter]
            .agg(["min", "max", "mean"])
            .sort_values("mean")
        )
        class_order = [int(index) for index in stats.index]
        thresholds: list[float] = []
        separable = True
        for position in range(len(stats) - 1):
            lower_max = float(stats["max"].iloc[position])
            upper_min = float(stats["min"].iloc[position + 1])
            if lower_max > upper_min:
                separable = False
            thresholds.append((lower_max + upper_min) / 2.0)

        values = frame[parameter].to_numpy(dtype=float)
        position = np.zeros(len(values), dtype=int)
        for threshold in thresholds:
            position += (values > threshold).astype(int)
        predicted = np.array([class_order[value] for value in position])
        agreement = float((predicted == actual).mean()) * 100.0
        results[parameter] = {
            "class_ranges": {
                str(int(index)): [round(float(row["min"]), 4), round(float(row["max"]), 4)]
                for index, row in stats.iterrows()
            },
            "thresholds": [round(value, 4) for value in thresholds],
            "classes_separable": separable,
            "agreement_pct": round(agreement, 2),
        }
    return results


def load_kaggle_three_class() -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(KAGGLE_3CLASS, low_memory=False)
    frame, log = _coerce_and_clean(frame, KAGGLE_COLUMNS, KAGGLE_PARAMETERS, "label_3class")
    frame["species"] = "carp"
    # Keep the raw numeric class so the single-feature diagnostic can use it.
    frame["label_raw"] = frame["label"].astype(int)
    # The source labels carry no published meaning, so they are reported verbatim.
    frame["label"] = frame["label"].astype(int).map(lambda value: f"class_{value}")
    return frame, log


def load_mendeley() -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(MENDELEY_CSV, low_memory=False)
    frame, log = _coerce_and_clean(frame, MENDELEY_COLUMNS, MENDELEY_PARAMETERS, "Water Quality")
    frame["species"] = "carp"
    frame["label_raw"] = frame["label"].astype(int)
    frame["label"] = frame["label"].astype(int).map(lambda value: f"class_{value}")
    return frame, log


def with_our_label(frame: pd.DataFrame, parameters: tuple[str, ...], species: str) -> pd.DataFrame:
    """Attach the Pollution Index and its band, computed from our own rule."""
    readings = frame[list(parameters)].to_dict("records")
    results = [
        calculate_pollution_index(reading, species, parameters=parameters)
        for reading in readings
    ]
    frame = frame.copy()
    frame["pollution_index"] = [item["pollution_index"] for item in results]
    frame["label"] = [item["band"] for item in results]
    return frame


def stratified_sample(frame: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Take a stratified subsample so the runtime stays bounded and reproducible."""
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame
    sampled, _ = train_test_split(
        frame,
        train_size=max_rows,
        random_state=seed,
        stratify=frame["label"],
        shuffle=True,
    )
    return sampled.reset_index(drop=True)


def class_distribution(frame: pd.DataFrame) -> dict[str, dict]:
    counts = frame["label"].value_counts()
    total = int(counts.sum())
    return {
        str(label): {
            "count": int(count),
            "share_pct": round(int(count) / total * 100.0, 2),
        }
        for label, count in counts.items()
    }


def majority_baseline(frame: pd.DataFrame) -> float:
    """Accuracy a constant 'most common class' predictor would reach."""
    counts = frame["label"].value_counts()
    return round(float(counts.iloc[0]) / float(counts.sum()) * 100.0, 2)


def run_supervised(
    name: str,
    frame: pd.DataFrame,
    parameters: tuple[str, ...],
    species: str,
    log: list[str],
    max_rows: int,
    cv_folds: int,
    seed: int,
) -> dict:
    started = time.perf_counter()
    sampled = stratified_sample(frame, max_rows, seed)
    print(f"\n=== {name} :: {len(sampled)} rows, {len(parameters)} parameters ({', '.join(parameters)}) ===")
    trained = train_and_evaluate(
        sampled,
        output_dir=RESULTS / "artifacts" / name,
        seed=seed,
        cv_folds=cv_folds,
        verbose=True,
        parameters=parameters,
        save_artifacts=False,
    )
    elapsed = round(time.perf_counter() - started, 1)
    return {
        "experiment": name,
        "species": species,
        "parameters": list(parameters),
        "rows_available": int(len(frame)),
        "rows_used": int(len(sampled)),
        "subsampled": bool(len(sampled) != len(frame)),
        "majority_baseline_accuracy_pct": majority_baseline(sampled),
        "class_distribution": class_distribution(sampled),
        # Recorded on the full cleaned frame, before any subsampling, so a paper
        # can quote an observed range without retyping a number.
        "value_ranges": {
            parameter: {
                "min": round(float(frame[parameter].min()), 4),
                "median": round(float(frame[parameter].median()), 4),
                "max": round(float(frame[parameter].max()), 4),
            }
            for parameter in parameters
        },
        "cleaning_log": log,
        "seconds": elapsed,
        "training": trained,
    }


def run_anomaly(frame: pd.DataFrame, parameters: tuple[str, ...], species: str, log: list[str], seed: int) -> dict:
    """Experiment D: unsupervised Isolation Forest, no labels involved."""
    print(f"\n=== D :: Isolation Forest on {len(frame)} readings ===")
    started = time.perf_counter()
    per_station = {}
    for station, block in frame.groupby(frame["station"].fillna("unknown")):
        matrix = block[list(parameters)].to_numpy(dtype=float)
        model = IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=seed,
            n_jobs=-1,
        )
        flags = model.fit_predict(matrix)
        is_anomaly = flags == -1
        bands = [
            calculate_pollution_index(reading, species, parameters=parameters)["band"]
            for reading in block[list(parameters)].to_dict("records")
        ]
        table = pd.crosstab(pd.Series(bands, name="band"), pd.Series(is_anomaly, name="anomaly"))
        per_station[str(station)] = {
            "rows": int(len(block)),
            "anomaly_rate_pct": round(float(is_anomaly.mean()) * 100.0, 2),
            "band_vs_anomaly": {
                str(index): {str(column): int(table.loc[index, column]) for column in table.columns}
                for index in table.index
            },
        }
        print(
            f"  {station}: {len(block)} rows, "
            f"flagged {float(is_anomaly.mean()) * 100.0:.2f}%"
        )
    return {
        "experiment": "D",
        "description": "Isolation Forest per station, contamination 0.05, six parameters, no labels",
        "parameters": list(parameters),
        "rows_used": int(len(frame)),
        "cleaning_log": log,
        "per_station": per_station,
        "seconds": round(time.perf_counter() - started, 1),
    }


def _table(result: dict) -> list[str]:
    lines = [
        "| model | accuracy | precision | recall | weighted F1 | macro F1 | CV macro-F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result["training"]["leaderboard"]:
        lines.append(
            f"| {row['model']} | {row['accuracy']:.2f} | {row['precision']:.2f} | "
            f"{row['recall']:.2f} | {row['f1']:.2f} | {row['macro_f1']:.2f} | "
            f"{row['cv_mean']:.2f} +/- {row['cv_std']:.2f} |"
        )
    return lines


def write_summary(payload: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# External-data study",
        "",
        "Generated by `backend/experiments/real_data_study.py`. Every number below is",
        "code output; nothing here is hand-entered.",
        "",
        "**This is not field accuracy.** Neither source dataset contains measured pond",
        "samples: the Mendeley authors state their rows were prepared from threshold",
        "values, and the Kaggle labels do not follow the Kaggle parameters.",
        "",
    ]
    for name, block in payload["experiments"].items():
        lines += [f"## {name}", "", f"Rows used: **{block['rows_used']}** of "
                  f"{block['rows_available']}"
                  + (" (stratified subsample)" if block["subsampled"] else ""),
                  "", f"Parameters: `{', '.join(block['parameters'])}` | species "
                  f"profile `{block['species']}` | majority-class baseline "
                  f"**{block['majority_baseline_accuracy_pct']:.2f}%**", ""]
        lines += _table(block)
        lines += ["", "Class distribution: " + ", ".join(
            f"{label} {item['count']} ({item['share_pct']:.1f}%)"
            for label, item in block["class_distribution"].items()
        ), "", "Cleaning log:"] + [f"- {step}" for step in block["cleaning_log"]]
        lines += ["", f"Best by CV macro-F1: **{block['training']['best_model']}**", ""]

    diagnostic = payload.get("label_diagnostic")
    if diagnostic:
        lines += [
            "## Single-parameter label diagnostic",
            "",
            f"Dataset: {diagnostic['dataset']}",
            "",
            diagnostic["method"],
            "",
            "| parameter | class ranges | thresholds | classes separable | agreement |",
            "|---|---|---|---|---|",
        ]
        for parameter, item in diagnostic["agreement_pct"].items():
            ranges = "; ".join(
                f"{label}: {low:g}-{high:g}"
                for label, (low, high) in item["class_ranges"].items()
            )
            thresholds = ", ".join(f"{value:g}" for value in item["thresholds"])
            lines.append(
                f"| `{parameter}` | {ranges} | {thresholds} | "
                f"{'yes' if item['classes_separable'] else 'no'} | "
                f"**{item['agreement_pct']:.2f}%** |"
            )
        lines += [
            "",
            "A parameter reaching 100% with separable ranges means the published label",
            "is literally that parameter's threshold rule. Any classifier then scores",
            "~100% on it, which is a dataset leak, not a water-quality result.",
            "",
        ]

    lines += ["## D - Isolation Forest", ""]
    for station, block in payload["anomaly"]["per_station"].items():
        lines.append(
            f"- `{station}`: {block['rows']} readings, "
            f"{block['anomaly_rate_pct']:.2f}% flagged"
        )
    lines += [""]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rows", type=int, default=12000,
                        help="stratified subsample per supervised experiment (0 = all rows)")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip", nargs="*", default=[],
                        help="experiment keys to skip: A B C D")
    args = parser.parse_args()

    required = [KAGGLE_3CLASS, KAGGLE_SERIES, MENDELEY_CSV]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print("Missing source files (see docs/DATA_NOTES.md section 4):")
        for path in missing:
            print(f"  - {path}")
        return 1

    payload = {"provenance": PROVENANCE, "experiments": {}}
    started = time.perf_counter()

    if "A" not in args.skip:
        frame, log = load_kaggle_three_class()
        labelled = with_our_label(frame, KAGGLE_PARAMETERS, "carp")
        payload["experiments"]["A_kaggle_our_pollution_index"] = run_supervised(
            "A_kaggle_our_pollution_index", labelled, KAGGLE_PARAMETERS, "carp",
            log, args.max_rows, args.cv_folds, args.seed,
        )

    if "B" not in args.skip:
        frame, log = load_kaggle_three_class()
        payload["label_diagnostic"] = {
            "dataset": "Kaggle apgopi/pondsdata, Aquaponds Dataset.csv",
            "method": "For each parameter: compare the per-class value ranges, threshold at the midpoint between neighbouring classes, re-label every reading, and report agreement with the published class.",
            "agreement_pct": diagnose_single_feature_labels(frame, KAGGLE_PARAMETERS),
        }
        payload["experiments"]["B_kaggle_source_label"] = run_supervised(
            "B_kaggle_source_label", frame, KAGGLE_PARAMETERS, "carp",
            log, args.max_rows, args.cv_folds, args.seed,
        )

    if "C" not in args.skip:
        frame, log = load_mendeley()
        payload["experiments"]["C_mendeley_source_label"] = run_supervised(
            "C_mendeley_source_label", frame, MENDELEY_PARAMETERS, "carp",
            log, args.max_rows, args.cv_folds, args.seed,
        )

    if "D" not in args.skip:
        series = pd.read_csv(KAGGLE_SERIES, low_memory=False)
        series = series.rename(columns=KAGGLE_COLUMNS)
        for parameter in KAGGLE_PARAMETERS:
            series[parameter] = pd.to_numeric(series[parameter], errors="coerce")
        before = len(series)
        series = series.dropna(subset=list(KAGGLE_PARAMETERS)).reset_index(drop=True)
        log = [f"read {before} rows", f"dropped {before - len(series)} rows with a missing parameter"]
        payload["anomaly"] = run_anomaly(series, KAGGLE_PARAMETERS, "carp", log, args.seed)

    payload["total_seconds"] = round(time.perf_counter() - started, 1)
    payload["settings"] = {
        "max_rows": args.max_rows,
        "cv_folds": args.cv_folds,
        "seed": args.seed,
        "protocol": "Stratified 5-fold CV macro-F1 on the training split only; hold-out test evaluated once.",
    }
    write_summary(payload)
    print(f"\nwrote {RESULTS / 'metrics.json'}")
    print(f"wrote {RESULTS / 'summary.md'}")
    print(f"total {payload['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
