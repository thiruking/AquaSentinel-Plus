"""Check a pond-reading CSV before you trust it, and say what to run next.

The gap this closes
-------------------
`data_loader.load_real_dataset` already ingests a CSV, but it fails late and it
only complains about one problem at a time. A student who measures a pond for
two weeks wants to know *before* training whether the file is usable: are the
columns named the way the loader expects, is every value physically possible, is
there a species per row, does any pond have enough consecutive readings for the
trend module to say anything.

So this is a pre-flight check. It never trains and never writes to `models/`; it
reads the file, reports, and prints the exact command to run next.

Usage (from ``backend/``)::

    python ../scripts/check_pond_data.py data/templates/pond_readings_template.csv
    python ../scripts/check_pond_data.py data/raw/my_pond.csv --json

Exit codes: 0 = usable as-is, 1 = usable after the listed fixes, 2 = unusable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import pandas as pd  # noqa: E402

from data_loader import load_real_dataset  # noqa: E402
from pollution_index import calculate_pollution_index  # noqa: E402
from species_config import PARAMETERS, SPECIES_PROFILES  # noqa: E402
from trend_analysis import analyze_trend  # noqa: E402

# Physical outside limits, not agronomic ones. A value beyond these is not a
# degraded reading, it is a misread instrument or a wrong unit, so it is worth
# naming rather than silently clipping.
PHYSICAL_LIMITS = {
    "ph": (0.0, 14.0),
    "do": (0.0, 25.0),
    "ammonia": (0.0, 25.0),
    "nitrate": (0.0, 500.0),
    "turbidity": (0.0, 500.0),
    "temperature": (0.0, 45.0),
    "salinity": (0.0, 60.0),
}

# The trend module needs three readings; six is what the API passes it, so that
# is the number that makes a pond's drift check meaningful.
TREND_MINIMUM = 3
TREND_RECOMMENDED = 6
TEMPLATE_MARKER = "example row"


def _fmt(value: float) -> str:
    return f"{value:g}"


def audit(path: str | Path, parameters=None) -> dict:
    """Return a report dict. Raises nothing for a merely imperfect file."""
    csv_path = Path(path)
    names = list(parameters) if parameters else list(PARAMETERS)
    report: dict = {
        "path": str(csv_path),
        "problems": [],
        "warnings": [],
        "parameters": names,
    }

    if not csv_path.is_file():
        report["problems"].append(f"file not found: {csv_path}")
        report["usable"] = False
        return report

    # ---- physical plausibility, measured BEFORE the loader clips ---------- #
    # `load_real_dataset` clips pH to 0-14 and negatives to 0, which would hide
    # a unit error such as pH 20 or ammonia -1. So the raw values are checked
    # first. The mapping helper is reused rather than re-implemented, so the
    # column aliases stay in exactly one place.
    try:
        raw = pd.read_csv(csv_path)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        report["problems"].append(f"cannot parse the CSV: {error}")
        report["usable"] = False
        return report

    from data_loader import _map_columns  # noqa: PLC0415 - kept local and explicit

    raw_mapped, mapped, rename = _map_columns(raw)
    report["column_mapping"] = {source: target for source, target in rename.items()}

    # Species is validated here rather than left to the loader, so the message can
    # name the allowed values instead of only reporting what was found.
    if "species" in raw_mapped.columns:
        raw_species = raw_mapped["species"].astype(str).str.strip().str.lower()
        unknown_species = sorted(set(raw_species) - set(SPECIES_PROFILES))
        if unknown_species:
            report["problems"].append(
                f"unknown species {unknown_species}; use one of {sorted(SPECIES_PROFILES)}"
            )
            report["usable"] = False
            return report

    impossible = {}
    for parameter in names:
        if parameter not in raw_mapped.columns:
            continue
        low, high = PHYSICAL_LIMITS[parameter]
        values = pd.to_numeric(raw_mapped[parameter], errors="coerce")
        out = int(((values < low) | (values > high)).sum())
        if out:
            impossible[parameter] = {
                "rows": out,
                "observed_min": round(float(values.min()), 4),
                "observed_max": round(float(values.max()), 4),
                "allowed": [low, high],
            }
    report["impossible_values"] = impossible
    if impossible:
        described = ", ".join(f"{name} x{detail['rows']}" for name, detail in impossible.items())
        report["problems"].append(
            f"{described}: value(s) outside physical limits, which is a unit error "
            "rather than a degraded pond"
        )

    try:
        frame = load_real_dataset(csv_path, parameters=parameters)
    except (ValueError, FileNotFoundError, pd.errors.ParserError) as error:
        report["problems"].append(str(error))
        report["usable"] = False
        return report

    names = list(frame.attrs.get("parameters", report["parameters"]))
    report["parameters"] = names
    report["rows_loaded"] = int(len(frame))
    report["cleaning_log"] = list(frame.attrs.get("cleaning_log", []))

    if frame.empty:
        report["problems"].append("the file has no usable rows after cleaning")
        report["usable"] = False
        return report

    # ---- template leftovers --------------------------------------------- #
    if "note" in frame.columns:
        leftovers = int(
            frame["note"].astype(str).str.lower().str.contains(TEMPLATE_MARKER).sum()
        )
        if leftovers:
            report["problems"].append(
                f"{leftovers} row(s) still carry the template note {TEMPLATE_MARKER!r}; delete them"
            )

    # ---- timestamps ------------------------------------------------------ #
    if "timestamp" in frame.columns:
        stamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        bad = int(stamps.isna().sum())
        if bad:
            report["problems"].append(
                f"{bad} row(s) have an unreadable timestamp; use ISO 8601, e.g. 2026-12-14T06:30:00"
            )
        good = stamps.dropna()
        if len(good) >= 2:
            report["from"] = good.min().isoformat()
            report["to"] = good.max().isoformat()
            report["span_days"] = round((good.max() - good.min()).total_seconds() / 86400.0, 2)
        frame["timestamp"] = stamps
    else:
        report["warnings"].append(
            "no 'timestamp' column: rows cannot be ordered, so trend analysis will be skipped"
        )

    # ---- species --------------------------------------------------------- #
    species = frame["species"].astype(str).str.strip().str.lower()
    unknown = sorted(set(species) - set(SPECIES_PROFILES))
    if unknown:
        report["problems"].append(
            f"unknown species {unknown}; use one of {sorted(SPECIES_PROFILES)}"
        )
    report["species"] = sorted(set(species))

    # ---- coverage per pond ---------------------------------------------- #
    if "pond_id" not in frame.columns:
        report["warnings"].append(
            "no 'pond_id' column: every row is treated as one pond, so cross-pond "
            "comparison and per-pond trend checks are unavailable"
        )
        frame = frame.assign(pond_id="pond")
    else:
        report["ponds"] = {}

    ponds: dict[str, dict] = {}
    trend_available = set(PARAMETERS) <= set(names)
    for pond, block in frame.groupby("pond_id", dropna=False):
        block = block.sort_values("timestamp") if "timestamp" in block else block
        readings = block[names].to_dict("records")
        indices = [
            calculate_pollution_index(reading, species, parameters=names)
            for reading, species in zip(readings, block["species"])
        ]
        bands: dict[str, int] = {}
        for item in indices:
            bands[item["band"]] = bands.get(item["band"], 0) + 1

        entry = {
            "rows": int(len(block)),
            "bands": bands,
            "mean_pollution_index": round(
                sum(item["pollution_index"] for item in indices) / len(indices), 2
            ),
        }
        if trend_available and "timestamp" in block and len(block) >= TREND_MINIMUM:
            # The drift check reads all seven parameters, so it only runs when the
            # file supplies all seven. A subset is not silently padded.
            result = analyze_trend(
                block.tail(TREND_RECOMMENDED)[list(PARAMETERS)].to_dict("records"),
                str(block.iloc[-1]["species"]),
            )
            entry["trend_warnings"] = len(result["warnings"])
            entry["trend_notes"] = result["warnings"]
        ponds[str(pond)] = entry

    report["ponds"] = ponds
    if not trend_available:
        report["warnings"].append(
            "drift check skipped: `analyze_trend` evaluates all seven parameters, and "
            f"this file supplies {len(names)}; add the missing column(s) to enable it"
        )
    elif "timestamp" not in frame.columns:
        report["warnings"].append("drift check skipped: rows cannot be ordered without a timestamp")

    thin = [name for name, entry in ponds.items() if entry["rows"] < TREND_MINIMUM]
    if thin:
        report["warnings"].append(
            f"pond(s) {thin} have fewer than {TREND_MINIMUM} readings, so the drift "
            "check cannot run on them"
        )
    shallow = [
        name for name, entry in ponds.items()
        if TREND_MINIMUM <= entry["rows"] < TREND_RECOMMENDED
    ]
    if shallow:
        report["warnings"].append(
            f"pond(s) {shallow} have fewer than the {TREND_RECOMMENDED} readings the API "
            "passes to the drift check; more readings make the slope meaningful"
        )

    covered = set(names)
    missing = [name for name in PARAMETERS if name not in covered]
    if missing:
        report["warnings"].append(
            f"not scored: {missing}. The Pollution Index renormalises over the "
            f"{len(names)} parameters present, so the score is not comparable with a "
            "seven-parameter score"
        )

    report["usable"] = not report["problems"]
    return report


def render(report: dict) -> str:
    lines: list[str] = [f"file: {report['path']}"]

    if "problems" in report and report.get("rows_loaded") is None:
        lines += ["", "UNUSABLE"]
        lines += [f"  - {item}" for item in report["problems"]]
        return "\n".join(lines)

    lines.append(
        f"rows: {report['rows_loaded']}  |  parameters: {', '.join(report['parameters'])}"
    )
    if "from" in report:
        lines.append(f"span: {report['from']} to {report['to']}  ({report['span_days']} days)")
    lines.append(f"species: {', '.join(report['species']) or 'none'}")

    if report["ponds"]:
        lines += ["", "per pond:"]
        for name, entry in sorted(report["ponds"].items()):
            bands = ", ".join(f"{band} {count}" for band, count in sorted(entry["bands"].items()))
            line = (
                f"  {name:14} rows {entry['rows']:>3}   mean index "
                f"{entry['mean_pollution_index']:>5}   {bands or 'no bands'}"
            )
            if "trend_warnings" in entry:
                line += f"   drift warnings {entry['trend_warnings']}"
            lines.append(line)

    if report["warnings"]:
        lines += ["", "warnings:"]
        lines += [f"  - {item}" for item in report["warnings"]]

    if report["problems"]:
        lines += ["", "problems (fix before training):"]
        lines += [f"  - {item}" for item in report["problems"]]

    lines += ["", "verdict: " + ("USABLE" if report["usable"] else "NOT USABLE YET")]
    if report["usable"]:
        relative = Path(report["path"])
        lines += [
            "",
            "next:",
            f"  python evaluate.py --source real --path {relative} \\",
            f"      --parameters {','.join(report['parameters'])}",
            "  python ../scripts/check_pond_data.py " + str(relative) + "   # re-run after edits",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="pond reading CSV to check")
    parser.add_argument(
        "--parameters",
        default=None,
        help="comma-separated subset (default: all seven the file provides)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    subset = None
    if args.parameters:
        subset = tuple(item.strip() for item in args.parameters.split(",") if item.strip())

    try:
        report = audit(args.csv, subset)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render(report))

    if report.get("rows_loaded") is None:
        return 2
    if report["problems"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
