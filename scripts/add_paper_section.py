"""Insert the external-data audit section into the project's Word deliverables.

Why a script instead of a hand-typed paragraph
----------------------------------------------
`AGENTS.md` hard rule 3: never hard-code a metric. Paper and report text is
generated here from `backend/results/*/metrics.json`, which is written by
`evaluate.py` and `experiments/real_data_study.py`. Re-run those, re-run this,
and the documents agree with the code by construction. If a key is missing this
raises instead of quietly printing a stale or invented number.

No dependency is added. A `.docx` is a zip of XML parts, so the section is built
as WordprocessingML and spliced into `word/document.xml` before a marker
paragraph. python-docx would be the obvious tool, but this repository has no
Word dependency and the edit is small and localised: a heading, five paragraphs
and one table, inserted before an existing heading. Nothing else in the file is
touched, and the original is never overwritten -- `--out` must be a new path.

Usage (from the repository root)::

    python scripts/add_paper_section.py --target paper \
        --docx AquaSentinel_Plus_IEEE_Conference_Paper_Review2.docx \
        --out AquaSentinel_Plus_IEEE_Conference_Paper_Review2_with_external.docx

    python scripts/add_paper_section.py --target report \
        --docx AquaSentinel_Plus_Miniproject_Review2_Report.docx \
        --out AquaSentinel_Plus_Miniproject_Review2_Report_with_external.docx

    python scripts/add_paper_section.py --target paper --dry-run   # print only

After opening the output in Word, refresh the table of contents (Ctrl+A, F9)
because a new subsection was added.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parent.parent
BACKEND = REPO / "backend"

STUDY_JSON = BACKEND / "results" / "real" / "metrics.json"
EVALUATION_JSON = BACKEND / "results" / "real_eval" / "metrics.json"
BASELINE_JSON = BACKEND / "results" / "metrics.json"

# Insertion presets. The marker must match an existing paragraph exactly (after
# stripping markup), because it is located by its text, not by an index.
TARGETS = {
    "paper": {
        "marker": "VI. RESULTS AND DISCUSSION",
        "heading": "D. External Dataset Audit",
        "caption": "TABLE II. EXTERNAL-DATA EXPERIMENTS (THE SOURCE FILES ARE NOT DISTRIBUTED)",
        "table_font_size": 16,  # half-points, so 8 pt: the paper is two columns
        "table_number": "II",
    },
    "report": {
        "marker": "Chapter 6",
        "heading": "5.4 EXTERNAL DATASET AUDIT",
        "caption": "Table 5.4.1 External-data experiments (source files not distributed)",
        "table_font_size": 18,  # 9 pt
        "table_number": "5.4.1",
    },
}

# Column widths in twentieths of a point. The table width is 100% of the text
# width (pct 5000), so these are proportions, not absolutes -- which is what
# lets the same table fit one IEEE column and a full A4 page.
COLUMN_WIDTHS = (900, 2400, 700, 1400, 1700)


# --------------------------------------------------------------------------- #
# metrics access
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the producer first:\n"
            f"  python evaluate.py                      (writes {BASELINE_JSON.relative_to(REPO)})\n"
            f"  python experiments/real_data_study.py   (writes {STUDY_JSON.relative_to(REPO)})\n"
            f"  python evaluate.py --source real ...    (writes {EVALUATION_JSON.relative_to(REPO)})"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _get(mapping, *keys):
    """Walk a nested dict, naming the full path when a key is absent."""
    node = mapping
    walked = []
    for key in keys:
        walked.append(str(key))
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"metrics.json is missing {' -> '.join(walked)}")
        node = node[key]
    return node


def _best_row(experiment: dict) -> dict:
    """Return the leaderboard row for the model cross-validation selected."""
    model = experiment["training"]["best_model"]
    for row in experiment["training"]["leaderboard"]:
        if row["model"] == model:
            return row
    raise KeyError(f"no leaderboard row for the selected model {model!r}")


_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}


def _word(number: int) -> str:
    """Spell small counts for prose; leave larger ones as digits."""
    return _WORDS.get(int(number), f"{int(number)}")


# --------------------------------------------------------------------------- #
# section text
# --------------------------------------------------------------------------- #
def build_blocks(study: dict, evaluation: dict, baseline: dict, target: str) -> list[tuple]:
    """Return the section as (kind, payload) pairs. Every number is read."""
    preset = TARGETS[target]

    kaggle = study["experiments"]["B_kaggle_source_label"]
    ours = study["experiments"]["A_kaggle_our_pollution_index"]
    mendeley = study["experiments"]["C_mendeley_source_label"]

    diagnostic = _get(study, "label_diagnostic", "agreement_pct")
    do_agree = _get(diagnostic, "do", "agreement_pct")
    best_other = max(item["agreement_pct"] for name, item in diagnostic.items() if name != "do")

    guard = _get(evaluation, "accuracy_guard")
    b_row = _best_row(kaggle)
    b_acc = b_row["accuracy"]
    b_flagged = [row["model"] for row in kaggle["training"]["leaderboard"] if row["flagged_suspicious"]]

    do_max = _get(kaggle, "value_ranges", "do", "max")
    temp_max = _get(kaggle, "value_ranges", "temperature", "max")
    k_rows = kaggle["rows_available"]
    k_params = len(kaggle["parameters"])

    m_rows = mendeley["rows_available"]
    m_params = len(mendeley["parameters"])
    c_row = _best_row(mendeley)
    a_row = _best_row(ours)

    anomaly = study["anomaly"]["per_station"]
    rates = {round(float(station["anomaly_rate_pct"]), 2) for station in anomaly.values()}
    d_rate = sorted(rates)[0] if len(rates) == 1 else min(rates)
    d_stations = len(anomaly)

    e_model = _get(evaluation, "best", "model")
    e_stats = _get(evaluation, "aggregated", e_model)
    e_f1 = _get(e_stats, "macro_f1_mean")
    e_std = _get(e_stats, "macro_f1_std")
    e_recall = _get(evaluation, "best", "per_class_metrics", "Critical", "recall")

    s_recall = _get(baseline, "best", "per_class_metrics", "Critical", "recall")
    s_ceiling = _get(baseline, "ceiling", "per_class_max_recall_pct", "Critical")
    s_noise = _get(baseline, "ceiling", "label_noise")

    flagged_text = (
        f"{', '.join(b_flagged)} all score"
        if b_flagged
        else "models therefore score"
    )

    p1 = (
        "The benchmark reported above is synthetic: its label is derived from the same species "
        "ranges that build the features, so its scores measure how well the rule can be relearned, "
        "not how the system behaves in a pond. To establish whether a field-accuracy claim is "
        "available at all, two public aquaculture datasets were audited and the project's own "
        "protocol was applied to them."
    )

    p2 = (
        f"The Kaggle aquaculture archive supplies {k_rows:,} usable readings and {_word(k_params)} "
        "of the seven parameters; salinity is absent from every file in the archive. Its published "
        "three-class label is not a water-quality assessment. The per-class dissolved-oxygen ranges "
        "are disjoint, and thresholding dissolved oxygen at the midpoints between them reproduces "
        f"the published class for {do_agree:.2f}% of readings. No other parameter exceeds "
        f"{best_other:.2f}%. {flagged_text} above the project's {guard:.1f}% accuracy guard, which "
        "identifies a dataset leak rather than a result. The same file also holds readings a pond "
        f"cannot physically sustain: dissolved oxygen reaches {do_max:.2f} mg/L, where saturation "
        f"near 27 C is about 8 mg/L, and temperature reaches {temp_max:.1f} C."
    )

    p3 = (
        f"The Mendeley dataset (CC BY 4.0, {m_rows:,} rows) is threshold-derived by its authors' "
        "own description: rows were prepared from the acceptable, desirable and stress ranges of "
        "each input feature. It carries no salinity, its turbidity column is a Secchi depth in "
        "centimetres rather than NTU, and its nitrate-family column is nitrite, a different ion. "
        f"{_word(m_params).capitalize()} parameters remain unit-compatible (pH, dissolved oxygen, "
        "ammonia, temperature), and the Pollution Index renormalises its weights over those four "
        "rather than imputing a column the source never provided."
    )

    p4 = (
        f"Table {preset['table_number']} summarises the four experiments. In A the label is "
        "produced by our own rule applied to external features, so the score is circular by "
        "construction and is reported only to show the pipeline runs unchanged. B is the leak "
        "described above. C uses a threshold-derived label from an independent source, which is "
        "learnable because it was generated by a threshold rule rather than measured. D is "
        "unsupervised and uses no label at all: an Isolation Forest flags "
        f"{d_rate:.2f}% of readings at each of the {_word(d_stations)} stations."
    )

    table = [
        ["Exp.", "Data and label", "Params", "Selected model", "Result"],
        [
            "A",
            "Kaggle, our Pollution Index",
            str(len(ours["parameters"])),
            a_row["model"],
            f"CV macro-F1 {a_row['cv_mean']:.2f}",
        ],
        [
            "B",
            "Kaggle, published label",
            str(len(kaggle["parameters"])),
            b_row["model"],
            f"CV macro-F1 {b_row['cv_mean']:.2f}",
        ],
        [
            "C",
            "Mendeley, published label",
            str(len(mendeley["parameters"])),
            c_row["model"],
            f"CV macro-F1 {c_row['cv_mean']:.2f}",
        ],
        [
            "D",
            "Kaggle time series, unlabelled",
            str(len(study["anomaly"]["parameters"])),
            "Isolation Forest",
            f"{d_rate:.2f}% flagged per station",
        ],
    ]

    p5 = (
        "Run through the project's own report tool over three seeds on the Mendeley file "
        f"({m_rows:,} readings, {m_params} parameters), {e_model} is the strongest model with a "
        f"mean macro-F1 of {e_f1:.2f} +/- {e_std:.2f} and {e_recall:.2f}% recall on the rarest "
        f"class. On the synthetic benchmark that same class reaches {s_recall:.2f}%, against a "
        f"measured ceiling of {s_ceiling:.2f}% at {s_noise:.0%} label noise. The gap between "
        f"{e_recall:.2f}% and {s_recall:.2f}% measures the injected noise, not a difference in "
        "model quality, and neither figure is field accuracy."
    )

    p6 = (
        "Neither dataset is a set of field measurements, so no result here validates the system "
        "on a real pond, and the model the API serves remains the synthetic one. The audited files "
        "are not redistributed: the Mendeley archive is CC BY 4.0 and the Kaggle archive publishes "
        "no licence, so both stay out of version control and only the audited results are "
        "committed. What the audit does establish is that a high score on a public aquaculture "
        "dataset is not evidence of field skill, which is the limitation a reviewer is entitled to "
        "raise, answered with measurement rather than assertion."
    )

    return [
        ("heading", preset["heading"]),
        ("para", p1),
        ("para", p2),
        ("para", p3),
        ("para", p4),
        ("caption", preset["caption"]),
        ("table", (table, COLUMN_WIDTHS, preset["table_font_size"])),
        ("para", p5),
        ("para", p6),
    ]


# --------------------------------------------------------------------------- #
# WordprocessingML
# --------------------------------------------------------------------------- #
def _run(text: str, bold: bool = False, size: int | None = None) -> str:
    props = ""
    if bold:
        props += "<w:b/>"
    if size:
        props += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def _para(text: str, style: str | None = None, bold: bool = False, size: int | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}{_run(text, bold=bold, size=size)}</w:p>"


def _cell(text: str, width: int, bold: bool = False, size: int | None = None) -> str:
    return (
        f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>'
        '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/></w:pPr>'
        f"{_run(text, bold=bold, size=size)}</w:p></w:tc>"
    )


def _table(rows: list[list[str]], widths: tuple[int, ...], size: int | None) -> str:
    grid = "".join(f'<w:gridCol w:w="{width}"/>' for width in widths)
    body = []
    for index, row in enumerate(rows):
        cells = "".join(
            _cell(value, widths[column], bold=(index == 0), size=size)
            for column, value in enumerate(row)
        )
        header = "<w:trPr><w:tblHeader/></w:trPr>" if index == 0 else ""
        body.append(f"<w:tr>{header}{cells}</w:tr>")
    return (
        "<w:tbl><w:tblPr>"
        '<w:tblStyle w:val="TableGrid"/>'
        '<w:tblW w:w="5000" w:type="pct"/>'
        '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" '
        'w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
        f"</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{''.join(body)}</w:tbl>"
    )


def render_blocks(blocks: list[tuple]) -> str:
    chunks: list[str] = []
    for kind, payload in blocks:
        if kind == "heading":
            chunks.append(_para(payload, style="Heading2", bold=True))
        elif kind == "para":
            chunks.append(_para(payload))
        elif kind == "caption":
            chunks.append(_para(payload, bold=True))
        elif kind == "table":
            rows, widths, size = payload
            chunks.append(_table(rows, widths, size))
        else:  # pragma: no cover - programming error
            raise ValueError(f"unknown block kind {kind!r}")
    return "".join(chunks)


# --------------------------------------------------------------------------- #
# document splicing
# --------------------------------------------------------------------------- #
_BLOCK = re.compile(
    r"<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>|<w:p/>|<w:sectPr.*?</w:sectPr>",
    re.S,
)
_TEXT = re.compile(r"<w:t[^>]*>([^<]*)</w:t>")


def _block_text(xml: str) -> str:
    return "".join(_TEXT.findall(xml)).strip()


def _split_document(document: str) -> tuple[str, str, str]:
    opening = document.index("<w:body>") + len("<w:body>")
    closing = document.rindex("</w:body>")
    return document[:opening], document[opening:closing], document[closing:]


def _locate(body: str, marker: str) -> int:
    """Return the offset where the marker paragraph starts."""
    for match in _BLOCK.finditer(body):
        if _block_text(match.group(0)) == marker:
            return match.start()
    raise LookupError(
        f"marker paragraph {marker!r} not found. The document may have been "
        "reformatted; pass --marker with the exact heading text."
    )


def insert_section(docx_in: Path, docx_out: Path, marker: str, section_xml: str) -> dict:
    """Write a copy of ``docx_in`` with ``section_xml`` inserted before ``marker``."""
    docx_in = Path(docx_in)
    docx_out = Path(docx_out)
    if not docx_in.is_file():
        raise FileNotFoundError(f"No such document: {docx_in}")
    if docx_in.resolve() == docx_out.resolve():
        raise ValueError("--out must differ from --docx; the original is never overwritten")

    with zipfile.ZipFile(docx_in) as source:
        document = source.read("word/document.xml").decode("utf-8")
        head, body, tail = _split_document(document)

        if section_xml and _block_text(section_xml) and _block_text(section_xml) in "".join(
            _block_text(match.group(0)) for match in _BLOCK.finditer(body)
        ):
            raise ValueError("the section heading is already in this document")

        offset = _locate(body, marker)
        new_document = head + body[:offset] + section_xml + body[offset:] + tail

        # Fail before writing if the splice produced invalid XML.
        ElementTree.fromstring(new_document)

        docx_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(docx_out, "w", zipfile.ZIP_DEFLATED) as target:
            for item in source.infolist():
                data = (
                    new_document.encode("utf-8")
                    if item.filename == "word/document.xml"
                    else source.read(item.filename)
                )
                target.writestr(item, data)

    with zipfile.ZipFile(docx_out) as written:
        if written.testzip() is not None:
            raise RuntimeError(f"written package is corrupt: {docx_out}")
        check = written.read("word/document.xml").decode("utf-8")

    return {
        "output": str(docx_out),
        "bytes_before": docx_in.stat().st_size,
        "bytes_after": docx_out.stat().st_size,
        "marker_still_present": check.count(marker) == document.count(marker),
        "inserted_characters": len(section_xml),
        "paragraphs_before": len(_BLOCK.findall(_split_document(document)[1])),
        "paragraphs_after": len(_BLOCK.findall(_split_document(check)[1])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=sorted(TARGETS), default="paper")
    parser.add_argument("--docx", help="source .docx (required unless --dry-run)")
    parser.add_argument("--out", help="destination .docx (required unless --dry-run)")
    parser.add_argument("--marker", help="override the marker heading text")
    parser.add_argument("--heading", help="override the inserted heading text")
    parser.add_argument("--study", default=str(STUDY_JSON))
    parser.add_argument("--evaluation", default=str(EVALUATION_JSON))
    parser.add_argument("--baseline", default=str(BASELINE_JSON))
    parser.add_argument("--dry-run", action="store_true", help="print the generated text only")
    args = parser.parse_args(argv)

    preset = TARGETS[args.target]
    if args.marker:
        preset = dict(preset, marker=args.marker)
    if args.heading:
        preset = dict(preset, heading=args.heading)

    try:
        blocks = build_blocks(
            _read_json(Path(args.study)),
            _read_json(Path(args.evaluation)),
            _read_json(Path(args.baseline)),
            args.target,
        )
    except (FileNotFoundError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    section_xml = render_blocks(blocks)

    if args.dry_run:
        for kind, payload in blocks:
            if kind == "table":
                rows, _, _ = payload
                for row in rows:
                    print(" | ".join(row))
                print()
            else:
                print(f"[{kind}] {payload}\n")
        print(f"({len(section_xml)} characters of WordprocessingML)")
        return 0

    if not args.docx or not args.out:
        parser.error("--docx and --out are required unless --dry-run")

    try:
        result = insert_section(Path(args.docx), Path(args.out), preset["marker"], section_xml)
    except (FileNotFoundError, LookupError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"wrote {result['output']}")
    print(f"  {result['bytes_before']:,} -> {result['bytes_after']:,} bytes")
    print(
        f"  blocks {result['paragraphs_before']} -> {result['paragraphs_after']}, "
        f"marker preserved: {result['marker_still_present']}"
    )
    print("  next: open it in Word and refresh the table of contents (Ctrl+A, F9)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
