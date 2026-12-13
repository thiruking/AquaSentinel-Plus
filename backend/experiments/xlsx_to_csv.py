"""Convert the Mendeley ``WQD.xlsx`` sheet to CSV using only the stdlib.

The project's runtime depends on pandas/scikit-learn, not on an XLSX reader, so
``openpyxl`` is deliberately not added as a dependency. This one-off converter
reads the published workbook directly (OOXML is a zip of XML) and writes a plain
CSV next to it, so the study can use pandas without a new dependency.

Usage (from ``backend/``)::

    python experiments/xlsx_to_csv.py data/raw/WQD.xlsx data/raw/WQD.csv

The conversion is lossless for this workbook: every cell is either a shared
string (the header row) or a number, and no formulas are present.
"""

from __future__ import annotations

import csv
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _column_index(reference: str) -> int:
    """Turn an A1-style cell reference into a zero-based column index."""
    letters = re.match(r"([A-Z]+)", reference)
    if letters is None:
        raise ValueError(f"Unparseable cell reference: {reference!r}")
    index = 0
    for character in letters.group(1):
        index = index * 26 + (ord(character) - ord("A") + 1)
    return index - 1


def read_sheet(path: Path, sheet: str = "xl/worksheets/sheet1.xml") -> list[list[str]]:
    """Return the first worksheet as a list of rows of strings."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if sheet not in names:
            sheets = [name for name in names if name.startswith("xl/worksheets/")]
            raise FileNotFoundError(f"{sheet} not in {path.name}; found {sheets}")

        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall(NS + "si"):
                shared.append(
                    "".join(node.text or "" for node in item.iter(NS + "t"))
                )

        root = ET.fromstring(archive.read(sheet))

    rows: list[list[str]] = []
    for row in root.findall(".//" + NS + "sheetData/" + NS + "row"):
        cells: dict[int, str] = {}
        for cell in row.findall(NS + "c"):
            reference = cell.get("r")
            if not reference:
                continue
            index = _column_index(reference)
            value_node = cell.find(NS + "v")
            if value_node is None:
                inline = cell.find(NS + "is")
                if inline is None:
                    cells[index] = ""
                    continue
                cells[index] = "".join(n.text or "" for n in inline.iter(NS + "t"))
                continue
            raw = value_node.text or ""
            cells[index] = shared[int(raw)] if cell.get("t") == "s" else raw
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(i, "") for i in range(width)])
    return rows


def convert(source: Path, destination: Path) -> int:
    """Write ``source`` as CSV and return the number of data rows written."""
    rows = read_sheet(source)
    if not rows:
        raise ValueError(f"{source.name} has no rows")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)
    return len(rows) - 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    written = convert(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"wrote {written} data rows to {sys.argv[2]}")
