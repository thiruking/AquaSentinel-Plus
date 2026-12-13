"""Fetch a government water-quality table from data.gov.in and make it loadable.

What this can and cannot do
---------------------------
This pulls an Open Government Data resource (for example the surface-water-quality
series from India-WRIS) and writes a CSV that `data_loader.load_real_dataset` can
read. It cannot turn river or lake monitoring into pond data: those resources carry
station readings for surface water, usually without salinity, and never with an
aquaculture label. So the honest use is

  - as an unlabelled series for the anomaly detector (experiment D's approach), or
  - as extra feature distribution for `evaluate.py --source real`.

It does not invent a label, does not impute a missing parameter, and does not claim
the result is field validation for a pond.

An API key is required. Registration is free:
  https://www.data.gov.in -> Login -> My Account -> "API key"

Then set it in the environment (never in the repository):

  PowerShell   $env:DATA_GOV_IN_API_KEY = "..."
  bash         export DATA_GOV_IN_API_KEY="..."

Usage (from ``backend/``)::

    python ../scripts/fetch_water_data.py --probe
    python ../scripts/fetch_water_data.py \
        --dataset-url https://www.data.gov.in/resource/agency-wise-surface-water-quality \
        --out data/raw/gov_surface_water.csv --max-rows 5000

Exit codes: 0 = written, 1 = fetched but nothing usable, 2 = cannot fetch (no key,
bad key, unreachable), 3 = bad arguments.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import pandas as pd  # noqa: E402

from data_loader import _map_columns  # noqa: E402
from species_config import PARAMETERS  # noqa: E402

API_BASE = "https://api.data.gov.in"
PAGE_SIZE = 1000
KEY_ENV = "DATA_GOV_IN_API_KEY"
RESOURCE_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)

REGISTER = (
    f"No API key. Register once at https://www.data.gov.in (free), copy the key from "
    f"Login -> My Account, then set {KEY_ENV} in your shell. It is never written to "
    "this repository."
)


class FetchError(RuntimeError):
    """Any failure that should stop the run with a readable message."""


def _client(timeout: float = 60.0) -> httpx.Client:
    """Build the HTTP client. A factory so tests can swap in a mock transport."""
    return httpx.Client(timeout=timeout)


# --------------------------------------------------------------------------- #
# resource id resolution
# --------------------------------------------------------------------------- #
def resolve_resource_id(target: str, client: httpx.Client | None = None) -> str:
    """Accept a bare UUID, an api.data.gov.in URL, or an OGD page URL."""
    match = RESOURCE_ID.search(target)
    # A UUID in an API URL *is* the resource id; only a human-facing landing page
    # needs fetching. Checking the path rather than the host keeps mirrors working.
    if match and ("/resource/" in target or not target.lower().startswith("http")):
        return match.group(0)

    # An OGD landing page: the id lives in the page body, not the URL.
    client = client or _client(30.0)
    try:
        response = client.get(target, follow_redirects=True)
    except httpx.HTTPError as error:
        raise FetchError(f"could not open {target}: {error}") from error
    if response.status_code != 200:
        raise FetchError(f"{target} returned HTTP {response.status_code}")

    found = RESOURCE_ID.findall(response.text)
    if not found:
        raise FetchError(
            "no resource id on that page. Open the dataset page and copy the id from "
            "its API tab, or pass --resource <uuid> directly."
        )
    return found[0]


# --------------------------------------------------------------------------- #
# fetching
# --------------------------------------------------------------------------- #
def fetch_rows(
    resource_id: str,
    api_key: str,
    client: httpx.Client | None = None,
    page_size: int = PAGE_SIZE,
    max_rows: int = 0,
) -> pd.DataFrame:
    """Page through the resource until it runs out (or ``max_rows`` is reached)."""
    if not api_key:
        raise FetchError(REGISTER)

    client = client or _client(60.0)
    frames: list[pd.DataFrame] = []
    offset = 0
    collected = 0

    while True:
        limit = page_size
        if max_rows:
            remaining = max_rows - collected
            if remaining <= 0:
                break
            limit = min(page_size, remaining)

        params = {
            "api-key": api_key,
            "format": "csv",
            "limit": limit,
            "offset": offset,
        }
        try:
            response = client.get(f"{API_BASE}/resource/{resource_id}", params=params)
        except httpx.HTTPError as error:
            raise FetchError(f"request failed: {error}") from error

        if response.status_code == 403:
            raise FetchError(
                "the key was refused (HTTP 403). Check it is the API key, not the login "
                "password, and that the account has confirmed its email."
            )
        if response.status_code == 404:
            raise FetchError(f"resource {resource_id} not found (HTTP 404)")
        if response.status_code != 200:
            raise FetchError(f"HTTP {response.status_code}: {response.text[:200]}")

        text = response.text
        if not text.strip() or text.lstrip().lower().startswith(("invalid", "error")):
            # data.gov.in answers a bad key with a 200 and a plain-text refusal.
            raise FetchError(f"the service returned no table: {text[:200]!r}")

        page = pd.read_csv(io.StringIO(text), low_memory=False)
        if page.empty:
            break

        frames.append(page)
        collected += len(page)
        offset += len(page)
        if len(page) < limit:
            break

    if not frames:
        raise FetchError("the resource returned no rows")
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# coverage
# --------------------------------------------------------------------------- #
def coverage(frame: pd.DataFrame) -> dict:
    """Which of the seven project parameters this table actually supplies."""
    _, mapped, rename = _map_columns(frame)
    present = [name for name in PARAMETERS if name in mapped]
    return {
        "present": present,
        "missing": [name for name in PARAMETERS if name not in present],
        "column_mapping": {source: target for source, target in rename.items()},
        "columns": [str(column) for column in frame.columns],
    }


def to_loadable(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Keep the matched parameters plus any station/date columns that exist."""
    keep = dict(mapping)
    passthrough = [
        column for column in frame.columns
        if re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_") in {
            "station_name", "station_code", "state_name", "district_name",
            "date", "timestamp", "year", "month", "day", "time",
        }
    ]
    # Context first, then the measured parameters: the file reads like a log.
    ordered = passthrough + [column for column in keep if column in frame.columns]
    return frame[ordered].rename(columns=keep)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _describe(frame: pd.DataFrame, report: dict) -> str:
    lines = [
        f"rows fetched: {len(frame)}",
        f"columns: {', '.join(report['columns'][:12])}"
        + (" ..." if len(report["columns"]) > 12 else ""),
        "",
        f"scored parameters ({len(report['present'])}/7): "
        + (", ".join(report["present"]) or "none"),
    ]
    if report["missing"]:
        lines.append(f"absent: {', '.join(report['missing'])}")
        lines.append(
            "Those columns are not imputed. Pass --parameters with the ones present; "
            "the Pollution Index renormalises its weights over that subset."
        )
    if not report["present"]:
        lines += [
            "",
            "Nothing here maps to the seven parameters, so this table cannot feed the "
            "classifier. It may still be useful as prose evidence in the report.",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-url", help="data.gov.in resource page URL")
    parser.add_argument("--resource", help="bare resource UUID")
    parser.add_argument("--out", help="where to write the loadable CSV")
    parser.add_argument("--max-rows", type=int, default=0, help="0 = all rows")
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE)
    parser.add_argument("--probe", action="store_true",
                        help="only report whether a key is configured")
    args = parser.parse_args(argv)

    api_key = os.environ.get(KEY_ENV, "").strip()

    if args.probe:
        print(f"{KEY_ENV}: {'set (' + str(len(api_key)) + ' characters)' if api_key else 'NOT SET'}")
        if not api_key:
            print(REGISTER)
            return 2
        return 0

    if not args.out:
        parser.error("--out is required (unless --probe)")
    if not args.resource and not args.dataset_url:
        parser.error("pass --resource <uuid> or --dataset-url <page>")

    try:
        resource_id = args.resource or resolve_resource_id(args.dataset_url)
        print(f"resource: {resource_id}")

        frame = fetch_rows(
            resource_id,
            api_key,
            page_size=args.page_size,
            max_rows=args.max_rows,
        )
        report = coverage(frame)
        print(_describe(frame, report))

        if not report["present"]:
            return 1

        loadable = to_loadable(frame, report["column_mapping"])
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        loadable.to_csv(target, index=False)

        print("")
        print(f"wrote {target}  ({len(loadable)} rows, {len(loadable.columns)} columns)")
        print("next:")
        print(
            f"  python evaluate.py --source real --path {target} "
            f"--parameters {','.join(report['present'])}"
        )
        if report["missing"]:
            print(
                f"  ({len(report['missing'])} parameter(s) absent: the score is not comparable "
                "with a seven-parameter score)"
            )
        return 0

    except FetchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
