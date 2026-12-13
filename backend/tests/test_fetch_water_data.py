"""Tests for ``scripts/fetch_water_data.py``.

Nothing here touches the network. `httpx.MockTransport` serves a canned response
list, so the paging loop, the refusal paths and the coverage report are all
exercised offline. The point of those tests is that the script never fabricates a
table: every failure mode must end in `FetchError` or a non-zero exit, never in a
CSV of made-up rows.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import fetch_water_data as fetch  # noqa: E402

UUID = "b1e2c3d4-0000-4000-8000-000000000001"
PAGE = pd.DataFrame(
    {
        "Station Name": ["Alpha", "Beta"],
        "pH": [7.4, 8.1],
        "Dissolved Oxygen (mg/l)": [6.2, 5.4],
        "Ammonia (mg/l)": [0.02, 0.31],
        "Temperature (c)": [27.5, 29.0],
        "State Name": ["Tamil Nadu", "Tamil Nadu"],
    }
)


def _mock(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _csv(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False)


# --------------------------------------------------------------------------- #
# the key is never optional
# --------------------------------------------------------------------------- #
def test_fetching_without_a_key_raises_with_registration_instructions():
    with pytest.raises(fetch.FetchError, match="No API key"):
        fetch.fetch_rows(UUID, "")


def test_probe_reports_a_missing_key_without_fetching(monkeypatch, capsys):
    monkeypatch.delenv(fetch.KEY_ENV, raising=False)
    assert fetch.main(["--probe"]) == 2
    out = capsys.readouterr().out
    assert "NOT SET" in out
    assert "data.gov.in" in out


def test_probe_never_prints_the_key_itself(monkeypatch, capsys):
    monkeypatch.setenv(fetch.KEY_ENV, "super-secret-value-123")
    assert fetch.main(["--probe"]) == 0
    out = capsys.readouterr().out
    assert "super-secret-value-123" not in out, "the key must not be echoed"
    assert "set (22 characters)" in out


def test_the_key_comes_from_the_environment_only(monkeypatch):
    """A missing --out/--resource is an argument error, not a silent default."""
    monkeypatch.delenv(fetch.KEY_ENV, raising=False)
    with pytest.raises(SystemExit):
        fetch.main(["--out", "x.csv"])


# --------------------------------------------------------------------------- #
# paging
# --------------------------------------------------------------------------- #
def test_paging_stops_when_a_short_page_arrives():
    calls: list[dict] = []
    rows = PAGE.to_dict("records")
    pages = [rows[:2], rows[:1]]  # full page, then a short one

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        page = pages[len(calls) - 1]
        return httpx.Response(200, text=_csv(pd.DataFrame(page)))

    frame = fetch.fetch_rows(UUID, "k", client=_mock(handler), page_size=2)

    assert len(frame) == 3
    assert calls[0]["offset"] == "0"
    assert calls[1]["offset"] == "2"
    assert calls[0]["format"] == "csv"
    assert calls[0]["api-key"] == "k"


def test_max_rows_stops_the_paging_early():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=_csv(PAGE))

    frame = fetch.fetch_rows(UUID, "k", client=_mock(handler), page_size=2, max_rows=2)
    assert len(frame) == 2


def test_an_empty_resource_raises_instead_of_returning_an_empty_frame():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="")

    with pytest.raises(fetch.FetchError):
        fetch.fetch_rows(UUID, "k", client=_mock(handler))


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #
def test_a_refused_key_explains_the_likely_cause():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    with pytest.raises(fetch.FetchError, match="403"):
        fetch.fetch_rows(UUID, "k", client=_mock(handler))


def test_an_unknown_resource_says_so():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    with pytest.raises(fetch.FetchError, match="not found"):
        fetch.fetch_rows(UUID, "k", client=_mock(handler))


def test_a_plain_text_refusal_is_not_parsed_as_a_table():
    """data.gov.in answers a bad key with HTTP 200 and a message, not a CSV."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="Invalid API key supplied")

    with pytest.raises(fetch.FetchError, match="no table"):
        fetch.fetch_rows(UUID, "k", client=_mock(handler))


# --------------------------------------------------------------------------- #
# resource id resolution
# --------------------------------------------------------------------------- #
def test_a_bare_uuid_is_accepted():
    assert fetch.resolve_resource_id(UUID) == UUID


def test_a_uuid_inside_a_url_is_accepted():
    url = f"https://api.data.gov.in/resource/{UUID}?format=json"
    assert fetch.resolve_resource_id(url) == UUID


def test_an_api_url_does_not_need_a_page_fetch(monkeypatch):
    def explode(*_args, **_kwargs):  # pragma: no cover - must not run
        raise AssertionError("no HTTP call needed for a URL carrying the id")

    monkeypatch.setattr(fetch, "_client", explode)
    assert fetch.resolve_resource_id(f"https://api.data.gov.in/resource/{UUID}") == UUID


def test_a_page_without_an_id_says_where_to_find_one():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><body>nothing here</body></html>")

    with pytest.raises(fetch.FetchError, match="no resource id"):
        fetch.resolve_resource_id("https://www.data.gov.in/resource/example", client=_mock(handler))


# --------------------------------------------------------------------------- #
# coverage and the loadable CSV
# --------------------------------------------------------------------------- #
def test_coverage_names_the_parameters_the_table_actually_has():
    report = fetch.coverage(PAGE)
    assert set(report["present"]) == {"ph", "do", "ammonia", "temperature"}
    assert "salinity" in report["missing"]
    assert "nitrate" in report["missing"]
    assert set(report["present"]) | set(report["missing"]) == set(fetch.PARAMETERS)


def test_coverage_reports_nothing_present_for_an_unrelated_table():
    report = fetch.coverage(pd.DataFrame({"District": ["A"], "Population": [1]}))
    assert report["present"] == []
    assert len(report["missing"]) == 7


def test_the_written_frame_is_loadable_and_keeps_the_station_column():
    report = fetch.coverage(PAGE)
    loadable = fetch.to_loadable(PAGE, report["column_mapping"])

    assert list(loadable.columns)[:1] == ["Station Name"]
    assert {"ph", "do", "ammonia", "temperature"} <= set(loadable.columns)
    assert "salinity" not in loadable.columns, "an absent parameter is never imputed"
    assert len(loadable) == len(PAGE)


def test_a_whole_run_writes_a_csv_and_prints_the_next_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(fetch.KEY_ENV, "test-key")
    monkeypatch.setattr(fetch, "_client", lambda *_a, **_k: _mock(
        lambda request: httpx.Response(200, text=_csv(PAGE))
    ))

    out = tmp_path / "gov.csv"
    assert fetch.main(["--resource", UUID, "--out", str(out)]) == 0

    written = pd.read_csv(out)
    assert len(written) == 2
    assert "do" in written.columns

    printed = capsys.readouterr().out
    assert "4/7" in printed, "the coverage line must state how many parameters matched"
    assert "--parameters" in printed
    assert "not imputed" in printed


def test_a_table_with_no_recognised_parameter_exits_one_and_writes_nothing(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv(fetch.KEY_ENV, "test-key")
    unrelated = pd.DataFrame({"District": ["A"], "Population": [1]})
    monkeypatch.setattr(fetch, "_client", lambda *_a, **_k: _mock(
        lambda request: httpx.Response(200, text=_csv(unrelated))
    ))

    out = tmp_path / "useless.csv"
    assert fetch.main(["--resource", UUID, "--out", str(out)]) == 1
    assert not out.exists(), "nothing loadable means nothing written"
    assert "cannot feed the classifier" in capsys.readouterr().out


def test_the_next_command_lists_only_the_present_parameters(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(fetch.KEY_ENV, "test-key")
    monkeypatch.setattr(fetch, "_client", lambda *_a, **_k: _mock(
        lambda request: httpx.Response(200, text=_csv(PAGE))
    ))

    fetch.main(["--resource", UUID, "--out", str(tmp_path / "g.csv")])
    printed = capsys.readouterr().out
    command = next(line for line in printed.splitlines() if "evaluate.py --source real" in line)
    assert "salinity" not in command
    assert "ph,do,ammonia,temperature" in command


def test_a_missing_key_exits_two_and_writes_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(fetch.KEY_ENV, raising=False)
    out = tmp_path / "never.csv"

    assert fetch.main(["--resource", UUID, "--out", str(out)]) == 2
    assert not out.exists()
    assert "No API key" in capsys.readouterr().err
