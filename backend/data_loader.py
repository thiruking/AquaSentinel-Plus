"""Dataset loading for AquaSentinel+.

``load_dataset`` is the single entry point used by training and evaluation:

- ``source="synthetic"`` generates data with :func:`data_generator.generate_dataset`.
- ``source="real"`` reads a CSV, maps columns using
  :data:`species_config.REAL_COLUMN_MAPPING`, cleans it, and records every
  cleaning step in ``df.attrs["cleaning_log"]``.

A public CSV rarely carries all seven parameters. Pass the ones it does have with
``parameters=("ph", "do", ...)``; the loader then demands exactly those and scores
them with renormalised weights. Nothing is inferred and a whole absent column is
never imputed - that would fabricate measurements.

The real-data path never guesses units; it assumes the values are in the units
documented in ``PARAMETERS``/``PARAMETER_UNITS``. If a column is missing it
raises ``ValueError`` listing the missing keys.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from data_generator import generate_dataset
from pollution_index import calculate_pollution_index
from species_config import (
    PARAMETERS,
    REAL_COLUMN_MAPPING,
    REAL_DEFAULT_SPECIES,
    SEED,
    SPECIES_PROFILES,
    resolve_parameters,
)


def load_dataset(
    source: str = "synthetic",
    path: str | Path | None = None,
    parameters=None,
    **synthetic_kwargs,
) -> pd.DataFrame:
    """Load a dataset by source name. See the module docstring.

    ``parameters`` selects which of the seven parameters the frame must carry. It
    only applies to ``source="real"``; external datasets frequently lack one or
    two parameters, and the caller has to say so explicitly rather than have the
    loader guess or impute.
    """
    if source == "synthetic":
        allowed = {"n_per_species", "label_noise", "seed"}
        unknown = set(synthetic_kwargs) - allowed
        if unknown:
            raise TypeError(f"Unexpected synthetic options: {sorted(unknown)}")
        return generate_dataset(**synthetic_kwargs)

    if source == "real":
        if path is None:
            raise ValueError("source='real' requires path= to a CSV file")
        return load_real_dataset(path, parameters=parameters)

    raise ValueError(f"Unknown source: {source!r} (expected 'synthetic' or 'real')")


def _normalise(column: str) -> str:
    """Reduce a CSV header to a bare parameter name.

    ``"AMMONIA(mg/l)"`` -> ``"ammonia"``, ``"pH`"`` -> ``"ph"``,
    ``"Turbidity (NTU)"`` -> ``"turbidity"``. Units are dropped from the *name*
    only: nothing here converts or validates a unit, and the matched source
    column is written to the cleaning log so the mapping stays visible.
    """
    text = str(column).strip().lower()
    text = re.sub(r"[\(\[].*?[\)\]]", " ", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def _map_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Rename source columns to parameter keys and report what was matched."""
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    normalised = {_normalise(column): column for column in frame.columns}
    rename: dict[str, str] = {}
    for key, candidates in REAL_COLUMN_MAPPING.items():
        for candidate in candidates:
            column = lowered.get(candidate.strip().lower())
            if column is None:
                column = normalised.get(_normalise(candidate))
            if column is not None:
                rename[column] = key
                break
    return frame.rename(columns=rename), list(rename.values()), rename


def load_real_dataset(
    path: str | Path,
    default_species: str = REAL_DEFAULT_SPECIES,
    parameters=None,
) -> pd.DataFrame:
    """Read, validate and clean a real CSV; return the cleaned DataFrame.

    ``parameters`` defaults to all seven. Pass an explicit subset when the source
    file genuinely does not carry every parameter; a parameter that is listed but
    absent from the CSV still raises, because silently imputing a whole column
    would fabricate data that the Pollution Index then treats as measured.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    names = resolve_parameters(parameters)
    frame = pd.read_csv(csv_path)
    log: list[str] = [f"read {len(frame)} rows from {csv_path.name}"]
    if names != tuple(PARAMETERS):
        omitted = [name for name in PARAMETERS if name not in names]
        log.append(f"scoring {len(names)} parameters; omitted {omitted} (not in the source file)")

    frame, mapped, rename = _map_columns(frame)
    missing = [parameter for parameter in names if parameter not in mapped]
    if missing:
        raise ValueError(
            "CSV is missing required parameter columns: "
            f"{missing}. Map them in species_config.REAL_COLUMN_MAPPING."
        )
    log.append(
        "column mapping: "
        + ", ".join(f"{source!r} -> {target}" for source, target in rename.items())
    )

    if "species" in frame.columns:
        species = frame["species"].astype(str).str.strip().str.lower()
        invalid = sorted(set(species) - set(SPECIES_PROFILES))
        if invalid:
            raise ValueError(f"Unknown species values in CSV: {invalid}")
        frame["species"] = species
    else:
        frame["species"] = default_species
        log.append(f"no species column; defaulted to {default_species!r}")

    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    log.append(f"dropped {before - len(frame)} duplicate rows")

    present = frame[list(names)]
    # "More than half the parameters" generalises to the subset being scored.
    minimum_present = max(1, -(-len(names) // 2))
    before = len(frame)
    frame = frame[present.notna().sum(axis=1) >= minimum_present].reset_index(drop=True)
    log.append(
        f"dropped {before - len(frame)} rows missing more than half of the {len(names)} scored parameters"
    )

    for parameter in names:
        frame[parameter] = pd.to_numeric(frame[parameter], errors="coerce")
        median = frame[parameter].median()
        filled = int(frame[parameter].isna().sum())
        if filled:
            frame[parameter] = frame[parameter].fillna(median)
            log.append(f"median-imputed {filled} values in {parameter}")

    before = len(frame)
    frame = frame.dropna(subset=list(names)).reset_index(drop=True)
    if before != len(frame):
        log.append(f"dropped {before - len(frame)} rows still missing parameters")

    frame["ph"] = frame["ph"].clip(lower=0.0, upper=14.0)
    for parameter in names:
        if parameter != "ph":
            frame[parameter] = frame[parameter].clip(lower=0.0)
    log.append("clipped pH to 0-14 and negative concentrations to 0")

    if "label" not in frame.columns or "pollution_index" not in frame.columns:
        indices = [
            calculate_pollution_index(row, species, parameters=names)
            for row, species in zip(
                frame[list(names)].to_dict("records"), frame["species"]
            )
        ]
        frame["pollution_index"] = [item["pollution_index"] for item in indices]
        frame["label"] = [item["band"] for item in indices]
        log.append("derived pollution_index and label from species ranges")

    frame.attrs["cleaning_log"] = log
    frame.attrs["parameters"] = list(names)
    return frame


def load_for_training(source: str = "synthetic", path=None, parameters=None, **kwargs) -> pd.DataFrame:
    """Convenience wrapper with the shared default seed."""
    if source == "synthetic":
        kwargs.setdefault("seed", SEED)
        return load_dataset(source=source, path=path, **kwargs)
    return load_dataset(source=source, path=path, parameters=parameters)
