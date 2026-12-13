"""Single source of truth for AquaSentinel+ domain constants.

The safe ranges below are literature-informed *approximations*, not measured
field values. They are declared assumptions and must be reported as such in the
README, report and paper.

All backend modules run with ``backend/`` as the working directory, so imports
are plain module imports (``from species_config import ...``).
"""

from __future__ import annotations

SEED = 42

PARAMETERS = (
    "ph",
    "do",
    "ammonia",
    "nitrate",
    "turbidity",
    "temperature",
    "salinity",
)

PARAMETER_UNITS = {
    "ph": "pH units",
    "do": "mg/L",
    "ammonia": "mg/L",
    "nitrate": "mg/L",
    "turbidity": "NTU",
    "temperature": "C",
    "salinity": "ppt",
}

# Expert-judgement weights; they sum to 1.0 (asserted by the test-suite).
# They are not fitted from data and need validation on real ponds.
PARAMETER_WEIGHTS = {
    "ph": 0.15,
    "do": 0.25,
    "ammonia": 0.25,
    "nitrate": 0.10,
    "turbidity": 0.08,
    "temperature": 0.10,
    "salinity": 0.07,
}

# (minimum, maximum) inclusive safe range per species and parameter.
SPECIES_PROFILES = {
    "shrimp": {
        "label": "Shrimp (P. vannamei)",
        "ranges": {
            "ph": (7.5, 8.5),
            "do": (5.0, 8.0),
            "ammonia": (0.0, 0.05),
            "nitrate": (0.0, 20.0),
            "turbidity": (25.0, 45.0),
            "temperature": (26.0, 33.0),
            "salinity": (10.0, 30.0),
        },
    },
    "tilapia": {
        "label": "Tilapia (O. niloticus)",
        "ranges": {
            "ph": (6.5, 9.0),
            "do": (4.0, 8.0),
            "ammonia": (0.0, 0.10),
            "nitrate": (0.0, 30.0),
            "turbidity": (20.0, 50.0),
            "temperature": (25.0, 32.0),
            "salinity": (0.0, 10.0),
        },
    },
    "carp": {
        "label": "Carp (C. carpio)",
        "ranges": {
            "ph": (6.5, 8.5),
            "do": (5.0, 9.0),
            "ammonia": (0.0, 0.08),
            "nitrate": (0.0, 25.0),
            "turbidity": (15.0, 40.0),
            "temperature": (20.0, 30.0),
            "salinity": (0.0, 5.0),
        },
    },
}


# Candidate source-column names for a real CSV, matched case-insensitively.
# The loader takes the first candidate that exists in the uploaded file.
REAL_COLUMN_MAPPING = {
    "ph": ("ph", "pH", "PH", "p_h"),
    "do": ("do", "DO", "dissolved_oxygen", "dissolved oxygen", "oxygen"),
    "ammonia": ("ammonia", "Ammonia", "nh3", "NH3", "ammonia_n"),
    "nitrate": ("nitrate", "Nitrate", "no3", "NO3"),
    "turbidity": ("turbidity", "Turbidity", "ntu", "NTU"),
    "temperature": ("temperature", "Temperature", "temp", "water_temperature"),
    "salinity": ("salinity", "Salinity", "ppt", "salt"),
}

# Used when a real CSV has no species column; reported in DATA_NOTES.md.
REAL_DEFAULT_SPECIES = "shrimp"


def resolve_parameters(parameters=None) -> tuple[str, ...]:
    """Return the parameter subset to use, validating every name.

    ``None`` means all seven parameters, which is the default everywhere.
    External datasets rarely carry all seven, so callers may state an explicit
    subset. Nothing is inferred and no missing parameter is imputed; the caller
    must name what it actually has.
    """
    if parameters is None:
        return tuple(PARAMETERS)
    subset = tuple(parameters)
    if not subset:
        raise ValueError("parameters must contain at least one parameter")
    unknown = [name for name in subset if name not in PARAMETER_WEIGHTS]
    if unknown:
        raise ValueError(f"Unknown parameters: {unknown}")
    duplicates = sorted({name for name in subset if subset.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate parameters: {duplicates}")
    return subset


def parameter_weights(parameters=None) -> dict[str, float]:
    """Return weights for the given subset, rescaled to sum to 1.0.

    The full default set is returned unchanged (bit-for-bit), so scoring all
    seven parameters behaves exactly as before. A strict subset is renormalised
    so the Pollution Index keeps its 0-100 meaning.
    """
    names = resolve_parameters(parameters)
    if names == tuple(PARAMETERS):
        return {name: PARAMETER_WEIGHTS[name] for name in names}
    total = sum(PARAMETER_WEIGHTS[name] for name in names)
    return {name: PARAMETER_WEIGHTS[name] / total for name in names}


def list_species() -> list[dict[str, str]]:
    """Return ``[{"id": ..., "label": ...}]`` in a stable order."""
    return [
        {"id": species, "label": profile["label"]}
        for species, profile in SPECIES_PROFILES.items()
    ]


def get_species_range(species: str, parameter: str | None = None):
    """Return the safe range for a species.

    ``get_species_range("shrimp")`` returns the full ``{parameter: (min, max)}``
    mapping; passing ``parameter`` returns that single ``(min, max)`` tuple.
    Raises ``KeyError`` for an unknown species or parameter.
    """
    if species not in SPECIES_PROFILES:
        raise KeyError(f"Unknown species: {species!r}")
    ranges = SPECIES_PROFILES[species]["ranges"]
    if parameter is None:
        return dict(ranges)
    if parameter not in ranges:
        raise KeyError(f"Unknown parameter for {species}: {parameter!r}")
    return ranges[parameter]
