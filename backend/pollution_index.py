"""Species-weighted Pollution Index (0-100) for AquaSentinel+.

The index measures how far a reading sits outside the species-safe range.
Deviation is zero inside the range; outside it is the distance to the nearest
bound divided by the range width, capped at 3.0. The score is the weighted sum
of deviations scaled to 0-100, rounded to one decimal place.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from species_config import (
    get_species_range,
    parameter_weights,
    resolve_parameters,
)

MAX_DEVIATION = 3.0
SAFE_BAND_MAX = 30.0
MODERATE_BAND_MAX = 60.0


def score_to_band(score: float) -> str:
    """Map a Pollution Index score to ``Safe``, ``Moderate`` or ``Critical``."""
    if score < SAFE_BAND_MAX:
        return "Safe"
    if score < MODERATE_BAND_MAX:
        return "Moderate"
    return "Critical"


def _deviation(value: float, low: float, high: float) -> float:
    width = max(high - low, 1e-6)
    if value < low:
        deviation = (low - value) / width
    elif value > high:
        deviation = (value - high) / width
    else:
        deviation = 0.0
    return min(deviation, MAX_DEVIATION)


def calculate_pollution_index(
    reading: Mapping[str, float],
    species: str,
    parameters: Sequence[str] | None = None,
) -> dict:
    """Return the Pollution Index and per-parameter contributions.

    Parameters
    ----------
    reading:
        Mapping containing the keys being scored. With the default ``parameters``
        this must be all seven keys in :data:`species_config.PARAMETERS`.
    species:
        One of ``shrimp``, ``tilapia`` or ``carp``.
    parameters:
        Optional explicit subset of parameter names to score. Used by the
        external-data study, whose source files do not carry all seven
        parameters. Weights are renormalised over the subset so the score stays
        on the usual 0-100 scale. The default (``None``) scores all seven and is
        behaviourally identical to the pre-subset implementation.
    """
    names = resolve_parameters(parameters)
    ranges = get_species_range(species)
    missing = [key for key in names if key not in reading]
    if missing:
        raise KeyError(f"Reading is missing parameters: {missing}")

    weights = parameter_weights(names)

    deviations: dict[str, float] = {}
    weighted_total = 0.0
    for parameter in names:
        low, high = ranges[parameter]
        deviation = _deviation(float(reading[parameter]), low, high)
        deviations[parameter] = deviation
        weighted_total += weights[parameter] * deviation

    score = round(min(100.0, 100.0 * weighted_total), 1)

    deviation_sum = sum(deviations.values())
    contributions: dict[str, dict] = {}
    for parameter in names:
        low, high = ranges[parameter]
        deviation_pct = round(deviations[parameter] * 100.0, 2)
        share = (
            round(deviations[parameter] / deviation_sum * 100.0, 2)
            if deviation_sum > 0.0
            else 0.0
        )
        contributions[parameter] = {
            "value": float(reading[parameter]),
            "safe_range": [low, high],
            "deviation_pct": deviation_pct,
            "contribution_share_pct": share,
        }

    return {
        "species": species,
        "pollution_index": score,
        "band": score_to_band(score),
        "contributions": contributions,
    }
