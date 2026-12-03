"""Gradual-drift (trend) detection over recent pond readings.

A trend needs at least three readings. For every parameter the slope of a
least-squares line is compared with a threshold of 3% of that parameter's
species range width per step, and a warning is raised only when the current
value is still inside the range but in the outer quarter of that range, i.e.
genuinely approaching the bound it is moving towards. This catches slow
deterioration before a limit is crossed without crying wolf while the reading
is still near the middle of the safe band.
"""

from __future__ import annotations

import numpy as np

from species_config import PARAMETERS, get_species_range

RATE_FRACTION = 0.03
BOUNDARY_FRACTION = 0.25
MIN_READINGS = 3


def _extract_reading(item) -> dict:
    if isinstance(item, dict) and "reading" in item and isinstance(item["reading"], dict):
        return item["reading"]
    return item


def analyze_trend(history: list, species: str) -> dict:
    """Return ``{"trending": bool, "warnings": [str]}`` for a reading history."""
    readings = [_extract_reading(item) for item in (history or [])]
    if len(readings) < MIN_READINGS:
        return {"trending": False, "warnings": []}

    warnings: list[str] = []
    x = np.arange(len(readings), dtype=float)

    for parameter in PARAMETERS:
        values = np.array(
            [float(reading[parameter]) for reading in readings], dtype=float
        )
        low, high = get_species_range(species, parameter)
        width = max(high - low, 1e-6)
        threshold = RATE_FRACTION * width
        slope = float(np.polyfit(x, values, 1)[0])
        current = values[-1]

        if slope > threshold and 0.0 < high - current < BOUNDARY_FRACTION * width:
            warnings.append(
                f"{parameter} is rising towards its upper limit "
                f"({current:.3g}, safe {low:g}-{high:g})."
            )
        elif slope < -threshold and 0.0 < current - low < BOUNDARY_FRACTION * width:
            warnings.append(
                f"{parameter} is falling towards its lower limit "
                f"({current:.3g}, safe {low:g}-{high:g})."
            )

    return {"trending": bool(warnings), "warnings": warnings}
