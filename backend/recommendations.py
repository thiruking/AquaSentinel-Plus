"""Species-aware corrective actions in technical and farmer wording.

Recommendations are derived only from the Pollution Index contributions: the
top three parameters by contribution share that are actually outside their safe
range. A Safe result returns a single routine-monitoring line.
"""

from __future__ import annotations

MODES = ("technical", "farmer")

_TEXT = {
    "ph": {
        "technical": "pH is outside the species range: apply a buffering agent and re-test before the next feeding.",
        "farmer": "Water pH is off. Add the buffer your pond uses and check it again before the next feed.",
    },
    "do": {
        "technical": "Dissolved oxygen is low: increase aeration and reduce feeding until DO recovers.",
        "farmer": "Oxygen is low. Run the aerators longer and feed less until the fish look active again.",
    },
    "ammonia": {
        "technical": "Ammonia is elevated: exchange 20-30% of the water and reduce feeding to cut nitrogen load.",
        "farmer": "Ammonia is high. Change part of the water and give less feed for a day or two.",
    },
    "nitrate": {
        "technical": "Nitrate is high: exchange water and support the biofilter to restore nitrification.",
        "farmer": "Nitrate is high. Change some water and keep the filter running well.",
    },
    "turbidity": {
        "technical": "Turbidity is high: allow solids to settle, then filter or exchange water.",
        "farmer": "Water is cloudy. Let the mud settle and clear the water before the next check.",
    },
    "temperature": {
        "technical": "Temperature is outside the species range: provide shade or exchange water to stabilise it.",
        "farmer": "Water is too hot or too cold. Add shade or change water to steady the temperature.",
    },
    "salinity": {
        "technical": "Salinity is outside the species range: mix fresh and saline water to return to range.",
        "farmer": "Salt level is wrong. Mix fresh water and sea water until it is back in range.",
    },
}

SAFE_MESSAGE = "All measured parameters are in range. Maintain routine monitoring."


def get_recommendations(contributions: dict, band: str, mode: str = "technical") -> list[dict]:
    """Return at most three corrective actions for a non-Safe band."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r} (expected one of {MODES})")

    if band == "Safe":
        return [{"parameter": None, "mode": mode, "message": SAFE_MESSAGE}]

    ranked = sorted(
        (
            (parameter, item)
            for parameter, item in contributions.items()
            if item.get("deviation_pct", 0.0) > 0.0
        ),
        key=lambda pair: pair[1].get("contribution_share_pct", 0.0),
        reverse=True,
    )[:3]

    if not ranked:
        return [
            {
                "parameter": None,
                "mode": mode,
                "message": (
                    "All parameters are inside their safe ranges, but the reading was "
                    "escalated by an anomaly or trend signal. Re-check the pond and repeat "
                    "the measurement before changing anything."
                ),
            }
        ]

    return [
        {"parameter": parameter, "mode": mode, "message": _TEXT[parameter][mode]}
        for parameter, _ in ranked
    ]
