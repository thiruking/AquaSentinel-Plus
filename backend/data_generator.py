"""Synthetic training data for AquaSentinel+.

The dataset is generated from the species safe ranges, so the labels are a
deterministic function of the features plus injected label noise. This is a
known limitation: accuracy on this data is *not* evidence of accuracy on real
ponds (see README "Limitations").

What the code does, exactly:
- For each species, ``n_per_species`` rows are drawn.
- Each parameter is sampled independently: with probability 0.8 from
  ``Normal(center, 0.28 * range_width)``; otherwise pushed beyond one bound by
  ``Uniform(0.3, 1.8) * range_width``. Values are floored at 0.
- The label is the Pollution Index band, then ``label_noise`` of all rows have
  their label flipped to one of the other two classes.
- A local ``numpy.random.Generator`` seeded with ``seed`` is used, so results
  do not depend on call order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pollution_index import calculate_pollution_index
from species_config import PARAMETERS, SEED, SPECIES_PROFILES

CLASS_LABELS = ("Critical", "Moderate", "Safe")


def _sample_parameter(rng: np.random.Generator, low: float, high: float) -> float:
    width = high - low
    center = (low + high) / 2.0
    if rng.random() < 0.8:
        value = rng.normal(center, 0.28 * width)
    else:
        offset = rng.uniform(0.3, 1.8) * width
        value = low - offset if rng.random() < 0.5 else high + offset
    return max(0.0, float(value))


def generate_dataset(
    n_per_species: int = 1800,
    label_noise: float = 0.06,
    seed: int = SEED,
) -> pd.DataFrame:
    """Return a synthetic DataFrame with 7 parameters, species, index and label."""
    if n_per_species < 1:
        raise ValueError("n_per_species must be >= 1")
    if not 0.0 <= label_noise < 1.0:
        raise ValueError("label_noise must be in [0, 1)")

    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for species, profile in SPECIES_PROFILES.items():
        ranges = profile["ranges"]
        for _ in range(n_per_species):
            reading = {
                parameter: _sample_parameter(rng, *ranges[parameter])
                for parameter in PARAMETERS
            }
            index = calculate_pollution_index(reading, species)
            row = dict(reading)
            row["species"] = species
            row["pollution_index"] = index["pollution_index"]
            row["label"] = index["band"]
            rows.append(row)

    frame = pd.DataFrame(rows)

    n_flip = int(round(label_noise * len(frame)))
    if n_flip:
        for position in rng.choice(len(frame), size=n_flip, replace=False):
            current = frame.at[position, "label"]
            alternatives = [label for label in CLASS_LABELS if label != current]
            frame.at[position, "label"] = alternatives[int(rng.integers(0, 2))]

    return frame
