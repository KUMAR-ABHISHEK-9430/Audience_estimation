"""Give each synthetic person between one and four devices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.generate.schema import DEVICE_TYPES


def device_type_probs(age: np.ndarray) -> np.ndarray:
    """Return per-person probabilities over (tv, phone, laptop, tablet).

    Younger people lean to phones and laptops, older people to TV sets and tablets.
    The weights are made up but monotone in age, which is all the methods need.

    Example:
        >>> device_type_probs(np.array([20, 80])).round(2)[:, 0]  # TV share rises with age
        array([0.23, 0.58])
    """
    a = (np.clip(age, 15, 85) - 15) / 70.0  # 0 for 15-year-olds, 1 for 85-year-olds
    w = np.column_stack(
        [
            0.20 + 0.50 * a,  # tv
            0.45 - 0.25 * a,  # phone
            0.30 - 0.20 * a,  # laptop
            0.05 + 0.10 * a,  # tablet
        ]
    )
    return w / w.sum(axis=1, keepdims=True)


def generate_devices(population: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create the ``devices`` table.

    Each person gets 1 to 4 devices (younger people get more). Every person's first
    device is drawn from their age-based mix, so not everyone owns a TV.

    Args:
        population: The ``population`` table.
        rng: Random generator.

    Returns:
        One row per device with ``device_id``, ``person_id`` and ``device_type``,
        sorted by ``person_id``.
    """
    age = population["age"].to_numpy()
    young = (85 - np.clip(age, 15, 85)) / 70.0
    lam = 0.6 + 1.4 * young  # expected extra devices: 0.6 at 85, 2.0 at 15
    n_dev = 1 + np.minimum(rng.poisson(lam), 3)

    person_idx = np.repeat(np.arange(len(population)), n_dev)
    probs = device_type_probs(age)[person_idx]
    u = rng.random(len(person_idx))[:, None]
    type_idx = (u > np.cumsum(probs, axis=1)).sum(axis=1)
    return pd.DataFrame(
        {
            "device_id": np.arange(1, len(person_idx) + 1, dtype="int64"),
            "person_id": population["person_id"].to_numpy()[person_idx],
            "device_type": np.asarray(DEVICE_TYPES)[np.minimum(type_idx, 3)],
        }
    )
