"""Build the synthetic population by weighted resampling of ATUS respondents."""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.generate.atus import age_group


def generate_population(atus: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Resample ATUS respondents with probability proportional to their survey weight.

    Each ATUS final weight says how many US people a respondent stands for, so drawing
    with probability ``weight / sum(weight)`` gives a population whose demographic mix
    matches the US. Small jitter keeps copies of one respondent from being identical.

    Args:
        atus: Clean respondent table from :func:`audience.generate.atus.load_atus`.
        n: Number of synthetic people.
        rng: Random generator.

    Returns:
        The ``population`` table, one row per person.

    Example:
        >>> atus = pd.DataFrame({"tucaseid": [1, 2], "weight": [1.0, 3.0], "age": [20, 70],
        ...     "gender": ["male", "female"], "region": ["south", "west"],
        ...     "metro": ["metro", "nonmetro"], "tv_minutes_day": [60.0, 240.0]})
        >>> len(generate_population(atus, 10, np.random.default_rng(0)))
        10
    """
    p = atus["weight"].to_numpy(dtype=float)
    idx = rng.choice(len(atus), size=n, replace=True, p=p / p.sum())
    src = atus.iloc[idx].reset_index(drop=True)

    # Age: +/- up to 2 years, kept inside the ATUS range so groups stay valid.
    age = np.clip(src["age"].to_numpy() + rng.integers(-2, 3, size=n), 15, 85)
    # TV minutes: multiplicative noise (about +/-15%) keeps zeros at zero and never goes negative.
    tv = src["tv_minutes_day"].to_numpy() * rng.lognormal(0.0, 0.15, size=n)

    return pd.DataFrame(
        {
            "person_id": np.arange(1, n + 1, dtype="int64"),
            "age": age.astype("int64"),
            "age_group": age_group(age).to_numpy(),
            "gender": src["gender"].to_numpy(),
            "region": src["region"].to_numpy(),
            "metro": src["metro"].to_numpy(),
            "tv_minutes_day": np.round(tv, 1),
            "source_tucaseid": src["tucaseid"].to_numpy(dtype="int64"),
        }
    )
