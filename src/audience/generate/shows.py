"""Create about 50 shows with different audience profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.generate.schema import REGIONS


def generate_shows(n_shows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw show profiles that decide who watches each show.

    Columns that start with ``coef_`` drive the viewing simulation and are kept so the
    simulation is explainable; methods should only use ``show_id``.

    Args:
        n_shows: Number of shows.
        rng: Random generator.

    Returns:
        The ``shows`` table, one row per show.
    """
    age_center = rng.uniform(18, 78, n_shows)
    # Younger-skewing shows are watched more on streaming.
    streaming_share = 1 / (1 + np.exp((age_center - 45) / 10 + rng.normal(0, 0.5, n_shows)))
    region_boost = np.zeros((n_shows, len(REGIONS)))
    regional = rng.random(n_shows) < 0.25  # a quarter of shows are regional favourites
    region_boost[regional, rng.integers(0, len(REGIONS), regional.sum())] = rng.uniform(
        0.5, 1.2, regional.sum()
    )
    df = pd.DataFrame(
        {
            "show_id": np.arange(1, n_shows + 1, dtype="int64"),
            "show_name": [f"Show {i:02d}" for i in range(1, n_shows + 1)],
            "duration_min": rng.choice([30, 60], n_shows, p=[0.6, 0.4]).astype("int64"),
            "streaming_share": streaming_share.round(3),
            "age_center": age_center.round(1),
            "coef_base": rng.uniform(-4.2, -1.6, n_shows),  # overall popularity (logit scale)
            "coef_age_width": rng.uniform(10, 25, n_shows),
            "coef_age_strength": rng.uniform(0.8, 2.0, n_shows),
            "coef_female": rng.normal(0, 0.4, n_shows),
            "coef_tv": 0.15 + 0.5 * (1 - streaming_share),  # linear shows follow TV habits
            "coef_trend": rng.normal(0, 0.015, n_shows),  # weekly drift
            "coef_season_amp": rng.uniform(0, 0.3, n_shows),
            "coef_season_phase": rng.uniform(0, 2 * np.pi, n_shows),
        }
    )
    for j, region in enumerate(REGIONS):
        df[f"coef_region_{region}"] = region_boost[:, j]
    return df
