"""Draw the biased panel and build its viewing tables with missing days.

The panel deliberately over-represents older and metro people, as real meter panels
often do. Each person's true inclusion probability is written to ``data/truth/`` for
analysis only; the estimation methods never read it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.generate.schema import MECHANISMS

PANEL_AGE_SLOPE = 0.03  # log-odds of selection per year of age
PANEL_METRO_FACTOR = 1.8  # metro people are this many times as likely to be selected


def _solve_scale(f, target: float, lo: float = -30.0, hi: float = 30.0) -> float:
    """Find ``c`` with ``f(c) == target`` by bisection, for increasing ``f``."""
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def selection_probabilities(population: pd.DataFrame, n_target: int) -> np.ndarray:
    """Return each person's probability of joining the panel.

    Probabilities are proportional to ``exp(0.03 * (age - 45)) * (1.8 if metro else 1)``,
    capped at 1, and scaled so they sum to ``n_target`` (the expected panel size).
    """
    w = np.exp(PANEL_AGE_SLOPE * (population["age"].to_numpy() - 45))
    w = w * np.where(population["metro"].to_numpy() == "metro", PANEL_METRO_FACTOR, 1.0)
    log_c = _solve_scale(lambda c: np.minimum(1.0, np.exp(c) * w).sum(), n_target)
    return np.minimum(1.0, np.exp(log_c) * w)


def draw_panel(
    population: pd.DataFrame, n_target: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw the panel with Poisson sampling (each person flips their own biased coin).

    Args:
        population: The ``population`` table.
        n_target: Expected panel size.
        rng: Random generator.

    Returns:
        ``(panel_members, selection)``. ``panel_members`` holds the demographics a panel
        operator knows about its members. ``selection`` holds ``person_id`` and the true
        ``selection_prob`` and must be written under ``data/truth/``.
    """
    prob = selection_probabilities(population, n_target)
    chosen = rng.random(len(population)) < prob
    cols = ["person_id", "age", "age_group", "gender", "region", "metro", "tv_minutes_day"]
    members = population.loc[chosen, cols].reset_index(drop=True)
    selection = pd.DataFrame(
        {
            "person_id": population.loc[chosen, "person_id"].to_numpy(),
            "selection_prob": prob[chosen],
        }
    )
    return members, selection


def panel_viewing_complete(panel_events: pd.DataFrame) -> pd.DataFrame:
    """Sum panel sessions to one row per person, show and day (days with no viewing have no row)."""
    return (
        panel_events.groupby(["person_id", "show_id", "date"], as_index=False)["minutes"]
        .sum()
        .astype({"minutes": "int64"})
    )


def _calibrated_drop_prob(score: np.ndarray, rate: float, strength: float) -> np.ndarray:
    """Return ``sigmoid(a + strength * score)`` with ``a`` chosen so the mean is ``rate``."""
    a = _solve_scale(lambda c: (1 / (1 + np.exp(-(c + strength * score)))).mean(), rate)
    return 1 / (1 + np.exp(-(a + strength * score)))


def make_missing_days(
    members: pd.DataFrame,
    complete: pd.DataFrame,
    dates: list[str],
    rates: dict[str, float],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Decide which panel person-days are unreported under MCAR, MAR and MNAR.

    - MCAR: every person-day has the same drop probability.
    - MAR: drop probability rises for younger people (age is observed).
    - MNAR: drop probability rises with that day's true viewing minutes (not observed
      once the day is dropped).

    Args:
        members: The ``panel_members`` table.
        complete: Output of :func:`panel_viewing_complete`.
        dates: All ISO dates in the simulation.
        rates: Average drop rate per mechanism, keys ``mcar``, ``mar``, ``mnar``.
        rng: Random generator.

    Returns:
        ``panel_reporting``: one row per mechanism, person and day, with ``reported``.
    """
    grid = pd.MultiIndex.from_product(
        [members["person_id"].to_numpy(), dates], names=["person_id", "date"]
    ).to_frame(index=False)
    daily = complete.groupby(["person_id", "date"], as_index=False)["minutes"].sum()
    grid = grid.merge(daily, on=["person_id", "date"], how="left").fillna({"minutes": 0})
    age = grid["person_id"].map(members.set_index("person_id")["age"]).to_numpy(dtype=float)

    young = (45 - age) / 15  # standardised: positive for people under 45
    heavy = np.log1p(grid["minutes"].to_numpy())
    heavy = (heavy - heavy.mean()) / (heavy.std() or 1.0)
    drop_prob = {
        "mcar": np.full(len(grid), rates["mcar"]),
        "mar": _calibrated_drop_prob(young, rates["mar"], strength=1.0),
        "mnar": _calibrated_drop_prob(heavy, rates["mnar"], strength=1.0),
    }
    out = []
    for mech in MECHANISMS:
        reported = rng.random(len(grid)) >= drop_prob[mech]
        out.append(grid[["person_id", "date"]].assign(mechanism=mech, reported=reported))
    return pd.concat(out, ignore_index=True)


def observed_panel_viewing(complete: pd.DataFrame, reporting: pd.DataFrame) -> pd.DataFrame:
    """Keep only viewing rows on reported days, for each mechanism.

    Rows on unreported days are removed (not set to null), because a null row would reveal
    that the person watched that show that day.
    """
    out = complete.merge(reporting, on=["person_id", "date"], how="inner")
    return out.loc[out["reported"], ["mechanism", "person_id", "show_id", "date", "minutes"]]
