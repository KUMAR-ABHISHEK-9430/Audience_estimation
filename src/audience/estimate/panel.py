"""Panel reach estimates with bootstrap intervals.

A panel person counts toward a show's weekly reach if they watched it for at least one
minute on some day of that week. On reported days that is known. On missing days only the
imputed value is known, and it is an *expected* number of minutes: 1.5 minutes can mean a
5% chance of a 30-minute session. Thresholding it would count far too many viewers, and
summing small values over seven days even more. So an imputed day is turned into a viewing
probability, ``p = expected minutes / typical minutes when the show is watched`` (capped at
1), and a person's chance of being in the week's reach is
``1 - (1 - p_1) * ... * (1 - p_7)``, or 1 if any reported day shows viewing. Reach is
the weighted sum of these probabilities.

Intervals come from a bootstrap: resample panel people with replacement, **re-rake** the
resample to the census, recompute reach, repeat. Re-raking matters: the weights are part
of the estimator, so their variability belongs in the interval too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from audience.generate.viewing import N_CELLS, cell_index
from audience.weight.raking import trim_and_rake


@dataclass
class PanelReach:
    """Point estimate and bootstrap replicates, each shaped ``(n_shows * n_weeks, N_CELLS)``."""

    point: np.ndarray
    replicates: np.ndarray


def watched_matrix(
    viewing: pd.DataFrame,
    person_ids: np.ndarray,
    show_ids: list[int],
    n_weeks: int,
    start_date: str,
) -> np.ndarray:
    """Probability that each person watched each show in each week.

    Args:
        viewing: Panel viewing for one mechanism and imputation method (``person_id``,
            ``show_id``, ``date``, ``minutes`` and, for imputed tables, ``imputed``).
        person_ids: Row order of the output.
        show_ids: Column order of the shows.
        n_weeks: Number of weeks.
        start_date: First day of week 1.

    Returns:
        A ``(n_persons, n_shows * n_weeks)`` matrix of probabilities in ``[0, 1]``.

    Example:
        >>> v = pd.DataFrame({"person_id": [1, 2, 2], "show_id": [5, 5, 5],
        ...                   "date": ["2024-01-01", "2024-01-08", "2024-01-09"],
        ...                   "minutes": [20.0, 5.0, 5.0], "imputed": [False, True, True]})
        >>> watched_matrix(v, np.array([1, 2]), [5], 2, "2024-01-01").tolist()
        [[1.0, 0.0], [0.0, 0.4375]]
    """
    imputed = (
        viewing["imputed"].to_numpy() if "imputed" in viewing else np.zeros(len(viewing), bool)
    )
    minutes = viewing["minutes"].to_numpy(dtype=float)
    # Typical minutes on a day the show is actually watched, from reported days.
    seen = ~imputed & (minutes >= 1)
    typical = pd.Series(minutes[seen]).groupby(viewing["show_id"].to_numpy()[seen]).mean()
    per_row_typical = (
        pd.Series(viewing["show_id"].to_numpy()).map(typical).fillna(typical.mean()).to_numpy()
    )
    p = np.where(
        imputed, np.clip(minutes / per_row_typical, 0.0, 1.0), (minutes >= 1).astype(float)
    )

    days = (pd.to_datetime(viewing["date"]) - pd.Timestamp(start_date)).dt.days.to_numpy()
    week = days // 7
    show_pos = pd.Index(show_ids).get_indexer(viewing["show_id"])
    person_pos = pd.Index(person_ids).get_indexer(viewing["person_id"])
    keep = (week >= 0) & (week < n_weeks) & (show_pos >= 0) & (person_pos >= 0)
    rows, cols = person_pos[keep], show_pos[keep] * n_weeks + week[keep]
    shape = (len(person_ids), len(show_ids) * n_weeks)
    log_none = np.zeros(shape)  # log P(no viewing day this week)
    np.add.at(log_none, (rows, cols), np.log1p(-np.minimum(p[keep], 1 - 1e-12)))
    certain = np.zeros(shape, dtype=bool)
    certain[rows[p[keep] >= 1], cols[p[keep] >= 1]] = True
    return np.where(certain, 1.0, 1.0 - np.exp(log_none))


def cell_onehot(members: pd.DataFrame) -> np.ndarray:
    """``(n_persons, 48)`` 0/1 matrix of each panel person's demographic cell."""
    idx = cell_index(members["age_group"], members["gender"], members["region"])
    out = np.zeros((len(members), N_CELLS))
    out[np.arange(len(members)), idx] = 1.0
    return out


def reach(watched: np.ndarray, weights: np.ndarray, onehot: np.ndarray) -> np.ndarray:
    """Weighted reach per (show-week, cell): ``sum_i w_i * watched_i * [cell_i = c]``.

    Example:
        >>> reach(np.array([[1.0], [1.0]]), np.array([2.0, 3.0]), np.array([[1.0, 0], [0, 1.0]]))
        array([[2., 3.]])
    """
    return (watched * weights[:, None]).T @ onehot


def bootstrap(
    members: pd.DataFrame,
    watched: np.ndarray,
    onehot: np.ndarray,
    weights: np.ndarray,
    margins: Mapping[str, Mapping[str, float]],
    reps: int,
    rng: np.random.Generator,
    max_ratio: float,
    min_ratio: float,
) -> PanelReach:
    """Point estimate plus ``reps`` bootstrap replicates with re-raked weights.

    A resample that misses a census level entirely cannot be raked; it is redrawn.
    """
    point = reach(watched, weights, onehot)
    n = len(members)
    out = np.empty((reps, *point.shape))
    for b in range(reps):
        for _ in range(50):
            idx = rng.integers(0, n, n)
            sample = members.iloc[idx].reset_index(drop=True)
            if all(set(sample[v]) >= set(m) for v, m in margins.items()):
                break
        else:  # pragma: no cover - only with absurdly small panels
            raise RuntimeError("bootstrap could not draw a resample covering every census level")
        result, _ = trim_and_rake(sample, margins, max_ratio=max_ratio, min_ratio=min_ratio)
        out[b] = reach(watched[idx], result.weights.to_numpy(), onehot[idx])
    return PanelReach(point, out)


def percentile_interval(replicates: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap interval, e.g. 2.5% and 97.5% for ``level = 0.95``."""
    alpha = (1 - level) / 2
    return (
        np.quantile(replicates, alpha, axis=0),
        np.quantile(replicates, 1 - alpha, axis=0),
    )
