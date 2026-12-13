"""Raking (iterative proportional fitting) written from scratch with NumPy.

Raking adjusts sample weights so that, for each variable separately (age group, gender,
region), the weighted count in every level equals a known population total. It loops over
the variables, scaling the weights of each level by ``target / current weighted total``, until
all margins match. Only margins are needed, not the full cross-table of the population.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RakeResult:
    """Output of :func:`rake`.

    Attributes:
        weights: Final weight per sample row, aligned with the input index.
        iterations: Full passes over all variables that were run.
        converged: True if the largest relative margin error fell below ``tol``.
        max_rel_error: Largest ``|weighted total - target| / target`` over all levels.
    """

    weights: pd.Series
    iterations: int
    converged: bool
    max_rel_error: float


def _margin_error(codes: list[np.ndarray], targets: list[np.ndarray], w: np.ndarray) -> float:
    err = 0.0
    for c, t in zip(codes, targets, strict=True):
        totals = np.bincount(c, weights=w, minlength=len(t))
        err = max(err, float(np.max(np.abs(totals - t) / t)))
    return err


def rake(
    sample: pd.DataFrame,
    margins: Mapping[str, Mapping[str, float]],
    base_weights: pd.Series | np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> RakeResult:
    """Rake sample weights so weighted counts match every margin.

    Args:
        sample: One row per respondent, with one column per raking variable.
        margins: ``{variable: {level: population total}}``. Every level present in the
            sample must have a target and every target level must appear in the sample.
            All variables must share the same grand total.
        base_weights: Starting weights (design weights). Defaults to 1 for everyone.
        max_iter: Maximum number of full passes over the variables.
        tol: Stop when the largest relative margin error is below this.

    Returns:
        A :class:`RakeResult`.

    Raises:
        ValueError: If levels do not line up, totals disagree, or weights are not positive.

    Example:
        >>> s = pd.DataFrame({"sex": ["m", "f", "f"]})
        >>> rake(s, {"sex": {"m": 50, "f": 50}}).weights.tolist()
        [50.0, 25.0, 25.0]
    """
    n = len(sample)
    w = np.ones(n) if base_weights is None else np.asarray(base_weights, dtype=float).copy()
    if w.shape != (n,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("base_weights must be positive and finite, one per sample row")

    grand = {var: float(sum(levels.values())) for var, levels in margins.items()}
    if len(set(np.round(list(grand.values()), 6))) > 1:
        raise ValueError(f"margins have different grand totals: {grand}")

    codes, targets = [], []
    for var, levels in margins.items():
        names = list(levels)
        values = sample[var].astype(str)
        unknown = sorted(set(values) - set(names))
        if unknown:
            raise ValueError(f"{var}: sample levels with no target: {unknown}")
        cat = pd.Categorical(values, categories=names)
        present = np.bincount(cat.codes, minlength=len(names))
        if (present == 0).any():
            empty = [names[i] for i in np.flatnonzero(present == 0)]
            raise ValueError(f"{var}: target levels with no sample rows: {empty}")
        t = np.array([levels[k] for k in names], dtype=float)
        if np.any(t <= 0):
            raise ValueError(f"{var}: targets must be positive")
        codes.append(cat.codes.astype(np.int64))
        targets.append(t)

    iterations = 0
    err = _margin_error(codes, targets, w)
    while err > tol and iterations < max_iter:
        for c, t in zip(codes, targets, strict=True):
            totals = np.bincount(c, weights=w, minlength=len(t))
            w *= (t / totals)[c]
        iterations += 1
        err = _margin_error(codes, targets, w)

    return RakeResult(
        weights=pd.Series(w, index=sample.index, name="weight"),
        iterations=iterations,
        converged=err <= tol,
        max_rel_error=err,
    )


def trim_and_rake(
    sample: pd.DataFrame,
    margins: Mapping[str, Mapping[str, float]],
    max_ratio: float = 5.0,
    min_ratio: float = 0.2,
    max_cycles: int = 20,
    tol: float = 1e-6,
) -> tuple[RakeResult, int]:
    """Rake, cap extreme weights, and re-rake, so weights stay in a band around the mean.

    Capping alone breaks the margins; raking alone can give a few people huge weights that
    make estimates noisy. This alternates the two. The band is
    ``[min_ratio, max_ratio] x (population total / sample size)``, i.e. relative to the mean
    weight once margins hold. If the caps and the margins cannot both hold (a tiny cell with a
    big target), the caps win and the remaining margin error is reported: that is the
    bias-variance trade-off of trimming made explicit.

    Args:
        sample: Sample with the raking variables.
        margins: Targets, as for :func:`rake`.
        max_ratio: Upper cap as a multiple of the mean weight.
        min_ratio: Lower floor as a multiple of the mean weight.
        max_cycles: Maximum trim-then-rake cycles.
        tol: Relative margin tolerance for each rake.

    Returns:
        ``(result, cycles)``: the final :class:`RakeResult` and the number of trim cycles.
        ``result.converged`` is False if the caps prevented the margins from matching.
    """
    mean_w = float(sum(next(iter(margins.values())).values())) / len(sample)
    lo, hi = min_ratio * mean_w, max_ratio * mean_w
    result = rake(sample, margins, tol=tol)
    for cycle in range(1, max_cycles + 1):
        w = result.weights.to_numpy()
        if w.min() >= lo * (1 - 1e-9) and w.max() <= hi * (1 + 1e-9):
            return result, cycle - 1
        result = rake(sample, margins, base_weights=np.clip(w, lo, hi), tol=tol)

    w = result.weights.to_numpy()
    if w.min() >= lo * (1 - 1e-9) and w.max() <= hi * (1 + 1e-9):
        return result, max_cycles
    # Caps and margins conflict: keep the caps, report how far the margins are off.
    clipped = np.clip(w, lo, hi)
    codes_targets = [
        (
            pd.Categorical(sample[v].astype(str), categories=list(lv)).codes,
            np.array(list(lv.values()), dtype=float),
        )
        for v, lv in margins.items()
    ]
    err = _margin_error([c for c, _ in codes_targets], [t for _, t in codes_targets], clipped)
    final = RakeResult(
        weights=pd.Series(clipped, index=sample.index, name="weight"),
        iterations=result.iterations,
        converged=False,
        max_rel_error=err,
    )
    return final, max_cycles


def kish_design_effect(weights: np.ndarray | pd.Series) -> float:
    """Kish's design effect from unequal weighting: ``n * sum(w^2) / sum(w)^2``.

    1.0 means equal weights; 2.0 means the weighted sample is as precise as a simple random
    sample half its size.

    Example:
        >>> kish_design_effect(np.array([1.0, 1.0, 1.0, 1.0]))
        1.0
    """
    w = np.asarray(weights, dtype=float)
    return float(len(w) * np.sum(w**2) / np.sum(w) ** 2)


def effective_sample_size(weights: np.ndarray | pd.Series) -> float:
    """Kish's effective sample size: ``sum(w)^2 / sum(w^2)`` = ``n / design effect``.

    Example:
        >>> effective_sample_size(np.array([1.0, 1.0, 2.0, 4.0]))
        2.909090909090909
    """
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w) ** 2 / np.sum(w**2))


def margins_from_census(
    census: pd.DataFrame, variables: tuple[str, ...] = ("age_group", "gender", "region")
) -> dict[str, dict[str, float]]:
    """Turn the ``census_totals`` table into the ``margins`` mapping :func:`rake` expects."""
    out: dict[str, dict[str, float]] = {}
    for var in variables:
        rows = census[census["variable"] == var]
        if rows.empty:
            raise ValueError(f"census_totals has no rows for {var}")
        out[var] = dict(zip(rows["level"].astype(str), rows["count"].astype(float), strict=True))
    return out
