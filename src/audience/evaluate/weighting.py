"""How much weighting helps: panel reach before and after raking.

The panel over-recruits some groups (selection depends on age, region and TV habit), so an
unweighted panel gets the population mix wrong. The analyst does not know the selection
probabilities, so the design weights are equal (``base_weight = N / n``); raking then
calibrates the panel to the census on age group, gender and region. This module computes
panel point estimates both ways for every missing-data mechanism and imputation method and
scores each against the truth:

``unweighted``
    ``base_weight`` from ``results/panel_weights``: every panel person counts ``N / n``;
``raked``
    ``weight`` from ``results/panel_weights`` (the estimator used in ``reach_estimates``).

Reads ``results/panel_weights``, ``results/panel_viewing_imputed``, ``curated/panel_members``,
``shows`` and ``truth/truth_reach``. Writes ``results/weighting_effect``
(one row per mechanism, imputation and weighting) and ``results/weighting_by_group`` (the
same, broken down by one demographic variable at a time), each also as ``.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.common.config import Settings
from audience.common.io import join, read_table, write_csv, write_table
from audience.common.logging import get_logger
from audience.estimate import panel
from audience.estimate.digital import CELLS
from audience.evaluate.truth import read_truth

log = get_logger(__name__)

WEIGHTINGS = ["unweighted", "raked"]
GROUP_VARIABLES = ["age_group", "gender", "region"]


def weight_sets(members: pd.DataFrame, weights: pd.DataFrame) -> dict[str, np.ndarray]:
    """The weight vectors for each weighting, aligned with ``members`` row order.

    Example:
        >>> m = pd.DataFrame({"person_id": [1, 2]})
        >>> w = pd.DataFrame({"person_id": [2, 1], "base_weight": [50.0, 50.0],
        ...                   "weight": [60.0, 40.0]})
        >>> {k: v.tolist() for k, v in weight_sets(m, w).items()}
        {'unweighted': [50.0, 50.0], 'raked': [40.0, 60.0]}
    """
    w = weights.set_index("person_id").reindex(members["person_id"])
    if w[["base_weight", "weight"]].isna().any().any():
        raise ValueError("some panel members have no weight in results/panel_weights")
    return {
        "unweighted": w["base_weight"].to_numpy(dtype=float),
        "raked": w["weight"].to_numpy(dtype=float),
    }


def cell_frame(values: np.ndarray, show_ids: list[int], n_weeks: int) -> pd.DataFrame:
    """Turn a ``(n_shows * n_weeks, 48)`` array into ``show_id, week, cell..., estimate`` rows."""
    n_sw = len(show_ids) * n_weeks
    sw = np.repeat(np.arange(n_sw), len(CELLS))
    cells = np.asarray(CELLS)[np.tile(np.arange(len(CELLS)), n_sw)]
    return pd.DataFrame(
        {
            "show_id": np.asarray(show_ids, dtype="int64")[sw // n_weeks],
            "week": (sw % n_weeks + 1).astype("int64"),
            "age_group": cells[:, 0],
            "gender": cells[:, 1],
            "region": cells[:, 2],
            "estimate": values.ravel(),
        }
    )


def score(est: pd.DataFrame, truth: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Cell- and total-level error of one set of estimates, plus the error by group.

    Returns:
        ``(metrics, by_group)``: a dict with ``cell_bias``, ``cell_rel_rmse``, ``total_bias``,
        ``total_rel_rmse``; and one row per demographic variable and level with the
        estimated and true reach summed over shows and weeks and their relative error.
    """
    keys = ["show_id", "week", "age_group", "gender", "region"]
    df = est.merge(truth[[*keys, "reach"]], on=keys, how="left", validate="one_to_one")
    df["reach"] = df["reach"].fillna(0).astype(float)
    err = df["estimate"] - df["reach"]
    tot = df.groupby(["show_id", "week"])[["estimate", "reach"]].sum()
    terr = tot["estimate"] - tot["reach"]
    metrics = {
        "cell_bias": float(err.mean()),
        "cell_rel_rmse": float(np.sqrt((err**2).mean()) / df["reach"].mean()),
        "total_bias": float(terr.mean()),
        "total_rel_rmse": float(np.sqrt((terr**2).mean()) / tot["reach"].mean()),
    }
    parts = []
    for var in GROUP_VARIABLES:
        g = df.groupby(var)[["estimate", "reach"]].sum().reset_index()
        parts.append(g.rename(columns={var: "level"}).assign(variable=var))
    by_group = pd.concat(parts, ignore_index=True).rename(columns={"reach": "true_reach"})
    by_group["rel_error"] = by_group["estimate"] / by_group["true_reach"] - 1
    return metrics, by_group[["variable", "level", "estimate", "true_reach", "rel_error"]]


def run(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score both weightings for every mechanism and imputation; write both tables."""
    cur, res, g = settings.paths.curated, settings.paths.results, settings.generate
    members = read_table(join(cur, "panel_members")).sort_values("person_id").reset_index(drop=True)
    show_ids = sorted(int(s) for s in read_table(join(cur, "shows"))["show_id"])
    weights = read_table(join(res, "panel_weights"))
    imputed = read_table(join(res, "panel_viewing_imputed"))
    truth = read_truth(settings, "truth_reach")

    sets = weight_sets(members, weights)
    onehot = panel.cell_onehot(members)
    pids = members["person_id"].to_numpy()

    rows, groups = [], []
    for (mech, method), v in imputed.groupby(["mechanism", "method"], sort=True):
        watched = panel.watched_matrix(v, pids, show_ids, g.n_weeks, g.start_date)
        for name in WEIGHTINGS:
            est = cell_frame(panel.reach(watched, sets[name], onehot), show_ids, g.n_weeks)
            metrics, by_group = score(est, truth)
            combo = {"mechanism": mech, "imputation": method, "weighting": name}
            rows.append({**combo, **metrics})
            groups.append(by_group.assign(**combo))

    effect = pd.DataFrame(rows)
    by_group = pd.concat(groups, ignore_index=True)[
        ["mechanism", "imputation", "weighting", "variable", "level", "estimate", "true_reach"]
        + ["rel_error"]
    ]
    write_table(effect, join(res, "weighting_effect"))
    write_csv(effect, join(res, "weighting_effect.csv"))
    write_table(by_group, join(res, "weighting_by_group"))
    write_csv(by_group, join(res, "weighting_by_group.csv"))
    summary = effect.groupby("weighting", sort=False)[["cell_rel_rmse", "total_rel_rmse"]].mean()
    log.info("weighting effect, mean over mechanisms and imputations:\n%s", summary.round(3))
    return effect, by_group
