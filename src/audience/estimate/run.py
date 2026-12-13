"""Estimate weekly reach per show and demographic cell three ways, with intervals.

``panel``
    Weighted panel reach (one estimate per missing-data mechanism and imputation method),
    with percentile bootstrap intervals that re-rake every resample. Unbiased in principle,
    but a 1% panel has only a few people per cell, so it is noisy.

``digital``
    Reach counted from the full digital feed after fusion and the device merge (one per
    fusion method and hard/soft assignment). Precise counts, but demographics are guessed,
    so it can be biased. Intervals cover only the counting noise of soft assignment.

``hybrid``
    The digital feed's total reach per show and week, split over cells with the panel's
    demographic mix for that show and week. It takes the scale from the feed and the
    demographics from the panel. Intervals come from the panel bootstrap. When no panel
    member watched a show that week, the digital soft mix is used instead.

Reads ``results/panel_viewing_imputed``, ``results/panel_weights``, ``results/digital_reach``
and ``curated/panel_members``, ``census_totals``, ``shows``. Writes ``results/reach_estimates``
(partitioned by ``estimator``). Never reads the truth.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from audience.common import checks
from audience.common.config import Settings
from audience.common.io import exists, join, read_table, write_table
from audience.common.logging import get_logger
from audience.common.metrics import publish
from audience.estimate import panel
from audience.estimate.digital import CELLS
from audience.weight.raking import margins_from_census
from audience.weight.run import RAKING_VARIABLES

log = get_logger(__name__)

KEYS = ["estimator", "mechanism", "imputation", "fusion", "assignment"]
COLUMNS = [*KEYS, "show_id", "week", "age_group", "gender", "region", "estimate", "lower", "upper"]


def long_table(
    values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    show_ids: list[int],
    n_weeks: int,
    **combo: str,
) -> pd.DataFrame:
    """Turn ``(n_shows * n_weeks, 48)`` arrays into the long ``reach_estimates`` layout."""
    n_sw = len(show_ids) * n_weeks
    sw = np.repeat(np.arange(n_sw), len(CELLS))
    cell = np.tile(np.arange(len(CELLS)), n_sw)
    cells = np.asarray(CELLS)
    out = pd.DataFrame(
        {
            **{k: combo.get(k, "none") for k in KEYS},
            "show_id": np.asarray(show_ids, dtype="int64")[sw // n_weeks],
            "week": (sw % n_weeks + 1).astype("int64"),
            "age_group": cells[cell, 0],
            "gender": cells[cell, 1],
            "region": cells[cell, 2],
            "estimate": values.ravel(),
            "lower": lower.ravel(),
            "upper": upper.ravel(),
        }
    )
    return out[COLUMNS]


def digital_arrays(digital: pd.DataFrame, show_ids: list[int], n_weeks: int):
    """Reshape ``digital_reach`` rows of one combo into ``(show-week, cell)`` arrays."""
    d = digital.sort_values(["show_id", "week", "age_group", "gender", "region"])
    order = pd.MultiIndex.from_tuples(
        [(s, w, *c) for s in show_ids for w in range(1, n_weeks + 1) for c in CELLS]
    )
    d = d.set_index(["show_id", "week", "age_group", "gender", "region"]).reindex(order)
    shape = (len(show_ids) * n_weeks, len(CELLS))
    return d["reach"].to_numpy().reshape(shape), d["variance"].to_numpy().reshape(shape)


def hybrid(total: np.ndarray, panel_reach: np.ndarray, fallback_mix: np.ndarray) -> np.ndarray:
    """Split digital totals over cells with the panel's mix (fallback when the panel is empty).

    Example:
        >>> hybrid(np.array([10.0, 4.0]), np.array([[1.0, 3.0], [0.0, 0.0]]),
        ...        np.array([[0.5, 0.5], [0.25, 0.75]]))
        array([[2.5, 7.5],
               [1. , 3. ]])
    """
    panel_total = panel_reach.sum(axis=1, keepdims=True)
    mix = np.where(panel_total > 0, panel_reach / np.where(panel_total > 0, panel_total, 1), 0)
    mix = np.where(panel_total > 0, mix, fallback_mix)
    return total[:, None] * mix


def run(settings: Settings) -> pd.DataFrame:
    """Compute every estimator combination and write ``results/reach_estimates``."""
    t0 = time.time()
    cur, res, g, e = (
        settings.paths.curated,
        settings.paths.results,
        settings.generate,
        settings.estimate,
    )
    for name in ["panel_weights", "panel_viewing_imputed", "digital_reach"]:
        if not exists(join(res, name)):
            step = {"panel_weights": "weight", "panel_viewing_imputed": "impute"}.get(name, "reach")
            raise FileNotFoundError(
                f"results/{name} is missing: run the '{step}' step first "
                "(order: weight, impute, features, fuse, reach, estimate)"
            )
    members = read_table(join(cur, "panel_members")).sort_values("person_id").reset_index(drop=True)
    census = read_table(join(cur, "census_totals"))
    show_ids = sorted(int(s) for s in read_table(join(cur, "shows"))["show_id"])
    weights = read_table(join(res, "panel_weights")).set_index("person_id")["weight"]
    imputed = read_table(join(res, "panel_viewing_imputed"))
    digital = read_table(join(res, "digital_reach"))
    n_weeks = g.n_weeks

    w = weights.reindex(members["person_id"]).to_numpy()
    checks.check_positive_finite(pd.DataFrame({"weight": w}), ["weight"], "panel weights")
    margins = margins_from_census(census, RAKING_VARIABLES)
    onehot = panel.cell_onehot(members)
    pids = members["person_id"].to_numpy()

    frames = []
    # Digital: one combo per fusion method and assignment.
    soft_mix = None
    total = None
    for (fusion, assignment), d in digital.groupby(["method", "assignment"], sort=True):
        values, variance = digital_arrays(d, show_ids, n_weeks)
        half = norm.ppf(0.5 + e.interval / 2) * np.sqrt(variance)
        frames.append(
            long_table(
                values,
                np.maximum(values - half, 0),
                values + half,
                show_ids,
                n_weeks,
                estimator="digital",
                fusion=fusion,
                assignment=assignment,
            )
        )
        if total is None:
            total = values.sum(axis=1)  # the same for every combo: merged persons who watched
        if fusion == "lightgbm" and assignment == "soft":
            t = values.sum(axis=1, keepdims=True)
            soft_mix = np.where(t > 0, values / np.where(t > 0, t, 1), 1.0 / len(CELLS))
    if soft_mix is None:
        soft_mix = np.full((len(show_ids) * n_weeks, len(CELLS)), 1.0 / len(CELLS))

    rng = np.random.default_rng(settings.seed)
    for (mech, method), v in imputed.groupby(["mechanism", "method"], sort=True):
        tm = time.time()
        watched = panel.watched_matrix(v, pids, show_ids, n_weeks, g.start_date)
        boot = panel.bootstrap(
            members,
            watched,
            onehot,
            w,
            margins,
            e.bootstrap_reps,
            rng,
            settings.weight.max_ratio,
            settings.weight.min_ratio,
        )
        lo, hi = panel.percentile_interval(boot.replicates, e.interval)
        frames.append(
            long_table(
                boot.point,
                lo,
                hi,
                show_ids,
                n_weeks,
                estimator="panel",
                mechanism=mech,
                imputation=method,
            )
        )

        hyb = hybrid(total, boot.point, soft_mix)
        reps = np.stack([hybrid(total, r, soft_mix) for r in boot.replicates])
        hlo, hhi = panel.percentile_interval(reps, e.interval)
        frames.append(
            long_table(
                hyb,
                hlo,
                hhi,
                show_ids,
                n_weeks,
                estimator="hybrid",
                mechanism=mech,
                imputation=method,
            )
        )
        log.info(
            "panel + hybrid %s/%s: %d replicates in %.1fs",
            mech,
            method,
            e.bootstrap_reps,
            time.time() - tm,
        )

    out = pd.concat(frames, ignore_index=True)
    null_rate = float(out[["estimate", "lower", "upper"]].isna().mean().max())
    checks.check_not_null(out, out.columns, "reach_estimates")
    bad = (out["lower"] > out["estimate"] + 1e-9) | (out["upper"] < out["estimate"] - 1e-9)
    if bad.mean() > 0.05:
        log.warning("%.1f%% of intervals do not contain their point estimate", 100 * bad.mean())
    write_table(out, join(res, "reach_estimates"), ["estimator"])
    publish(settings, "estimate", {"EstimateRows": len(out), "EstimateNullRate": null_rate})
    log.info(
        "reach_estimates: %d rows, %d combos in %.1fs",
        len(out),
        out[KEYS].drop_duplicates().shape[0],
        time.time() - t0,
    )
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Console entry point: ``audience-estimate --scale 0.01``."""
    from audience.common.cli import main_for

    return main_for(run, "audience-estimate", "Estimate reach per show, week and cell.", argv)
