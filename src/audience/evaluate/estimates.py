"""Score every reach estimator and every forecast model against the truth.

Reads ``results/reach_estimates``, ``results/forecast_backtest`` and ``truth/truth_reach``.

Estimates are scored at two levels:

* **cell**: one show, week and demographic cell (what a buyer targeting "women 25-34 in
  the South" sees). ``bias`` is the mean error, ``rmse`` the root mean squared error,
  ``rel_rmse`` RMSE divided by the mean true reach, ``coverage`` the share of cells whose
  interval contains the truth (should be close to the nominal 95%), ``width`` the mean
  interval width relative to the mean true reach.
* **total**: one show and week, summed over cells (what a network's headline number is).

Writes ``results/estimate_evaluation`` (+ ``.csv``), ``results/forecast_evaluation.csv``,
and ``reports/ablation.csv`` (the estimator table, best first).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.common.config import Settings
from audience.common.io import join, read_table, write_csv, write_table
from audience.common.logging import get_logger
from audience.evaluate.truth import read_truth
from audience.forecast.run import scores as forecast_scores

log = get_logger(__name__)

COMBO = ["estimator", "mechanism", "imputation", "fusion", "assignment"]
CELL = ["show_id", "week", "age_group", "gender", "region"]


def combo_name(row: pd.Series) -> str:
    """Short readable label for one estimator combination.

    Example:
        >>> combo_name(pd.Series({"estimator": "panel", "mechanism": "mnar",
        ...     "imputation": "knn", "fusion": "none", "assignment": "none"}))
        'panel / mnar / knn'
    """
    parts = [row["estimator"]] + [
        str(row[k]) for k in ["mechanism", "imputation", "fusion", "assignment"] if row[k] != "none"
    ]
    return " / ".join(parts)


def score_estimates(estimates: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Bias, RMSE, coverage and interval width per estimator combination."""
    df = estimates.merge(truth[[*CELL, "reach"]], on=CELL, how="left", validate="many_to_one")
    if df["reach"].isna().any():
        raise ValueError("some estimate rows have no matching truth_reach row")
    rows = []
    for key, g in df.groupby(COMBO, sort=False):
        err = g["estimate"] - g["reach"]
        mean_true = g["reach"].mean()
        tot = g.groupby(["show_id", "week"])[["estimate", "reach"]].sum()
        terr = tot["estimate"] - tot["reach"]
        rows.append(
            {
                **dict(zip(COMBO, key, strict=True)),
                "cell_bias": float(err.mean()),
                "cell_rmse": float(np.sqrt((err**2).mean())),
                "cell_rel_rmse": float(np.sqrt((err**2).mean()) / mean_true),
                "coverage": float(((g["lower"] <= g["reach"]) & (g["reach"] <= g["upper"])).mean()),
                "rel_width": float((g["upper"] - g["lower"]).mean() / mean_true),
                "total_bias": float(terr.mean()),
                "total_rel_rmse": float(np.sqrt((terr**2).mean()) / tot["reach"].mean()),
                "n_cells": len(g),
            }
        )
    out = pd.DataFrame(rows).sort_values("cell_rmse").reset_index(drop=True)
    out.insert(0, "combo", out.apply(combo_name, axis=1))
    return out


def score_forecasts(backtest: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Forecast error per model against the true total reach and against the series."""
    totals = truth.groupby(["show_id", "week"])["reach"].sum().rename("true_reach").reset_index()
    bt = backtest.merge(totals, left_on=["show_id", "target_week"], right_on=["show_id", "week"])
    vs_truth = forecast_scores(bt, "true_reach").add_suffix("_vs_truth")
    vs_series = forecast_scores(bt, "series_value").add_suffix("_vs_series")
    out = vs_truth.rename(columns={"model_vs_truth": "model", "n_vs_truth": "n"})
    return out.merge(
        vs_series.drop(columns=["n_vs_series"]).rename(columns={"model_vs_series": "model"}),
        on="model",
    )


def run(settings: Settings) -> pd.DataFrame:
    """Score estimates and forecasts; write the tables listed in the module docstring."""
    res, rep = settings.paths.results, settings.paths.reports
    truth = read_truth(settings, "truth_reach")
    estimates = read_table(join(res, "reach_estimates"))
    table = score_estimates(estimates, truth)
    write_table(table, join(res, "estimate_evaluation"))
    write_csv(table, join(res, "estimate_evaluation.csv"))
    write_csv(table, join(rep, "ablation.csv"))
    log.info(
        "estimators, best cell RMSE first:\n%s",
        table[["combo", "cell_rmse", "coverage", "total_rel_rmse"]].round(3).to_string(),
    )

    fc = None
    try:
        backtest = read_table(join(res, "forecast_backtest"))
    except (FileNotFoundError, OSError):
        log.warning("results/forecast_backtest not found: forecasts not scored")
    else:
        fc = score_forecasts(backtest, truth)
        write_csv(fc, join(res, "forecast_evaluation.csv"))
        log.info("forecasts:\n%s", fc.round(3).to_string(index=False))

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        log.warning("matplotlib not installed (pip install -e '.[reports]'): figures skipped")
    else:
        from audience.evaluate.report import write_figures

        write_figures(settings, table, estimates, truth, fc, backtest if fc is not None else None)
    return table
