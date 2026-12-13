"""Forecast next week's reach per show, and backtest the forecasts honestly.

The series is one estimator combination from ``results/reach_estimates`` (chosen in the
``forecast`` config section), summed over cells to total weekly reach per show.

Models
    ``naive``: next week = this week.
    ``seasonal_naive``: next week = the same week one season (13 weeks) earlier.
    ``lightgbm``: a gradient-boosted model on lag features (last 4 weeks, the value one
    season back, a 4-week mean, the trend over 4 weeks, the position in the season) plus the
    show as a category, trained on all shows at once.

Backtest
    Time-based, expanding window, never random: for each origin week ``t`` from
    ``first_origin_week`` to the last week minus one, models see only weeks ``<= t`` and
    forecast week ``t + 1``. A random split would let the model learn from the future.

Writes ``results/forecast_backtest`` (every backtest forecast next to the series value),
``results/forecast_next_week`` (the forecast for the week after the data ends) and
``results/forecast_scores.csv`` (error against the series itself). Error against the true
reach is computed by ``audience.evaluate``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from audience.common.config import ForecastConfig, Settings
from audience.common.io import join, read_table, write_csv, write_table
from audience.common.logging import get_logger
from audience.common.metrics import publish

log = get_logger(__name__)

LAGS = [1, 2, 3, 4]
MODELS = ["naive", "seasonal_naive", "lightgbm"]


def reach_series(estimates: pd.DataFrame, cfg: ForecastConfig) -> pd.DataFrame:
    """Total weekly reach per show for the configured estimator combination.

    Returns:
        A ``(week x show)`` table of reach.
    """
    sel = estimates
    for key in ["estimator", "mechanism", "imputation", "fusion", "assignment"]:
        sel = sel[sel[key] == getattr(cfg, key)]
    if sel.empty:
        raise ValueError(f"no reach_estimates rows for the forecast combination {cfg}")
    return sel.groupby(["week", "show_id"])["estimate"].sum().unstack("show_id").sort_index()


def lag_features(series: pd.DataFrame, season: int) -> pd.DataFrame:
    """One row per (show, target week) with lag features known one week before.

    Example:
        >>> s = pd.DataFrame({7: np.arange(1.0, 7.0)}, index=range(1, 7))
        >>> f = lag_features(s, season=3)
        >>> f.loc[f["target_week"] == 6, ["lag_1", "lag_2", "season_lag", "y"]].values.tolist()
        [[5.0, 4.0, 3.0, 6.0]]
    """
    named = series.rename_axis(index="week", columns="show_id")
    long = named.stack().rename("y").reset_index()  # week, show_id, y
    long = long.sort_values(["show_id", "week"])
    g = long.groupby("show_id")["y"]
    out = pd.DataFrame(
        {
            "show_id": long["show_id"],
            "target_week": long["week"],
            "y": long["y"],
        }
    )
    for k in LAGS:
        out[f"lag_{k}"] = g.shift(k)
    out["season_lag"] = g.shift(season)
    out["mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    out["trend_4"] = out["lag_1"] - out["lag_4"]
    out["season_pos"] = (out["target_week"] - 1) % season
    return out.dropna().reset_index(drop=True)


def _lightgbm(train: pd.DataFrame, test: pd.DataFrame, n_estimators: int, seed: int) -> np.ndarray:
    from lightgbm import LGBMRegressor

    cols = [c for c in train.columns if c not in ("y", "target_week")]
    x_tr, x_te = train[cols].copy(), test[cols].copy()
    cats = sorted(set(train["show_id"]) | set(test["show_id"]))
    for x in (x_tr, x_te):
        x["show_id"] = pd.Categorical(x["show_id"], categories=cats)
    model = LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
        random_state=seed,
        verbose=-1,
        n_jobs=1,
    )
    model.fit(x_tr, train["y"])
    return np.maximum(model.predict(x_te), 0.0)


def forecast_week(feats: pd.DataFrame, target_week: int, cfg: ForecastConfig, seed: int):
    """Forecast every show for ``target_week`` using only rows with earlier target weeks."""
    test = feats[feats["target_week"] == target_week]
    train = feats[feats["target_week"] < target_week]
    out = {
        "naive": test["lag_1"].to_numpy(),
        "seasonal_naive": test["season_lag"].to_numpy(),
    }
    if len(train) >= 20:
        out["lightgbm"] = _lightgbm(train, test, cfg.lightgbm_estimators, seed)
    else:  # too little history: fall back to the seasonal value
        out["lightgbm"] = test["season_lag"].to_numpy()
    return test, out


def scores(backtest: pd.DataFrame, actual_col: str) -> pd.DataFrame:
    """MAE, RMSE and MAPE per model against ``actual_col``."""
    rows = []
    for model, g in backtest.groupby("model", sort=False):
        err = g["forecast"] - g[actual_col]
        nz = g[actual_col] > 0
        rows.append(
            {
                "model": model,
                "mae": float(err.abs().mean()),
                "rmse": float(np.sqrt((err**2).mean())),
                "mape": float((err[nz].abs() / g.loc[nz, actual_col]).mean()),
                "n": len(g),
            }
        )
    return pd.DataFrame(rows)


def run(settings: Settings) -> pd.DataFrame:
    """Backtest the models, forecast the next week, write the outputs."""
    t0 = time.time()
    res, cfg = settings.paths.results, settings.forecast
    estimates = read_table(join(res, "reach_estimates"))
    series = reach_series(estimates, cfg)
    last = int(series.index.max())

    # Add an empty row for the week after the data, so its lag features are built too.
    future = pd.DataFrame(np.nan, index=[last + 1], columns=series.columns)
    feats_all = lag_features(pd.concat([series, future]).fillna(-1.0), cfg.season_weeks)
    feats_all.loc[feats_all["target_week"] == last + 1, "y"] = np.nan
    feats = feats_all[feats_all["target_week"] <= last]

    parts = []
    for origin in range(cfg.first_origin_week, last):
        test, preds = forecast_week(feats, origin + 1, cfg, settings.seed)
        for model in MODELS:
            parts.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "show_id": test["show_id"].astype("int64").to_numpy(),
                        "origin_week": origin,
                        "target_week": origin + 1,
                        "forecast": preds[model],
                        "series_value": test["y"].to_numpy(),
                    }
                )
            )
    backtest = pd.concat(parts, ignore_index=True)

    nxt = feats_all[feats_all["target_week"] == last + 1]
    train = feats_all[feats_all["target_week"] <= last]
    _, preds = forecast_week(pd.concat([train, nxt]), last + 1, cfg, settings.seed)
    next_week = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": m,
                    "show_id": nxt["show_id"].astype("int64").to_numpy(),
                    "week": last + 1,
                    "forecast": preds[m],
                }
            )
            for m in MODELS
        ],
        ignore_index=True,
    )

    sc = scores(backtest, "series_value")
    write_table(backtest, join(res, "forecast_backtest"))
    write_table(next_week, join(res, "forecast_next_week"))
    write_csv(sc, join(res, "forecast_scores.csv"))
    publish(settings, "forecast", {"ForecastRows": len(backtest)})
    log.info(
        "forecast backtest (%d origins) in %.1fs:\n%s",
        last - cfg.first_origin_week,
        time.time() - t0,
        sc.round(2).to_string(index=False),
    )
    return sc


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Console entry point: ``audience-forecast --scale 0.01``."""
    from audience.common.cli import main_for

    return main_for(
        run, "audience-forecast", "Backtest reach forecasts and forecast next week.", argv
    )
