import numpy as np
import pandas as pd

from audience.common.config import load_settings
from audience.forecast.run import forecast_week, lag_features, reach_series


def _series(n_weeks=26, n_shows=4, seed=0):
    rng = np.random.default_rng(seed)
    weeks = np.arange(1, n_weeks + 1)
    data = {
        s: 1000 + 10 * s * weeks + 200 * np.sin(2 * np.pi * weeks / 13) + rng.normal(0, 20, n_weeks)
        for s in range(1, n_shows + 1)
    }
    return pd.DataFrame(data, index=pd.Index(weeks, name="week"))


def test_lag_features_use_only_the_past():
    s = _series()
    f = lag_features(s, season=13)
    row = f[(f["show_id"] == 2) & (f["target_week"] == 20)].iloc[0]
    assert row["lag_1"] == s.loc[19, 2]
    assert row["season_lag"] == s.loc[7, 2]
    assert row["y"] == s.loc[20, 2]


def test_forecast_never_trains_on_the_target_week_or_later():
    s = _series()
    f = lag_features(s, season=13)
    poisoned = f.copy()
    poisoned.loc[poisoned["target_week"] >= 20, "y"] = 1e9  # the future is garbage
    cfg = load_settings().forecast
    _, clean = forecast_week(f, 20, cfg, seed=0)
    _, dirty = forecast_week(poisoned, 20, cfg, seed=0)
    assert np.allclose(clean["lightgbm"], dirty["lightgbm"])


def test_lightgbm_beats_seasonal_naive_on_a_trending_series():
    s = _series()
    f = lag_features(s, season=13)
    cfg = load_settings().forecast
    err = {"lightgbm": [], "seasonal_naive": []}
    for week in range(18, 27):
        test, preds = forecast_week(f, week, cfg, seed=0)
        for m in err:
            err[m].append(np.abs(preds[m] - test["y"].to_numpy()).mean())
    assert np.mean(err["lightgbm"]) < np.mean(err["seasonal_naive"])


def test_reach_series_selects_one_combination():
    est = pd.DataFrame(
        {
            "estimator": ["hybrid", "hybrid", "panel"],
            "mechanism": "mcar",
            "imputation": "lightgbm",
            "fusion": "none",
            "assignment": "none",
            "show_id": [1, 1, 1],
            "week": [1, 1, 1],
            "estimate": [2.0, 3.0, 100.0],
        }
    )
    s = reach_series(est, load_settings().forecast)
    assert s.loc[1, 1] == 5.0
