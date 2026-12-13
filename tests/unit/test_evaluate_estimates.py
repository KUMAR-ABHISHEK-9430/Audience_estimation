import pandas as pd
import pytest

from audience.evaluate.estimates import score_estimates, score_forecasts

CELL = {"age_group": "15-24", "gender": "male", "region": "west"}


def test_score_estimates_bias_rmse_and_coverage():
    truth = pd.DataFrame({"show_id": 1, "week": [1, 2], **CELL, "reach": [10.0, 20.0]})
    est = pd.DataFrame(
        {
            "estimator": "panel",
            "mechanism": "mcar",
            "imputation": "knn",
            "fusion": "none",
            "assignment": "none",
            "show_id": 1,
            "week": [1, 2],
            **CELL,
            "estimate": [12.0, 18.0],
            "lower": [11.0, 15.0],
            "upper": [13.0, 25.0],
        }
    )
    t = score_estimates(est, truth).iloc[0]
    assert t["combo"] == "panel / mcar / knn"
    assert t["cell_bias"] == 0.0
    assert t["cell_rmse"] == pytest.approx(2.0)
    assert t["coverage"] == 0.5  # 10 is outside [11, 13]


def test_score_forecasts_against_truth_totals():
    truth = pd.DataFrame(
        {"show_id": 1, "week": [5, 5], "age_group": ["a", "b"], "reach": [3.0, 7.0]}
    )
    bt = pd.DataFrame(
        {
            "model": "naive",
            "show_id": 1,
            "origin_week": 4,
            "target_week": 5,
            "forecast": [12.0],
            "series_value": [11.0],
        }
    )
    s = score_forecasts(bt, truth).iloc[0]
    assert s["mae_vs_truth"] == 2.0 and s["mae_vs_series"] == 1.0
