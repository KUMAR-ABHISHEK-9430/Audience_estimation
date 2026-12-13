import numpy as np
import pandas as pd

from audience.estimate.digital import CELLS
from audience.evaluate.weighting import cell_frame, score


def _truth(values):
    est = cell_frame(np.asarray(values, dtype=float), [7], 1)
    return est.rename(columns={"estimate": "reach"})


def test_perfect_estimate_has_no_error():
    values = np.arange(len(CELLS), dtype=float)[None, :] + 1
    truth = _truth(values)
    metrics, by_group = score(cell_frame(values, [7], 1), truth)
    assert metrics["cell_bias"] == 0
    assert metrics["total_rel_rmse"] == 0
    assert np.allclose(by_group["rel_error"], 0)
    assert set(by_group["variable"]) == {"age_group", "gender", "region"}


def test_double_estimate_is_one_hundred_percent_high():
    values = np.ones((1, len(CELLS)))
    metrics, by_group = score(cell_frame(2 * values, [7], 1), _truth(values))
    assert metrics["cell_bias"] == 1
    assert np.isclose(metrics["total_rel_rmse"], 1.0)
    assert np.allclose(by_group["rel_error"], 1.0)


def test_cell_frame_layout():
    df = cell_frame(np.zeros((2 * 3, len(CELLS))), [5, 9], 3)
    assert len(df) == 2 * 3 * len(CELLS)
    assert df.groupby("show_id")["week"].nunique().tolist() == [3, 3]
    assert pd.api.types.is_integer_dtype(df["week"])
