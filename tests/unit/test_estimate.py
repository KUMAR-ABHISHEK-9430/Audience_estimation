import numpy as np
import pandas as pd
import pytest

from audience.estimate import panel
from audience.estimate.run import hybrid, long_table
from audience.weight.raking import margins_from_census


def _members(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "person_id": np.arange(n),
            "age_group": rng.choice(["15-24", "65+"], n),
            "gender": rng.choice(["male", "female"], n),
            "region": rng.choice(["south", "west"], n),
        }
    )


def test_reported_viewing_counts_fully_and_imputed_days_as_probabilities():
    v = pd.DataFrame(
        {
            "person_id": [1, 1, 2],
            "show_id": [5, 5, 5],
            "date": ["2024-01-01", "2024-01-03", "2024-01-02"],
            "minutes": [30.0, 0.5, 30.0],
            "imputed": [False, False, True],
        }
    )
    w = panel.watched_matrix(v, np.array([1, 2, 3]), [5], 1, "2024-01-01")
    assert w[0, 0] == 1.0  # a reported 30-minute day
    assert w[1, 0] == 1.0  # imputed 30 min = typical minutes -> probability 1
    assert w[2, 0] == 0.0  # no rows at all


def test_small_imputed_values_do_not_add_up_to_a_viewer():
    days = [f"2024-01-0{d}" for d in range(1, 8)]
    v = pd.DataFrame(
        {
            "person_id": [1] + [2] * 7,
            "show_id": 5,
            "date": ["2024-01-01", *days],
            "minutes": [40.0] + [0.4] * 7,
            "imputed": [False] + [True] * 7,
        }
    )
    w = panel.watched_matrix(v, np.array([2]), [5], 1, "2024-01-01")
    # seven days at 1% each: about a 7% chance, not "watched"
    assert 0.06 < w[0, 0] < 0.08


def test_bootstrap_brackets_the_point_estimate():
    members = _members()
    census = pd.DataFrame(
        {
            "variable": ["age_group"] * 2 + ["gender"] * 2 + ["region"] * 2,
            "level": ["15-24", "65+", "male", "female", "south", "west"],
            "count": [600, 400, 500, 500, 300, 700],
        }
    )
    margins = margins_from_census(census)
    rng = np.random.default_rng(1)
    watched = (rng.random((len(members), 4)) < 0.3).astype(float)
    onehot = np.zeros((len(members), 48))
    onehot[np.arange(len(members)), rng.integers(0, 48, len(members))] = 1
    w = np.full(len(members), 1000 / len(members))
    res = panel.bootstrap(members, watched, onehot, w, margins, 50, rng, 5.0, 0.2)
    lo, hi = panel.percentile_interval(res.replicates, 0.95)
    tot_lo, tot_hi = lo.sum(axis=1), hi.sum(axis=1)
    assert res.replicates.shape == (50, 4, 48)
    assert (tot_lo <= res.point.sum(axis=1) + 1e-6).all()
    assert (tot_hi >= res.point.sum(axis=1) - 1e-6).all()


def test_hybrid_keeps_digital_totals():
    total = np.array([100.0, 50.0])
    panel_reach = np.array([[3.0, 1.0], [0.0, 0.0]])
    out = hybrid(total, panel_reach, np.array([[0.5, 0.5], [0.2, 0.8]]))
    assert np.allclose(out.sum(axis=1), total)
    assert np.allclose(out[1], [10.0, 40.0])  # no panel viewers: digital mix


def test_long_table_layout():
    vals = np.arange(2 * 3 * 48, dtype=float).reshape(6, 48)
    t = long_table(vals, vals - 1, vals + 1, [10, 20], 3, estimator="panel", mechanism="mcar")
    assert len(t) == 2 * 3 * 48
    assert set(t["fusion"]) == {"none"}
    first = t.iloc[0]
    assert (first["show_id"], first["week"], first["age_group"], first["region"]) == (
        10,
        1,
        "15-24",
        "northeast",
    )
    assert t.loc[t["show_id"] == 20, "week"].max() == 3


def test_missing_input_names_the_step_to_run(tiny_settings):
    from audience.estimate.run import run

    with pytest.raises(FileNotFoundError, match="run the 'weight' step first"):
        run(tiny_settings)
