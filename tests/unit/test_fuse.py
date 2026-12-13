import numpy as np
import pandas as pd

from audience.fuse import merge, model
from audience.generate.schema import DEVICE_TYPES


def test_merge_joins_devices_on_a_shared_home_and_ignores_public_ips():
    edges = pd.DataFrame(
        {
            # devices 1 and 2 share home IP 100; devices 3-12 all use public IP 999
            "device_id": [1, 2, *range(3, 13), 1],
            "ip_hash": [100, 100, *[999] * 10, 999],
            "sessions": [10, 10, *[5] * 10, 1],
        }
    )
    kept = merge.link_edges(edges, min_sessions=3, min_share=0.2, max_devices_per_ip=8)
    assert set(kept["ip_hash"]) == {100}
    persons = merge.merge_devices(np.arange(1, 13), kept)
    groups = persons.set_index("device_id")["merged_person_id"]
    assert groups[1] == groups[2] == 1
    assert groups[3:].is_unique


def test_folds_keep_each_person_in_one_fold():
    y = pd.Series(["a", "b"] * 30)
    groups = pd.Series(np.repeat(np.arange(20), 3))
    for train, test in model.folds(y, groups, 5, seed=0):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])


def _toy_features(n=300, seed=0):
    rng = np.random.default_rng(seed)
    young = rng.random(n) < 0.5
    df = pd.DataFrame(
        {
            "device_id": np.arange(1, n + 1),
            "device_type": rng.choice(DEVICE_TYPES, n),
            "n_sessions": rng.integers(1, 50, n),
            "total_minutes": rng.random(n) * 1000,
            "active_days": rng.integers(1, 20, n),
            "n_ips": rng.integers(1, 5, n),
            "mean_session_minutes": rng.random(n) * 60,
            "show_001": np.where(young, 0.8, 0.1) + rng.random(n) * 0.1,
            "show_002": np.where(young, 0.1, 0.8) + rng.random(n) * 0.1,
        }
    )
    return df, np.where(young, "15-24", "65+")


def test_both_methods_learn_a_clear_signal():
    feats, age = _toy_features()
    x = model.design_matrix(feats)
    y = pd.Series(age, index=x.index)
    groups = pd.Series(np.arange(len(y)) // 2, index=x.index)
    splits = model.folds(y, groups, 3, seed=0)
    proj = model.fit_projection(x, 0.9, 5, seed=0)
    assert 1 <= proj.n_components <= 5
    z = proj.transform(x)
    assert model.nn_cv_accuracy(z, y, splits, k=5) > 0.9
    grid = {"num_leaves": [3], "n_estimators": [20], "min_child_samples": [5]}
    tuned = model.tune_lightgbm(x, y, splits, grid, seed=0)
    assert tuned.cv_accuracy > 0.9
    p = model.lightgbm_proba(tuned.model, x, ["15-24", "25-34", "65+"])
    assert np.allclose(p.sum(axis=1), 1) and (p[:, 1] == 0).all()
    imp = model.shap_importance(tuned.model, x)
    assert imp.index[0] in {"show_001", "show_002"}
