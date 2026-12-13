import numpy as np
import pandas as pd
import pytest

from audience.common.config import load_settings
from audience.impute.matrix import build, hide_extra, target_matrix
from audience.impute.methods import METHODS
from audience.impute.run import impute_mechanism, score

CFG = load_settings(env={}).impute
FAST = load_settings(
    env={
        "AUDIENCE__IMPUTE__MICE_IMPUTATIONS": "2",
        "AUDIENCE__IMPUTE__MICE_MAX_ITER": "2",
        "AUDIENCE__IMPUTE__LIGHTGBM_ESTIMATORS": "20",
    }
)


def _panel(n_people=40, n_days=28, seed=0):
    rng = np.random.default_rng(seed)
    members = pd.DataFrame(
        {
            "person_id": np.arange(n_people),
            "age": rng.integers(15, 86, n_people),
            "age_group": rng.choice(["15-24", "65+"], n_people),
            "gender": rng.choice(["male", "female"], n_people),
            "region": rng.choice(["south", "west"], n_people),
            "metro": rng.choice(["metro", "nonmetro"], n_people),
            "tv_minutes_day": rng.uniform(0, 300, n_people),
        }
    )
    dates = [str(d.date()) for d in pd.date_range("2024-01-01", periods=n_days)]
    heavy = members["age"].to_numpy() > 50  # older people watch show 1 a lot, every day
    rows = []
    for p in range(n_people):
        for d in dates:
            if heavy[p]:
                rows.append((p, 1, d, 60 + int(rng.integers(0, 5))))
            if rng.random() < 0.2:
                rows.append((p, 2, d, 30))
    complete = pd.DataFrame(rows, columns=["person_id", "show_id", "date", "minutes"])
    reporting = pd.MultiIndex.from_product(
        [members["person_id"], dates], names=["person_id", "date"]
    ).to_frame(index=False)
    reporting["reported"] = rng.random(len(reporting)) > 0.15
    observed = complete.merge(reporting[reporting["reported"]][["person_id", "date"]])
    return members, observed, reporting, [1, 2, 3]


def test_target_matrix_zero_vs_missing():
    members, viewing, reporting, shows = _panel()
    keys, y = target_matrix(viewing, reporting, shows)
    assert y.shape == (len(reporting), 3)
    rep = (
        reporting.set_index(["person_id", "date"])
        .loc[list(zip(keys["person_id"], keys["date"], strict=True)), "reported"]
        .to_numpy()
    )
    assert y[~rep].isna().all().all()  # unreported days are NaN
    assert y[rep].notna().all().all()  # reported days are filled (0 if not watched)
    assert (y[3].dropna() == 0).all()  # show nobody watched has a column of zeros


def test_hide_extra_only_hides_observed_rows():
    members, viewing, reporting, shows = _panel()
    pm = build(viewing, reporting, members, shows)
    masked, hidden = hide_extra(pm.targets, 0.3, np.random.default_rng(1))
    assert pm.targets[hidden].notna().all().all()
    assert masked[hidden].isna().all().all()
    assert 0.2 < hidden.mean() / pm.targets.notna().all(axis=1).mean() < 0.4


@pytest.mark.parametrize("name", sorted(METHODS))
def test_methods_fill_everything_non_negative(name):
    members, viewing, reporting, shows = _panel()
    pm = build(viewing, reporting, members, shows)
    filled = METHODS[name](pm.features, pm.targets, FAST.impute, np.random.default_rng(0))
    assert filled.notna().all().all()
    assert (filled.to_numpy() >= 0).all()
    observed = pm.targets.notna().all(axis=1)
    pd.testing.assert_frame_equal(filled[observed], pm.targets[observed])


@pytest.mark.parametrize("name", ["knn", "lightgbm"])
def test_smart_methods_beat_mean_when_habits_matter(name):
    members, viewing, reporting, shows = _panel(n_people=60)
    pm = build(viewing, reporting, members, shows)
    rng = np.random.default_rng(2)
    masked, hidden = hide_extra(pm.targets, 0.2, rng)
    from audience.impute.matrix import feature_matrix

    f = feature_matrix(pm.keys, masked, members)
    base = score(pm.targets[hidden], METHODS["mean"](f, masked, FAST.impute, rng)[hidden])
    smart = score(pm.targets[hidden], METHODS[name](f, masked, FAST.impute, rng)[hidden])
    assert smart["mae"] < base["mae"]


def test_score_values():
    t = pd.DataFrame({1: [0.0, 10.0]})
    p = pd.DataFrame({1: [2.0, 10.0]})
    s = score(t, p)
    assert s["mae"] == 1.0 and s["bias"] == 1.0 and s["watched_accuracy"] == 0.5


def test_impute_mechanism_output():
    members, viewing, reporting, shows = _panel()
    imputed, scores = impute_mechanism(
        viewing, reporting, members, shows, FAST, np.random.default_rng(0)
    )
    assert set(imputed) == set(FAST.impute.methods)
    assert {s["method"] for s in scores} == set(FAST.impute.methods)
    for df in imputed.values():
        obs = df[~df["imputed"]].merge(viewing, on=["person_id", "show_id", "date"])
        assert (obs["minutes_x"] == obs["minutes_y"]).all()  # observed values untouched
        unrep = reporting.loc[~reporting["reported"], ["person_id", "date"]]
        assert df[df["imputed"]].merge(unrep).shape[0] == df["imputed"].sum()
