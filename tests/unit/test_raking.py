import numpy as np
import pandas as pd
import pytest

from audience.weight.raking import (
    effective_sample_size,
    kish_design_effect,
    margins_from_census,
    rake,
    trim_and_rake,
)
from audience.weight.run import weight_panel


def test_known_2x2_example_converges_to_independence():
    # One respondent per cell of a 2x2 table, equal starting weights. Row targets (30, 70),
    # column targets (40, 60). IPF from a uniform seed converges to row * col / total:
    # [[12, 18], [28, 42]] (Deming and Stephan, 1940).
    s = pd.DataFrame({"row": ["a", "a", "b", "b"], "col": ["x", "y", "x", "y"]})
    res = rake(s, {"row": {"a": 30, "b": 70}, "col": {"x": 40, "y": 60}})
    assert res.converged
    np.testing.assert_allclose(res.weights.to_numpy(), [12, 18, 28, 42], rtol=1e-8)


def test_one_variable_equals_post_stratification():
    s = pd.DataFrame({"g": ["m", "m", "f", "f", "f"]})
    res = rake(s, {"g": {"m": 40, "f": 60}})
    assert res.iterations == 1
    np.testing.assert_allclose(res.weights, [20, 20, 20, 20, 20])


def test_margins_match_on_random_sample():
    rng = np.random.default_rng(0)
    s = pd.DataFrame({"a": rng.choice(list("xyz"), 500), "b": rng.choice(list("pq"), 500)})
    m = {"a": {"x": 100.0, "y": 300.0, "z": 600.0}, "b": {"p": 450.0, "q": 550.0}}
    res = rake(s, m, base_weights=rng.uniform(0.5, 2, 500))
    assert res.converged
    for var, levels in m.items():
        got = res.weights.groupby(s[var]).sum()
        for level, target in levels.items():
            assert got[level] == pytest.approx(target, rel=1e-7)


def test_raking_removes_bias():
    # Sample over-represents group "old"; raking to the true shares fixes the weighted mean.
    rng = np.random.default_rng(1)
    pop = pd.DataFrame({"age": rng.choice(["young", "old"], 100_000, p=[0.6, 0.4])})
    pop["y"] = np.where(pop["age"] == "old", 10.0, 2.0) + rng.normal(0, 1, len(pop))
    p_sel = np.where(pop["age"] == "old", 0.02, 0.005)
    sample = pop[rng.random(len(pop)) < p_sel].reset_index(drop=True)
    counts = pop["age"].value_counts().to_dict()
    w = rake(sample, {"age": counts}).weights
    assert abs(np.average(sample["y"], weights=w) - pop["y"].mean()) < 0.1
    assert abs(sample["y"].mean() - pop["y"].mean()) > 1.0  # unweighted is clearly biased


def test_errors_are_loud():
    s = pd.DataFrame({"g": ["m", "f"]})
    with pytest.raises(ValueError, match="no target"):
        rake(s, {"g": {"m": 1.0}})
    with pytest.raises(ValueError, match="no sample rows"):
        rake(s, {"g": {"m": 1.0, "f": 1.0, "x": 1.0}})
    with pytest.raises(ValueError, match="grand totals"):
        rake(pd.DataFrame({"g": ["m"], "h": ["a"]}), {"g": {"m": 1.0}, "h": {"a": 2.0}})
    with pytest.raises(ValueError, match="positive"):
        rake(s, {"g": {"m": 1.0, "f": 1.0}}, base_weights=[1.0, 0.0])


def test_trimming_caps_weights_and_keeps_margins_close():
    rng = np.random.default_rng(2)
    s = pd.DataFrame({"g": ["rare"] * 3 + ["common"] * 197, "h": rng.choice(list("ab"), 200)})
    m = {"g": {"rare": 300.0, "common": 700.0}, "h": {"a": 500.0, "b": 500.0}}
    untrimmed = rake(s, m).weights
    assert untrimmed.max() / untrimmed.mean() > 10
    res, cycles = trim_and_rake(s, m, max_ratio=5.0)
    assert cycles >= 1
    assert res.weights.max() <= 5.0 * 1000 / 200 + 1e-6  # cap holds
    # 3 people cannot carry 300 of 1000 under a 5x cap, so margins are reported as off
    assert not res.converged and res.max_rel_error > 0.1


def test_trimming_is_a_no_op_when_weights_are_moderate():
    rng = np.random.default_rng(4)
    s = pd.DataFrame({"g": rng.choice(list("ab"), 300), "h": rng.choice(list("xy"), 300)})
    m = {"g": {"a": 400.0, "b": 600.0}, "h": {"x": 500.0, "y": 500.0}}
    res, cycles = trim_and_rake(s, m)
    assert cycles == 0 and res.converged


def test_design_effect_and_ess():
    w = np.array([1.0, 1.0, 2.0, 4.0])
    assert kish_design_effect(w) == pytest.approx(4 * 22 / 64)
    assert effective_sample_size(w) == pytest.approx(len(w) / kish_design_effect(w))
    assert kish_design_effect(np.ones(10)) == pytest.approx(1.0)


def test_weight_panel_end_to_end():
    census = pd.DataFrame(
        {
            "variable": ["total", "age_group", "age_group", "gender", "gender", "region", "region"],
            "level": ["all", "15-24", "65+", "male", "female", "south", "west"],
            "count": [1000, 600, 400, 480, 520, 700, 300],
        }
    )
    rng = np.random.default_rng(3)
    members = pd.DataFrame(
        {
            "person_id": np.arange(60),
            "age_group": rng.choice(["15-24", "65+"], 60, p=[0.35, 0.65]),
            "gender": rng.choice(["male", "female"], 60),
            "region": rng.choice(["south", "west"], 60),
        }
    )
    weights, summary = weight_panel(members, census)
    assert summary["converged"]
    assert summary["design_effect"] >= 1.0
    assert summary["effective_sample_size"] <= 60
    by_age = weights.merge(members, on="person_id").groupby("age_group")["weight"].sum()
    assert by_age["15-24"] == pytest.approx(600, rel=0.02)
    assert margins_from_census(census)["region"] == {"south": 700.0, "west": 300.0}
