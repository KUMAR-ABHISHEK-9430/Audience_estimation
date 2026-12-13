import numpy as np
import pandas as pd

from audience.generate.census import census_totals
from audience.generate.panel import (
    draw_panel,
    make_missing_days,
    observed_panel_viewing,
    selection_probabilities,
)
from audience.generate.population import generate_population


def test_selection_probs_sum_and_bias(atus):
    pop = generate_population(atus, 10000, np.random.default_rng(1))
    p = selection_probabilities(pop, 500)
    assert abs(p.sum() - 500) < 1e-6
    assert (p > 0).all() and (p <= 1).all()
    old = pop["age"] >= 65
    assert p[old].mean() > p[~old].mean()


def test_panel_is_biased_toward_old_and_metro(atus):
    pop = generate_population(atus, 20000, np.random.default_rng(1))
    members, selection = draw_panel(pop, 2000, np.random.default_rng(2))
    assert "selection_prob" not in members.columns
    assert members["age"].mean() > pop["age"].mean() + 3
    assert (members["metro"] == "metro").mean() > (pop["metro"] == "metro").mean()
    assert selection["person_id"].tolist() == members["person_id"].tolist()


def _panel_fixture(n_people=300, days=28, seed=0):
    rng = np.random.default_rng(seed)
    members = pd.DataFrame(
        {"person_id": np.arange(n_people), "age": rng.integers(15, 86, n_people)}
    )
    dates = [str(d.date()) for d in pd.date_range("2024-01-01", periods=days)]
    rows = [
        (p, s, d, int(rng.integers(1, 300)))
        for p in range(n_people)
        for d in dates
        for s in (1, 2)
        if rng.random() < 0.5
    ]
    complete = pd.DataFrame(rows, columns=["person_id", "show_id", "date", "minutes"])
    return members, complete, dates


def test_missing_mechanisms_rates_and_direction():
    members, complete, dates = _panel_fixture()
    rates = {"mcar": 0.1, "mar": 0.1, "mnar": 0.1}
    rep = make_missing_days(members, complete, dates, rates, np.random.default_rng(1))
    assert len(rep) == 3 * len(members) * len(dates)
    drop = 1 - rep.groupby("mechanism")["reported"].mean()
    assert drop.between(0.07, 0.13).all()

    rep = rep.merge(members, on="person_id")
    mar = rep[rep["mechanism"] == "mar"]
    assert (1 - mar.loc[mar["age"] < 30, "reported"].mean()) > (
        1 - mar.loc[mar["age"] >= 60, "reported"].mean()
    )
    daily = complete.groupby(["person_id", "date"], as_index=False)["minutes"].sum()
    mnar = rep[rep["mechanism"] == "mnar"].merge(daily, on=["person_id", "date"], how="left")
    mnar["minutes"] = mnar["minutes"].fillna(0)
    heavy = mnar["minutes"] > mnar["minutes"].median()
    assert (1 - mnar.loc[heavy, "reported"].mean()) > (1 - mnar.loc[~heavy, "reported"].mean())


def test_observed_drops_rows_on_unreported_days():
    members, complete, dates = _panel_fixture(50, 14)
    rep = make_missing_days(
        members, complete, dates, {"mcar": 0.3, "mar": 0.3, "mnar": 0.3}, np.random.default_rng(2)
    )
    obs = observed_panel_viewing(complete, rep)
    assert obs["minutes"].notna().all()
    unreported = rep.loc[~rep["reported"], ["mechanism", "person_id", "date"]]
    leak = obs.merge(unreported, on=["mechanism", "person_id", "date"])
    assert leak.empty
    assert len(obs) < 3 * len(complete)


def test_census_totals():
    pop = pd.DataFrame(
        {
            "age_group": ["15-24", "15-24", "65+"],
            "gender": ["male", "female", "male"],
            "region": ["south"] * 3,
        }
    )
    c = census_totals(pop).set_index(["variable", "level"])["count"]
    assert c[("total", "all")] == 3
    assert c[("age_group", "15-24")] == 2
    for var in ["age_group", "gender", "region"]:
        assert c[var].sum() == 3
