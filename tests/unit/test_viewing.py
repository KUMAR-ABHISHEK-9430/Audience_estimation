import numpy as np
import pandas as pd

from audience.generate.devices import generate_devices
from audience.generate.population import generate_population
from audience.generate.shows import generate_shows
from audience.generate.viewing import N_CELLS, cell_index, simulate_viewing


def _simulate(atus, chunk_size):
    pop = generate_population(atus, 1500, np.random.default_rng(1))
    dev = generate_devices(pop, np.random.default_rng(2))
    shows = generate_shows(6, np.random.default_rng(3))
    written = []
    res = simulate_viewing(
        pop,
        dev,
        shows,
        pop["person_id"].to_numpy()[:100],
        2,
        "2024-01-01",
        chunk_size,
        np.random.default_rng(4),
        lambda df, b: written.append(df),
    )
    return pop, dev, shows, pd.concat(written, ignore_index=True), res


def test_cell_index_range():
    idx = cell_index(
        pd.Series(["15-24", "65+"]), pd.Series(["male", "female"]), pd.Series(["northeast", "west"])
    )
    assert idx.tolist() == [0, N_CELLS - 1]


def test_events_are_valid(atus):
    pop, dev, shows, events, res = _simulate(atus, 500)
    assert res.n_events == len(events) > 0
    assert (events["minutes"] >= 1).all()
    assert (events["minutes"] <= shows["duration_min"].max()).all()
    assert events["device_id"].isin(dev["device_id"]).all()
    assert events["date"].between("2024-01-01", "2024-01-14").all()
    # linear TV sessions always happen on a TV set
    tv_ids = set(dev.loc[dev["device_type"] == "tv", "device_id"])
    assert events.loc[events["platform"] == "linear_tv", "device_id"].isin(tv_ids).all()


def test_truth_reach_matches_events(atus):
    pop, dev, shows, events, res = _simulate(atus, 500)
    events = events.merge(dev, on="device_id")
    events["week"] = (pd.to_datetime(events["date"]) - pd.Timestamp("2024-01-01")).dt.days // 7 + 1
    persons = events.drop_duplicates(["person_id", "show_id", "week"]).merge(pop, on="person_id")
    expected = persons.groupby(["show_id", "week", "age_group", "gender", "region"]).size()
    truth = res.truth_reach.set_index(["show_id", "week", "age_group", "gender", "region"])["reach"]
    assert truth.sum() == expected.sum()
    assert (truth.loc[expected.index] == expected).all()
    assert len(res.truth_reach) == 6 * 2 * N_CELLS


def test_panel_events_only_panel_people(atus):
    pop, dev, shows, events, res = _simulate(atus, 500)
    assert res.panel_events["person_id"].isin(pop["person_id"].to_numpy()[:100]).all()


def test_older_people_watch_older_shows(atus):
    pop, dev, shows, events, res = _simulate(atus, 2000)
    persons = events.merge(dev, on="device_id").merge(pop, on="person_id")
    persons = persons.merge(shows[["show_id", "age_center"]], on="show_id")
    assert np.corrcoef(persons["age"], persons["age_center"])[0, 1] > 0.1


def test_every_session_has_an_ip(atus):
    pop, dev, shows, events, res = _simulate(atus, 500)
    assert (events["ip_hash"] >= 0).all()
    # a TV is nearly always at home, so it shows few distinct networks
    tv = events.merge(dev, on="device_id").query("device_type == 'tv'")
    assert (
        tv.groupby("device_id")["ip_hash"]
        .agg(lambda s: s.value_counts(normalize=True).iloc[0])
        .mean()
        > 0.8
    )
