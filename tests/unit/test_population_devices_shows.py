import numpy as np
import pandas as pd

from audience.generate.devices import device_type_probs, generate_devices
from audience.generate.population import generate_population
from audience.generate.shows import generate_shows


def test_population_shape_and_source(atus):
    pop = generate_population(atus, 5000, np.random.default_rng(1))
    assert len(pop) == 5000
    assert pop["person_id"].is_unique
    assert pop["source_tucaseid"].isin(atus["tucaseid"]).all()
    assert pop["age"].between(15, 85).all()
    assert (pop["tv_minutes_day"] >= 0).all()


def test_population_follows_weights():
    atus = pd.DataFrame(
        {
            "tucaseid": [1, 2],
            "weight": [1.0, 9.0],
            "age": [30, 60],
            "gender": ["male", "female"],
            "region": ["south", "west"],
            "metro": ["metro", "metro"],
            "tv_minutes_day": [10.0, 100.0],
        }
    )
    pop = generate_population(atus, 20000, np.random.default_rng(2))
    share = (pop["source_tucaseid"] == 2).mean()
    assert abs(share - 0.9) < 0.01


def test_population_is_reproducible(atus):
    a = generate_population(atus, 100, np.random.default_rng(5))
    b = generate_population(atus, 100, np.random.default_rng(5))
    pd.testing.assert_frame_equal(a, b)


def test_device_probs_sum_to_one_and_skew_by_age():
    p = device_type_probs(np.array([15, 50, 85]))
    assert np.allclose(p.sum(axis=1), 1)
    assert p[0, 1] > p[2, 1]  # phones: young > old
    assert p[2, 0] > p[0, 0]  # tv: old > young


def test_devices_counts(atus):
    pop = generate_population(atus, 3000, np.random.default_rng(1))
    dev = generate_devices(pop, np.random.default_rng(2))
    per_person = dev.groupby("person_id").size()
    assert per_person.between(1, 4).all()
    assert len(per_person) == len(pop)
    young = pop.loc[pop["age"] < 30, "person_id"]
    old = pop.loc[pop["age"] >= 65, "person_id"]
    assert per_person[young].mean() > per_person[old].mean()
    assert dev["person_id"].is_monotonic_increasing


def test_shows_profiles():
    shows = generate_shows(50, np.random.default_rng(3))
    assert len(shows) == 50
    assert shows["streaming_share"].between(0, 1).all()
    # younger-targeted shows stream more
    assert np.corrcoef(shows["age_center"], shows["streaming_share"])[0, 1] < -0.5
