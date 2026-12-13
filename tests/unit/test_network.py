import numpy as np

from audience.generate.network import HOME_SHARE, Network, hash_ids
from audience.generate.schema import DEVICE_TYPES


def test_hash_ids_is_one_to_one_and_stable():
    ids = np.arange(100_000)
    h = hash_ids(ids)
    assert len(np.unique(h)) == len(ids)
    assert (h >= 0).all()
    assert (hash_ids(ids[:5]) == h[:5]).all()


def test_sessions_use_home_network_at_the_expected_rate():
    net = Network.build(1000, np.random.default_rng(0), shared_home_rate=0.0)
    home = set(hash_ids(net.home).tolist())
    rng = np.random.default_rng(1)
    for t, expected in HOME_SHARE.items():
        ips = net.session_ips(np.zeros(20_000, int), np.full(20_000, DEVICE_TYPES.index(t)), rng)
        at_home = np.isin(ips, list(home)).mean()
        assert abs(at_home - expected) < 0.02


def test_shared_homes_exist_but_are_rare():
    net = Network.build(10_000, np.random.default_rng(0), shared_home_rate=0.03)
    shared = 1 - len(np.unique(net.home)) / len(net.home)
    assert 0.01 < shared < 0.05
