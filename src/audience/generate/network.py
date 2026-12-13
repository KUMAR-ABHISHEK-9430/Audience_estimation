"""Network (IP) signal for the digital feed, used later to merge devices into persons.

Real digital feeds carry no demographics, but each session usually comes with a hashed IP
address. Devices that keep appearing on the same home connection probably belong to the
same person or household. This module gives every person a home connection and decides,
session by session, whether a device was at home or on a shared public network
(mobile carrier, office, cafe wifi).

Two things make the signal realistic rather than perfect:

* Some people share one home connection with another person (flatmates, carrier-grade
  NAT), so a home IP does not always mean one person.
* Phones are mostly away from home, so they link to the rest of a person's devices
  less often than TV sets and laptops do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audience.generate.schema import DEVICE_TYPES

# Chance that a session on each device type happens on the home connection.
HOME_SHARE = {"tv": 0.95, "phone": 0.40, "laptop": 0.75, "tablet": 0.85}
_HOME_SHARE_BY_TYPE = np.array([HOME_SHARE[t] for t in DEVICE_TYPES])
_MASK63 = np.uint64(0x7FFF_FFFF_FFFF_FFFF)


def hash_ids(ids: np.ndarray) -> np.ndarray:
    """Turn small integer connection ids into opaque, stable int64 hashes.

    Feeds publish hashed IPs, not addresses. Any one-to-one scramble works here; this
    is the SplitMix64 finaliser, kept to 63 bits so it fits a signed bigint.

    Example:
        >>> h = hash_ids(np.array([0, 1, 2]))
        >>> len(set(h.tolist())), bool((h >= 0).all())
        (3, True)
    """
    z = ids.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z & _MASK63).astype(np.int64)


@dataclass(frozen=True)
class Network:
    """Home connection of every person plus a pool of shared public connections.

    Attributes:
        home: Connection id of each person's home, aligned with the population rows.
        n_public: Size of the public pool; public ids follow the home ids.
    """

    home: np.ndarray
    n_public: int

    @classmethod
    def build(
        cls, n_persons: int, rng: np.random.Generator, shared_home_rate: float = 0.03
    ) -> Network:
        """Create home connections, letting a share of people use someone else's.

        Args:
            n_persons: Number of people in the population.
            rng: Random generator (its own stream, so other tables do not change).
            shared_home_rate: Share of people whose home connection is another
                person's (flatmates, carrier-grade NAT).

        Returns:
            A :class:`Network`.
        """
        home = np.arange(n_persons, dtype=np.int64)
        shared = rng.random(n_persons) < shared_home_rate
        home[shared] = rng.integers(0, n_persons, int(shared.sum()))
        return cls(home=home, n_public=max(10, n_persons // 200))

    def session_ips(
        self, person_row: np.ndarray, device_type_idx: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the hashed IP of each session.

        Args:
            person_row: Population row of the person behind each session.
            device_type_idx: Index into ``DEVICE_TYPES`` of the session's device.
            rng: Random generator.

        Returns:
            One int64 ``ip_hash`` per session.
        """
        n = len(person_row)
        at_home = rng.random(n) < _HOME_SHARE_BY_TYPE[device_type_idx]
        public = len(self.home) + rng.integers(0, self.n_public, n)
        return hash_ids(np.where(at_home, self.home[person_row], public))
