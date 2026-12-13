"""Merge devices into persons using the hashed IPs they share.

A device is linked to an IP only if it is used there regularly (enough sessions, and a
decent share of the device's sessions). IPs that many devices use are public networks
(carriers, offices, cafes) and are ignored. Devices and kept IPs then form a graph, and
each connected group of devices is treated as one person.

The thresholds trade two errors against each other: loose rules glue different people
together (people sharing a home connection), strict rules leave one person's phone
split off from their TV. ``audience.evaluate.fusion`` measures both against the truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def link_edges(
    edges: pd.DataFrame, min_sessions: int, min_share: float, max_devices_per_ip: int
) -> pd.DataFrame:
    """Keep the (device, IP) pairs that look like a device's regular network.

    Args:
        edges: ``device_ip_edges`` (``device_id``, ``ip_hash``, ``sessions``).
        min_sessions: Fewest sessions on the IP for a link.
        min_share: Smallest share of the device's sessions that must be on the IP.
        max_devices_per_ip: IPs with more linked devices than this are dropped as public.

    Returns:
        The kept edges.

    Example:
        >>> e = pd.DataFrame({"device_id": [1, 1, 2], "ip_hash": [9, 8, 9], "sessions": [9, 1, 5]})
        >>> link_edges(e, 3, 0.2, 5)["device_id"].tolist()
        [1, 2]
    """
    share = edges["sessions"] / edges.groupby("device_id")["sessions"].transform("sum")
    kept = edges[(edges["sessions"] >= min_sessions) & (share >= min_share)]
    n_dev = kept.groupby("ip_hash")["device_id"].transform("nunique")
    return kept[n_dev <= max_devices_per_ip].reset_index(drop=True)


def merge_devices(device_ids: np.ndarray, kept_edges: pd.DataFrame) -> pd.DataFrame:
    """Group devices that are connected through shared IPs.

    Args:
        device_ids: Every device to assign (devices with no kept edge stay alone).
        kept_edges: Output of :func:`link_edges`.

    Returns:
        ``device_id`` and ``merged_person_id`` (the smallest device id in the group).

    Example:
        >>> e = pd.DataFrame({"device_id": [1, 2], "ip_hash": [7, 7], "sessions": [4, 4]})
        >>> merge_devices(np.array([1, 2, 3]), e)["merged_person_id"].tolist()
        [1, 1, 3]
    """
    device_ids = np.sort(np.asarray(device_ids))
    n_dev = len(device_ids)
    dev_pos = np.searchsorted(device_ids, kept_edges["device_id"].to_numpy())
    ip_codes, ip_pos = np.unique(kept_edges["ip_hash"].to_numpy(), return_inverse=True)
    n = n_dev + len(ip_codes)
    graph = coo_matrix((np.ones(len(dev_pos)), (dev_pos, n_dev + ip_pos)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    out = pd.DataFrame({"device_id": device_ids, "_group": label[:n_dev]})
    out["merged_person_id"] = out.groupby("_group")["device_id"].transform("min")
    return out.drop(columns="_group")


def person_proba(proba: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine device-level class probabilities into one distribution per merged person.

    Log-probabilities are summed within each group (treating devices as independent
    evidence about the same owner) and renormalised.

    Args:
        proba: ``(n_devices, n_classes)`` probabilities.
        groups: Group label per device.

    Returns:
        ``(group_labels, person_proba)`` with one row per distinct group (sorted).

    Example:
        >>> g, p = person_proba(np.array([[0.9, 0.1], [0.5, 0.5]]), np.array([7, 7]))
        >>> g.tolist(), p.round(2).tolist()
        ([7], [[0.9, 0.1]])
    """
    logp = np.log(np.clip(proba, 1e-6, 1.0))
    codes, inv = np.unique(groups, return_inverse=True)
    total = np.zeros((len(codes), proba.shape[1]))
    np.add.at(total, inv, logp)
    total -= total.max(axis=1, keepdims=True)
    p = np.exp(total)
    return codes, p / p.sum(axis=1, keepdims=True)


def consensus(proba: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Combine device-level class probabilities into one answer per merged person.

    Log-probabilities are summed within each group (treating devices as independent
    evidence about the same owner), then every device gets its group's best class.

    Args:
        proba: ``(n_devices, n_classes)`` probabilities.
        groups: Group label per device.

    Returns:
        Index of the chosen class for every device.

    Example:
        >>> p = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])
        >>> consensus(p, np.array([1, 1, 2])).tolist()
        [0, 0, 1]
    """
    _, inv = np.unique(groups, return_inverse=True)
    _, p = person_proba(proba, groups)
    return p.argmax(axis=1)[inv]
