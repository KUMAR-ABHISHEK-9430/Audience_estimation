"""Score fusion and the device merge against the truth.

Reads ``results/device_demographics`` and ``results/device_persons`` plus the truth tables
``devices`` and ``population``. Writes:

``results/fusion_evaluation`` (+ ``.csv``)
    Accuracy per method, target and stage (``device`` = the device's own prediction,
    ``merged`` = after combining the devices of a merged person), on non-panel devices
    only, next to the majority-class baseline. ``share_error`` is the total variation
    distance between the predicted and true class mix: what matters most for reach
    estimates, because errors in opposite directions cancel there.

``results/fusion_merge_quality.json``
    How well the merge recovers real persons: pairwise precision and recall (of all
    device pairs put together, how many truly share an owner; of all true same-owner
    pairs, how many were found), the adjusted Rand index, and person counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from audience.common.config import Settings
from audience.common.io import join, read_table, write_csv, write_json, write_table
from audience.common.logging import get_logger
from audience.evaluate.truth import read_truth
from audience.fuse.model import TARGETS

log = get_logger(__name__)


def _pairs(counts: np.ndarray) -> float:
    return float((counts * (counts - 1) / 2).sum())


def merge_quality(true_owner: np.ndarray, merged: np.ndarray) -> dict[str, float]:
    """Pairwise precision, recall, F1 and adjusted Rand index of a device grouping.

    Args:
        true_owner: True person of each device.
        merged: Merged person of each device.

    Returns:
        A dict of scores and counts.

    Example:
        >>> q = merge_quality(np.array([1, 1, 2, 2]), np.array([1, 1, 2, 3]))
        >>> q["pair_precision"], q["pair_recall"]
        (1.0, 0.5)
    """
    both = pd.DataFrame({"t": true_owner, "m": merged})
    together = _pairs(both.groupby(["t", "m"]).size().to_numpy())
    pred_pairs = _pairs(both.groupby("m").size().to_numpy())
    true_pairs = _pairs(both.groupby("t").size().to_numpy())
    precision = together / pred_pairs if pred_pairs else 1.0
    recall = together / true_pairs if true_pairs else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pair_precision": precision,
        "pair_recall": recall,
        "pair_f1": f1,
        "adjusted_rand_index": float(adjusted_rand_score(true_owner, merged)),
        "n_true_persons": int(both["t"].nunique()),
        "n_merged_persons": int(both["m"].nunique()),
        "n_devices": int(len(both)),
    }


def share_error(pred: pd.Series, truth: pd.Series) -> float:
    """Total variation distance between two class mixes (0 = identical, 1 = disjoint).

    Example:
        >>> share_error(pd.Series(["a", "a", "b", "b"]), pd.Series(["a", "b", "b", "b"]))
        0.25
    """
    p = pred.value_counts(normalize=True)
    t = truth.value_counts(normalize=True)
    return float(0.5 * p.sub(t, fill_value=0).abs().sum())


def accuracy_table(demo: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and class-mix error per method, target and stage on non-panel devices."""
    df = demo[demo["label_source"] == "model"].merge(
        truth, on="device_id", suffixes=("", "_true"), validate="many_to_one"
    )
    rows = []
    for method, g in df.groupby("method"):
        for target in TARGETS:
            t = g[f"{target}_true"]
            base = float(t.value_counts(normalize=True).iloc[0])
            for stage, col in [("device", f"{target}_device"), ("merged", target)]:
                rows.append(
                    dict(
                        method=method,
                        target=target,
                        stage=stage,
                        accuracy=float((g[col] == t).mean()),
                        majority_accuracy=base,
                        share_error=share_error(g[col], t),
                        n_devices=len(g),
                    )
                )
        for stage, suffix in [("device", "_device"), ("merged", "")]:
            all_ok = np.logical_and.reduce([g[f"{t}{suffix}"] == g[f"{t}_true"] for t in TARGETS])
            rows.append(
                dict(
                    method=method,
                    target="all_three",
                    stage=stage,
                    accuracy=float(all_ok.mean()),
                    majority_accuracy=np.nan,
                    share_error=np.nan,
                    n_devices=len(g),
                )
            )
    return pd.DataFrame(rows)


def run(settings: Settings) -> pd.DataFrame:
    """Score fusion and the merge; write the outputs listed in the module docstring."""
    res = settings.paths.results
    demo = read_table(join(res, "device_demographics"))
    persons = read_table(join(res, "device_persons"))
    devices = read_truth(settings, "devices")
    population = read_truth(settings, "population")
    truth = devices[["device_id", "person_id"]].merge(
        population[["person_id", *TARGETS]], on="person_id"
    )

    table = accuracy_table(demo, truth[["device_id", *TARGETS]])
    write_table(table, join(res, "fusion_evaluation"))
    write_csv(table, join(res, "fusion_evaluation.csv"))

    m = persons.merge(truth[["device_id", "person_id"]], on="device_id", validate="one_to_one")
    quality = merge_quality(m["person_id"].to_numpy(), m["merged_person_id"].to_numpy())
    write_json(quality, join(res, "fusion_merge_quality.json"))
    log.info("merge quality: %s", quality)
    return table


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Console entry point: ``python -m audience.evaluate.fusion``."""
    from audience.common.cli import main_for

    return main_for(run, "audience-evaluate-fusion", "Score fusion against the truth.", argv)


if __name__ == "__main__":
    main()
