"""Fusion step: give every device in the feed a demographic label, then merge devices into persons.

Reads (written earlier by the Spark job and the weighting step)::

    results/device_features, results/device_ip_edges, results/panel_weights (optional)
    curated/panel_devices, curated/panel_members

Writes::

    results/device_demographics   one row per device and method (partitioned by method)
    results/device_persons        device -> merged person
    results/person_demographics   one row per merged person and method: combined probabilities
    results/fusion_cv_scores      cross-validated accuracy per method and target (+ .csv)
    results/fusion_shap           top features per target by mean |SHAP|
    results/fusion_summary.json

Panel devices keep their known labels (``label_source = panel``); all others are predicted
(``label_source = model``). Each device carries both its own prediction (``*_device``)
and the consensus of the merged person it belongs to (the main columns).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from audience.common import checks
from audience.common.config import Settings
from audience.common.io import join, read_table, write_csv, write_json, write_table
from audience.common.logging import get_logger
from audience.common.metrics import publish
from audience.fuse import merge, model
from audience.fuse.model import TARGETS, prob_column

log = get_logger(__name__)

METHODS = ["nn", "lightgbm"]
SHAP_TOP = 15


def _panel_weights(settings: Settings) -> pd.DataFrame | None:
    try:
        return read_table(join(settings.paths.results, "panel_weights"))
    except (FileNotFoundError, OSError):
        log.warning("results/panel_weights not found: LightGBM trains unweighted")
        return None


def predict_all(
    x: pd.DataFrame,
    labelled: pd.DataFrame,
    settings: Settings,
    weights: pd.DataFrame | None,
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame, pd.DataFrame, dict]:
    """Fit both methods for every target and predict class probabilities for all devices.

    Args:
        x: Design matrix for all devices (index ``device_id``).
        labelled: Output of :func:`audience.fuse.model.labelled_devices`.
        settings: Project settings (``fuse`` section, seed).
        weights: Panel weights (``person_id``, ``weight``) or None.

    Returns:
        ``proba[method][target]`` arrays aligned with ``x``, the CV score table, the SHAP
        table, and PCA details.
    """
    f = settings.fuse
    proj = model.fit_projection(x, f.pca_variance, f.pca_max_components, settings.seed)
    z_all = proj.transform(x)
    pos = x.index.get_indexer(labelled.index)
    x_lab, z_lab = x.iloc[pos], z_all[pos]
    groups = labelled["person_id"]
    sw = None
    if weights is not None:
        sw = labelled[["person_id"]].merge(weights, on="person_id", how="left")["weight"]
        sw = sw.fillna(sw.mean()).to_numpy()
    grid = {
        "num_leaves": list(f.lgbm_num_leaves),
        "learning_rate": list(f.lgbm_learning_rate),
        "n_estimators": list(f.lgbm_n_estimators),
        "min_child_samples": list(f.lgbm_min_child_samples),
    }
    rng = np.random.default_rng(settings.seed)
    shap_rows = rng.choice(len(x), size=min(f.shap_sample, len(x)), replace=False)

    proba: dict[str, dict[str, np.ndarray]] = {m: {} for m in METHODS}
    scores, shap_parts = [], []
    for target, classes in TARGETS.items():
        y = labelled[target]
        splits = model.folds(y, groups, f.cv_folds, settings.seed)
        baseline = model.majority_accuracy(y)

        t0 = time.time()
        nn_acc = model.nn_cv_accuracy(z_lab, y, splits, f.nn_neighbors)
        proba["nn"][target] = model.nn_proba(z_lab, y, z_all, f.nn_neighbors, classes)
        scores.append(
            dict(
                method="nn",
                target=target,
                cv_accuracy=nn_acc,
                majority_accuracy=baseline,
                params=json.dumps({"k": f.nn_neighbors, "pca_components": proj.n_components}),
                seconds=round(time.time() - t0, 2),
            )
        )

        t0 = time.time()
        tuned = model.tune_lightgbm(x_lab, y, splits, grid, settings.seed, sw)
        proba["lightgbm"][target] = model.lightgbm_proba(tuned.model, x, classes)
        scores.append(
            dict(
                method="lightgbm",
                target=target,
                cv_accuracy=tuned.cv_accuracy,
                majority_accuracy=baseline,
                params=json.dumps(tuned.best_params),
                seconds=round(time.time() - t0, 2),
            )
        )
        imp = model.shap_importance(tuned.model, x.iloc[shap_rows]).head(SHAP_TOP)
        shap_parts.append(
            pd.DataFrame(
                {
                    "target": target,
                    "rank": np.arange(1, len(imp) + 1),
                    "feature": imp.index,
                    "mean_abs_shap": imp.to_numpy(),
                }
            )
        )
        log.info(
            "%s: nn cv %.3f, lightgbm cv %.3f, majority %.3f",
            target,
            nn_acc,
            tuned.cv_accuracy,
            baseline,
        )

    pca_info = {
        "pca_components": proj.n_components,
        "pca_explained_variance": proj.explained_variance,
    }
    return proba, pd.DataFrame(scores), pd.concat(shap_parts, ignore_index=True), pca_info


def assemble(
    x: pd.DataFrame,
    device_type: pd.Series,
    labelled: pd.DataFrame,
    proba: dict[str, dict[str, np.ndarray]],
    persons: pd.DataFrame,
) -> pd.DataFrame:
    """Build the ``device_demographics`` table for all methods.

    Panel devices get their known labels as one-hot probabilities before the merge, so
    a merged person that contains a panel device takes that device's labels.
    """
    ids = x.index.to_numpy()
    is_panel = np.isin(ids, labelled.index.to_numpy())
    lab_pos = labelled.index.get_indexer(ids[is_panel])
    groups = persons.set_index("device_id").loc[ids, "merged_person_id"].to_numpy()

    frames = []
    for method in METHODS:
        out = pd.DataFrame(
            {
                "device_id": ids,
                "device_type": device_type.loc[ids].to_numpy(),
                "merged_person_id": groups,
                "label_source": np.where(is_panel, "panel", "model"),
            }
        )
        for target, classes in TARGETS.items():
            p = proba[method][target].copy()
            known = pd.Categorical(labelled[target].iloc[lab_pos], categories=classes).codes
            p[is_panel] = np.eye(len(classes))[known]
            cls = np.asarray(classes)
            out[f"{target}_device"] = cls[p.argmax(axis=1)]
            out[target] = cls[merge.consensus(p, groups)]
            for j, c in enumerate(classes):
                out[prob_column(target, c)] = p[:, j]
        frames.append(out.assign(method=method))
    return pd.concat(frames, ignore_index=True)


def person_table(demo: pd.DataFrame) -> pd.DataFrame:
    """One row per method and merged person: combined class probabilities and labels.

    This is what reach estimation uses: a merged person counts towards a demographic cell
    with probability ``p(age) * p(gender) * p(region)`` (soft assignment), or fully in the
    cell of its labels (hard assignment).
    """
    frames = []
    for method, g in demo.groupby("method", sort=True):
        groups = g["merged_person_id"].to_numpy()
        out = None
        for target, classes in TARGETS.items():
            cols = [prob_column(target, c) for c in classes]
            codes, p = merge.person_proba(g[cols].to_numpy(), groups)
            if out is None:
                n_dev = pd.Series(groups).value_counts().reindex(codes).to_numpy()
                out = pd.DataFrame({"merged_person_id": codes, "n_devices": n_dev})
            out[target] = np.asarray(classes)[p.argmax(axis=1)]
            for j, c in enumerate(cols):
                out[c] = p[:, j]
        frames.append(out.assign(method=method))
    return pd.concat(frames, ignore_index=True)


def run(settings: Settings) -> pd.DataFrame:
    """Run fusion and the device merge; write the outputs listed in the module docstring."""
    t0 = time.time()
    cur, res, f = settings.paths.curated, settings.paths.results, settings.fuse
    features = read_table(join(res, "device_features"))
    edges = read_table(join(res, "device_ip_edges"))
    panel_devices = read_table(join(cur, "panel_devices"))
    members = read_table(join(cur, "panel_members"))
    checks.check_unique(features, ["device_id"], "device_features")
    checks.check_row_count(features, "device_features", minimum=1)

    x = model.design_matrix(features)
    checks.check_not_null(x, x.columns, "device_features")
    labelled = model.labelled_devices(panel_devices, members)
    labelled = labelled[labelled.index.isin(x.index)]
    checks.check_row_count(labelled, "labelled panel devices", minimum=10)

    weights = _panel_weights(settings)
    proba, scores, shap, pca_info = predict_all(x, labelled, settings, weights)

    kept = merge.link_edges(
        edges, f.merge_min_sessions, f.merge_min_share, f.merge_max_devices_per_ip
    )
    persons = merge.merge_devices(x.index.to_numpy(), kept)
    device_type = features.set_index("device_id")["device_type"]
    demo = assemble(x, device_type, labelled, proba, persons)
    checks.check_not_null(demo, demo.columns, "device_demographics")
    for target, classes in TARGETS.items():
        checks.check_in_set(demo, target, classes, "device_demographics")

    write_table(demo, join(res, "device_demographics"), ["method"])
    write_table(persons, join(res, "device_persons"))
    write_table(person_table(demo), join(res, "person_demographics"), ["method"])
    write_table(scores, join(res, "fusion_cv_scores"))
    write_csv(scores, join(res, "fusion_cv_scores.csv"))
    write_table(shap, join(res, "fusion_shap"))
    summary = {
        "n_devices": int(len(x)),
        "n_features": int(x.shape[1]),
        "n_labelled_devices": int(len(labelled)),
        "n_labelled_persons": int(labelled["person_id"].nunique()),
        "trained_with_panel_weights": weights is not None,
        **pca_info,
        "n_kept_ip_links": int(len(kept)),
        "n_merged_persons": int(persons["merged_person_id"].nunique()),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(summary, join(res, "fusion_summary.json"))
    publish(settings, "fuse", {"LabelledDevices": summary["n_labelled_devices"]})
    log.info("fusion finished: %s", summary)
    return scores


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Console entry point: ``audience-fuse --scale 0.01``."""
    from audience.common.cli import main_for

    return main_for(run, "audience-fuse", "Label devices with demographics and merge them.", argv)
