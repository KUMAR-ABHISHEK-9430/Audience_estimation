"""Guess each device's owner demographics from its viewing behaviour.

Only panel devices have known owners (``curated/panel_devices`` + ``panel_members``). Fusion
learns from them and labels every other device in the digital feed, two ways:

* **Nearest neighbours in PCA space.** Behaviour features are standardised and compressed
  with PCA; each device takes the weighted vote of its closest panel devices.
* **LightGBM classifier.** Trained on the raw features with cross-validation grouped by
  panel person, a small hyperparameter grid, and SHAP values to show which behaviours
  drive each prediction.

Both methods are scored with the same cross-validation folds, so their accuracy on the
panel is comparable. Accuracy on the rest of the feed is measured later by
``audience.evaluate.fusion`` against the truth, which this module never reads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from audience.generate.schema import AGE_GROUPS, DEVICE_TYPES, GENDERS, REGIONS

TARGETS: dict[str, list[str]] = {"age_group": AGE_GROUPS, "gender": GENDERS, "region": REGIONS}
COUNT_COLUMNS = ["n_sessions", "total_minutes", "active_days", "n_ips", "mean_session_minutes"]


def prob_column(target: str, label: str) -> str:
    """Column name for the probability of one class, safe for Athena.

    Example:
        >>> prob_column("age_group", "65+"), prob_column("gender", "female")
        ('p_age_group_65plus', 'p_gender_female')
    """
    return f"p_{target}_" + re.sub(r"[^0-9a-z]+", "_", label.lower().replace("+", "plus"))


def design_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Turn ``device_features`` into a numeric model matrix indexed by ``device_id``.

    Counts are log-transformed (they are heavily skewed), shares are kept as they are,
    and the device type becomes four 0/1 columns.

    Args:
        features: The ``device_features`` table.

    Returns:
        A float DataFrame, one row per device.
    """
    df = features.set_index("device_id").sort_index()
    out = df.drop(columns=["device_type"]).astype(float)
    for col in COUNT_COLUMNS:
        out[col] = np.log1p(out[col])
    for t in DEVICE_TYPES:
        out[f"type_{t}"] = (df["device_type"] == t).astype(float)
    return out


@dataclass
class Projection:
    """Standardise-then-PCA projection fitted on all devices."""

    scaler: StandardScaler
    pca: PCA
    n_components: int
    explained_variance: float

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        """Project rows of the design matrix onto the kept components."""
        return self.pca.transform(self.scaler.transform(x.to_numpy()))[:, : self.n_components]


def fit_projection(x: pd.DataFrame, variance: float, max_components: int, seed: int) -> Projection:
    """Fit PCA and keep the fewest components that explain ``variance`` of the variance.

    Args:
        x: Design matrix (all devices).
        variance: Target share of variance, e.g. 0.9.
        max_components: Upper limit on the number of components.
        seed: Random seed for the randomised SVD solver.

    Returns:
        A fitted :class:`Projection`.
    """
    scaler = StandardScaler().fit(x.to_numpy())
    n_max = min(max_components, x.shape[1], x.shape[0])
    pca = PCA(n_components=n_max, random_state=seed).fit(scaler.transform(x.to_numpy()))
    cum = np.cumsum(pca.explained_variance_ratio_)
    k = int(min(np.searchsorted(cum, variance) + 1, n_max))
    return Projection(scaler, pca, k, float(cum[k - 1]))


def labelled_devices(panel_devices: pd.DataFrame, panel_members: pd.DataFrame) -> pd.DataFrame:
    """Panel devices with their owner's demographics: the training labels.

    Returns:
        ``device_id``, ``person_id`` and one column per target, indexed by ``device_id``.
    """
    lab = panel_devices[["device_id", "person_id"]].merge(
        panel_members[["person_id", *TARGETS]], on="person_id", how="inner"
    )
    return lab.set_index("device_id").sort_index()


def folds(y: pd.Series, groups: pd.Series, n_folds: int, seed: int) -> list[tuple]:
    """Cross-validation folds, stratified by class and grouped by panel person.

    Grouping keeps all devices of one person in the same fold. Otherwise a person's phone
    could be in training while their laptop is scored, and the score would be too rosy.
    """
    n = min(n_folds, groups.nunique(), int(y.value_counts().min()) if len(y) else 2)
    cv = StratifiedGroupKFold(n_splits=max(2, n), shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def _aligned_proba(proba: np.ndarray, model_classes, classes: list[str]) -> np.ndarray:
    """Reorder (and pad) predicted probabilities to the canonical class order."""
    out = np.zeros((proba.shape[0], len(classes)))
    pos = {c: i for i, c in enumerate(classes)}
    for j, c in enumerate(model_classes):
        out[:, pos[c]] = proba[:, j]
    return out


def nn_proba(z_train: np.ndarray, y_train, z: np.ndarray, k: int, classes: list[str]):
    """Class probabilities from a distance-weighted vote of the ``k`` nearest panel devices."""
    knn = KNeighborsClassifier(n_neighbors=min(k, len(y_train)), weights="distance")
    knn.fit(z_train, np.asarray(y_train))
    return _aligned_proba(knn.predict_proba(z), knn.classes_, classes)


def nn_cv_accuracy(z: np.ndarray, y: pd.Series, splits: list[tuple], k: int) -> float:
    """Cross-validated accuracy of the nearest-neighbour method."""
    hits = 0
    for tr, te in splits:
        classes = sorted(y.unique())
        p = nn_proba(z[tr], y.iloc[tr], z[te], k, classes)
        hits += int((np.asarray(classes)[p.argmax(axis=1)] == y.iloc[te].to_numpy()).sum())
    return hits / len(y)


@dataclass
class TunedModel:
    """Best LightGBM classifier for one target and its cross-validation result."""

    model: object
    best_params: dict
    cv_accuracy: float


def tune_lightgbm(
    x: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple],
    grid: dict[str, list],
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> TunedModel:
    """Grid-search a LightGBM classifier on grouped folds and refit it on all panel devices.

    Args:
        x: Design matrix of the labelled devices.
        y: Their labels for one target.
        splits: Folds from :func:`folds`.
        grid: Parameter grid, e.g. ``{"num_leaves": [7, 15], ...}``.
        seed: Random seed.
        sample_weight: Optional training weights (the panel raking weights), so the
            model learns the population's class mix rather than the biased panel's.

    Returns:
        A :class:`TunedModel`.
    """
    from lightgbm import LGBMClassifier

    base = LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1, subsample_freq=0)
    search = GridSearchCV(base, grid, cv=splits, scoring="accuracy", n_jobs=1, refit=True)
    fit_params = {} if sample_weight is None else {"sample_weight": sample_weight}
    search.fit(x, y.to_numpy(), **fit_params)
    return TunedModel(search.best_estimator_, search.best_params_, float(search.best_score_))


def lightgbm_proba(model, x: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Class probabilities from a fitted LightGBM model, in canonical class order."""
    return _aligned_proba(model.predict_proba(x), model.classes_, classes)


def shap_importance(model, x: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per feature (averaged over classes for multi-class models).

    LightGBM computes exact TreeSHAP values itself (``pred_contrib=True``), so the separate
    ``shap`` package is not needed on Glue.

    Returns:
        Importance per feature, largest first.
    """
    contrib = model.predict(x, pred_contrib=True)
    contrib = np.asarray(contrib)
    n_feat = x.shape[1]
    # Binary: (n, n_feat + 1); multi-class: (n, n_classes * (n_feat + 1)).
    # The last column of each block is the bias term, which is dropped.
    blocks = contrib.reshape(len(x), -1, n_feat + 1)[:, :, :n_feat]
    imp = np.abs(blocks).mean(axis=(0, 1))
    return pd.Series(imp, index=x.columns).sort_values(ascending=False)


def majority_accuracy(y: pd.Series) -> float:
    """Accuracy of always guessing the most common class: the bar a method must clear.

    Example:
        >>> majority_accuracy(pd.Series(["a", "a", "b"]))
        0.6666666666666666
    """
    return float(y.value_counts(normalize=True).iloc[0])
