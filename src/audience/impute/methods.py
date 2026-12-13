"""Four imputation methods with one interface: ``fn(features, targets, settings, rng)``.

Each returns a copy of ``targets`` with every NaN filled by a value >= 0. Missing rows are
whole person-days, so the methods predict a day's minutes per show from that person's
covariates and viewing habits.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates the API)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

from audience.common.config import ImputeConfig

Imputer = Callable[[pd.DataFrame, pd.DataFrame, ImputeConfig, np.random.Generator], pd.DataFrame]


def impute_mean(
    features: pd.DataFrame, targets: pd.DataFrame, cfg: ImputeConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Fill each show's missing minutes with that show's mean over all observed person-days.

    The baseline: ignores who the person is, so it shrinks everyone towards the average.
    """
    return targets.fillna(targets.mean()).fillna(0.0)


def impute_knn(
    features: pd.DataFrame, targets: pd.DataFrame, cfg: ImputeConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Average the k most similar observed person-days (similar = close in standardised features).

    A missing person-day has no observed targets, so similarity uses the features only and the
    donors are the fully observed person-days. Donors are weighted by inverse distance.
    (scikit-learn's ``KNNImputer`` does the same with NaN-aware distances, but is ~20x slower
    here because it cannot use a fast neighbour index.)
    """
    from sklearn.neighbors import NearestNeighbors

    missing = targets.isna().all(axis=1).to_numpy()
    out = targets.copy()
    if not missing.any():
        return out
    x = StandardScaler().fit_transform(features.to_numpy())
    donors_x, donors_y = x[~missing], targets.to_numpy()[~missing]
    k = min(cfg.knn_neighbors, len(donors_x))
    dist, idx = NearestNeighbors(n_neighbors=k).fit(donors_x).kneighbors(x[missing])
    w = 1.0 / np.maximum(dist, 1e-9)
    w /= w.sum(axis=1, keepdims=True)
    out.loc[missing, :] = np.einsum("ik,ikj->ij", w, donors_y[idx])
    return out


def impute_mice(
    features: pd.DataFrame, targets: pd.DataFrame, cfg: ImputeConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Multiple imputation by chained equations, averaged over several draws.

    Each draw cycles through the columns, regressing each on the others (Bayesian ridge) and
    sampling from the posterior, so draws differ. Averaging ``cfg.mice_imputations`` draws gives
    the point estimate; the spread between draws (not used here) is the imputation uncertainty.
    """
    x = features.to_numpy()
    y = targets.to_numpy()
    data = np.hstack([x, y])
    draws = []
    for i in range(cfg.mice_imputations):
        imp = IterativeImputer(
            estimator=BayesianRidge(),
            sample_posterior=True,
            max_iter=cfg.mice_max_iter,
            n_nearest_features=min(20, data.shape[1] - 1),
            random_state=int(rng.integers(0, 2**31 - 1)) + i,
            skip_complete=True,
        )
        draws.append(imp.fit_transform(data)[:, x.shape[1] :])
    filled = np.mean(draws, axis=0)
    return pd.DataFrame(np.clip(filled, 0, None), index=targets.index, columns=targets.columns)


def impute_lightgbm(
    features: pd.DataFrame, targets: pd.DataFrame, cfg: ImputeConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """One gradient-boosted tree model per show, trained on observed person-days.

    Trees capture non-linear effects (weekend x age, habit thresholds) that linear MICE misses.
    """
    import lightgbm as lgb

    out = targets.copy()
    missing = targets.isna().all(axis=1).to_numpy()
    if not missing.any():
        return out
    x_obs, x_mis = features.to_numpy()[~missing], features.to_numpy()[missing]
    seed = int(rng.integers(0, 2**31 - 1))
    for col in targets.columns:
        y_obs = targets[col].to_numpy()[~missing]
        if np.all(y_obs == y_obs[0]):
            out.loc[missing, col] = y_obs[0]
            continue
        model = lgb.LGBMRegressor(
            n_estimators=cfg.lightgbm_estimators,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            random_state=seed,
            verbose=-1,
        )
        model.fit(x_obs, y_obs)
        out.loc[missing, col] = np.clip(model.predict(x_mis), 0, None)
    return out.fillna(0.0)


METHODS: dict[str, Imputer] = {
    "mean": impute_mean,
    "knn": impute_knn,
    "mice": impute_mice,
    "lightgbm": impute_lightgbm,
}
