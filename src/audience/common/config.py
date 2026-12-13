"""Load project settings from one YAML file plus environment variable overrides.

Settings are never hard-coded in modules. The default file is
``src/audience/conf/default.yaml``, shipped inside the package so it also exists when the
package is installed as a wheel on Glue or Fargate;
set ``AUDIENCE_CONFIG`` to use another file. Any key can be overridden with an
environment variable named ``AUDIENCE__<SECTION>__<KEY>`` (double underscores
separate levels), for example ``AUDIENCE__SCALE=1.0`` or
``AUDIENCE__PATHS__CURATED=s3://my-bucket/curated``.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "AUDIENCE__"
CONFIG_ENV_VAR = "AUDIENCE_CONFIG"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "conf" / "default.yaml"


@dataclass(frozen=True)
class Paths:
    """Storage locations. Each is a local path or an ``s3://`` URI."""

    raw: str
    curated: str
    truth: str
    results: str
    reports: str


@dataclass(frozen=True)
class AtusConfig:
    """Where the raw ATUS files live and what they are called."""

    dir: str
    summary_file: str
    cps_file: str


@dataclass(frozen=True)
class MissingConfig:
    """Average drop rates for the three missing-data mechanisms."""

    mcar_rate: float
    mar_rate: float
    mnar_rate: float


@dataclass(frozen=True)
class GenerateConfig:
    """Sizes and simulation settings for the synthetic data generator."""

    population_full_size: int
    panel_full_size: int
    n_shows: int
    n_weeks: int
    start_date: str
    person_chunk_size: int
    missing: MissingConfig


@dataclass(frozen=True)
class ImputeConfig:
    """Settings for the panel imputation step."""

    methods: tuple[str, ...]
    holdout_rate: float
    knn_neighbors: int
    mice_imputations: int
    mice_max_iter: int
    lightgbm_estimators: int


@dataclass(frozen=True)
class WeightConfig:
    """Settings for raking and trimming."""

    max_ratio: float
    min_ratio: float


@dataclass(frozen=True)
class FuseConfig:
    """Settings for data fusion (device demographics) and the device merge."""

    pca_variance: float
    pca_max_components: int
    nn_neighbors: int
    cv_folds: int
    lgbm_num_leaves: tuple[int, ...]
    lgbm_learning_rate: tuple[float, ...]
    lgbm_n_estimators: tuple[int, ...]
    lgbm_min_child_samples: tuple[int, ...]
    shap_sample: int
    merge_min_sessions: int
    merge_min_share: float
    merge_max_devices_per_ip: int


@dataclass(frozen=True)
class EstimateConfig:
    """Settings for reach estimation."""

    bootstrap_reps: int
    interval: float


@dataclass(frozen=True)
class ForecastConfig:
    """Which reach series to forecast and how to backtest it."""

    estimator: str
    mechanism: str
    imputation: str
    fusion: str
    assignment: str
    season_weeks: int
    first_origin_week: int
    lightgbm_estimators: int


@dataclass(frozen=True)
class AwsConfig:
    """AWS settings. Credentials are never stored here; they come from the ``aws login`` session."""

    region: str
    bucket: str | None
    publish_metrics: bool
    metrics_namespace: str
    athena_workgroup: str


@dataclass(frozen=True)
class Settings:
    """All project settings."""

    scale: float
    seed: int
    paths: Paths
    atus: AtusConfig
    generate: GenerateConfig
    impute: ImputeConfig
    weight: WeightConfig
    fuse: FuseConfig
    estimate: EstimateConfig
    forecast: ForecastConfig
    aws: AwsConfig


def _apply_env_overrides(raw: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    """Return a copy of ``raw`` with ``AUDIENCE__A__B=value`` variables applied.

    Values are parsed as YAML scalars, so ``1.0`` becomes a float and ``null`` becomes None.
    """
    merged = copy.deepcopy(raw)
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        keys = [k.lower() for k in name[len(ENV_PREFIX) :].split("__") if k]
        if not keys:
            continue
        node = merged
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ValueError(f"Environment override {name} points inside a non-section key")
        node[keys[-1]] = yaml.safe_load(value)
    return merged


def _build(raw: dict[str, Any]) -> Settings:
    gen = dict(raw["generate"])
    gen["missing"] = MissingConfig(**gen["missing"])
    gen["start_date"] = str(gen["start_date"])
    settings = Settings(
        scale=float(raw["scale"]),
        seed=int(raw["seed"]),
        paths=Paths(**raw["paths"]),
        atus=AtusConfig(**raw["atus"]),
        generate=GenerateConfig(**gen),
        impute=ImputeConfig(**{**raw["impute"], "methods": tuple(raw["impute"]["methods"])}),
        weight=WeightConfig(**raw["weight"]),
        fuse=FuseConfig(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in raw["fuse"].items()}
        ),
        estimate=EstimateConfig(**raw["estimate"]),
        forecast=ForecastConfig(**raw["forecast"]),
        aws=AwsConfig(**raw["aws"]),
    )
    for name, value in vars(settings.paths).items():
        if value.startswith("s3://") and (value == "s3://" or value[5] == "/"):
            raise ValueError(
                f"paths.{name} is {value!r}: the S3 bucket name is missing "
                "(is the shell variable holding the bucket name empty?)"
            )
    if not 0 < settings.scale <= 1:
        raise ValueError(f"scale must be in (0, 1], got {settings.scale}")
    return settings


def load_settings(
    path: str | Path | None = None,
    env: dict[str, str] | None = None,
    **overrides: Any,
) -> Settings:
    """Load settings from YAML, then environment variables, then keyword overrides.

    Args:
        path: YAML file to read. Defaults to ``$AUDIENCE_CONFIG`` or the packaged ``default.yaml``.
        env: Environment mapping to read overrides from. Defaults to ``os.environ``.
        **overrides: Top-level keys to set last, e.g. ``scale=0.01`` from a CLI flag.
            ``None`` values are ignored.

    Returns:
        A frozen :class:`Settings` object.

    Example:
        >>> s = load_settings(scale=0.01, seed=7)
        >>> s.scale, s.seed
        (0.01, 7)
    """
    env = dict(os.environ) if env is None else env
    config_path = Path(path or env.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG)
    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw = _apply_env_overrides(raw, env)
    for key, value in overrides.items():
        if value is not None:
            raw[key] = value
    return _build(raw)
