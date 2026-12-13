"""Check that the generator's Parquet files match the Glue catalog in infra/terraform/tables.json.

If a column is added, renamed or changes type in the generator without updating the catalog,
Athena would return nulls or fail; this test catches that before anything reaches AWS.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from audience.common.io import join, read_table, write_table
from audience.estimate.run import run as run_estimate
from audience.evaluate.run import run as run_evaluate
from audience.forecast.run import run as run_forecast
from audience.fuse.run import run as run_fuse
from audience.generate.run import run
from audience.impute.run import run as run_impute
from audience.weight.run import run as run_weight

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "infra" / "terraform" / "tables.json").read_text())
# device_features has one column per show, so its schema depends on the number of shows;
# it is an intermediate table read by the fusion step, not by Athena.
NOT_IN_CATALOG = {"results/device_features"}
FAST_FUSE_ENV = {
    "AUDIENCE__FUSE__LGBM_NUM_LEAVES": "[3]",
    "AUDIENCE__FUSE__LGBM_LEARNING_RATE": "[0.1]",
    "AUDIENCE__FUSE__LGBM_N_ESTIMATORS": "[5, 10]",
    "AUDIENCE__FUSE__LGBM_MIN_CHILD_SAMPLES": "[5]",
    "AUDIENCE__FUSE__CV_FOLDS": "3",
    "AUDIENCE__FUSE__SHAP_SAMPLE": "200",
    "AUDIENCE__ESTIMATE__BOOTSTRAP_REPS": "5",
    "AUDIENCE__FORECAST__SEASON_WEEKS": "2",
    "AUDIENCE__FORECAST__FIRST_ORIGIN_WEEK": "6",
    "AUDIENCE__FORECAST__LIGHTGBM_ESTIMATORS": "5",
}


def write_device_tables(settings) -> None:
    """Stand-in for the Spark feature job, using the pandas reference implementation."""
    from tests.reference_features import device_features, device_ip_edges

    cur, res = settings.paths.curated, settings.paths.results
    events = read_table(join(cur, "viewing_events"))
    registry = read_table(join(cur, "device_registry"))
    show_ids = sorted(read_table(join(cur, "shows"))["show_id"])
    write_table(device_features(events, registry, show_ids), join(res, "device_features"))
    write_table(device_ip_edges(events), join(res, "device_ip_edges"))


def write_digital_reach(settings) -> None:
    """Stand-in for the Spark digital reach job."""
    from tests.reference_features import digital_reach

    cur, res, g = settings.paths.curated, settings.paths.results, settings.generate
    reach = digital_reach(
        read_table(join(cur, "viewing_events")),
        read_table(join(res, "device_persons")),
        read_table(join(res, "person_demographics")),
        g.start_date,
        sorted(read_table(join(cur, "shows"))["show_id"]),
        g.n_weeks,
    )
    write_table(reach, join(res, "digital_reach"))


def glue_type(t: pa.DataType) -> str:
    """Map an Arrow type to the Glue/Athena type used in the catalog."""
    if pa.types.is_int64(t):
        return "bigint"
    if pa.types.is_floating(t):
        return "double"
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return "string"
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_timestamp(t):
        assert t.unit == "ms", "Athena reads millisecond timestamps most reliably"
        return "timestamp"
    raise AssertionError(f"no Glue mapping for Arrow type {t}")


@pytest.fixture(scope="module")
def generated(tmp_path_factory, fake_atus_dir):
    from audience.common.config import load_settings

    base = tmp_path_factory.mktemp("cat")
    env = {
        "AUDIENCE__PATHS__CURATED": str(base / "curated"),
        "AUDIENCE__PATHS__TRUTH": str(base / "truth"),
        "AUDIENCE__PATHS__RESULTS": str(base / "results"),
        "AUDIENCE__PATHS__REPORTS": str(base / "reports"),
        "AUDIENCE__IMPUTE__MICE_IMPUTATIONS": "1",
        "AUDIENCE__IMPUTE__MICE_MAX_ITER": "1",
        "AUDIENCE__IMPUTE__LIGHTGBM_ESTIMATORS": "5",
        "AUDIENCE__ATUS__DIR": str(fake_atus_dir),
        "AUDIENCE__GENERATE__POPULATION_FULL_SIZE": "100000",
        "AUDIENCE__GENERATE__N_SHOWS": "4",
        "AUDIENCE__GENERATE__N_WEEKS": "8",
        **FAST_FUSE_ENV,
    }
    settings = load_settings(env=env, scale=0.01, seed=3)
    run(settings)
    run_weight(settings)
    run_impute(settings)
    write_device_tables(settings)
    run_fuse(settings)
    write_digital_reach(settings)
    run_estimate(settings)
    run_forecast(settings)
    run_evaluate(settings)
    return base


def test_every_generated_table_is_in_the_catalog(generated):
    on_disk = NOT_IN_CATALOG ^ {
        f"{db}/{p.name}"
        for db in ("curated", "truth", "results")
        for p in (generated / db).iterdir()
        if p.is_dir()
    }
    assert on_disk == set(CATALOG)


@pytest.mark.parametrize("key", sorted(CATALOG))
def test_parquet_schema_matches_catalog(generated, key):
    spec = CATALOG[key]
    files = sorted((generated / key).rglob("*.parquet"))
    assert files, f"no parquet files for {key}"
    schema = pq.read_schema(files[0])
    actual = {f.name: glue_type(f.type) for f in schema}
    expected = {c["name"]: c["type"] for c in spec["columns"]}
    assert actual == expected
    for part in spec["partitions"]:
        assert part not in actual  # partition values live in folder names, not files
        assert all(f"{part}=" in str(f) for f in files)
