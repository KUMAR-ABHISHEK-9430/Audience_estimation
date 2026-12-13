"""Check the Spark jobs against their pandas references. Skipped without pyspark/Java."""

import shutil

import numpy as np
import pytest

pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("Java is needed for Spark", allow_module_level=True)

from audience.common.io import join, read_table  # noqa: E402
from audience.estimate.digital import run as run_digital  # noqa: E402
from audience.fuse.features import get_spark, run  # noqa: E402
from audience.fuse.run import run as run_fuse  # noqa: E402
from audience.generate.run import run as run_generate  # noqa: E402
from tests.reference_features import (  # noqa: E402
    device_features,
    device_ip_edges,
    digital_reach,
)
from tests.unit.test_catalog_schema import FAST_FUSE_ENV  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = get_spark("audience-tests")
    yield s
    s.stop()


@pytest.fixture(scope="module")
def generated(tmp_path_factory, fake_atus_dir, spark):
    from audience.common.config import load_settings

    base = tmp_path_factory.mktemp("spark")
    env = {
        "AUDIENCE__PATHS__CURATED": str(base / "curated"),
        "AUDIENCE__PATHS__TRUTH": str(base / "truth"),
        "AUDIENCE__PATHS__RESULTS": str(base / "results"),
        "AUDIENCE__ATUS__DIR": str(fake_atus_dir),
        "AUDIENCE__GENERATE__POPULATION_FULL_SIZE": "50000",
        "AUDIENCE__GENERATE__N_SHOWS": "5",
        "AUDIENCE__GENERATE__N_WEEKS": "2",
        **FAST_FUSE_ENV,
    }
    settings = load_settings(env=env, scale=0.01, seed=5)
    run_generate(settings)
    counts = run(settings, spark)
    return settings, counts


def test_spark_features_match_pandas_reference(generated):
    settings, counts = generated
    cur, res = settings.paths.curated, settings.paths.results
    events = read_table(join(cur, "viewing_events"))
    registry = read_table(join(cur, "device_registry"))
    shows = sorted(read_table(join(cur, "shows"))["show_id"])

    expected = device_features(events, registry, shows).sort_values("device_id")
    actual = read_table(join(res, "device_features")).sort_values("device_id")
    assert counts["device_features"] == len(registry)
    assert list(actual.columns) == list(expected.columns)
    assert (actual["device_type"].to_numpy() == expected["device_type"].to_numpy()).all()
    num = [c for c in expected.columns if c != "device_type"]
    np.testing.assert_allclose(actual[num].to_numpy(float), expected[num].to_numpy(float))

    edges = read_table(join(res, "device_ip_edges")).sort_values(["device_id", "ip_hash"])
    ref = device_ip_edges(events).sort_values(["device_id", "ip_hash"])
    np.testing.assert_array_equal(edges.to_numpy(), ref.to_numpy())


def test_spark_digital_reach_matches_pandas_reference(generated, spark):
    settings, _ = generated
    cur, res, g = settings.paths.curated, settings.paths.results, settings.generate
    run_fuse(settings)
    run_digital(settings, spark)

    keys = ["method", "assignment", "show_id", "week", "age_group", "gender", "region"]
    actual = read_table(join(res, "digital_reach")).sort_values(keys).reset_index(drop=True)
    expected = (
        digital_reach(
            read_table(join(cur, "viewing_events")),
            read_table(join(res, "device_persons")),
            read_table(join(res, "person_demographics")),
            g.start_date,
            sorted(read_table(join(cur, "shows"))["show_id"]),
            g.n_weeks,
        )
        .sort_values(keys)
        .reset_index(drop=True)
    )
    assert len(actual) == len(expected)
    assert (actual[keys].astype(str).to_numpy() == expected[keys].astype(str).to_numpy()).all()
    np.testing.assert_allclose(actual["reach"], expected["reach"], atol=1e-9)
    np.testing.assert_allclose(actual["variance"], expected["variance"], atol=1e-9)
