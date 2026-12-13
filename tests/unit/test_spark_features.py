"""Check the Spark feature job against the pandas reference. Skipped without pyspark/Java."""

import shutil

import numpy as np
import pytest

pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("Java is needed for Spark", allow_module_level=True)

from audience.common.io import join, read_table  # noqa: E402
from audience.fuse.features import get_spark, run  # noqa: E402
from audience.generate.run import run as run_generate  # noqa: E402
from tests.reference_features import device_features, device_ip_edges  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = get_spark("audience-tests")
    yield s
    s.stop()


def test_spark_features_match_pandas_reference(tmp_path_factory, fake_atus_dir, spark):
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
    }
    settings = load_settings(env=env, scale=0.01, seed=5)
    run_generate(settings)
    counts = run(settings, spark)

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
