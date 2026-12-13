import pytest

from audience.common.config import load_settings


def test_defaults_load():
    s = load_settings(env={})
    assert s.scale == 0.01
    assert s.aws.region == "ap-south-1"
    assert s.generate.n_weeks == 26


def test_env_overrides_nested_and_typed():
    env = {"AUDIENCE__SCALE": "0.5", "AUDIENCE__PATHS__CURATED": "s3://b/curated"}
    s = load_settings(env=env)
    assert s.scale == 0.5
    assert s.paths.curated == "s3://b/curated"


def test_keyword_overrides_win_and_none_is_ignored():
    s = load_settings(env={"AUDIENCE__SEED": "1"}, seed=9, scale=None)
    assert s.seed == 9
    assert s.scale == 0.01


def test_invalid_scale_rejected():
    with pytest.raises(ValueError, match="scale"):
        load_settings(env={}, scale=2.0)


@pytest.mark.parametrize("path", ["s3:///curated", "s3://"])
def test_s3_path_without_bucket_rejected(path):
    with pytest.raises(ValueError, match="bucket name is missing"):
        load_settings(env={"AUDIENCE__PATHS__CURATED": path})
