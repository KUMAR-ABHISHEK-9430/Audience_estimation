import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_step", ROOT / "jobs" / "glue" / "run_step.py")
run_step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_step)


def test_parse_args_without_glue():
    argv = ["x", "--step", "weight", "--bucket", "b", "--scale", "0.01", "--seed", "1"]
    args = run_step.parse_glue_args(argv, ["step", "bucket", "scale", "seed"])
    assert args == {"step": "weight", "bucket": "b", "scale": "0.01", "seed": "1"}


def test_unknown_step_rejected():
    with pytest.raises(SystemExit, match="unknown step"):
        run_step.main(["x", "--step", "nope", "--bucket", "b", "--scale", "0.01", "--seed", "1"])


def test_sets_s3_paths_and_calls_step(monkeypatch):
    called = {}

    def fake_run(settings):
        called["curated"] = settings.paths.curated
        called["results"] = settings.paths.results
        called["scale"] = settings.scale

    import audience.weight.run as weight_run

    monkeypatch.setattr(weight_run, "run", fake_run)
    # setenv first so monkeypatch restores the environment after main() overwrites it
    monkeypatch.setenv("AUDIENCE__PATHS__CURATED", "unused")
    monkeypatch.setenv("AUDIENCE__PATHS__RESULTS", "unused")
    monkeypatch.setenv("AUDIENCE__AWS__PUBLISH_METRICS", "false")
    run_step.main(["x", "--step", "weight", "--bucket", "bkt", "--scale", "0.05", "--seed", "1"])
    assert called == {"curated": "s3://bkt/curated", "results": "s3://bkt/results", "scale": 0.05}


@pytest.mark.parametrize("step", sorted(run_step.STEPS))
def test_every_step_module_has_a_run_function(step):
    module = importlib.import_module(run_step.STEPS[step])
    assert callable(module.run)
