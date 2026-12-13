"""Run the whole generator on a tiny dataset and check every output table."""

import json
import time
from pathlib import Path

import pandas as pd

from audience.common.io import join, read_table
from audience.generate.cli import main
from audience.generate.run import run

CURATED = [
    "shows",
    "device_registry",
    "viewing_events",
    "panel_members",
    "panel_devices",
    "panel_viewing",
    "panel_reporting",
    "census_totals",
]
TRUTH = [
    "population",
    "devices",
    "show_profiles",
    "panel_selection",
    "panel_viewing_complete",
    "truth_reach",
]


def test_end_to_end(tiny_settings):
    t0 = time.time()
    counts = run(tiny_settings)
    assert time.time() - t0 < 60

    for name in CURATED:
        assert len(read_table(join(tiny_settings.paths.curated, name))) > 0, name
    for name in TRUTH:
        assert len(read_table(join(tiny_settings.paths.truth, name))) > 0, name

    pop = read_table(join(tiny_settings.paths.truth, "population"))
    assert len(pop) == counts["population"] == 3000
    members = read_table(join(tiny_settings.paths.curated, "panel_members"))
    assert "selection_prob" not in members.columns

    events = read_table(join(tiny_settings.paths.curated, "viewing_events"))
    assert len(events) == counts["viewing_events"]
    assert "person_id" not in events.columns  # the feed carries no person link
    assert events["date"].nunique() == 21
    assert Path(tiny_settings.paths.curated, "viewing_events", "date=2024-01-01").is_dir()

    pv = read_table(join(tiny_settings.paths.curated, "panel_viewing"))
    assert set(pv["mechanism"]) == {"mcar", "mar", "mnar"}

    # Reach in the truth table equals distinct person-show-weeks in the feed.
    dev = read_table(join(tiny_settings.paths.truth, "devices"))
    ev = events.merge(dev, on="device_id")
    ev["week"] = (pd.to_datetime(ev["date"]) - pd.Timestamp("2024-01-01")).dt.days // 7 + 1
    truth = read_table(join(tiny_settings.paths.truth, "truth_reach"))
    assert truth["reach"].sum() == len(ev.drop_duplicates(["person_id", "show_id", "week"]))

    census = read_table(join(tiny_settings.paths.curated, "census_totals"))
    assert census.loc[census["variable"] == "total", "count"].item() == len(pop)

    manifest = json.loads(Path(tiny_settings.paths.curated, "_manifest.json").read_text())
    assert manifest["row_counts"]["population"] == 3000


def test_same_seed_same_output(tiny_settings, tmp_path):
    run(tiny_settings)
    a = read_table(join(tiny_settings.paths.truth, "truth_reach"))
    run(tiny_settings)
    b = read_table(join(tiny_settings.paths.truth, "truth_reach"))
    pd.testing.assert_frame_equal(a, b)


def test_cli_flags(tiny_settings, monkeypatch):
    for key, value in {
        "AUDIENCE__PATHS__CURATED": tiny_settings.paths.curated,
        "AUDIENCE__PATHS__TRUTH": tiny_settings.paths.truth,
        "AUDIENCE__ATUS__DIR": tiny_settings.atus.dir,
        "AUDIENCE__GENERATE__POPULATION_FULL_SIZE": "100000",
        "AUDIENCE__GENERATE__N_SHOWS": "4",
        "AUDIENCE__GENERATE__N_WEEKS": "2",
    }.items():
        monkeypatch.setenv(key, value)
    main(["--scale", "0.01", "--seed", "1"])
    manifest = json.loads(Path(tiny_settings.paths.curated, "_manifest.json").read_text())
    assert manifest["settings"]["seed"] == 1
    assert manifest["row_counts"]["population"] == 1000


def test_read_truth_entry_point(tiny_settings):
    import pytest

    from audience.evaluate.truth import read_truth

    run(tiny_settings)
    assert len(read_truth(tiny_settings, "truth_reach")) > 0
    with pytest.raises(ValueError, match="unknown truth table"):
        read_truth(tiny_settings, "viewing_events")
