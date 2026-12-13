from __future__ import annotations

from pathlib import Path

import pytest

from audience.common.config import load_settings
from audience.generate.atus import load_atus
from tests.fake_atus import write_fake_atus


@pytest.fixture(scope="session")
def fake_atus_dir(tmp_path_factory) -> Path:
    return write_fake_atus(tmp_path_factory.mktemp("atus"))


@pytest.fixture(scope="session")
def atus(fake_atus_dir):
    return load_atus(fake_atus_dir, "atussum_0324.dat", "atuscps_0324.dat")


@pytest.fixture
def tiny_settings(tmp_path, fake_atus_dir):
    """Settings for a run small enough to finish in a few seconds."""
    env = {
        "AUDIENCE__PATHS__CURATED": str(tmp_path / "curated"),
        "AUDIENCE__PATHS__TRUTH": str(tmp_path / "truth"),
        "AUDIENCE__PATHS__RESULTS": str(tmp_path / "results"),
        "AUDIENCE__ATUS__DIR": str(fake_atus_dir),
        "AUDIENCE__GENERATE__POPULATION_FULL_SIZE": "300000",
        "AUDIENCE__GENERATE__PANEL_FULL_SIZE": "20000",
        "AUDIENCE__GENERATE__N_SHOWS": "8",
        "AUDIENCE__GENERATE__N_WEEKS": "3",
        "AUDIENCE__GENERATE__PERSON_CHUNK_SIZE": "1200",
    }
    return load_settings(env=env, scale=0.01, seed=123)
