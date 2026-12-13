"""The single entry point for reading truth tables."""

from __future__ import annotations

import pandas as pd

from audience.common.config import Settings
from audience.common.io import join, read_table

TRUTH_TABLES = {
    "population",
    "devices",
    "show_profiles",
    "panel_selection",
    "panel_viewing_complete",
    "truth_reach",
}


def read_truth(settings: Settings, table: str) -> pd.DataFrame:
    """Read one table from ``paths.truth``.

    Args:
        settings: Project settings.
        table: One of :data:`TRUTH_TABLES`.

    Returns:
        The table as a DataFrame.
    """
    if table not in TRUTH_TABLES:
        raise ValueError(f"unknown truth table {table!r}; choose from {sorted(TRUTH_TABLES)}")
    return read_table(join(settings.paths.truth, table))
