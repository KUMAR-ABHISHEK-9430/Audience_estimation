"""Run the whole generator: ATUS -> population -> devices -> shows -> panel -> viewing.

Output locations (relative to the configured ``paths``):

``curated/`` (what the estimation methods may read)
    ``shows``, ``device_registry``, ``viewing_events`` (by ``date``), ``panel_members``,
    ``panel_devices``, ``panel_viewing`` (by ``mechanism`` and ``date``),
    ``panel_reporting`` (by ``mechanism``), ``census_totals``.

``truth/`` (only the evaluation module may read)
    ``population``, ``devices`` (device to person link), ``show_profiles``,
    ``panel_selection`` (``selection_prob``), ``panel_viewing_complete``, ``truth_reach``.
"""

from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from audience.common import checks
from audience.common.config import Settings
from audience.common.io import join, write_json, write_table
from audience.common.logging import get_logger
from audience.common.metrics import publish
from audience.generate import schema
from audience.generate.atus import load_atus
from audience.generate.census import census_totals
from audience.generate.devices import generate_devices
from audience.generate.network import Network
from audience.generate.panel import (
    draw_panel,
    make_missing_days,
    observed_panel_viewing,
    panel_viewing_complete,
)
from audience.generate.population import generate_population
from audience.generate.shows import generate_shows
from audience.generate.viewing import simulate_viewing

log = get_logger(__name__)

# Append new streams at the end: SeedSequence children keep their position, so existing
# tables stay identical when a stream is added.
STREAMS = ["population", "devices", "shows", "panel", "viewing", "missing", "network"]


def rngs(seed: int) -> dict[str, np.random.Generator]:
    """Return one independent random generator per generation step.

    Spawning child seeds from one ``SeedSequence`` means changing one step (say, the
    panel) does not change the random numbers drawn by any other step.
    """
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(s) for name, s in zip(STREAMS, children, strict=True)}


def scaled(full_size: int, scale: float, minimum: int = 1) -> int:
    """Scale a full-size count, never going below ``minimum``.

    Example:
        >>> scaled(2_000_000, 0.01)
        20000
    """
    return max(minimum, round(full_size * scale))


def run(settings: Settings, atus: pd.DataFrame | None = None) -> dict[str, int]:
    """Generate every synthetic table and write it as Parquet.

    Args:
        settings: Project settings (scale, seed, paths, sizes).
        atus: Pre-loaded clean ATUS table. If None, it is read from ``settings.atus``.

    Returns:
        Row count per table, also written to ``curated/_manifest.json``.
    """
    t0 = time.time()
    g = settings.generate
    cur, tru = settings.paths.curated, settings.paths.truth
    r = rngs(settings.seed)
    counts: dict[str, int] = {}

    def save(df: pd.DataFrame, base: str, name: str, partition_cols: list[str] | None = None):
        write_table(df, join(base, name), partition_cols=partition_cols)
        counts[name] = len(df)
        log.info("wrote %s: %d rows", name, len(df))

    if atus is None:
        atus = load_atus(settings.atus.dir, settings.atus.summary_file, settings.atus.cps_file)

    n_pop = scaled(g.population_full_size, settings.scale, minimum=100)
    population = generate_population(atus, n_pop, r["population"])
    checks.check_schema(population, schema.POPULATION_SCHEMA, "population")
    checks.check_not_null(population, population.columns, "population")
    checks.check_unique(population, ["person_id"], "population")
    checks.check_row_count(population, "population", n_pop, n_pop)
    save(population, tru, "population")

    devices = generate_devices(population, r["devices"])
    checks.check_schema(devices, schema.DEVICES_SCHEMA, "devices")
    checks.check_in_set(devices, "device_type", schema.DEVICE_TYPES, "devices")
    checks.check_row_count(devices, "devices", n_pop, 4 * n_pop)
    save(devices, tru, "devices")
    save(devices[["device_id", "device_type"]], cur, "device_registry")

    shows = generate_shows(g.n_shows, r["shows"])
    checks.check_schema(shows, schema.SHOWS_SCHEMA, "shows")
    save(shows, tru, "show_profiles")
    save(shows[["show_id", "show_name", "duration_min"]], cur, "shows")

    n_panel = scaled(g.panel_full_size, settings.scale, minimum=50)
    members, selection = draw_panel(population, n_panel, r["panel"])
    checks.check_row_count(members, "panel_members", minimum=max(10, n_panel // 2))
    checks.check_positive_finite(selection, ["selection_prob"], "panel_selection")
    save(members, cur, "panel_members")
    save(selection, tru, "panel_selection")
    save(devices[devices["person_id"].isin(members["person_id"])], cur, "panel_devices")

    events_path = join(cur, "viewing_events")
    write_table(pd.DataFrame(columns=list(schema.VIEWING_EVENTS_SCHEMA)), events_path)

    def write_events(df: pd.DataFrame, block: int) -> None:
        checks.check_schema(df, schema.VIEWING_EVENTS_SCHEMA, "viewing_events")
        checks.check_positive_finite(df, ["minutes"], "viewing_events")
        checks.check_in_set(df, "platform", schema.PLATFORMS, "viewing_events")
        write_table(df, events_path, ["date"], part_name=f"block-{block:04d}", overwrite=False)
        log.info("viewing_events block %d: %d sessions", block, len(df))

    result = simulate_viewing(
        population,
        devices,
        shows,
        members["person_id"].to_numpy(),
        g.n_weeks,
        g.start_date,
        g.person_chunk_size,
        r["viewing"],
        write_events,
        network=Network.build(len(population), r["network"]),
        net_rng=r["network"],
    )
    counts["viewing_events"] = result.n_events
    checks.check_row_count(pd.DataFrame(index=range(result.n_events)), "viewing_events")

    truth = result.truth_reach
    checks.check_schema(truth, schema.TRUTH_REACH_SCHEMA, "truth_reach")
    checks.check_unique(truth, ["show_id", "week", "age_group", "gender", "region"], "truth_reach")
    save(truth, tru, "truth_reach")

    complete = panel_viewing_complete(result.panel_events)
    save(complete, tru, "panel_viewing_complete", ["date"])
    dates = [str(d) for d in pd.date_range(g.start_date, periods=7 * g.n_weeks, freq="D").date]
    m = g.missing
    rates = {"mcar": m.mcar_rate, "mar": m.mar_rate, "mnar": m.mnar_rate}
    reporting = make_missing_days(members, complete, dates, rates, r["missing"])
    observed = observed_panel_viewing(complete, reporting)
    checks.check_schema(observed, schema.PANEL_VIEWING_SCHEMA | {"minutes": "i"}, "panel_viewing")
    save(reporting, cur, "panel_reporting", ["mechanism"])
    save(observed, cur, "panel_viewing", ["mechanism", "date"])

    census = census_totals(population)
    checks.check_schema(census, schema.CENSUS_SCHEMA, "census_totals")
    checks.check_positive_finite(census, ["count"], "census_totals")
    save(census, cur, "census_totals")

    manifest = {
        "settings": asdict(settings),
        "row_counts": counts,
        "seconds": round(time.time() - t0, 1),
    }
    write_json(manifest, join(cur, "_manifest.json"))
    publish(settings, "generate", {"ViewingEventsRows": counts["viewing_events"]})
    log.info("generation finished in %.1fs", manifest["seconds"])
    return counts
