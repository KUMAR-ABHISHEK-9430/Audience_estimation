"""Simulate weekly viewing of every show by every synthetic person.

The simulation runs in blocks of people so memory stays bounded at full size. For each
block it writes digital-feed sessions, adds to the true weekly reach counts, and keeps
the sessions of panel members so the panel tables can be built afterwards.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from audience.generate.network import Network
from audience.generate.schema import AGE_GROUPS, DEVICE_TYPES, GENDERS, REGIONS

N_CELLS = len(AGE_GROUPS) * len(GENDERS) * len(REGIONS)
SEASON_PERIOD_WEEKS = 13
# Share of sessions starting in each hour of the day: low overnight, peak 8-10 pm.
_HOUR_WEIGHTS = np.array(
    [2, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 6, 8, 10, 12, 12, 9, 5], dtype=float
)
HOUR_PROBS = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()


@dataclass
class ViewingResult:
    """Outputs of :func:`simulate_viewing` that are not streamed to storage."""

    truth_reach: pd.DataFrame
    panel_events: pd.DataFrame
    n_events: int


def cell_index(age_group: pd.Series, gender: pd.Series, region: pd.Series) -> np.ndarray:
    """Encode (age group, gender, region) as one integer in ``[0, 48)``."""
    a = pd.Categorical(age_group, categories=AGE_GROUPS).codes
    g = pd.Categorical(gender, categories=GENDERS).codes
    r = pd.Categorical(region, categories=REGIONS).codes
    if (a < 0).any() or (g < 0).any() or (r < 0).any():
        raise ValueError("unknown age group, gender or region label")
    return (a * len(GENDERS) + g) * len(REGIONS) + r


def static_logits(
    persons: pd.DataFrame, shows: pd.DataFrame, tv_mean: float, tv_std: float
) -> np.ndarray:
    """Return the week-independent part of each person's log-odds of watching each show.

    Shape is ``(n_persons, n_shows)``. The log-odds add up: show popularity, closeness of
    the person's age to the show's target age, a gender skew, a regional boost, and the
    person's ATUS TV minutes (standardised on the log scale).
    """
    age = persons["age"].to_numpy(dtype=float)[:, None]
    female = np.where(persons["gender"].to_numpy() == "female", 0.5, -0.5)[:, None]
    z_tv = ((np.log1p(persons["tv_minutes_day"].to_numpy()) - tv_mean) / tv_std)[:, None]
    region_idx = pd.Categorical(persons["region"], categories=REGIONS).codes
    region_boost = shows[[f"coef_region_{r}" for r in REGIONS]].to_numpy().T[region_idx]

    s = {c: shows[c].to_numpy()[None, :] for c in shows.columns if c.startswith("coef_")}
    centre = shows["age_center"].to_numpy()[None, :]
    age_fit = np.exp(-0.5 * ((age - centre) / s["coef_age_width"]) ** 2) - 0.5
    return (
        s["coef_base"]
        + s["coef_age_strength"] * age_fit
        + s["coef_female"] * female
        + region_boost
        + s["coef_tv"] * z_tv
    )


def week_effect(shows: pd.DataFrame, week: int) -> np.ndarray:
    """Return the log-odds shift for every show in a 0-based week (trend plus seasonality)."""
    return shows["coef_trend"].to_numpy() * week + shows["coef_season_amp"].to_numpy() * np.sin(
        2 * np.pi * week / SEASON_PERIOD_WEEKS + shows["coef_season_phase"].to_numpy()
    )


def simulate_viewing(
    population: pd.DataFrame,
    devices: pd.DataFrame,
    shows: pd.DataFrame,
    panel_person_ids: np.ndarray,
    n_weeks: int,
    start_date: str,
    chunk_size: int,
    rng: np.random.Generator,
    write_events: Callable[[pd.DataFrame, int], None],
    network: Network | None = None,
    net_rng: np.random.Generator | None = None,
) -> ViewingResult:
    """Simulate viewing sessions for ``n_weeks`` and stream them to ``write_events``.

    Args:
        population: The ``population`` table.
        devices: The ``devices`` table (sorted by ``person_id``).
        shows: The ``shows`` table.
        panel_person_ids: ``person_id`` values of panel members.
        n_weeks: Number of weeks to simulate.
        start_date: ISO date of the first day of week 1.
        chunk_size: Number of persons simulated at once.
        rng: Random generator.
        write_events: Called once per block with the block's ``viewing_events`` rows
            and the block number.
        network: Home and public connections used for each session's ``ip_hash``.
            Built with a fixed seed when not given (handy in tests).
        net_rng: Random generator for the IP draws. It is separate from ``rng`` so that
            adding the IP column did not change any other generated value.

    Returns:
        A :class:`ViewingResult` with the true reach table and the panel members' sessions.
    """
    n_shows = len(shows)
    start = np.datetime64(start_date, "D")
    if network is None:
        network = Network.build(len(population), np.random.default_rng(0))
    if net_rng is None:
        net_rng = np.random.default_rng(1)
    dev_type_idx = pd.Categorical(devices["device_type"], categories=DEVICE_TYPES).codes
    log_tv = np.log1p(population["tv_minutes_day"].to_numpy())
    tv_mean, tv_std = float(log_tv.mean()), float(log_tv.std() or 1.0)

    # Device lookup: devices are sorted by person, so each person owns a contiguous slice.
    dev_person = devices["person_id"].to_numpy()
    dev_ids = devices["device_id"].to_numpy()
    pid = population["person_id"].to_numpy()
    first = np.searchsorted(dev_person, pid, side="left")
    count = np.searchsorted(dev_person, pid, side="right") - first
    is_tv = devices["device_type"].to_numpy() == "tv"
    # Index of each person's first TV device, or -1 if they have none.
    first_tv = np.full(len(population), -1)
    tv_owner_rows = np.flatnonzero(is_tv)
    owner_pos = np.searchsorted(pid, dev_person[tv_owner_rows])
    owners, first_hit = np.unique(owner_pos, return_index=True)
    first_tv[owners] = tv_owner_rows[first_hit]

    cells = cell_index(population["age_group"], population["gender"], population["region"])
    youth = (85 - np.clip(population["age"].to_numpy(), 15, 85)) / 70.0 - 0.5
    is_panel = np.isin(pid, panel_person_ids)
    duration = shows["duration_min"].to_numpy()
    stream_share = shows["streaming_share"].to_numpy()

    reach = np.zeros((n_weeks, n_shows * N_CELLS), dtype=np.int64)
    panel_parts: list[pd.DataFrame] = []
    n_events = 0

    for block, lo in enumerate(range(0, len(population), chunk_size)):
        hi = min(lo + chunk_size, len(population))
        base = static_logits(population.iloc[lo:hi], shows, tv_mean, tv_std)
        frames = []
        for week in range(n_weeks):
            p = 1.0 / (1.0 + np.exp(-(base + week_effect(shows, week)[None, :])))
            watch_p, watch_s = np.nonzero(rng.random(p.shape) < p)
            watch_p += lo
            reach[week] += np.bincount(
                watch_s * N_CELLS + cells[watch_p], minlength=n_shows * N_CELLS
            )

            # Sessions: each watcher-week has 1 to 5 sessions on random days of the week.
            k = 1 + np.minimum(rng.poisson(0.7, len(watch_p)), 4)
            sp, ss = np.repeat(watch_p, k), np.repeat(watch_s, k)
            n = len(sp)
            day = rng.integers(0, 7, n)
            p_stream = np.clip(stream_share[ss] + 0.3 * youth[sp], 0.02, 0.98)
            streaming = (rng.random(n) < p_stream) | (first_tv[sp] < 0)
            dev_row = np.where(
                streaming,
                first[sp] + (rng.random(n) * count[sp]).astype(np.int64),
                first_tv[sp],
            )
            minutes = np.maximum(1, np.round(duration[ss] * rng.beta(2.0, 1.5, n))).astype(np.int64)
            dates = start + 7 * week + day
            hour = rng.choice(24, n, p=HOUR_PROBS)
            start_ts = dates.astype("datetime64[m]") + (hour * 60 + rng.integers(0, 60, n)).astype(
                "timedelta64[m]"
            )
            frames.append(
                pd.DataFrame(
                    {
                        "device_id": dev_ids[dev_row],
                        "show_id": shows["show_id"].to_numpy()[ss],
                        "date": np.datetime_as_string(dates, unit="D"),
                        # millisecond precision: the timestamp unit Athena reads most reliably
                        "start_ts": start_ts.astype("datetime64[ms]"),
                        "minutes": minutes,
                        "platform": np.where(streaming, "streaming", "linear_tv"),
                        "ip_hash": network.session_ips(sp, dev_type_idx[dev_row], net_rng),
                        "_person_row": sp,
                    }
                )
            )
        events = pd.concat(frames, ignore_index=True)
        in_panel = is_panel[events["_person_row"].to_numpy()]
        panel_parts.append(
            events.loc[in_panel, ["show_id", "date", "minutes"]].assign(
                person_id=pid[events.loc[in_panel, "_person_row"].to_numpy()]
            )
        )
        events = events.drop(columns="_person_row")
        n_events += len(events)
        write_events(events, block)

    truth = _reach_table(reach, shows["show_id"].to_numpy())
    panel_events = pd.concat(panel_parts, ignore_index=True)[
        ["person_id", "show_id", "date", "minutes"]
    ]
    return ViewingResult(truth_reach=truth, panel_events=panel_events, n_events=n_events)


def _reach_table(reach: np.ndarray, show_ids: np.ndarray) -> pd.DataFrame:
    """Turn the ``(week, show * cell)`` count matrix into the long ``truth_reach`` table."""
    n_weeks = reach.shape[0]
    n_shows = len(show_ids)
    week, flat = np.meshgrid(np.arange(n_weeks), np.arange(n_shows * N_CELLS), indexing="ij")
    show_pos, cell = np.divmod(flat.ravel(), N_CELLS)
    age_pos, rest = np.divmod(cell, len(GENDERS) * len(REGIONS))
    gender_pos, region_pos = np.divmod(rest, len(REGIONS))
    return pd.DataFrame(
        {
            "show_id": show_ids[show_pos],
            "week": week.ravel().astype("int64") + 1,
            "age_group": np.asarray(AGE_GROUPS)[age_pos],
            "gender": np.asarray(GENDERS)[gender_pos],
            "region": np.asarray(REGIONS)[region_pos],
            "reach": reach.ravel(),
        }
    )
