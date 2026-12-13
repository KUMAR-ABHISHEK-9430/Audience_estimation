"""Turn the long panel tables into a person-day x show matrix with features.

Each row is one panel person on one day. Target columns hold that day's minutes per show:
0 on a reported day with no viewing, NaN on an unreported (missing) day. Feature columns
hold what is known even on a missing day: demographics, day of week, and the person's own
average viewing of each show on the days they did report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from audience.generate.schema import AGE_GROUPS, METRO, REGIONS


@dataclass
class PanelMatrix:
    """Wide panel matrix for one missing-data mechanism.

    Attributes:
        keys: ``person_id`` and ``date`` for each row.
        targets: Minutes per show (columns named by ``show_id``); NaN where unknown.
        features: Numeric covariates, never NaN.
    """

    keys: pd.DataFrame
    targets: pd.DataFrame
    features: pd.DataFrame


def target_matrix(
    viewing: pd.DataFrame, reporting: pd.DataFrame, show_ids: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the person-day x show minutes matrix for one mechanism.

    Args:
        viewing: Observed ``panel_viewing`` rows for one mechanism.
        reporting: ``panel_reporting`` rows for the same mechanism.
        show_ids: Every show, so shows nobody watched still get a column.

    Returns:
        ``(keys, targets)`` aligned row by row.
    """
    keys = reporting[["person_id", "date"]].sort_values(["person_id", "date"])
    keys = keys.reset_index(drop=True)
    wide = viewing.pivot_table(
        index=["person_id", "date"], columns="show_id", values="minutes", aggfunc="sum"
    ).reindex(columns=show_ids)
    idx = pd.MultiIndex.from_frame(keys)
    targets = wide.reindex(idx).fillna(0.0).astype(float)
    reported = reporting.set_index(["person_id", "date"])["reported"].reindex(idx).to_numpy()
    targets.loc[~reported, :] = np.nan
    targets.columns = [int(c) for c in show_ids]
    return keys, targets.reset_index(drop=True)


def feature_matrix(
    keys: pd.DataFrame, targets: pd.DataFrame, members: pd.DataFrame
) -> pd.DataFrame:
    """Covariates for every person-day; uses only non-missing targets.

    Columns: age, female flag, one-hot age group / region / metro, log TV minutes, day-of-week
    one-hot, weekend flag, and the person's mean minutes per show over their observed days
    (``hab_<show_id>``, the strongest predictor: people are creatures of habit).
    """
    m = members.set_index("person_id")
    per = m.loc[keys["person_id"]].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "age": per["age"].astype(float),
            "female": (per["gender"] == "female").astype(float),
            "log_tv": np.log1p(per["tv_minutes_day"].astype(float)),
        }
    )
    for col, levels in (("age_group", AGE_GROUPS), ("region", REGIONS), ("metro", METRO)):
        for level in levels:
            out[f"{col}_{level}"] = (per[col] == level).astype(float)
    dow = pd.to_datetime(keys["date"]).dt.day_of_week.to_numpy()
    for d in range(7):
        out[f"dow_{d}"] = (dow == d).astype(float)
    out["weekend"] = (dow >= 5).astype(float)

    habit = targets.groupby(keys["person_id"].to_numpy()).mean()  # NaN-aware: observed days only
    habit = habit.reindex(keys["person_id"].to_numpy()).fillna(0.0).to_numpy()
    for j, show in enumerate(targets.columns):
        out[f"hab_{show}"] = habit[:, j]
    return out


def build(
    viewing: pd.DataFrame,
    reporting: pd.DataFrame,
    members: pd.DataFrame,
    show_ids: list[int],
) -> PanelMatrix:
    """Build keys, targets and features for one mechanism."""
    keys, targets = target_matrix(viewing, reporting, show_ids)
    return PanelMatrix(keys, targets, feature_matrix(keys, targets, members))


def hide_extra(
    targets: pd.DataFrame, rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray]:
    """Hide a random share of the *observed* person-days so methods can be scored.

    Returns:
        ``(masked_targets, hidden_rows)``: a copy with the hidden rows set to NaN, and a
        boolean array marking which rows were hidden.
    """
    observed = targets.notna().all(axis=1).to_numpy()
    hidden = observed & (rng.random(len(targets)) < rate)
    masked = targets.copy()
    masked.loc[hidden, :] = np.nan
    return masked, hidden
