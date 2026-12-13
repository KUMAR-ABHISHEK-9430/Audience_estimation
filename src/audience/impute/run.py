"""Impute missing panel days for every mechanism and method, and score the methods.

Reads ``curated/panel_viewing``, ``curated/panel_reporting``, ``curated/panel_members`` and
``curated/shows``. Writes ``results/panel_viewing_imputed`` (partitioned by ``mechanism``
and ``method``) and ``results/imputation_scores.csv``.

Scoring: for each mechanism, an extra share of *reported* person-days is hidden at random,
every method imputes them along with the truly missing days, and the hidden values are
compared with what was observed. This uses no truth data. Its blind spot is deliberate and
worth knowing: hidden-at-random days look like MCAR, so the score cannot reveal MNAR bias;
only the evaluation step (against the truth tables) can.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from audience.common import checks
from audience.common.config import Settings
from audience.common.io import clear, join, read_table, write_table
from audience.common.logging import get_logger
from audience.generate.schema import MECHANISMS
from audience.impute.matrix import build, feature_matrix, hide_extra
from audience.impute.methods import METHODS

log = get_logger(__name__)


def score(truth: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    """Error of imputed values on hidden cells, per show-day cell and per daily total.

    Returns MAE, RMSE and bias (mean of prediction minus observed) in minutes, plus the
    share of cells where "watched at least 1 minute" is predicted correctly.
    """
    t, p = truth.to_numpy(), pred.to_numpy()
    err = p - t
    day_err = p.sum(axis=1) - t.sum(axis=1)
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "bias": float(err.mean()),
        "daily_total_mae": float(np.abs(day_err).mean()),
        "watched_accuracy": float(((p >= 1) == (t >= 1)).mean()),
    }


def impute_mechanism(
    viewing: pd.DataFrame,
    reporting: pd.DataFrame,
    members: pd.DataFrame,
    show_ids: list[int],
    settings: Settings,
    rng: np.random.Generator,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Run every configured method for one mechanism.

    Returns:
        ``(imputed, scores)``: per method, the long table of observed plus imputed rows;
        and one score dict per method.
    """
    pm = build(viewing, reporting, members, show_ids)
    masked, hidden = hide_extra(pm.targets, settings.impute.holdout_rate, rng)
    # Habits must be recomputed without the hidden days, or the features would leak them.
    features = feature_matrix(pm.keys, masked, members)
    truly_missing = pm.targets.isna().all(axis=1).to_numpy()

    imputed, scores = {}, []
    for name in settings.impute.methods:
        t0 = time.time()
        filled = METHODS[name](features, masked, settings.impute, rng)
        s = score(pm.targets[hidden], filled[hidden])
        s.update(
            method=name,
            n_hidden_days=int(hidden.sum()),
            n_missing_days=int(truly_missing.sum()),
            seconds=round(time.time() - t0, 2),
        )
        scores.append(s)
        log.info("  %-8s mae %.3f rmse %.3f bias %+.3f", name, s["mae"], s["rmse"], s["bias"])

        # Final output: observed values everywhere they exist (hidden days restored), imputed
        # values only on truly missing days.
        final = pm.targets.fillna(filled)  # NaN only on truly missing days
        long = final.assign(
            person_id=pm.keys["person_id"].to_numpy(),
            date=pm.keys["date"].to_numpy(),
            imputed=truly_missing,
        )
        long = long.melt(
            id_vars=["person_id", "date", "imputed"], var_name="show_id", value_name="minutes"
        )
        long = long[long["minutes"] > 0]
        imputed[name] = long.astype({"show_id": "int64", "minutes": "float64"})[
            ["person_id", "show_id", "date", "minutes", "imputed"]
        ]
    return imputed, scores


def run(settings: Settings) -> pd.DataFrame:
    """Impute every mechanism with every method; write tables and the score table."""
    cur, res = settings.paths.curated, settings.paths.results
    members = read_table(join(cur, "panel_members"))
    show_ids = sorted(read_table(join(cur, "shows"))["show_id"].astype(int).tolist())
    viewing_all = read_table(join(cur, "panel_viewing"))
    reporting_all = read_table(join(cur, "panel_reporting"))
    unknown = set(settings.impute.methods) - set(METHODS)
    if unknown:
        raise ValueError(
            f"unknown imputation methods {sorted(unknown)}; choose from {list(METHODS)}"
        )

    rng = np.random.default_rng(np.random.SeedSequence(settings.seed).spawn(1)[0])
    out_path = join(res, "panel_viewing_imputed")
    clear(out_path)
    all_scores = []
    for mech in MECHANISMS:
        log.info("mechanism %s", mech)
        viewing = viewing_all[viewing_all["mechanism"] == mech].drop(columns="mechanism")
        reporting = reporting_all[reporting_all["mechanism"] == mech].drop(columns="mechanism")
        imputed, scores = impute_mechanism(viewing, reporting, members, show_ids, settings, rng)
        for method, df in imputed.items():
            checks.check_not_null(df, df.columns, f"panel_viewing_imputed[{mech},{method}]")
            df = df.assign(mechanism=mech, method=method)
            write_table(
                df, out_path, ["mechanism", "method"], part_name=f"{mech}-{method}", overwrite=False
            )
        all_scores += [dict(s, mechanism=mech) for s in scores]

    table = pd.DataFrame(all_scores)[
        [
            "mechanism",
            "method",
            "mae",
            "rmse",
            "bias",
            "daily_total_mae",
            "watched_accuracy",
            "n_hidden_days",
            "n_missing_days",
            "seconds",
        ]
    ]
    write_table(table, join(res, "imputation_scores"))
    _write_csv(table, join(res, "imputation_scores.csv"))
    return table


def _write_csv(df: pd.DataFrame, path: str) -> None:
    import pyarrow as pa
    import pyarrow.csv as pacsv

    from audience.common.io import _filesystem

    fs, inner = _filesystem(path)
    fs.create_dir(inner.rsplit("/", 1)[0], recursive=True)
    with fs.open_output_stream(inner) as fh:
        pacsv.write_csv(pa.Table.from_pandas(df, preserve_index=False), fh)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Console entry point: ``audience-impute --scale 0.01``."""
    from audience.common.cli import main_for

    return main_for(run, "audience-impute", "Impute missing panel days and score methods.", argv)
