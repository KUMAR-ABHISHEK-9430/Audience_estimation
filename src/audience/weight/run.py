"""Weight the panel to census totals and write the weights plus diagnostics.

Reads ``curated/panel_members`` and ``curated/census_totals``; writes
``results/panel_weights`` and ``results/weighting_summary.json``. The true selection
probabilities are never read: the method only knows what a real panel operator would know.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.common import checks
from audience.common.config import Settings
from audience.common.io import join, read_table, write_json, write_table
from audience.common.logging import get_logger
from audience.common.metrics import publish
from audience.weight.raking import (
    effective_sample_size,
    kish_design_effect,
    margins_from_census,
    trim_and_rake,
)

log = get_logger(__name__)
RAKING_VARIABLES = ("age_group", "gender", "region")


def weight_panel(
    members: pd.DataFrame, census: pd.DataFrame, max_ratio: float = 5.0, min_ratio: float = 0.2
) -> tuple[pd.DataFrame, dict]:
    """Compute raked and trimmed weights for panel members.

    Args:
        members: ``panel_members`` table.
        census: ``census_totals`` table.
        max_ratio: Weight cap as a multiple of the mean weight.
        min_ratio: Weight floor as a multiple of the mean weight.

    Returns:
        ``(weights, summary)``: one row per person (``person_id``, ``base_weight``,
        ``weight``) and a dict of diagnostics.
    """
    margins = margins_from_census(census, RAKING_VARIABLES)
    total = float(census.loc[census["variable"] == "total", "count"].sum())
    base = np.full(len(members), total / len(members))  # equal design weights
    result, cycles = trim_and_rake(members, margins, max_ratio=max_ratio, min_ratio=min_ratio)
    weights = pd.DataFrame(
        {
            "person_id": members["person_id"].to_numpy(),
            "base_weight": base,
            "weight": result.weights.to_numpy(),
        }
    )
    w = weights["weight"].to_numpy()
    summary = {
        "n_panel": len(members),
        "population_total": total,
        "raking_variables": list(RAKING_VARIABLES),
        "converged": result.converged,
        "rake_iterations": result.iterations,
        "trim_cycles": cycles,
        "max_rel_margin_error": result.max_rel_error,
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
        "weight_max_over_mean": float(w.max() / w.mean()),
        "design_effect": kish_design_effect(w),
        "effective_sample_size": effective_sample_size(w),
    }
    return weights, summary


def run(settings: Settings) -> dict:
    """Read the panel and census tables, weight the panel, write results."""
    cur, res = settings.paths.curated, settings.paths.results
    members = read_table(join(cur, "panel_members"))
    census = read_table(join(cur, "census_totals"))
    checks.check_row_count(members, "panel_members", minimum=10)

    weights, summary = weight_panel(
        members, census, settings.weight.max_ratio, settings.weight.min_ratio
    )
    checks.check_not_null(weights, weights.columns, "panel_weights")
    checks.check_positive_finite(weights, ["weight"], "panel_weights")
    checks.check_unique(weights, ["person_id"], "panel_weights")

    write_table(weights, join(res, "panel_weights"))
    write_json(summary, join(res, "weighting_summary.json"))
    log.info(
        "weighted %d panel members: deff %.2f, ESS %.0f, converged=%s",
        summary["n_panel"],
        summary["design_effect"],
        summary["effective_sample_size"],
        summary["converged"],
    )
    publish(
        settings,
        "weight",
        {
            "PanelSize": summary["n_panel"],
            "WeightMaxOverMean": summary["weight_max_over_mean"],
            "DesignEffect": summary["design_effect"],
        },
    )
    return summary


def main(argv: list[str] | None = None) -> dict:
    """Console entry point: ``audience-weight --scale 0.01``."""
    from audience.common.cli import main_for

    return main_for(run, "audience-weight", "Rake panel weights to census totals.", argv)
