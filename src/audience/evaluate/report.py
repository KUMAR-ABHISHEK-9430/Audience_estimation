"""Figures for the methodology write-up, saved as PNG under ``reports/figures/``.

Colours follow one fixed order: panel = blue, digital = orange, hybrid = aqua; forecast
models use the same three slots. Text stays in neutral inks; the grid is light and behind
the data.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from audience.common.config import Settings
from audience.common.io import join, write_bytes
from audience.common.logging import get_logger

log = get_logger(__name__)

SERIES = ["#257de0", "#f47230", "#00b894"]
ESTIMATOR_COLOURS = dict(zip(["panel", "digital", "hybrid"], SERIES, strict=True))
MODEL_COLOURS = dict(zip(["naive", "seasonal_naive", "lightgbm"], SERIES, strict=True))
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def _save(fig, settings: Settings, name: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    path = join(settings.paths.reports, "figures", name)
    write_bytes(buf.getvalue(), path)
    return path


def _legend(ax, colours: dict[str, str]) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(color=c, label=k) for k, c in colours.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")


def _bar_panel(ax, table: pd.DataFrame, col: str, title: str, xlabel: str) -> None:
    t = table.sort_values(col, ascending=True)
    y = np.arange(len(t))
    ax.barh(
        y,
        t[col],
        height=0.7,
        color=[ESTIMATOR_COLOURS[e] for e in t["estimator"]],
        edgecolor="white",
        linewidth=1,
    )
    ax.set_yticks(y, t["combo"], fontsize=7)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel(xlabel)
    _style(ax)


def write_figures(
    settings: Settings,
    table: pd.DataFrame,
    estimates: pd.DataFrame,
    truth: pd.DataFrame,
    forecast_scores: pd.DataFrame | None,
    backtest: pd.DataFrame | None,
) -> list[str]:
    """Write the evaluation figures and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    h = max(4.0, 0.22 * len(table) + 1)

    fig, ax = plt.subplots(figsize=(7, h))
    _bar_panel(
        ax,
        table,
        "cell_rel_rmse",
        "Error per show, week and cell (lower is better)",
        "RMSE / mean true reach",
    )
    _legend(ax, ESTIMATOR_COLOURS)
    paths.append(_save(fig, settings, "ablation_rmse.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, h))
    _bar_panel(
        ax,
        table,
        "coverage",
        "Share of 95% intervals that contain the truth",
        "coverage (target 0.95)",
    )
    ax.axvline(0.95, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    _legend(ax, ESTIMATOR_COLOURS)
    paths.append(_save(fig, settings, "ablation_coverage.png"))
    plt.close(fig)

    # Estimate vs truth for the best combination of each estimator, per show and week.
    best = table.groupby("estimator", sort=False).head(1)
    fig, axes = plt.subplots(1, len(best), figsize=(4 * len(best), 4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    totals = truth.groupby(["show_id", "week"])["reach"].sum()
    for ax, (_, row) in zip(axes, best.iterrows(), strict=True):
        sel = estimates
        for k in ["estimator", "mechanism", "imputation", "fusion", "assignment"]:
            sel = sel[sel[k] == row[k]]
        est = sel.groupby(["show_id", "week"])["estimate"].sum().reindex(totals.index)
        ax.scatter(
            totals, est, s=10, color=ESTIMATOR_COLOURS[row["estimator"]], alpha=0.6, linewidths=0
        )
        lim = float(max(totals.max(), est.max()))
        ax.plot([0, lim], [0, lim], color=TEXT_2, linewidth=1)
        ax.set_title(row["combo"], fontsize=9, loc="left")
        ax.set_xlabel("true weekly reach")
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("estimated weekly reach")
    fig.suptitle(
        "Show-week totals: best combination of each estimator",
        fontsize=10,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    paths.append(_save(fig, settings, "estimate_vs_truth.png"))
    plt.close(fig)

    if backtest is not None:
        tt = truth.groupby(["show_id", "week"])["reach"].sum().rename("true_reach").reset_index()
        bt = backtest.merge(tt, left_on=["show_id", "target_week"], right_on=["show_id", "week"])
        bt["abs_err"] = (bt["forecast"] - bt["true_reach"]).abs()
        mae = bt.groupby(["model", "target_week"])["abs_err"].mean().unstack("model")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for model, colour in MODEL_COLOURS.items():
            if model in mae:
                ax.plot(
                    mae.index,
                    mae[model],
                    color=colour,
                    linewidth=2,
                    marker="o",
                    markersize=4,
                    label=model,
                )
                ax.annotate(
                    model,
                    (mae.index[-1], mae[model].iloc[-1]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    fontsize=8,
                    color=TEXT,
                    va="center",
                )
        ax.set_title(
            "Backtest: mean absolute error of next-week reach vs truth", fontsize=10, loc="left"
        )
        ax.set_xlabel("forecast week")
        ax.set_ylabel("MAE (people)")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        paths.append(_save(fig, settings, "forecast_backtest.png"))
        plt.close(fig)

    log.info("figures: %s", paths)
    return paths
