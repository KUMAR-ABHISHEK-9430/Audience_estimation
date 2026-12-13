"""Spark job: weekly reach per show and demographic cell from the digital feed.

The feed covers every device, so it can count *who watched* almost exactly. What it does
not know is the viewers' demographics; those come from fusion. This job:

1. maps every session to its merged person (``results/device_persons``),
2. keeps one row per (merged person, show, week) watched,
3. spreads each merged person over the 48 age x gender x region cells using the fused
   probabilities, in two ways:

   * ``soft``: the person adds ``p(age) * p(gender) * p(region)`` to each cell;
   * ``hard``: the person adds 1 to the cell of its most likely labels.

Output ``results/digital_reach``: one row per fusion method, assignment, show, week and
cell, with ``reach`` and ``variance``. For soft assignment the variance is that of a sum of
independent yes/no draws (``sum p (1 - p)``), which gives an interval for the counting part
of the error. It knows nothing about fusion's own model error, which is what the evaluation
measures.

Run locally with ``python -m audience.estimate.digital`` (Java 17 + ``.[spark]``); on AWS it
is the Glue job ``audience-estimation-reach``.
"""

from __future__ import annotations

import argparse
import itertools
import time
from typing import TYPE_CHECKING

import pandas as pd

from audience.common.config import Settings, load_settings
from audience.common.io import join, write_table
from audience.common.logging import get_logger
from audience.fuse.model import TARGETS, prob_column
from audience.generate.schema import AGE_GROUPS, GENDERS, REGIONS

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

log = get_logger("audience.estimate.digital")

# Same order as audience.generate.viewing.cell_index: age, then gender, then region.
CELLS = list(itertools.product(AGE_GROUPS, GENDERS, REGIONS))


def person_show_weeks(events: DataFrame, device_persons: DataFrame, start_date: str) -> DataFrame:
    """One row per (merged person, show, week) with at least one session.

    Weeks are numbered from 1, starting on ``start_date`` (the same weeks as ``truth_reach``).
    """
    from pyspark.sql import functions as F

    week = (F.floor(F.datediff(F.to_date("date"), F.lit(start_date)) / 7) + 1).cast("long")
    return (
        events.select("device_id", "show_id", week.alias("week"))
        .join(device_persons, "device_id")
        .select("merged_person_id", "show_id", "week")
        .distinct()
    )


def cell_reach(psw: DataFrame, persons: DataFrame) -> pd.DataFrame:
    """Sum soft and hard cell memberships per fusion method, show and week.

    Args:
        psw: Output of :func:`person_show_weeks`.
        persons: ``results/person_demographics`` (one row per method and merged person).

    Returns:
        A pandas DataFrame in long form: ``method``, ``assignment``, ``show_id``, ``week``,
        ``age_group``, ``gender``, ``region``, ``reach``, ``variance``.
    """
    from pyspark.sql import functions as F

    joined = psw.join(persons, "merged_person_id")
    aggs = []
    for k, (a, g, r) in enumerate(CELLS):
        p = (
            F.col(prob_column("age_group", a))
            * F.col(prob_column("gender", g))
            * F.col(prob_column("region", r))
        )
        hard = ((F.col("age_group") == a) & (F.col("gender") == g) & (F.col("region") == r)).cast(
            "double"
        )
        aggs += [
            F.sum(p).alias(f"soft_{k}"),
            F.sum(p * (1 - p)).alias(f"var_{k}"),
            F.sum(hard).alias(f"hard_{k}"),
        ]
    wide = joined.groupBy("method", "show_id", "week").agg(*aggs).toPandas()

    frames = []
    for k, (a, g, r) in enumerate(CELLS):
        base = wide[["method", "show_id", "week"]].assign(age_group=a, gender=g, region=r)
        frames.append(
            base.assign(assignment="soft", reach=wide[f"soft_{k}"], variance=wide[f"var_{k}"])
        )
        frames.append(base.assign(assignment="hard", reach=wide[f"hard_{k}"], variance=0.0))
    cols = ["method", "assignment", "show_id", "week", "age_group", "gender", "region"]
    out = pd.concat(frames, ignore_index=True)[[*cols, "reach", "variance"]]
    out["show_id"] = out["show_id"].astype("int64")
    out["week"] = out["week"].astype("int64")
    out["reach"] = out["reach"].astype(float)
    out["variance"] = out["variance"].astype(float)
    return out.sort_values(cols).reset_index(drop=True)


def complete_grid(reach: pd.DataFrame, show_ids: list[int], n_weeks: int) -> pd.DataFrame:
    """Add zero rows for (show, week) pairs nobody watched, so every cell has a row.

    Example:
        >>> r = pd.DataFrame({"method": ["nn"], "assignment": ["hard"], "show_id": [1],
        ...     "week": [1], "age_group": ["15-24"], "gender": ["male"],
        ...     "region": ["west"], "reach": [3.0], "variance": [0.0]})
        >>> len(complete_grid(r, [1, 2], 1))  # 2 shows x 1 week x 48 cells
        96
    """
    keys = ["method", "assignment", "show_id", "week", "age_group", "gender", "region"]
    methods = reach["method"].unique()
    assignments = reach["assignment"].unique()
    grid = pd.DataFrame(
        list(
            itertools.product(
                methods, assignments, show_ids, range(1, n_weeks + 1), AGE_GROUPS, GENDERS, REGIONS
            )
        ),
        columns=keys,
    )
    out = grid.merge(reach, on=keys, how="left")
    return out.fillna({"reach": 0.0, "variance": 0.0})


def run(settings: Settings, spark: SparkSession | None = None) -> int:
    """Compute ``results/digital_reach`` and return its row count."""
    from pyspark.sql import functions as F

    from audience.fuse.features import get_spark

    t0 = time.time()
    spark = spark or get_spark("audience-digital-reach")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    cur, res, g = settings.paths.curated, settings.paths.results, settings.generate

    events = spark.read.option("basePath", join(cur, "viewing_events")).parquet(
        join(cur, "viewing_events", "date=*")
    )
    events = events.select(
        F.col("device_id").cast("long"), F.col("show_id").cast("long"), F.col("date").cast("string")
    )
    device_persons = spark.read.parquet(join(res, "device_persons"))
    keep = ["merged_person_id", "age_group", "gender", "region"] + [
        prob_column(t, c) for t, classes in TARGETS.items() for c in classes
    ]
    persons = spark.read.option("basePath", join(res, "person_demographics")).parquet(
        join(res, "person_demographics", "method=*")
    )
    persons = persons.select("method", *keep)
    show_ids = sorted(int(r["show_id"]) for r in spark.read.parquet(join(cur, "shows")).collect())

    psw = person_show_weeks(events, device_persons, g.start_date)
    reach = complete_grid(cell_reach(psw, persons), show_ids, g.n_weeks)
    write_table(reach, join(res, "digital_reach"))
    log.info("digital_reach: %d rows in %.1fs", len(reach), time.time() - t0)
    return len(reach)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m audience.estimate.digital",
        description="Weekly reach per show and cell from the digital feed (Spark).",
    )
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    run(load_settings(scale=args.scale, seed=args.seed))


if __name__ == "__main__":
    main()
