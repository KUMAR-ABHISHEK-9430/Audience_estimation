"""Spark job: turn the digital feed into one behaviour profile per device.

``viewing_events`` is the only large table in the project (billions of rows at full size),
so this is the step written in PySpark. It reads the feed once and writes two small tables:

``results/device_features``
    One row per device: activity totals, the share of its minutes spent on each show,
    on each part of the day, at weekends and on streaming, plus how spread its sessions
    are over networks. These profiles are what fusion uses to guess demographics.

``results/device_ip_edges``
    One row per (device, hashed IP) with the number of sessions, used to merge devices
    into persons.

Run it locally (Java 17 and ``pip install -e ".[spark]"`` needed)::

    python -m audience.fuse.features            # or: spark-submit src/audience/fuse/features.py

On AWS the same code runs as a Glue Spark job (``jobs/glue/spark_step.py``).
"""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING

from audience.common.config import Settings, load_settings
from audience.common.io import join
from audience.common.logging import get_logger

if TYPE_CHECKING:  # pyspark is only needed when the job runs
    from pyspark.sql import DataFrame, SparkSession

log = get_logger(__name__)

DAYPARTS = {"night": (0, 6), "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24)}


def show_column(show_id: int) -> str:
    """Name of the feature that holds a device's share of minutes on one show.

    Example:
        >>> show_column(7)
        'show_007'
    """
    return f"show_{show_id:03d}"


def device_features(events: DataFrame, registry: DataFrame, show_ids: list[int]) -> DataFrame:
    """Build one behaviour profile per registered device.

    Args:
        events: ``viewing_events`` (``device_id``, ``show_id``, ``date``, ``start_ts``,
            ``minutes``, ``platform``, ``ip_hash``).
        registry: ``device_registry`` (``device_id``, ``device_type``).
        show_ids: Every show id, so the show columns are fixed even if a show has no
            viewing in this sample.

    Returns:
        One row per device in ``registry``. Devices with no sessions get zeros.
    """
    from pyspark.sql import functions as F

    hour = F.hour("start_ts")
    weekend = F.dayofweek(F.to_date("date")).isin(1, 7)  # Spark: 1 = Sunday, 7 = Saturday
    mins = F.col("minutes").cast("double")

    def minutes_where(cond):
        return F.sum(F.when(cond, mins).otherwise(0.0))

    totals = events.groupBy("device_id").agg(
        F.count(F.lit(1)).alias("n_sessions"),
        F.sum(mins).alias("total_minutes"),
        F.countDistinct("date").alias("active_days"),
        F.countDistinct("ip_hash").alias("n_ips"),
        minutes_where(F.col("platform") == "streaming").alias("_streaming"),
        minutes_where(weekend).alias("_weekend"),
        *[
            minutes_where((hour >= lo) & (hour < hi)).alias(f"_{name}")
            for name, (lo, hi) in DAYPARTS.items()
        ],
    )
    # Share of sessions on the device's most used network: near 1 for a home TV,
    # lower for a phone that moves around.
    per_ip = events.groupBy("device_id", "ip_hash").count()
    top_ip = per_ip.groupBy("device_id").agg(F.max("count").alias("_top_ip_sessions"))

    by_show = events.groupBy("device_id").pivot("show_id", show_ids).agg(F.sum(mins)).na.fill(0.0)
    by_show = by_show.select("device_id", *[F.col(str(s)).alias(f"_m_{s}") for s in show_ids])

    total = F.col("total_minutes")

    def share(col: str):
        return F.when(total > 0, F.col(col) / total).otherwise(0.0)

    out = (
        registry.select("device_id", "device_type")
        .join(totals, "device_id", "left")
        .join(top_ip, "device_id", "left")
        .join(by_show, "device_id", "left")
        .na.fill(0)
        .select(
            "device_id",
            "device_type",
            F.col("n_sessions").cast("long"),
            F.col("total_minutes").cast("double"),
            F.col("active_days").cast("long"),
            F.col("n_ips").cast("long"),
            F.when(F.col("n_sessions") > 0, total / F.col("n_sessions"))
            .otherwise(0.0)
            .alias("mean_session_minutes"),
            F.when(F.col("n_sessions") > 0, F.col("_top_ip_sessions") / F.col("n_sessions"))
            .otherwise(0.0)
            .alias("top_ip_share"),
            share("_streaming").alias("streaming_share"),
            share("_weekend").alias("weekend_share"),
            *[share(f"_{name}").alias(f"{name}_share") for name in DAYPARTS],
            *[share(f"_m_{s}").alias(show_column(s)) for s in show_ids],
        )
    )
    return out


def device_ip_edges(events: DataFrame) -> DataFrame:
    """Count sessions per (device, hashed IP)."""
    from pyspark.sql import functions as F

    return events.groupBy("device_id", "ip_hash").agg(F.count(F.lit(1)).alias("sessions"))


def get_spark(app_name: str = "audience-fuse-features") -> SparkSession:
    """Return the active Spark session, or start a local one."""
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def run(settings: Settings, spark: SparkSession | None = None) -> dict[str, int]:
    """Read the feed, build the device tables and write them to ``results/``.

    Args:
        settings: Project settings (paths).
        spark: Spark session to use; a local one is started if None.

    Returns:
        Row counts of the two output tables.
    """
    from pyspark.sql import functions as F

    t0 = time.time()
    spark = spark or get_spark()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    cur, res = settings.paths.curated, settings.paths.results

    events = spark.read.option("basePath", join(cur, "viewing_events")).parquet(
        join(cur, "viewing_events", "date=*")
    )
    registry = spark.read.parquet(join(cur, "device_registry"))
    show_ids = sorted(r["show_id"] for r in spark.read.parquet(join(cur, "shows")).collect())

    events = events.select(
        F.col("device_id").cast("long"),
        F.col("show_id").cast("long"),
        F.col("date").cast("string"),
        "start_ts",
        "minutes",
        "platform",
        F.col("ip_hash").cast("long"),
    ).cache()

    feats = device_features(events, registry, show_ids)
    edges = device_ip_edges(events)

    counts = {}
    for name, df in [("device_features", feats), ("device_ip_edges", edges)]:
        path = join(res, name)
        # A handful of files: the tables are small (one row per device or device-IP pair).
        df.coalesce(4).write.mode("overwrite").parquet(path)
        counts[name] = spark.read.parquet(path).count()
        log.info("wrote %s: %d rows", name, counts[name])
    events.unpersist()
    log.info("device features finished in %.1fs", time.time() - t0)
    return counts


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m audience.fuse.features",
        description="Build device behaviour features from viewing_events with Spark.",
    )
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    run(load_settings(scale=args.scale, seed=args.seed))


if __name__ == "__main__":
    main()
