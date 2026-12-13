"""Create the dashboard views in Athena and export each one to CSV for Tableau Public.

Tableau Public (the free edition) cannot connect to Athena, only to files. So the views in
``sql/dashboard.sql`` are created in Athena, each view is queried once, and Athena's result
file is downloaded to ``reports/dashboard/<view>.csv``. Those CSVs are the dashboard's data
sources. Rerun this after every pipeline run to refresh them.

Run from the repository root, signed in to AWS::

    python -m audience.evaluate.dashboard            # create views, export all of them
    python -m audience.evaluate.dashboard --no-create

Each query is billed by the data it scans ($5 per TB; the 1% tables are a few MB) and the
workgroup's scan limit stops any runaway query.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from audience.common.config import Settings, load_settings
from audience.common.logging import get_logger

log = get_logger(__name__)

VIEW_RE = re.compile(r"CREATE\s+OR\s+REPLACE\s+VIEW\s+([\w.]+)", re.IGNORECASE)


def split_statements(sql: str) -> list[str]:
    r"""Split a SQL file into statements, dropping ``--`` comments and empty pieces.

    Example:
        >>> split_statements("-- a view\nCREATE VIEW v AS SELECT 1; -- done\n;")
        ['CREATE VIEW v AS SELECT 1']
    """
    no_comments = re.sub(r"--[^\n]*", "", sql)
    return [s.strip() for s in no_comments.split(";") if s.strip()]


def view_names(statements: list[str]) -> list[str]:
    """Fully qualified view names created by ``statements``, in file order.

    Example:
        >>> view_names(["CREATE OR REPLACE VIEW db.v1 AS SELECT 1", "SELECT 2"])
        ['db.v1']
    """
    return [m.group(1) for s in statements if (m := VIEW_RE.search(s))]


def run_query(athena, sql: str, workgroup: str, poll_seconds: float = 1.0) -> dict:
    """Run one statement in ``workgroup`` and wait for it.

    Returns:
        The ``QueryExecution`` dict (result location, data scanned, state).

    Raises:
        RuntimeError: If the query fails or is cancelled, with Athena's reason.
    """
    qid = athena.start_query_execution(QueryString=sql, WorkGroup=workgroup)["QueryExecutionId"]
    while True:
        q = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        state = q["Status"]["State"]
        if state == "SUCCEEDED":
            return q
        if state in ("FAILED", "CANCELLED"):
            reason = q["Status"].get("StateChangeReason", "no reason given")
            raise RuntimeError(f"Athena query {qid} {state}: {reason}\n{sql[:200]}")
        time.sleep(poll_seconds)


def download(s3, uri: str, dest: Path) -> None:
    """Copy one ``s3://bucket/key`` object to a local file."""
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(dest))


def export(
    settings: Settings,
    sql_path: str | Path = "sql/dashboard.sql",
    out_dir: str | Path = "reports/dashboard",
    create: bool = True,
    session=None,
) -> dict[str, Path]:
    """Create the views (optional) and export each to ``out_dir/<view>.csv``.

    Args:
        settings: Project settings (region and Athena workgroup).
        sql_path: File with the ``CREATE OR REPLACE VIEW`` statements.
        out_dir: Local folder for the CSV files.
        create: Run the ``CREATE`` statements first. False exports existing views.
        session: A ``boto3.Session``; the default credential chain if None.

    Returns:
        View name to local CSV path.
    """
    if session is None:
        import boto3

        session = boto3.Session(region_name=settings.aws.region)
    athena, s3 = session.client("athena"), session.client("s3")
    wg = settings.aws.athena_workgroup
    statements = split_statements(Path(sql_path).read_text())
    views = view_names(statements)
    if create:
        for s in statements:
            run_query(athena, s, wg)
        log.info("created %d views from %s", len(views), sql_path)

    out = {}
    scanned = 0
    for view in views:
        q = run_query(athena, f"SELECT * FROM {view}", wg)
        dest = Path(out_dir) / f"{view.split('.')[-1]}.csv"
        download(s3, q["ResultConfiguration"]["OutputLocation"], dest)
        scanned += q.get("Statistics", {}).get("DataScannedInBytes", 0)
        out[view] = dest
        log.info("exported %s -> %s", view, dest)
    log.info("%d views exported, %.1f MB scanned in total", len(out), scanned / 1e6)
    return out


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m audience.evaluate.dashboard",
        description="Create the Athena dashboard views and export them to CSV for Tableau.",
    )
    parser.add_argument("--sql", default="sql/dashboard.sql")
    parser.add_argument("--out", default="reports/dashboard")
    parser.add_argument("--no-create", action="store_true", help="export existing views only")
    args = parser.parse_args(argv)
    export(load_settings(), args.sql, args.out, create=not args.no_create)


if __name__ == "__main__":
    main()
