"""Read and write Parquet tables on local disk or S3 with the same code.

Paths are plain strings. A path that starts with ``s3://`` is handled by PyArrow's
built-in S3 filesystem, which picks up credentials from the standard AWS chain
(for example an ``aws login`` session). Nothing here stores credentials.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs

# Files a partitioned write keeps open at once (pyarrow's default is 1024).
MAX_OPEN_FILES = 16


def join(base: str, *parts: str) -> str:
    """Join path parts with ``/`` for both local paths and S3 URIs.

    Example:
        >>> join("s3://bucket/curated", "population")
        's3://bucket/curated/population'
    """
    out = base.rstrip("/")
    for part in parts:
        out = f"{out}/{part.strip('/')}"
    return out


def _filesystem(path: str) -> tuple[pafs.FileSystem, str]:
    if path.startswith("s3://"):
        return pafs.FileSystem.from_uri(path)
    # Forward slashes on every OS, so callers can split off the parent folder
    # with "/" (a Windows path would otherwise keep its backslashes).
    return pafs.LocalFileSystem(), Path(path).resolve().as_posix()


def clear(path: str) -> None:
    """Delete a table directory if it exists, so a rerun does not mix old and new files."""
    if path.startswith("s3://"):
        fs, inner = _filesystem(path)
        info = fs.get_file_info(inner)
        if info.type != pafs.FileType.NotFound:
            fs.delete_dir(inner)
    elif Path(path).exists():
        shutil.rmtree(path)


def write_table(
    df: pd.DataFrame,
    path: str,
    partition_cols: list[str] | None = None,
    part_name: str = "part-0",
    overwrite: bool = True,
) -> None:
    """Write a DataFrame as Parquet, optionally Hive-partitioned (``date=2024-01-01/``).

    Args:
        df: Data to write.
        path: Table directory, local or ``s3://``.
        partition_cols: Columns to partition by. Partition columns are stored in the
            directory names, not in the files.
        part_name: File name prefix. Use a different prefix per chunk to append.
        overwrite: If True, delete the table directory first.
    """
    if overwrite:
        clear(path)
    fs, inner = _filesystem(path)
    fs.create_dir(inner, recursive=True)
    if partition_cols:
        # Write one partition at a time. Unsorted, every partition stays open at once, and on
        # S3 each open file holds its own upload buffer: 546 partitions of panel_viewing
        # needed over 4 GB. A stable sort keeps the row order inside each partition.
        df = df.sort_values(partition_cols, kind="stable")
    table = pa.Table.from_pandas(df, preserve_index=False)
    ds.write_dataset(
        table,
        inner,
        filesystem=fs,
        format="parquet",
        partitioning=partition_cols,
        partitioning_flavor="hive" if partition_cols else None,
        basename_template=f"{part_name}-{{i}}.parquet",
        existing_data_behavior="overwrite_or_ignore",
        max_open_files=MAX_OPEN_FILES,
        use_threads=False,  # threads can reorder rows and split a partition over several files
    )


def read_table(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet table (partitioned or not) into pandas.

    Hive partition columns come back as strings, e.g. ``date`` as ``"2024-01-01"``.
    """
    fs, inner = _filesystem(path)
    dataset = ds.dataset(
        inner,
        filesystem=fs,
        format="parquet",
        partitioning="hive",
    )
    df = dataset.to_table(columns=columns).to_pandas()
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(str)
    return df


def write_json(obj: object, path: str) -> None:
    """Write a small JSON document (for example a run manifest) locally or to S3."""
    import json

    fs, inner = _filesystem(path)
    fs.create_dir(inner.rsplit("/", 1)[0], recursive=True)
    with fs.open_output_stream(inner) as fh:
        fh.write(json.dumps(obj, indent=2, default=str).encode("utf-8"))


def write_csv(df: pd.DataFrame, path: str) -> None:
    """Write a small DataFrame as one CSV file (local path or ``s3://``), for quick reading."""
    import pyarrow.csv as pacsv

    fs, inner = _filesystem(path)
    fs.create_dir(inner.rsplit("/", 1)[0], recursive=True)
    with fs.open_output_stream(inner) as fh:
        pacsv.write_csv(pa.Table.from_pandas(df, preserve_index=False), fh)


def write_bytes(data: bytes, path: str) -> None:
    """Write raw bytes (e.g. a PNG figure) to a local path or ``s3://``."""
    fs, inner = _filesystem(path)
    fs.create_dir(inner.rsplit("/", 1)[0], recursive=True)
    with fs.open_output_stream(inner) as fh:
        fh.write(data)


def exists(path: str) -> bool:
    """True if a file or table directory exists, local or on S3.

    Example:
        >>> exists("/no/such/table")
        False
    """
    fs, inner = _filesystem(path)
    return fs.get_file_info(inner).type != pafs.FileType.NotFound


def fetch(path: str, dest_dir: str | Path) -> Path:
    """Return a local path for ``path``, copying it into ``dest_dir`` first if it is on S3.

    Used for raw input files that pandas reads in chunks (the ATUS files on Fargate).
    A local path is returned unchanged, so nothing is copied on a laptop.

    Example:
        >>> fetch("data/raw/atus/atussum_0324.dat", "/tmp").as_posix()
        'data/raw/atus/atussum_0324.dat'
    """
    if not path.startswith("s3://"):
        return Path(path)
    fs, inner = _filesystem(path)
    if fs.get_file_info(inner).type == pafs.FileType.NotFound:
        raise FileNotFoundError(path)
    local = Path(dest_dir) / inner.rsplit("/", 1)[-1]
    pafs.copy_files(
        inner,
        local.resolve().as_posix(),
        source_filesystem=fs,
        destination_filesystem=pafs.LocalFileSystem(),
    )
    return local
