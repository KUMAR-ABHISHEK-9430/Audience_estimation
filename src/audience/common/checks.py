"""Data-quality checks that run between pipeline steps and fail loudly.

Each check raises :class:`DataCheckError` with a clear message instead of
returning a flag, so a bad table can never flow silently into the next step.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


class DataCheckError(ValueError):
    """Raised when a table fails a data-quality check."""


def check_schema(df: pd.DataFrame, expected: Mapping[str, str], name: str) -> None:
    """Check that ``df`` has the expected columns with the expected dtype kinds.

    Args:
        df: Table to check.
        expected: Column name to NumPy dtype kind: ``"i"`` integer, ``"f"`` float,
            ``"b"`` bool, ``"O"`` string/object, ``"M"`` datetime. Use ``"if"`` to allow
            either integer or float.
        name: Table name used in error messages.

    Example:
        >>> check_schema(pd.DataFrame({"a": [1]}), {"a": "i"}, "demo")
    """
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataCheckError(f"{name}: missing columns {missing}")
    for col, kinds in expected.items():
        kind = df[col].dtype.kind
        if kinds == "O":
            ok = kind in "OUS" or pd.api.types.is_string_dtype(df[col])
        else:
            ok = kind in kinds
        if not ok:
            raise DataCheckError(
                f"{name}.{col}: expected dtype kind {kinds!r}, got {df[col].dtype}"
            )


def check_row_count(
    df: pd.DataFrame, name: str, minimum: int = 1, maximum: int | None = None
) -> None:
    """Check that the row count is within ``[minimum, maximum]``."""
    n = len(df)
    if n < minimum or (maximum is not None and n > maximum):
        raise DataCheckError(f"{name}: {n} rows, expected between {minimum} and {maximum}")


def check_not_null(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    """Check that the given columns contain no nulls."""
    for col in columns:
        n_null = int(df[col].isna().sum())
        if n_null:
            raise DataCheckError(f"{name}.{col}: {n_null} null values")


def check_unique(df: pd.DataFrame, columns: list[str], name: str) -> None:
    """Check that the given columns form a unique key."""
    n_dup = int(df.duplicated(subset=columns).sum())
    if n_dup:
        raise DataCheckError(f"{name}: {n_dup} duplicate rows on key {columns}")


def check_positive_finite(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    """Check that values are finite and strictly positive (for weights, minutes, counts)."""
    for col in columns:
        values = df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise DataCheckError(f"{name}.{col}: non-finite values")
        if np.any(values <= 0):
            raise DataCheckError(f"{name}.{col}: values must be > 0, min is {values.min()}")


def check_in_set(df: pd.DataFrame, column: str, allowed: Iterable[object], name: str) -> None:
    """Check that every value in ``column`` is in ``allowed``."""
    bad = set(df[column].unique()) - set(allowed)
    if bad:
        raise DataCheckError(f"{name}.{column}: unexpected values {sorted(map(str, bad))}")


def check_range(df: pd.DataFrame, column: str, low: float, high: float, name: str) -> None:
    """Check that every value in ``column`` lies in ``[low, high]``."""
    values = df[column]
    if values.min() < low or values.max() > high:
        raise DataCheckError(
            f"{name}.{column}: range [{values.min()}, {values.max()}] outside [{low}, {high}]"
        )
