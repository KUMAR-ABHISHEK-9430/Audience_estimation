"""Load and clean the respondent-level ATUS fields the generator needs.

The ATUS multi-year files are comma-separated text with a header row. Column names
change slightly across releases (for example the final weight is ``TUFINLWGT`` in
older releases and ``TUFNWGTP`` in newer multi-year files), so this loader accepts a
short list of candidates for each field and fails with a clear message if none is
present. Always confirm the choice against the data dictionary shipped with the files.

Checked against the 2003-2024 multi-year files (``atussum_0324.dat``, ``atuscps_0324.dat``):

- The final weight is ``TUFNWGTP``. It is ``-1`` for every 2020 respondent; those people
  only have ``TU20FWGT`` (the weight built with the 2020 pandemic method). So the weight is
  taken from the first candidate column that is positive for each respondent.
- ``GEMETSTA`` (1990 metro definitions, early years) and ``GTMETSTA`` (2000/2010
  definitions) are in the summary file; ``-1`` means blank.
- ``GEREG`` is only in the ATUS-CPS file.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from audience.common.checks import DataCheckError, check_not_null, check_positive_finite
from audience.common.io import fetch, join
from audience.common.logging import get_logger
from audience.generate.schema import AGE_BINS, AGE_GROUPS, GENDERS, REGIONS

log = get_logger(__name__)

WEIGHT_CANDIDATES = ["TUFINLWGT", "TUFNWGTP", "TU20FWGT"]
METRO_CANDIDATES = ["GTMETSTA", "GEMETSTA"]
TV_COLUMNS = ["t120303", "t120304"]  # TV (not religious) + TV religious, minutes on diary day
REGION_CODES = dict(zip([1, 2, 3, 4], REGIONS, strict=True))
SEX_CODES = {1: "male", 2: "female"}
METRO_CODES = {1: "metro", 2: "nonmetro"}  # 3 = not identified -> "unknown"


def _coalesce_weight(summ: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    """Return each respondent's weight from the first candidate column that is positive.

    Returns the weights and how many respondents took their weight from each column.
    """
    present = [c for c in WEIGHT_CANDIDATES if c in summ.columns]
    if not present:
        raise DataCheckError(f"ATUS: no final weight column found; looked for {WEIGHT_CANDIDATES}")
    weight = pd.Series(np.nan, index=summ.index)
    used: dict[str, int] = {}
    for col in present:
        take = weight.isna() & (summ[col] > 0)
        weight[take] = summ.loc[take, col].astype(float)
        used[col] = int(take.sum())
    return weight.fillna(0.0), used


def age_group(age: np.ndarray | pd.Series) -> pd.Series:
    """Map ages to the six reporting age groups (15-24 ... 65+).

    Example:
        >>> list(age_group(pd.Series([15, 34, 70])))
        ['15-24', '25-34', '65+']
    """
    return pd.Series(pd.cut(np.asarray(age), bins=AGE_BINS, labels=AGE_GROUPS, right=False)).astype(
        str
    )


def _read_cps_households(path: Path, wanted: list[str], chunksize: int = 200_000) -> pd.DataFrame:
    """Read a few columns from the large ATUS-CPS file, one row per household.

    The file is over 1 GB with hundreds of columns, so it is read in chunks and
    each chunk is cut down to the wanted columns and one row per ``TUCASEID``
    before the next one is read. Peak memory stays near one chunk.

    Args:
        path: ATUS-CPS ``.dat`` file (comma separated, with a header row).
        wanted: Columns to keep; any that the file does not have are skipped.
        chunksize: Rows per chunk.

    Returns:
        One row per ``TUCASEID`` with the wanted columns that exist.
    """
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in wanted if c in header]
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        # Region and metro status are household-level, so any row of the household works.
        parts.append(chunk.groupby("TUCASEID", as_index=False).first())
    cps = pd.concat(parts, ignore_index=True)
    # A household can straddle two chunks; keep its first row.
    return cps.groupby("TUCASEID", as_index=False).first()


def load_atus(atus_dir: str | Path, summary_file: str, cps_file: str) -> pd.DataFrame:
    """Read the ATUS Activity Summary and ATUS-CPS files into one clean respondent table.

    Args:
        atus_dir: Folder that holds the raw files.
        summary_file: Activity Summary file name (one row per respondent).
        cps_file: ATUS-CPS file name (one row per household member). Only used for
            region when the summary file has no ``GEREG`` column.

    Returns:
        One row per respondent with columns ``tucaseid``, ``weight``, ``age``,
        ``gender``, ``region``, ``metro`` and ``tv_minutes_day``.

    Raises:
        FileNotFoundError: If a needed file is missing.
        DataCheckError: If required columns are missing or values are invalid.
    """
    with tempfile.TemporaryDirectory(prefix="atus-") as tmp:
        return _load_atus(str(atus_dir), summary_file, cps_file, tmp)


def _load_atus(atus_dir: str, summary_file: str, cps_file: str, tmp: str) -> pd.DataFrame:
    # On S3 (the Fargate generate task) each file is copied to local disk first, and the
    # 1 GB CPS file only if it is needed.
    try:
        summary_path = fetch(join(atus_dir, summary_file), tmp)
    except FileNotFoundError:
        summary_path = None
    if summary_path is None or not summary_path.exists():
        raise FileNotFoundError(
            f"ATUS summary file not found: {join(atus_dir, summary_file)}. Download it from the "
            "BLS ATUS multi-year page into data/raw/atus/."
        )
    summ = pd.read_csv(summary_path, low_memory=False)
    weight, weight_used = _coalesce_weight(summ)
    for col in ["TUCASEID", "TEAGE", "TESEX", *TV_COLUMNS]:
        if col not in summ.columns:
            raise DataCheckError(f"ATUS summary: required column {col} missing")
    log.info("ATUS summary: %d respondents, weights taken from %s", len(summ), weight_used)

    need_cps = "GEREG" not in summ.columns or not any(c in summ.columns for c in METRO_CANDIDATES)
    if need_cps:
        try:
            cps_path = fetch(join(atus_dir, cps_file), tmp)
        except FileNotFoundError:
            cps_path = None
        if cps_path is None or not cps_path.exists():
            raise FileNotFoundError(f"ATUS-CPS file not found: {join(atus_dir, cps_file)}")
        cps = _read_cps_households(cps_path, ["TUCASEID", "GEREG", *METRO_CANDIDATES])
        extra = [c for c in cps.columns if c != "TUCASEID" and c not in summ.columns]
        summ = summ.merge(cps[["TUCASEID", *extra]], on="TUCASEID", how="left")

    if "GEREG" not in summ.columns:
        raise DataCheckError("ATUS: GEREG (region) not found in summary or CPS file")

    metro = pd.Series("unknown", index=summ.index)
    for col in METRO_CANDIDATES:  # newer coding first, older fills the gaps
        if col in summ.columns:
            coded = summ[col].map(METRO_CODES)
            metro = metro.where(metro != "unknown", coded.fillna("unknown"))

    out = pd.DataFrame(
        {
            "tucaseid": summ["TUCASEID"].astype("int64"),
            "weight": weight.to_numpy(),
            "age": summ["TEAGE"].astype("int64"),
            "gender": summ["TESEX"].map(SEX_CODES),
            "region": summ["GEREG"].map(REGION_CODES),
            "metro": metro.astype(str),
            "tv_minutes_day": summ[TV_COLUMNS].clip(lower=0).sum(axis=1).astype(float),
        }
    )
    n_before = len(out)
    out = out[(out["weight"] > 0) & out["gender"].notna() & out["region"].notna()]
    out = out[(out["age"] >= 15) & (out["age"] <= 85)].reset_index(drop=True)
    if len(out) < n_before:
        log.info("ATUS: dropped %d respondents with zero weight or bad codes", n_before - len(out))

    check_not_null(out, out.columns, "atus")
    check_positive_finite(out, ["weight"], "atus")
    if not set(out["gender"]) <= set(GENDERS):
        raise DataCheckError("ATUS: unexpected gender codes")
    return out
