"""Write a tiny fake ATUS extract with the same layout as the real multi-year files.

Tests and CI use this so they never need the real (uncommitted) BLS files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_fake_atus(folder: Path, n: int = 400, seed: int = 0) -> Path:
    """Create ``atussum_0324.dat`` and ``atuscps_0324.dat`` in ``folder`` and return it."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    case = 20030100000000 + np.arange(n) * 7
    age = rng.integers(15, 86, n)
    summ = pd.DataFrame(
        {
            "TUCASEID": case,
            "TUFNWGTP": rng.uniform(1e6, 2e7, n),
            "TEAGE": age,
            "TESEX": rng.integers(1, 3, n),
            "GTMETSTA": rng.choice([1, 2, 3], n, p=[0.8, 0.15, 0.05]),
            "t120303": rng.poisson(2 + age * 2, n),
            "t120304": rng.poisson(0.2, n),
            "t010101": rng.integers(300, 600, n),  # sleep, ignored
        }
    )
    summ.loc[0, "TUFNWGTP"] = 0  # a zero-weight respondent that the loader must drop
    summ.to_csv(folder / "atussum_0324.dat", index=False)

    members = rng.integers(1, 4, n)
    cps = pd.DataFrame(
        {
            "TUCASEID": np.repeat(case, members),
            "TULINENO": np.concatenate([np.arange(1, m + 1) for m in members]),
            "GEREG": np.repeat(rng.integers(1, 5, n), members),
        }
    )
    cps.to_csv(folder / "atuscps_0324.dat", index=False)
    return folder
