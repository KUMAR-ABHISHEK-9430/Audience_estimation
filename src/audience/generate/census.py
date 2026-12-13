"""Compute census-style marginal totals from the synthetic population."""

from __future__ import annotations

import pandas as pd


def census_totals(
    population: pd.DataFrame, variables: tuple[str, ...] = ("age_group", "gender", "region")
) -> pd.DataFrame:
    """Count people per level of each variable, plus one ``total`` row.

    These are the targets that raking will match the panel weights to.

    Example:
        >>> pop = pd.DataFrame({"age_group": ["15-24", "65+"], "gender": ["male", "male"],
        ...     "region": ["south", "west"]})
        >>> census_totals(pop).query("variable == 'gender'")["count"].tolist()
        [2]
    """
    parts = [pd.DataFrame({"variable": ["total"], "level": ["all"], "count": [len(population)]})]
    for var in variables:
        counts = population[var].value_counts().sort_index()
        parts.append(
            pd.DataFrame(
                {"variable": var, "level": counts.index.astype(str), "count": counts.values}
            )
        )
    out = pd.concat(parts, ignore_index=True)
    return out.astype({"count": "int64"})
