import numpy as np
import pandas as pd
import pytest

from audience.common import checks
from audience.common.checks import DataCheckError


def test_schema_missing_column():
    with pytest.raises(DataCheckError, match="missing columns"):
        checks.check_schema(pd.DataFrame({"a": [1]}), {"a": "i", "b": "f"}, "t")


def test_schema_wrong_kind():
    with pytest.raises(DataCheckError, match="dtype"):
        checks.check_schema(pd.DataFrame({"a": [1.5]}), {"a": "i"}, "t")


def test_schema_accepts_strings():
    checks.check_schema(pd.DataFrame({"s": ["x"]}), {"s": "O"}, "t")


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_positive_finite_rejects(bad):
    with pytest.raises(DataCheckError):
        checks.check_positive_finite(pd.DataFrame({"w": [1.0, bad]}), ["w"], "t")


def test_not_null_and_unique_and_range():
    df = pd.DataFrame({"k": [1, 1], "v": [None, 2.0]})
    with pytest.raises(DataCheckError, match="null"):
        checks.check_not_null(df, ["v"], "t")
    with pytest.raises(DataCheckError, match="duplicate"):
        checks.check_unique(df, ["k"], "t")
    with pytest.raises(DataCheckError, match="range"):
        checks.check_range(df, "k", 2, 3, "t")
    with pytest.raises(DataCheckError, match="rows"):
        checks.check_row_count(df, "t", minimum=3)
