import pandas as pd
import pytest

from audience.common.checks import DataCheckError
from audience.generate.atus import age_group, load_atus


def test_load_fake_atus(atus):
    assert set(atus.columns) == {
        "tucaseid",
        "weight",
        "age",
        "gender",
        "region",
        "metro",
        "tv_minutes_day",
    }
    assert (atus["weight"] > 0).all()  # the zero-weight row was dropped
    assert atus["tucaseid"].is_unique
    assert set(atus["region"]) <= {"northeast", "midwest", "south", "west"}
    assert set(atus["metro"]) <= {"metro", "nonmetro", "unknown"}


def test_tv_minutes_is_sum_of_two_codes(fake_atus_dir, atus):
    raw = pd.read_csv(fake_atus_dir / "atussum_0324.dat").set_index("TUCASEID")
    row = atus.iloc[5]
    expected = raw.loc[row["tucaseid"], "t120303"] + raw.loc[row["tucaseid"], "t120304"]
    assert row["tv_minutes_day"] == expected


def test_missing_weight_column_is_loud(tmp_path, fake_atus_dir):
    df = pd.read_csv(fake_atus_dir / "atussum_0324.dat").drop(columns="TUFNWGTP")
    df.to_csv(tmp_path / "s.dat", index=False)
    (tmp_path / "c.dat").write_text((fake_atus_dir / "atuscps_0324.dat").read_text())
    with pytest.raises(DataCheckError, match="final weight"):
        load_atus(tmp_path, "s.dat", "c.dat")


def test_missing_file_is_loud(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/raw/atus"):
        load_atus(tmp_path, "nope.dat", "nope.dat")


def test_age_group_edges():
    assert list(age_group(pd.Series([15, 24, 25, 64, 65, 85]))) == [
        "15-24",
        "15-24",
        "25-34",
        "55-64",
        "65+",
        "65+",
    ]


def test_weight_falls_back_to_pandemic_weight(tmp_path, fake_atus_dir):
    df = pd.read_csv(fake_atus_dir / "atussum_0324.dat")
    df["TU20FWGT"] = -1.0
    df.loc[1:10, "TUFNWGTP"] = -1  # like 2020 respondents in the real file
    df.loc[1:10, "TU20FWGT"] = 5e6
    df.to_csv(tmp_path / "s.dat", index=False)
    (tmp_path / "c.dat").write_text((fake_atus_dir / "atuscps_0324.dat").read_text())
    out = load_atus(tmp_path, "s.dat", "c.dat")
    ids = df.loc[1:10, "TUCASEID"]
    assert (out.set_index("tucaseid").loc[ids, "weight"] == 5e6).all()
    assert len(out) == len(df) - 1  # only the row with no positive weight is dropped
