import json

import pandas as pd

from audience.common.io import _filesystem, join, read_table, write_json, write_table


def test_join():
    assert join("s3://b/x/", "/y", "z") == "s3://b/x/y/z"
    assert join("data/curated", "t") == "data/curated/t"


def test_partitioned_roundtrip_and_append(tmp_path):
    path = str(tmp_path / "t")
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "v": [1, 2]})
    write_table(df, path, ["date"])
    write_table(df.assign(v=[3, 4]), path, ["date"], part_name="b", overwrite=False)
    assert (tmp_path / "t" / "date=2024-01-01").is_dir()
    back = read_table(path).sort_values("v")
    assert back["v"].tolist() == [1, 2, 3, 4]
    assert set(back["date"]) == {"2024-01-01", "2024-01-02"}


def test_overwrite_replaces(tmp_path):
    path = str(tmp_path / "t")
    write_table(pd.DataFrame({"v": [1, 2, 3]}), path)
    write_table(pd.DataFrame({"v": [9]}), path)
    assert read_table(path)["v"].tolist() == [9]


def test_local_paths_use_forward_slashes(tmp_path):
    _, inner = _filesystem(str(tmp_path / "a" / "b.json"))
    assert "\\" not in inner
    assert inner.endswith("/a/b.json")


def test_write_json_creates_a_file_in_a_new_folder(tmp_path):
    target = tmp_path / "new" / "_manifest.json"
    write_json({"rows": 3}, str(target))
    assert target.is_file()
    assert json.loads(target.read_text()) == {"rows": 3}
