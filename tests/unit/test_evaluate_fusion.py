import numpy as np
import pandas as pd
import pytest

from audience.evaluate.fusion import accuracy_table, merge_quality


def test_merge_quality_perfect_and_split():
    owner = np.array([1, 1, 2, 2, 3])
    perfect = merge_quality(owner, np.array([10, 10, 20, 20, 30]))
    assert perfect["pair_f1"] == 1.0 and perfect["adjusted_rand_index"] == 1.0
    glued = merge_quality(owner, np.ones(5, int))
    assert glued["pair_recall"] == 1.0 and glued["pair_precision"] == pytest.approx(0.2)


def test_accuracy_table_ignores_panel_devices():
    demo = pd.DataFrame(
        {
            "device_id": [1, 2, 3],
            "method": "nn",
            "label_source": ["panel", "model", "model"],
            **{
                f"{t}{s}": v
                for t, v in [("age_group", "65+"), ("gender", "male"), ("region", "west")]
                for s in ("", "_device")
            },
        }
    )
    truth = pd.DataFrame(
        {
            "device_id": [1, 2, 3],
            "age_group": ["15-24", "65+", "15-24"],
            "gender": "male",
            "region": "west",
        }
    )
    t = accuracy_table(demo, truth).set_index(["target", "stage"])
    assert t.loc[("age_group", "device"), "accuracy"] == 0.5
    assert t.loc[("gender", "merged"), "accuracy"] == 1.0
    assert (t["n_devices"] == 2).all()
