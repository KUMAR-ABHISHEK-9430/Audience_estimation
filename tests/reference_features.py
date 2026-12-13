"""Plain pandas version of the Spark feature job, for tests.

It is the specification the Spark code is checked against, and it lets tests run the
fusion step on machines without Java or Spark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from audience.fuse.features import DAYPARTS, show_column


def device_features(events: pd.DataFrame, registry: pd.DataFrame, show_ids) -> pd.DataFrame:
    e = events.copy()
    e["minutes"] = e["minutes"].astype(float)
    hour = pd.to_datetime(e["start_ts"]).dt.hour
    weekend = pd.to_datetime(e["date"]).dt.day_of_week >= 5
    g = e.groupby("device_id")
    out = pd.DataFrame(
        {
            "n_sessions": g.size(),
            "total_minutes": g["minutes"].sum(),
            "active_days": g["date"].nunique(),
            "n_ips": g["ip_hash"].nunique(),
            "_top": e.groupby(["device_id", "ip_hash"]).size().groupby("device_id").max(),
            "_streaming": e["minutes"]
            .where(e["platform"] == "streaming", 0)
            .groupby(e["device_id"])
            .sum(),
            "_weekend": e["minutes"].where(weekend, 0).groupby(e["device_id"]).sum(),
        }
    )
    for name, (lo, hi) in DAYPARTS.items():
        out[f"_{name}"] = (
            e["minutes"].where((hour >= lo) & (hour < hi), 0).groupby(e["device_id"]).sum()
        )
    by_show = e.pivot_table(index="device_id", columns="show_id", values="minutes", aggfunc="sum")
    by_show = by_show.reindex(columns=list(show_ids)).fillna(0.0)
    reg = registry[["device_id", "device_type"]].set_index("device_id")
    out = reg.join(out).join(by_show).fillna(0)
    tot = out["total_minutes"]

    def share(c):
        return np.where(tot > 0, out[c] / tot.where(tot > 0, 1), 0.0)

    res = pd.DataFrame(
        {
            "device_id": out.index.to_numpy(),
            "device_type": out["device_type"].to_numpy(),
            "n_sessions": out["n_sessions"].astype("int64").to_numpy(),
            "total_minutes": tot.astype(float).to_numpy(),
            "active_days": out["active_days"].astype("int64").to_numpy(),
            "n_ips": out["n_ips"].astype("int64").to_numpy(),
            "mean_session_minutes": np.where(
                out["n_sessions"] > 0, tot / out["n_sessions"].where(out["n_sessions"] > 0, 1), 0.0
            ),
            "top_ip_share": np.where(
                out["n_sessions"] > 0,
                out["_top"] / out["n_sessions"].where(out["n_sessions"] > 0, 1),
                0.0,
            ),
            "streaming_share": share("_streaming"),
            "weekend_share": share("_weekend"),
        }
    )
    for name in DAYPARTS:
        res[f"{name}_share"] = share(f"_{name}")
    for s in show_ids:
        res[show_column(s)] = share(s)
    return res


def device_ip_edges(events: pd.DataFrame) -> pd.DataFrame:
    return events.groupby(["device_id", "ip_hash"]).size().rename("sessions").reset_index()
