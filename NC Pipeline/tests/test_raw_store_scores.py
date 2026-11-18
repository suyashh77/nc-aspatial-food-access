"""The handover file: raw per-store dimension scores, no 1e-6 SE floor, B from per-review sentiment."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_drive_package import DIMS, raw_store_scores  # noqa: E402


def _stage6(n, mean, se):
    row = {"store_id": [1, 2]}
    for d in DIMS:
        row.update({f"{d}_n_reviews": n, f"{d}_raw_mean_signal": mean, f"{d}_raw_se_signal": se})
    return pd.DataFrame(row)


def test_raw_store_scores():
    stores = pd.DataFrame({"store_id": [1, 2, 3], "store_name": ["x", "y", "z"]})
    a = _stage6([1.0, 4.0], [1.0, 0.25], [1e-6, 0.4146])             # store 1: one review, floored SE
    frozen = _stage6([3.0, np.nan], [1.0, np.nan], [1e-6, np.nan])    # store 1: three identical reviews
    reviews = pd.DataFrame({"store_id": [1, 1, 2], **{f"b_{d}": [0.5, -0.5, np.nan] for d in DIMS}})

    t = raw_store_scores(stores, a, frozen, reviews).set_index("store_id")

    assert len(t) == 3 and t.loc[3, "Availability_A_n"] == 0          # every store kept; none = 0 reviews
    assert np.isnan(t.loc[1, "Availability_A_se"])                     # n = 1: no SE, not 1e-6
    assert t.loc[1, "Availability_A_frozen_se"] == 0.0                 # the floor stood in for SD 0
    assert t.loc[2, "Availability_A_se"] == 0.4146
    assert t.loc[1, "Availability_B_n"] == 2 and t.loc[1, "Availability_B_mean"] == 0.0
    assert abs(t.loc[1, "Availability_B_se"] - 0.5 / np.sqrt(2)) < 1e-12
    assert t.loc[2, "Availability_B_n"] == 0 and np.isnan(t.loc[2, "Availability_B_mean"])
    assert list(t.columns[-3:]) == ["Acceptability_B_n", "Acceptability_B_mean", "Acceptability_B_se"]
