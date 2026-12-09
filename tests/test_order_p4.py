"""夜間 フェーズ4 の突き合わせ（research/order_p4._cmp）。"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import order_p4 as op  # noqa: E402


def test_cmp_separates_input_change_from_pred_change(tmp_path):
    a = pd.DataFrame(dict(date=["2025-01-06", "2026-06-01", "2026-06-01"], code=["1", "1", "2"], prob=[0.1, 0.2, 0.3],
                          win_prob=0.5, inp=["x", "y", "z"]))
    b = pd.concat([a.assign(prob=[0.1, 0.25, 0.35], inp=["x", "y2", "z"]),
                   pd.DataFrame(dict(date=["2026-12-07"], code=["1"], prob=[0.4], win_prob=0.5, inp=["w"]))])
    a.to_csv(tmp_path / "a.csv.gz", index=False)
    b.to_csv(tmp_path / "b.csv.gz", index=False)
    r = op._cmp(tmp_path / "a.csv.gz", tmp_path / "b.csv.gz")
    assert r["only_b"] == 1 and r["differ"] == 2 and r["input_differ"] == 1 and r["pred_differ_same_input"] == 1
    assert r["differ_first"] == "2026-06-01" and r["only_b_dates"] == ["2026-12-07"]
