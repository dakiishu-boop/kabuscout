"""research/parity_q4.py の突き合わせ（3 列のずれが同じ日・同じ値か）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import parity_q4 as pq  # noqa: E402


def _long(shift=0.0, extra_col_diff=False):
    rows = []
    for c in pq.KNOWN + ["days_to_ex", "rs20"]:
        for code in ("1001", "1002"):
            p = 0.5 if c in pq.KNOWN else 1.0
            v = p + 0.01 if c in pq.KNOWN and code == "1001" else p
            if c == "breadth25" and code == "1002":
                v = p + shift
            if c == "days_to_ex" and extra_col_diff:
                v = p + 2
            rows.append(dict(date="2019-01-29", code=code, col=c, prod=p, verify=v))
    rows.append(dict(date="2019-01-29", code="1003", col="rs20", prod=np.nan, verify=np.nan))
    return pd.DataFrame(rows)


def test_compare_same_and_different(tmp_path):
    for name, df in (("main", _long(extra_col_diff=True)), ("pr63", _long()), ("bad", _long(shift=0.2))):
        (tmp_path / name).mkdir()
        df.to_parquet(tmp_path / name / "parity_long.parquet")
    r = pq.compare([str(tmp_path / n / "parity_long.parquet") for n in ("main", "pr63", "bad")])
    assert r["main_vs_pr63"]["all_three_same"] is True
    assert r["main_vs_pr63"]["other_columns_mismatch"] == {"main": {"days_to_ex": 2}, "pr63": {}}
    assert r["main_vs_bad"]["all_three_same"] is False
    assert r["main_vs_bad"]["breadth25"]["only_b"] == 1
