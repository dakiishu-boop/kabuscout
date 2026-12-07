"""夜間 フェーズ5・6 の集計の部品（research/robust_p5.py）。"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import robust_p5 as rp  # noqa: E402


def test_series_stats_matches_hand_calc():
    idx = pd.bdate_range("2020-01-01", periods=8)
    eq = pd.Series([100, 100, 110, 99, 108.9, 108.9, 119.79, 119.79], index=idx, dtype=float)
    s = rp.series_stats(eq)
    d = np.array([0.1, -0.1, 0.1, 0.0, 0.1])  # 最初と最後の動きの無い日を除く
    sr = d.mean() / d.std(ddof=1)
    assert s["T"] == 5 and math.isclose(s["t_stat"], sr * math.sqrt(5)) and math.isclose(s["sharpe_annual"], sr * math.sqrt(252))
    assert math.isclose(s["max_dd"], 99 / 110 - 1)
    h = d[int(math.floor(5 * 0.7)):]  # 最後の30%（gates の G4 と同じ切り方）
    assert math.isclose(s["last30_sharpe_annual"], h.mean() / h.std(ddof=1) * math.sqrt(252))


def test_dist_and_depth_rank():
    x = list(range(1, 21))
    d = rp.dist(x)
    assert d["min"] == 1 and d["max"] == 20 and d["median"] == 10.5
    assert rp.depth_rank([0.2, 0.25, 0.3, 0.35], 0.289) == 0.5
    assert rp.depth_rank([0.2, 0.289, 0.3, 0.35], 0.289) == 0.375
