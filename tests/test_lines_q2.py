"""止める線の候補の計算（research/lines_q2.py）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import lines_q2 as lq  # noqa: E402


def test_rolling_max_dd_by_hand():
    eq = np.array([100, 120, 90, 100, 130, 117, 140], dtype=float)
    r = lq.rolling_max_dd(eq, 3)
    # 窓 [100,120,90]→25% / [120,90,100]→25% / [90,100,130]→0 / [100,130,117]→10% / [130,117,140]→10%
    assert np.allclose(r, [0.25, 0.25, 0.0, 0.1, 0.1])
    assert np.isclose(lq.full_dd(eq), 0.25)
    assert len(lq.rolling_max_dd(eq, 10)) == 0


def test_pct_rank_direction():
    assert lq.pct_rank([0.2, 0.25, 0.3, 0.35], 0.28) == 0.5  # 浅い 0.2・0.25 の割合
    assert lq.pct_rank([0.2, 0.25, 0.3, 0.35], 0.34) == 0.75
    assert lq.pct_rank([1.0, 2.0, 3.0, 4.0], 3.0) == 0.625


def test_quantiles_keys():
    q = lq.quantiles(range(101))
    assert q["min"] == 0 and q["max"] == 100 and q["p90"] == 90 and q["p99"] == 99 and q["n"] == 101
