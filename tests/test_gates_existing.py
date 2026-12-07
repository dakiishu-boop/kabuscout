"""フェーズ3の部品（research/gates_existing.py）。作り物の株価だけで確かめる。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import gates_existing as ge  # noqa: E402


class _Store:
    def __init__(self, panel):
        self.panel = panel

    def load(self, codes=None, fields=None, **kw):
        return {k: v[codes] if codes is not None else v for k, v in self.panel.items() if fields is None or k in fields}


def _codes(panel):
    return [c for c in panel["close"].columns if not c.startswith("^")]


def test_outcomes_enter_next_open_and_match_closes(panel):
    codes = _codes(panel)
    P = ge.Prices(_Store(panel), codes)
    cal = P.cal
    rows = pd.DataFrame(dict(date=[cal[50], cal[60], cal[-1]], code=[codes[0], codes[1], codes[0]], atr=[20.0, 20.0, 20.0]))
    t, closes = ge.outcomes(rows, P, dict(tp_atr=2.0, sl_atr=1.0, horizon_days=5), "intraday")
    assert list(t["row"]) == [0, 1]  # 最後の日のシグナルは翌日が無いので結果が確定しない
    assert (t["entry_date"].to_numpy() == cal[[51, 61]].to_numpy()).all()
    assert np.isclose(t["entry"].iloc[0], panel["open"][codes[0]].iloc[51], rtol=1e-6)
    assert np.allclose(closes[:, 0], panel["close"][codes[0]].iloc[51:56].to_numpy(), rtol=1e-6)
    assert closes.shape == (5, 2)


def test_non_overlapping_skips_signals_while_holding():
    t = pd.DataFrame(dict(code=["a", "a", "a", "b"], ti=[10, 11, 20, 10], exit_days=[5, 5, 1, 3]))
    assert ge.non_overlapping(t) == 3  # a の 11日目は 10日目の保有中


def test_universe_counts():
    idx = pd.to_datetime(["2004-12-30", "2005-01-04", "2010-01-04", "2015-01-05", "2026-12-04"])
    close = pd.DataFrame({"^N225": 1.0, "1001": [np.nan, 1, 1, 1, 1], "1002": [np.nan, np.nan, np.nan, 1, 1],
                          "9999": [1, 1, np.nan, np.nan, np.nan]}, index=idx)
    r = ge.universe_counts(close, {"1001", "1002"}, "^N225")
    assert r["2005"]["codes_with_price"] == 2 and r["2010"]["codes_with_price"] == 1 and r["2015"]["codes_with_price"] == 2
    assert r["store_not_in_universe"] == 1 and r["universe_now"] == 2


def test_table_marks_pass_and_fail():
    row = dict(label="押し目", n_trades=120, non_overlapping=100, sharpe_annual=0.4, t=1.2, dsr=0.01,
               gates={k: "PASS" for k in ge.gates.ORDER}, first_failed=None)
    s = ge.table([row, dict(row, gates=dict(row["gates"], G6="FAIL"), first_failed="G6")])
    assert "（全部合格）" in s and "| G6 |" in s
