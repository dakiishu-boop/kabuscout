"""research/featcheck_q3.py の分類（PR 63 のマージ前の確認 1）を、作り物のデータで端から端まで通す。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import featcheck_q3 as fc  # noqa: E402
from kabuscout import dividends  # noqa: E402

CAL = dividends.jpx_business_days(pd.Timestamp("2016-01-04"), 900)
E = pd.Timestamp("2018-12-21")  # 期間のデータの最後の日（この先に年末年始・1/14・2/11 の休場日）


class _Store:
    def __init__(self, close, div):
        self.close, self.div = close, div

    def load(self, start=None, end=None, codes=None):
        c = self.close.loc[pd.Timestamp(start):pd.Timestamp(end), [x for x in codes if x in self.close.columns]]
        return {"close": c}

    def load_dividends(self, codes=None):
        return self.div[[c for c in codes if c in self.div.columns]]


def _setup():
    idx = CAL[CAL <= pd.Timestamp("2019-06-28")]
    close = pd.DataFrame(1000.0, index=idx, columns=["1001", "1002", "PX"])
    ex = [d for d in idx if (d.month in (12, 3) and d.day >= 25 and d.dayofweek == 2)]
    div = pd.DataFrame({"1001": pd.Series(50.0, index=pd.DatetimeIndex(ex)), "1002": pd.Series(50.0, index=pd.DatetimeIndex(ex))})
    store = _Store(close, div)
    cfg = {"universe": {"market_proxy": "PX"}}
    wins = [(pd.Timestamp("2016-01-01"), pd.Timestamp("2016-06-01"), pd.Timestamp("2018-12-10"), E)]
    w = close.loc[:E]
    fc._set_counting(True)
    o = dividends.wide_features(div, w)["days_to_ex"]
    fc._set_counting(False)
    n = dividends.wide_features(div, w)["days_to_ex"]
    keep = (w.index >= wins[0][1]) & (w.index < wins[0][2])
    return store, cfg, wins, o[keep], n[keep]


def _pool(dte):
    s = dte.stack(future_stack=True).rename("days_to_ex").reset_index()
    s.columns = ["date", "code", "days_to_ex"]
    s = s[s["code"] != "PX"]
    s["div_yield"], s["close"], s["sma75"] = 0.04, 1000.0, 1000.0
    return s.reset_index(drop=True)


def test_classify_accepts_holiday_shift_only():
    store, cfg, wins, o, n = _setup()
    A, B = _pool(o), _pool(n)
    cells, oa, ob, ca, cb, Bi = fc.raw_diff(A, B)
    assert cells and not ca and not cb
    cl = fc.classify(cells, oa, ob, Bi, cfg, store, wins)
    assert cl["fails"] == [], cl["fails"][:3]
    assert all(c["closed_weekdays"] for c in cl["cells"])


def test_classify_flags_other_columns_and_unexplained_values():
    store, cfg, wins, o, n = _setup()
    A, B = _pool(o), _pool(n)
    B.loc[B.index[5], "div_yield"] = 0.05  # 権利取りと関係ない列が変わった
    i = B.index[(B["date"] == pd.Timestamp("2017-06-01")) & (B["code"] == "1001")][0]
    B.loc[i, "days_to_ex"] = 7.0  # 祝日と関係ない日付の値が変わった
    cells, oa, ob, ca, cb, Bi = fc.raw_diff(A, B)
    cl = fc.classify(cells, oa, ob, Bi, cfg, store, wins)
    whys = [w for f in cl["fails"] for w in f["why"]]
    assert any("権利取り関連の列ではない" in w for w in whys)
    assert any("計算し直した値と合わない" in w for w in whys)
    assert np.isfinite(len(cl["cells"]))


def test_classify_explains_rows_added_by_the_dividend_net():
    store, cfg, wins, o, n = _setup()
    A, B = _pool(o), _pool(n)
    A = A[A["days_to_ex"].between(3, 50)].reset_index(drop=True)  # 緩い条件の権利取りに当たる行だけ（表の作り方と同じ）
    B = B[B["days_to_ex"].between(3, 50)].reset_index(drop=True)
    cells, oa, ob, ca, cb, Bi = fc.raw_diff(A, B)
    assert len(ob) > 0 and len(oa) == 0
    cl = fc.classify(cells, oa, ob, Bi, cfg, store, wins)
    assert cl["fails"] == [], cl["fails"][:3]
    assert all(r["side"] == "only_after" and r["ok"] for r in cl["rows"])
