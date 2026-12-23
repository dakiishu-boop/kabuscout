"""買って持つだけの ETF の成績の計算（research/etf_hold.py）。Yahoo の値の2種類の誤りで、成績が良く見えないこと。"""
import numpy as np
import pandas as pd
import pytest

from research import etf_hold as E


def _day(n=40):
    return pd.bdate_range("2022-12-15", periods=n)


def test_same_dividend_twice_is_counted_once():
    """1489 の 2023-01 と同じ形: 正しい配当（4.83円）の2日後に、分割前の単位の 145円 がもう1回付いている。"""
    i = _day()
    c, d = pd.Series(1440.0, i), pd.Series(0.0, i)
    d["2023-01-06"], d["2023-01-10"], d["2023-01-30"] = 4.833, 145.0, 10.0
    r, notes = E.total_return(c, d)
    assert (1 + r).prod() == pytest.approx((1 + 4.833 / 1440) * (1 + 10 / 1440)) and len(notes) == 1 and "2023-01-10" in notes[0]


def test_split_reflected_too_early_is_ignored_but_a_real_fall_is_kept():
    i = _day()
    c = pd.Series(np.linspace(2000, 2100, len(i)), i)
    good = c.iloc[-1] / c.iloc[0]
    x = c.copy()
    x.iloc[10:12] /= 30
    r, notes = E.total_return(x, pd.Series(0.0, i))
    assert (1 + r).prod() == pytest.approx(good) and len(notes) == 1 and r.abs().max() < 0.02
    x = c.copy()
    x.iloc[20:] *= 0.4                                              # 戻らない下落は本物として残す
    r, notes = E.total_return(x, pd.Series(0.0, i))
    assert (1 + r).prod() == pytest.approx(good * 0.4) and not notes


def test_average_needs_all_four_and_starts_at_one():
    i = _day()
    raw = {k: pd.DataFrame({"Close": 100.0 * (1 + n / 100) ** np.arange(len(i)), "Dividends": 0.0}, index=i) for n, k in enumerate(E.HIGH)}
    w = E.average(raw, i[5:])
    assert w.iloc[0] == 1.0 and w.iloc[-1] == pytest.approx(np.mean([(1 + n / 100) ** (len(i) - 6) for n in range(4)]))
    raw.popitem()
    with pytest.raises(RuntimeError):
        E.average(raw, i)
