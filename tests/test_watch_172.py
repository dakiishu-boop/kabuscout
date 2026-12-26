"""§172 の読みの道具: 計算してよい期間、順位の相関の決め方、線の読み方。"""
import json

import numpy as np
import pandas as pd
import pytest

from research import fast_book as F
from research import short_168 as V
from research import slow_167 as S
from research import watch_172 as W
from research import world_170 as G
from tests.test_short_168 import _random_table


def test_japan_2019_to_the_freeze_is_never_computed():
    assert list(W.sides("2012-01-04", "2018-12-31")) == ["版2"]
    assert W.sides("2026-12-25", "2027-06-30") == {"版2": V.V2, "版3 の候補": F.V3}
    for a, b in (("2019-01-04", "2026-12-18"), ("2012-01-04", "2019-01-31"), ("2026-12-24", "2027-06-30")):
        with pytest.raises(SystemExit, match="計算しない"):
            W.sides(a, b)


def _table(monkeypatch):
    d, m = _random_table(T=780, N=160)
    d["elig"] = np.ones(len(d["ii"]), bool)
    return d, m


def test_rank_correlation_is_the_same_as_overseas_and_follows_the_score(monkeypatch):
    d, m = _table(monkeypatch)
    a, b = str(m.cal[300].date()), str(m.cal[700].date())
    monkeypatch.setattr(G, "F0", a), monkeypatch.setattr(G, "F1", b)
    el, r = S.elig_wide(d, m), S.to_wide(d, d["r5"], m)
    noise = np.random.default_rng(3).normal(size=r.shape)
    sc = np.where(np.isfinite(r), np.nan_to_num(r) + 0.02 * noise, noise)
    x = W.rank_ic(d, m, sc, el, a, b)
    assert x.notna().sum() > 300
    pd.testing.assert_series_equal(x, G.rank_ic(d, m, sc, el))
    i = int(m.cal.get_loc(x.dropna().index[5]))
    one = pd.DataFrame(dict(s=sc[i], r=r[i]))[el[i]].dropna().corr(method="spearman").iloc[0, 1]
    assert abs(x.iloc[i - 300] - one) < 1e-9 and one > 0.3
    assert abs(W.rank_ic(d, m, noise, el, a, b).mean()) < 0.02
    np.testing.assert_allclose(W.rank_ic(d, m, -sc, el, a, b).dropna(), -x.dropna())


def test_one_set_runs_the_right_forms(monkeypatch):
    d, m = _table(monkeypatch)
    seen = []

    def fake(q, mk, y, hz, y0, y1, seed, every, cols):
        seen.append((seed, y0, y1))
        return q["X"][:, 3].astype("float32")
    monkeypatch.setattr(S, "walk_forward", fake)
    monkeypatch.setattr(S, "build", lambda cfg, horizons, end, events, fund: (d, m))
    a, b = str(m.cal[600].date()), str(m.cal[-1].date())
    monkeypatch.setattr(V, "DESIGN_END", b)
    out = W.one_set({}, 1, a, b)
    assert sorted({s for s, *_ in seen}) == [3, 4, 5] and list(out["day"]) == ["版2"] and not out["month"] and len(out["day"]["版2"]["ic"]) > 100
    monkeypatch.setattr(V, "DESIGN_END", "2000-01-01"), monkeypatch.setattr(W, "FREEZE", pd.Timestamp(a))
    ahead = json.loads(json.dumps(W.one_set({}, 0, a, b, workers=1)))
    assert list(ahead["day"]) == ["版2", "版3 の候補"] == list(ahead["month"]) and ahead["month"]["版2"]["orders"] > 0


def _part(k, start, end, ic, forms=("版2",), edge=0.002):
    days = pd.bdate_range(start, end)
    val = ic if callable(ic) else (lambda t: ic)
    return dict(k=k, start=start, end=end, last=end, cols=38, forms={f: f for f in forms},
                day={f: dict(ic=[[str(t.date()), val(t)] for t in days], edge=[[str(t.date()), edge + 0.001 * i] for t in days]) for i, f in enumerate(forms)},
                month={f: dict(wide=[[str(t)[:7] + "-01", 0.01 + 0.002 * i] for t in days.to_period("M").unique()], orders=5.0 + i) for i, f in enumerate(forms)} if len(forms) > 1 else {})


@pytest.mark.parametrize("end,level,hit", [("2027-06-30", 0.011, True), ("2027-06-30", 0.013, False), ("2027-12-30", 0.024, True), ("2027-12-30", 0.026, False)])
def test_lines_are_a_share_of_the_design_period(end, level, hit):
    """基準の平均 0.05 なら、6か月の線は 0.0125、12か月の線は 0.025。2026年12月の値は読みに入れない。"""
    wave = lambda t: 0.05 + 0.03 * (-1) ** (t.month + 12 * t.year)  # noqa: E731
    base = [_part(k, "2012-01-04", "2018-12-31", wave) for k in (0, 1)]
    two = ("版2", "版3 の候補")
    ahead = [_part(k, "2026-12-25", end, lambda t: 0.9 if t.year == 2026 else level + (0.01 if k else -0.01), two) for k in (0, 1)]
    txt = W.table(base + ahead)
    assert "+0.0125" in txt and "+0.0250" in txt and "平均 +0.0500" in txt
    assert ("弱った疑い" in txt) is hit and ("線には当たらない" in txt) is not hit
    assert "これで決めない" in txt and "+0.100%" in txt and "5.0 → 6.0件" in txt


def test_short_record_and_mixed_parts():
    base, two = _part(0, "2012-01-04", "2018-12-31", lambda t: 0.05 + 0.01 * (t.month % 2)), ("版2", "版3 の候補")
    assert "6か月に満たないので読まない" in W.table([base, _part(0, "2026-12-25", "2027-04-30", 0.0, two)])
    assert "前向き" not in W.table([base])
    with pytest.raises(ValueError):
        W.table([base, base])
    with pytest.raises(SystemExit):
        W.table([_part(0, "2026-12-25", "2027-06-30", 0.0, two)])
    assert [round(W.chance(1.09, 12, 0.5, x), 2) for x in (1, 0.45, 0)] == [0.03, 0.57, 0.97]
