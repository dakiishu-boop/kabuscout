"""§178 フクロウの比べる相手（決算の反応だけの決まり）: 買う日・売る日・外す会社・消えた会社・読む日。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from research import short_168 as V
from research import simple_178 as Q
from research import slow_167 as S


def _mkt(T=80, N=30, start="2026-12-01", seed=1):
    cal = pd.bdate_range(start, periods=T)
    c = 1000 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, (T, N)), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * 1.001
    ones = np.ones((T, N))
    return S.Mkt(cal=cal, codes=np.array([f"{1000 + k}" for k in range(N)]), o=o, c=c, seen=ones > 0, fac=ones, div=ones * 0, can=ones > 0,
                 turn20=ones * 1e9, sector=np.array(["x"] * N))


def _react(m, at):
    r = np.full(m.c.shape, np.nan)
    for (i, j), v in at.items():
        r[i, j] = v
    return r


def test_candidates_need_the_line_the_universe_and_no_exclusion():
    m = _mkt()
    r = _react(m, {(5, 0): 0.05, (5, 1): 0.049, (5, 2): 0.3, (5, 3): 0.3, (6, 4): -0.2})
    el, skip = np.ones(r.shape, bool), np.zeros(r.shape, bool)
    el[5, 2], skip[5, 3] = False, True
    assert list(zip(*np.nonzero(Q.signals(r, el, skip)))) == [(5, 0)]


def test_account_buys_the_next_open_and_sells_twenty_days_later():
    m = _mkt()
    r = _react(m, {(5, 0): 0.10, (30, 1): 0.06})
    q = Q.signals(r, np.ones(r.shape, bool), np.zeros(r.shape, bool))
    for wide in (True, False):
        x = V.simulate(m, Q.scores(r, q), q, Q.rules(0.002, wide)[1], str(m.cal[0].date()), str(m.cal[-1].date()))["trades"]
        assert [(t.j, t.i0, t.i1) for t in x.itertuples()] == [(0, 6, 26), (1, 31, 51)]
        assert x["e"].iloc[0] == pytest.approx(m.o[6, 0] * 1.001) and x["x"].iloc[0] == pytest.approx(m.o[26, 0] * 0.999)


def test_full_slots_take_the_biggest_reactions_and_never_buy_late():
    m = _mkt()
    r = _react(m, {(5, j): 0.05 + 0.01 * j for j in range(8)})
    q = Q.signals(r, np.ones(r.shape, bool), np.zeros(r.shape, bool))
    x = V.simulate(m, Q.scores(r, q), q, Q.rules(0.001, False)[1], str(m.cal[0].date()), str(m.cal[-1].date()))["trades"]
    # 余力の押さえで入り切らない1銘柄は、次の晩に回さず見送る（遅れて買わない）
    assert sorted(x["j"]) == [4, 5, 6, 7] and set(x["i0"]) == {6} and set(x["i1"]) == {26}


def test_the_owl_keeps_its_own_rule_and_only_two_things_differ():
    for wide, own in ((True, V.V2.wide), (False, V.V2.five)):
        o, s = Q.rules(own.cost, wide)
        assert o == own and replace(s, keep=own.keep, depth=own.depth) == own
        assert Q.rules(0.003, wide)[0] == replace(own, cost=0.003)


def test_power_is_the_twenty_day_return_over_the_same_night_average():
    m = _mkt()
    m.turn20[:, 1] = 5e7                                             # 小さい銘柄は +0.2%
    r = _react(m, {(5, 0): 0.10, (7, 1): 0.06, (70, 2): 0.2})        # 最後の1つは、まだ20営業日たっていない
    el = np.ones(r.shape, bool)
    q = Q.signals(r, el, np.zeros(r.shape, bool))
    p = Q.power(m, r, el, q, 0.002, m.cal[0]).set_index("code")["x"]
    f = lambda i, j: m.o[i + 21, j] / m.o[i + 1, j] - 1  # noqa: E731
    assert list(p.index) == ["1000", "1001"]
    assert p["1000"] == pytest.approx(f(5, 0) - np.mean([f(5, j) for j in range(30)]) - 0.002)
    assert p["1001"] == pytest.approx(f(7, 1) - np.mean([f(7, j) for j in range(30)]) - 0.004)
    assert list(Q.power(m, r, el, q, 0.002, m.cal[6])["code"]) == ["1001"]


def test_a_company_that_disappears_stays_in_the_result():
    m = _mkt()
    m.c[15:, 0] = m.c[14, 0] * 0.2                                    # 最後の日に大きく下げて、上場廃止（c は最後の値で埋まっている）
    m.c[14, 0] = m.c[15, 0]
    m.seen[15:, 0] = m.can[15:, 0] = False
    m.o[15:, 0] = np.nan
    r = _react(m, {(5, 0): 0.10})
    el = np.ones(r.shape, bool)
    q = Q.signals(r, el, np.zeros(r.shape, bool))
    assert Q.power(m, r, el, q, 0.0, m.cal[0])["x"].iloc[0] < -0.6
    x = V.simulate(m, Q.scores(r, q), q, Q.rules(0.002, True)[1], str(m.cal[0].date()), str(m.cal[-1].date()))["trades"]
    assert len(x) == 1 and x["x"].iloc[0] < 0.4 * x["e"].iloc[0]


def test_error_grows_when_a_month_moves_together():
    day = pd.to_datetime(["2027-01-10"] * 50 + ["2027-02-10"] * 50 + ["2027-03-10"] * 50 + ["2027-04-10"] * 50)
    rng = np.random.default_rng(0)
    alone = pd.DataFrame(dict(day=day, x=0.01 + rng.normal(0, 0.1, 200)))
    together = alone.assign(x=alone["x"] + np.repeat([0.08, -0.08, 0.08, -0.08], 50))
    assert Q.by_month(alone)[2:] == (200, 4) and abs(Q.by_month(together)[1]) < 0.6


def test_the_whole_reading_runs_on_made_up_data():
    m = _mkt(T=290, N=60)
    rng, el = np.random.default_rng(5), np.ones(m.c.shape, bool)
    r = _react(m, {(i, int(rng.integers(1, 60))): 0.05 + 0.1 * rng.random() for i in range(17, 280)})
    lists = {d: (pd.DataFrame({"code": m.codes, "elig": 1, "small": 0, "平均": rng.permutation(60)}), {}) for d in m.cal if d >= pd.Timestamp("2026-12-24")}
    txt = Q.read(m, el, r, Q.signals(r, el, np.zeros(el.shape, bool)), lists)
    assert "判定 1回目" in txt and "株価の表に無い会社: 0社" in txt and "nan" not in txt
    assert txt.count("| 25銘柄（物差し2） |") == 3 and txt.count("\n→ **") == 2 and "、11か月" in txt
    k = int(m.cal.searchsorted(pd.Timestamp("2027-12-30"), side="right"))         # 読む日が遅れても、同じ数字
    early = Q.cut(m, m.cal[k + 1], el, r, Q.signals(r, el, np.zeros(el.shape, bool)))
    assert Q.read(*early, lists) == txt


def test_holding_less_in_a_rising_market_is_not_a_loss_of_skill():
    day = pd.bdate_range("2027-01-01", "2027-03-31")
    ew = pd.Series({pd.Period("2027-01", "M"): 0.10, pd.Period("2027-02", "M"): -0.05, pd.Period("2027-03", "M"): 0.02})
    for share in (1.0, 0.6):                                          # 対象と同じ動きの株を、違う割合だけ持つ → 上乗せはどちらも 0
        end = (1 + share * ew).cumprod()
        eq = pd.Series([end[d.to_period("M")] for d in day], day)
        eq.iloc[0] = 1.0
        np.testing.assert_allclose(Q.over(dict(eq=eq, inv=pd.Series(share, day)), ew).to_numpy(), 0, atol=1e-12)


def test_nothing_is_read_before_the_day(monkeypatch):
    m = _mkt()
    r = _react(m, {})
    with pytest.raises(SystemExit, match="より前は読まない"):
        Q.read(m, r > 0, r, r > 0, {})
    monkeypatch.setattr(Q, "tables", lambda *a: pytest.fail("計算を始めた"))
    with pytest.raises(SystemExit, match="より前は読まない"):
        Q.main(["read", "--end", "2027-05-31"])


def test_verdicts():
    look = lambda s: Q.look(pd.Timestamp(s))  # noqa: E731
    assert [look(s) for s in ("2027-06-30", "2027-12-29", "2027-12-30", "2028-12-29")] == [0, 0, 1, 2]
    assert Q.verdict1(0.02, 5.0, 0).startswith("参考") and Q.verdict1(0.01, 2.1, 1).startswith("決まりの力は、いまもある")
    assert Q.verdict1(0.01, 1.9, 1).startswith("まだ") and "外す" in Q.verdict1(0.01, 1.9, 2) and "外す" in Q.verdict1(-0.01, -0.1, 1)
    x = pd.Series([0.02, 0.01, 0.03, 0.02, 0.01, 0.02])
    same = {c: x - c for c in Q.COSTS}
    assert Q.verdict2(same, 0).startswith("参考") and Q.verdict2(same, 1) == "フクロウの方が上"
    assert Q.verdict2({c: -v for c, v in same.items()}, 1).startswith("決まりの方が上")
    assert Q.verdict2({**same, 0.003: -x}, 1).startswith("見分けられない")         # コストで向きが変わる
    assert Q.verdict2({c: v * 0 + np.array([1, -1, 1, -1, 1, 0]) for c, v in same.items()}, 1).startswith("見分けられない")
