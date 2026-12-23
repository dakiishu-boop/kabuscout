"""§167 の研究コードの確かめ: 元の計算（autotrade.sim.run）と同じ条件で一致すること、先の情報を使わないこと、株数の直し。"""
import numpy as np
import pandas as pd
import pytest

from autotrade.sim import Market, run
from autotrade.strategy import Params
from research import slow_167 as S


def _market(T=420, N=60, seed=0, splits=False):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2010-01-04", periods=T)
    r = rng.normal(0.0003, 0.02, (T, N))
    raw_c = np.exp(np.cumsum(r, axis=0)) * rng.uniform(300, 4000, N)
    fac = np.ones((T, N))
    sp = np.ones((T, N))
    if splits:
        for j in range(0, N, 3):
            d = int(rng.integers(50, T - 50))
            sp[d, j] = 2.0
            fac[:d, j] = 2.0
            raw_c[d:, j] /= 2.0
    c = raw_c / fac
    o = c * np.exp(rng.normal(0, 0.005, (T, N)))
    h, l = np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996
    v = np.full((T, N), 1e6)
    v[rng.random((T, N)) < 0.01] = 0
    codes = [f"{1000 + j}" for j in range(N)]
    old = Market(cal=cal, codes=codes, open=o * fac, close=c * fac, splits=sp, div=None, weak=np.zeros(T, bool), weak_ma={},
                 high=h * fac, low=l * fac, volume=v, turn20=np.full((T, N), 1e9))
    new = S.Mkt(cal=cal, codes=np.array(codes), o=o, c=c, seen=np.ones((T, N), bool), fac=fac, div=np.zeros((T, N)), can=v > 0,
                turn20=np.full((T, N), 1e9), sector=np.array(["?"] * N))
    e = rng.normal(0, 1, (T, N))                       # 順位がほどよく入れ替わる点数
    x = pd.DataFrame(e).ewm(alpha=0.05).mean().to_numpy()
    score = (pd.DataFrame(x).rank(axis=1, pct=True)).to_numpy()
    elig = rng.random((T, N)) < 0.9
    return cal, old, new, score, elig


@pytest.mark.parametrize("lot,n,every,keep,depth,cost", [(1, 8, 5, 20, 30, 0.002), (100, 5, 10, 15, 25, 0.002), (1, 12, 20, 40, 40, 0.0)])
def test_same_as_autotrade_when_rules_are_the_same(lot, n, every, keep, depth, cost):
    cal, old, new, score, elig = _market()
    p = Params(n_hold=n, rebalance_every=every, keep_rank=keep, depth=depth, lot=lot, cost=cost)
    a = run(old, score, elig, p, capital=3_000_000, realistic_fills=True)["equity"]
    r = S.Rule(n=n, every=every, keep=keep, depth=depth, lot=lot, cost=cost, buy="same_open", even_cash=False, dividends=False,
               capital=3_000_000)
    res = S.simulate(new, score, elig, r, "2010-01-04", "2030-01-01")
    assert len(res["trades"]) > 30
    np.testing.assert_allclose(res["eq"].to_numpy(), a.to_numpy(), rtol=1e-9)


def test_split_does_not_change_value():
    """分割があっても、口座の値はほとんど変わらない（元の計算との差は、1株未満の切り捨てだけ）。"""
    cal, old, new, score, elig = _market(splits=True)
    p = Params(n_hold=8, rebalance_every=5, keep_rank=20, depth=30, lot=1, cost=0.002)
    a = run(old, score, elig, p, capital=30_000_000, realistic_fills=True)["equity"]
    r = S.Rule(n=8, every=5, keep=20, depth=30, buy="same_open", even_cash=False, dividends=False, capital=30_000_000)
    b = S.simulate(new, score, elig, r, "2010-01-04", "2030-01-01")["eq"]
    assert abs(b.iloc[-1] / a.iloc[-1] - 1) < 2e-3


def test_next_open_never_borrows_and_buys_after_sells():
    cal, _, new, score, elig = _market(seed=3)
    r = S.Rule(n=10, every=5, keep=15, depth=40, capital=1_000_000)
    res = S.simulate(new, score, elig, r, "2010-01-04", "2030-01-01")
    assert (res["inv"] <= 1 + 1e-9).all() and res["inv"].iloc[10:].mean() > 0.9
    tr = res["trades"]
    # 売りの判断の日（5日おきの引け後）の翌日に売り、その次の日に買う
    assert set((tr["i1"] % 5).unique()) <= {1, 2, 3} and (tr["i1"] % 5 == 1).mean() > 0.9
    later = tr[tr["i0"] > 5]
    assert set((later["i0"] % 5).unique()) <= {1, 2}


def test_forward_return_counts_only_dividends_of_the_holder():
    cal = pd.bdate_range("2020-01-06", periods=12)
    o = pd.DataFrame({"a": np.full(12, 100.0)}, index=cal)
    div = pd.DataFrame({"a": np.zeros(12)}, index=cal)
    div.iloc[5] = 3.0                          # 5日目が権利落ち
    f = S.forward_total_return(o, o, div, 3)["a"]
    got = f[f > 0.01].index
    # 買う日 = t+1、売る日 = t+4。権利落ち日の前の日から持っている（買う日 < 5）かつ、売る日が5以降
    assert [cal.get_loc(d) for d in got] == [1, 2, 3]
    assert f.iloc[1] == pytest.approx(0.03, abs=1e-4)


def test_forward_return_uses_only_the_window():
    """答えの期間の外の値を変えても、答えは変わらない。"""
    rng = np.random.default_rng(1)
    cal = pd.bdate_range("2020-01-06", periods=60)
    o = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (60, 2)), axis=0)) * 100, index=cal, columns=["a", "b"])
    a = S.forward_total_return(o, o, None, 10)
    o2 = o.copy()
    o2.iloc[32:] *= 5
    b = S.forward_total_return(o2, o2, None, 10)
    assert np.allclose(a.iloc[:21], b.iloc[:21])          # t=20 の答えは 21〜31 日目だけを使う


def _rows(code, rows):
    f = pd.DataFrame(rows, columns=["period_end", "filed_d", "profit", "eps", "years_back"])
    f["period_end"], f["filed_d"] = pd.to_datetime(f["period_end"]), pd.to_datetime(f["filed_d"])
    return f.assign(code=code)


def test_shares_today_picks_the_right_basis():
    ev = {"1111": (np.array(["2017-03-29"], dtype="datetime64[ns]"), np.array([2.0]))}
    # 1111: 2014・2015年の1株利益は分割前のまま、2016年は分割後に直してある（実際の有報にあった形）。正しい株数はどれも 200
    f = _rows("1111", [("2014-06-30", "2018-09-27", 1000, 10.0, 4), ("2015-06-30", "2018-09-27", 1000, 10.0, 3),
                       ("2016-06-30", "2018-09-27", 1000, 5.0, 2), ("2017-06-30", "2018-09-27", 1000, 5.0, 1)])
    assert S.shares_today(f, ev).round(6).tolist() == [200, 200, 200, 200]
    # 分割が無い会社はそのまま
    g = _rows("2222", [("2015-03-31", "2018-06-20", 500, 5.0, 3), ("2016-03-31", "2018-06-20", 500, 4.0, 2)])
    assert S.shares_today(g, ev).round(6).tolist() == [100, 125]


def test_fast_split_factor_is_the_same(tmp_path):
    from kabuscout.data import PriceStore
    idx = pd.bdate_range("2012-01-02", periods=300)
    rng = np.random.default_rng(5)
    codes = [str(1300 + k) for k in range(12)]
    sp = pd.DataFrame(0.0, index=idx, columns=codes)
    for k in range(8):
        for d in rng.integers(0, 300, 2):
            sp.iloc[d, k] = float(rng.choice([2.0, 3.0, 0.1, 1.5, 1.0]))
    c = pd.DataFrame(100.0, index=idx, columns=codes)
    st = PriceStore(tmp_path)
    st.save(dict(open=c, high=c, low=c, close=c, volume=c, splits=sp))
    want = PriceStore.__dict__["split_factor"](st, idx, codes)
    got = S.split_factor(st, idx, codes)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=1e-6)


def test_nw_t_and_monthly():
    rng = np.random.default_rng(0)
    x = rng.normal(0.01, 0.02, 600)
    assert 8 < S.nw_t(x) < 16 and abs(S.nw_t(x - x.mean())) < 1e-6
    eq = pd.Series([100, 110, 121], index=pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"]))
    assert S.monthly(eq).round(6).tolist() == [0.0, 0.1, 0.1]


def test_walk_forward_never_trains_on_the_tested_year(monkeypatch):
    """学習に使う行の答えの期間が、テストの年にかからない。"""
    cal = pd.bdate_range("2010-01-04", "2014-12-31")
    T, N = len(cal), 5
    ii, jj = np.repeat(np.arange(T), N), np.tile(np.arange(N), T)
    d = dict(X=np.zeros((T * N, 1), "float32"), names=["a"], ii=ii, jj=jj, elig=np.ones(T * N, bool),
             y60=np.where(cal.year.to_numpy()[ii] >= 2013, 1.0, 0.0).astype("float32"))
    seen = {}

    class Fake:
        def fit(self, X, y):
            seen.setdefault("max", []).append(float((y + 0.5).max()))
            seen.setdefault("n", []).append(len(y))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr("autotrade.model.make_model", lambda *a, **k: Fake())
    m = type("M", (), dict(cal=cal, codes=np.arange(N)))
    out = S.walk_forward(d, m, "y60", 60, 2013, 2013, seed=3)
    assert seen["max"] == [0.0] and np.isfinite(out[cal.year.to_numpy()[ii] == 2013]).all()
    first = int(np.searchsorted(cal, pd.Timestamp("2013-01-01")))
    assert seen["n"][0] == N * len([i for i in range(first - 62) if i % 10 == 3])
