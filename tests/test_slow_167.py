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


def _bars(c, v=None):
    c = np.array(c, float).reshape(-1, 1)
    v = np.full_like(c, 1e6) if v is None else np.array(v, float).reshape(-1, 1)
    return [c.copy(), c.copy(), c.copy(), c.copy(), v, np.ones_like(c)]


def test_repair_fixes_impossible_moves_and_keeps_real_crashes():
    # 10倍の段差（分割の調整もれ）→ 前をつなぐ。実際の株価（調整後 × fac）は変えない
    b = _bars([700, 690, 680, 7800, 7900, 7700] + [7800] * 12)
    assert [x[4] for x in S.repair_prices(*b)] == ["続く"]
    assert np.allclose(b[3][:3, 0], np.array([700, 690, 680]) * 7800 / 680) and np.allclose((b[3] * b[5])[:3, 0], [700, 690, 680])
    div = np.zeros((18, 1))
    div[1], div[5] = 6.9, 77.0
    b = _bars([700, 690, 680, 7800, 7900, 7700] + [7800] * 12)
    S.repair_prices(*b, div)
    assert np.isclose(div[1, 0] / b[3][1, 0], 0.01) and np.isclose(div[5, 0], 77.0)             # 配当利回りは変えない
    # 1日だけ 1/10 → 欠損にする
    b = _bars([700, 690, 69, 695, 700] + [700] * 12)
    assert [x[4] for x in S.repair_prices(*b)] == ["戻る"] and np.isnan(b[3][2, 0]) and np.isfinite(b[3][3:, 0]).all()
    # 本当の暴落: 日本航空（値幅30円の中）、スカイマーク（157→19円）→ 残す
    for c in ([76, 67, 37, 7, 8, 7] + [5] * 12, [315, 317, 237, 157, 19, 30, 28, 27, 29] + [25] * 12):
        b = _bars(c)
        assert S.repair_prices(*b) == [] and np.allclose(b[3][:, 0], c)
    # 売買停止の後に別の会社として再開（経営統合、4290→1475円）→ つなぐ
    b = _bars([4300, 4290, 4290, 4290, 4290, 1475, 1500, 1370] + [1400] * 12, [1e6, 1e6, 0, 0, 0, 1e6, 1e6, 1e6] + [1e6] * 12)
    assert [x[4] for x in S.repair_prices(*b)] == ["続く"]
    # ストップ高が続いただけ（値が付かない2日を含む）→ 残す
    b = _bars([500, 500, 500, 880, 1030] + [1100] * 12, [1e6, 0, 0, 1e6, 1e6] + [1e6] * 12)
    assert S.repair_prices(*b) == []


def test_repair_prices_keeps_the_turnover_in_yen_and_real_moves_under_the_widened_limit():
    """段差をつなぐとき、売買代金（株価 × 出来高）は変えない。2日続けてストップ高の後に値幅が4倍に広げられた動きは消さない。"""
    b = _bars([700, 690, 680, 7800, 7900, 7700] + [7800] * 12, [1e5, 2e5, 3e5] + [4e4] * 15)
    assert [x[4] for x in S.repair_prices(*b)] == ["続く"]
    assert np.allclose((b[3] * b[4])[:3, 0], [700 * 1e5, 690 * 2e5, 680 * 3e5]) and np.allclose(b[4][3:, 0], 4e4)
    c = [203, 206, 198, 248, 328, 648, 1048, 1340, 1140] + [1060] * 12               # 6072 の 2026-02（198 → 248 → 328 → 648円）
    b = _bars(c)
    assert S.repair_prices(*b) == [] and np.allclose(b[3][:, 0], c)
    b = _bars([203, 206, 198, 240, 328, 648, 1048, 1340, 1140] + [1060] * 12)        # 2日続きのストップ高ではない → 起こりえない動き
    assert [x[4] for x in S.repair_prices(*b)] == ["続く"]


def test_repair_prices_scales_dividends_for_a_squeeze_out_merger():
    """3676 の 2026-12 の形: 買収の株式併合（約300万分の1）だけが記録され、株価も配当も古い単位のまま、最後に出来高0の約31億円の足が付く。"""
    c = [1052, 1053, 1052, 1052, 1055, 3.13e9]
    b, div = _bars(c, [1e4, 1e4, 2e4, 3e4, 1e4, 0]), np.zeros((len(c), 1))
    b[5][:] = 1055 / 3.13e9                                         # 併合の日はこの後なので、どの日も同じ
    b[5][-1] = 1.0
    div[1] = 13.5
    assert [x[4] for x in S.repair_prices(*b, div)] == ["続く"]
    assert np.isclose(div[1, 0] / b[3][1, 0], 13.5 / 1053) and np.allclose((b[3] * b[4])[:5, 0], [1052e4, 1053e4, 1052 * 2e4, 1052 * 3e4, 1055e4])


def test_repair_prices_leaves_dividends_when_the_split_is_recorded():
    """しまむら 2026-02 の形: 3分割は記録されているのに、株価の古い分だけが直っていない（11,040円 → 3,713円）。配当と fac は正しいので触らない。"""
    c = [11000, 11050, 11030, 11040, 3713, 3628, 3537] + [3550] * 12
    b, div = _bars(c), np.zeros((len(c), 1))
    b[5][:5] = 3.0                                                  # 5日目に3分割（記録は正しい）
    div[1], div[5] = 33.3, 35.0
    want = div.copy()
    assert [x[4] for x in S.repair_prices(*b, div)] == ["続く"]
    assert np.array_equal(div, want) and np.allclose((b[3] * b[5])[:5, 0], [11000 * 3713 / 11040 * 3, 11050 * 3713 / 11040 * 3, 11030 * 3713 / 11040 * 3, 11139, 11139])


def test_repair_dividends_only_fixes_the_unit_of_a_split():
    T = 40
    fac = np.ones((T, 6))
    fac[:20] = 5.0                                                  # 20日目に5分割
    d = np.zeros((T, 6))
    d[[2, 8, 14], :] = [[16.0], [17.0], [16.0]]
    d[20] = [60.0, 60.0, 12.0, 60.0, 20.0, 60.0]
    d[[26, 32], 0] = 12.0                                           # 0: 後も12円 → 60円は分割の前の単位
    d[26, 1] = 66.0                                                 # 1: 後は66円 → 本当の増配（グンゼ 2025-03 の形）なので触らない
    fac[:, 3] = 1.0                                                 # 3: 分割が無い → 触らない
    d[[2, 8, 14], 5] = 0.0                                          # 5: 前の配当が無い → 決められないので触らない
    want = d.copy()
    want[20, 0] = 12.0
    done = S.repair_dividends(d, fac)
    assert np.array_equal(d, want) and [x[:3] for x in done] == [(0, 20, 5.0)]
    d[[26, 32], 0] = 0.0
    d[20, 0] = 60.0                                                 # 分割の晩（後の配当がまだ無い）でも、同じ答えになる
    assert [x[:3] for x in S.repair_dividends(d, fac)] == [(0, 20, 5.0)] and d[20, 0] == 12.0


def test_repairs_do_nothing_to_data_that_is_already_right():
    """本番の保存データが先に直されても、二重には直さない。直した後の表をもう一度入れても、初めから正しい表を入れても、1件も変わらない。"""
    n = 30
    c = [11000, 11050, 11030, 11040, 3713, 3628, 3537] + [3550] * (n - 7)              # 株価の古い分だけが3分割の前の単位（しまむらの形）
    fac = np.r_[[3.0] * 4, [1.0] * (n - 4)].reshape(-1, 1)
    div = np.zeros((n, 1))
    div[[0, 2], 0], div[4, 0] = 33.3, 100.0                                             # 分割の日の配当も前の単位（正しくは 33.3円）
    b = list(_bars(c))
    b[5] = fac.copy()
    d = div.copy()
    assert S.repair_prices(*b, d) and S.repair_dividends(d, b[5])
    right = [11000 / 3, 11050 / 3, 11030 / 3, 11040 / 3] + c[4:]
    r, rd = list(_bars(right)), div.copy()
    r[5], rd[4, 0] = fac.copy(), 33.3
    for x, y in ((b, d), (r, rd)):
        was = [z.copy() for z in (*x, y)]
        assert S.repair_prices(*x, y) == [] and S.repair_dividends(y, x[5]) == []
        assert all(np.array_equal(p, q, equal_nan=True) for p, q in zip(was, (*x, y)))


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


def test_labels():
    rng = np.random.default_rng(0)
    T, N = 30, 200
    ii, jj = [a.ravel() for a in np.meshgrid(np.arange(T), np.arange(N), indexing="ij")]
    vol = rng.random((T, N))
    r = rng.normal(0, 0.02 + 0.4 * vol)                       # 変動の大きい銘柄ほど散らばる
    d = dict(ii=ii, jj=jj, elig=np.ones(T * N, bool), names=["vol60"],
             X=pd.DataFrame(vol).rank(axis=1, pct=True).to_numpy("float32").reshape(-1, 1), r60=r.ravel().astype("float32"),
             y60=pd.DataFrame(r).rank(axis=1, pct=True).to_numpy("float32").ravel())
    d["elig"][::17] = False
    a = S.label(d, "vol", 60)
    b = np.clip(np.floor(d["X"][:, 0] * 5), 0, 4)
    g = pd.DataFrame({"i": ii, "b": b, "a": a}).dropna()
    assert np.isnan(a[::17]).all() and abs(g.groupby(["i", "b"]).a.mean()).max() < 1e-6      # どの帯の中でも平均0
    c = S.label(d, "clip", 60)
    h = pd.DataFrame({"i": ii, "c": c, "r": d["r60"]}).dropna().groupby("i")
    assert abs(h.c.mean()).max() < 1e-5 and np.allclose(h.c.std(), 1, atol=1e-3)
    assert all(q.r.corr(q.c, method="spearman") > 0.999 for _, q in h)                       # 並びは変えない（両端が同じ値になるだけ）
    assert np.allclose(S.label(d, "rank", 60), d["y60"] - 0.5)


def test_residual_label_removes_sector_and_style():
    rng = np.random.default_rng(1)
    T, N = 20, 400
    ii, jj = [a.ravel() for a in np.meshgrid(np.arange(T), np.arange(N), indexing="ij")]
    sec = np.array([f"s{j % 10}" for j in range(N)])
    X = rng.random((T * N, 3)).astype("float32")
    own = rng.normal(0, 0.05, T * N)
    r = own + rng.normal(0, 0.2, (T, 10))[ii, jj % 10] + 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * X[:, 2]
    d = dict(ii=ii, jj=jj, elig=np.ones(T * N, bool), names=["vol60", "beta120", "turn_log"], X=X, r60=r.astype("float32"), y60=np.zeros(T * N, "float32"))
    a = S.label(d, "res", 60, sec)
    q = pd.DataFrame({"i": ii, "a": a, "own": own, "r": r, "x": X[:, 0], "s": jj % 10})
    assert q.groupby("i").apply(lambda g: g.a.corr(g.own, method="spearman"), include_groups=False).min() > 0.9    # 銘柄ごとの分だけが残る
    assert abs(q.a.corr(q.x)) < 0.03 and abs(q.groupby(["i", "s"]).a.mean()).max() < 0.1


def test_slow_features_use_only_the_past():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2004-01-01", periods=1100)
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (1100, 3)), axis=0)), index=idx, columns=list("abc"))
    h, v = c * 1.01, pd.DataFrame(1e6, index=idx, columns=c.columns)
    div = pd.DataFrame(0.0, index=idx, columns=c.columns)
    div.iloc[100::250] = 2.0
    full = S.slow_features(h, c, v, div)
    assert sorted(full) == sorted(S.SLOW)
    t = 1000
    c2, h2, v2, d2 = (x.copy() for x in (c, h, v, div))
    for x in (c2, h2, v2, d2):
        x.iloc[t + 1:] = x.iloc[t + 1:] * 3 + 1                  # 後の日の値を変えても
    late = S.slow_features(h2, c2, v2, d2)
    for k in S.SLOW:
        assert np.allclose(full[k].iloc[:t + 1], late[k].iloc[:t + 1], equal_nan=True), k   # その日までの値は変わらない
    lc = np.log(c)
    want = np.mean([lc.iloc[t - 250 * q + 60] - lc.iloc[t - 250 * q] for q in (1, 2, 3)], axis=0)
    assert np.allclose(full["seas60"].iloc[t], want, atol=1e-5) and np.allclose(full["ltrev"].iloc[t], lc.iloc[t - 250] - lc.iloc[t - 750], atol=1e-5)


def test_smooth_keeps_missing_and_uses_past_days_only():
    p = np.random.default_rng(3).random((40, 30)).astype("float32")
    p[10:15, 4] = np.nan
    a = S.smooth(p, 5)
    assert np.isnan(a[10:15, 4]).all() and np.isfinite(a[20:]).all()
    r = pd.DataFrame(p).rank(axis=1, pct=True)
    assert np.allclose(a[30], r.iloc[26:31].mean(), atol=1e-6)
    q = p.copy()
    q[31:] = 0.5
    assert np.allclose(S.smooth(q, 5)[:31], a[:31], equal_nan=True)


def _acc(name, K, cagr, turn, ret, seed=0):
    """compare_trials・verdict に渡す、作り物の口座1つ"""
    return dict(tag=name, cost=0.002, seed=seed, offset=0, cagr=cagr, after_tax=cagr * 0.8, dd=-0.3, worst=-0.1, excess=0.0, t=0.0, turnover=turn, turnover_max=turn + 1,
                inv=0.9, trades=10, win=0.5, hold=100.0, month=[[f"{y}-{m:02d}", ret(y, m)] for y in range(2008, 2019) for m in range(1, 13)])


def test_trial_is_only_for_the_design_period():
    with pytest.raises(ValueError):
        S.trial_seed({}, {}, 0, "2008-01-04", "2019-01-31")


def test_compare_trials_picks_the_width_by_turnover_only():
    ew = [[f"{y}-{m:02d}", 0.01] for y in range(2008, 2019) for m in range(1, 13)]
    wob = lambda y, m: 0.002 * (-1) ** m
    # 幅60で初めて2.0倍以下。成績は幅40の方が良いが、選ばれてはいけない
    rows = lambda add: {str(K): [_acc("x", K, 0.5 if K == 40 else 0.1, 2.5 if K == 40 else 1.9 - K / 1000, lambda y, m, K=K: 0.01 + add + (0.1 if K == 40 else 0) + wob(y, m))] for K in S.KS}
    top = {"20": [["2008", 0.1]], "80": [["2008", 0.05]]}
    txt = S.compare_trials([dict(ew=ew, trials={"A": dict(rows=rows(0.0), top=top), "B": dict(rows=rows(0.002), top=top)})], "A")
    assert "A K=60" in txt and "B K=60" in txt and "差 B − A: +2.40%/年" in txt
    assert "採る条件を満たす" in txt or "t=" in txt


def _seed_json(ret, ew=0.005, spx=0.2, topix=0.1):
    months = [f"{y}-{m:02d}" for y in range(2019, 2027) for m in range(1, 13)]
    rows = []
    for tag, cost in (("main", 0.002), ("main", 0.005), ("main", 0.0), ("top500", 0.002)):
        for off in (0, 5):
            mo = [[k, ret + 0.002 * (-1) ** i] for i, k in enumerate(months)]
            c = float(np.prod([1 + v for _, v in mo]) ** (12 / len(mo)) - 1)
            rows.append(dict(tag=tag, cost=cost, seed=0, offset=off, cagr=c, after_tax=c * 0.8, capped=c * 0.9, dd=-0.3, worst=-0.1, excess=0.0, t=0.0, turnover=2.0, turnover_max=3.0,
                             inv=0.9, trades=10, win=0.5, hold=100.0, month=mo, years=[["2019", 0.1]], bought=[["2019", 1.0]], turn=[["2019", 2.0]], nisa_years=1,
                             orders=dict(sells_mean=3.0, sells_max=9), held=20))
    return dict(seed=0, start="2019-01-04", end="2026-12-18", last_price="2026-12-18", spec={}, rows=rows, ew=[[k, ew] for k in months],
                index={"S&P500（円建て・配当込み）": dict(cagr=spx, dd=-0.3), "TOPIX（1306、配当込み）": dict(cagr=topix, dd=-0.3)}, lottery=[dict(cagr=0.05, dd=-0.4)] * 5)


def test_verdict_follows_the_registered_lines():
    ai = dict(pre=[0.09] * 7, post=[0.07] * 7, dd=[-0.2] * 7)                 # 線 = 7% + 1.2% + 3.0% = 11.2%
    good = S.verdict([_seed_json(0.012)], ai)                                  # 約15%/年: 3つとも合格、S&P500 の 20% には届かない
    assert good.count("→ 合格") == 3 and "全部合格" in good and "届かなかった" in good
    low = S.verdict([_seed_json(0.012, topix=0.18)], ai)                       # TOPIX だけ負け
    assert low.count("→ 合格") == 2 and "「指数に勝つ」とは書かない" in low
    none = S.verdict([_seed_json(0.012, ew=0.012)], ai)                        # 等金額と同じ → 選ぶ力なし
    assert "選ぶ力は確かめられなかった" in none and "投資比率・税・配当の効果" in none
    weak = S.verdict([_seed_json(0.008, ew=0.001)], ai)                        # 約10%/年: 今の AI との差が足りない
    assert "先に決めていなかった" in weak and weak.count("→ 不合格") >= 1


def test_final_spec_is_the_registered_one(tmp_path, monkeypatch):
    from autotrade import features as F
    f = S.FINAL
    assert f.kinds == (("res", 60),) and f.cols == list(F.PRICE_FEATURES) and len(f.cols) == 30 and f.smooth == 20 and f.members == 1 and f.every == 10
    assert not f.events and not f.slow and f.params is None and not S.uses_fund(f)
    r = f.rule
    assert (r.n, r.every, r.keep, r.min_hold, r.cost, r.lot, r.capital, r.buy) == (20, 20, 240, 0, 0.002, 1, 1_000_000, "next_open")
    monkeypatch.setattr(S, "FINAL", S.Spec())                      # 仮の設定のままでは判定を始めない
    with pytest.raises(SystemExit):
        S.main(["seed", "--seed", "0", "--out", str(tmp_path), "--end", "2018-12-28", "--data", str(tmp_path)])


def test_nisa_capped_taxes_only_the_part_over_the_cap():
    cal = pd.bdate_range("2019-01-01", "2020-12-31")
    n = len(cal)
    a, b, z = 10, 200, int(cal.searchsorted(pd.Timestamp("2020-06-01")))
    c = np.full((n, 2), 1200.0)
    m = S.Mkt(cal=cal, codes=np.array(["1", "2"]), o=c, c=c, seen=c > 0, fac=np.ones((n, 2)), div=np.zeros((n, 2)), can=c > 0, turn20=c, sector=np.array(["a", "a"]))
    eq = pd.Series(1_000_000.0, index=cal)
    eq.iloc[b:] = 1_200_000.0                                     # 2019年に60万円×2回買い、1つは +20万円で売り、もう1つは損益0
    tr = pd.DataFrame([(0, a, b, 1000.0, 1200.0, 1000.0, "順位"), (1, a + 1, z, 1000.0, 1000.0, 600.0, "順位")], columns=["j", "i0", "i1", "e", "x", "u", "why"])
    res = dict(eq=eq, trades=tr, open={})
    yrs = (cal[-1] - cal[0]).days / 365.25
    assert np.isclose(S.nisa_capped(res, m, cap=5e6), S.cagr(eq))                                    # 枠の中なら税は0
    want = ((1_200_000 - 200_000 * 0.20315) / 1_000_000) ** (1 / yrs) - 1
    assert np.isclose(S.nisa_capped(res, m, cap=0), want)                                            # 全部が枠の外
    half = ((1_200_000 - 200_000 * 0.5 * 0.20315) / 1_000_000) ** (1 / yrs) - 1
    assert np.isclose(S.nisa_capped(res, m, cap=500_000), half)                                      # 早い買い（100万円）の半分だけが枠の外
    res["open"] = {1: [600.0, 1000.0, a + 1, 0, 0]}                                                   # 最後まで持っていた分は、最後の値段で売ったとみなす
    assert S.nisa_capped(dict(res, trades=tr.iloc[:1]), m, cap=0) < want


def test_score_averages_every_member_and_feature_set(monkeypatch):
    seen = []
    def fake(d, m, y, H, y0, y1, seed, every, cols, params):
        seen.append((seed, tuple(cols)))
        return np.random.default_rng(100 * seed + len(cols)).random(len(d["ii"])).astype("float32")
    monkeypatch.setattr(S, "walk_forward", fake)
    monkeypatch.setattr(S, "label", lambda *a: None)
    T, N = 6, 40
    ii, jj = [a.ravel() for a in np.meshgrid(np.arange(T), np.arange(N), indexing="ij")]
    d = dict(ii=ii, jj=jj)
    m = S.Mkt(cal=pd.bdate_range("2019-01-01", periods=T), codes=np.arange(N).astype(str), o=None, c=None, seen=None, fac=None, div=None, can=None, turn20=None, sector=None)
    sp = S.Spec(kinds=(("res", 60),), cols=[["a", "b"], ["a", "b", "c"]], members=3)
    out = S.score(d, m, sp, 2, 2019, 2019)
    assert sorted(seen) == sorted((s, c) for s in (2, 9, 16) for c in (("a", "b"), ("a", "b", "c")))
    want = np.mean([pd.DataFrame(np.random.default_rng(100 * s + n).random(T * N).astype("float32").reshape(T, N)).rank(axis=1, pct=True) for s in (2, 9, 16) for n in (2, 3)], axis=0)
    assert np.allclose(out, want, atol=1e-6)
    assert not S.uses_fund(sp) and S.uses_fund(S.Spec()) and S.uses_fund(S.replace(sp, cols=[["a"], ["roe"]]))
    assert len({(s + 7 * q) % 10 for s in (0,) for q in range(3)}) == 3 and len({s + 7 * q for s in range(7) for q in range(3)}) == 21    # 学習日もモデルも重ならない


def test_buying_power_is_held_at_the_day_limit_and_the_rest_waits_one_night():
    # 1,000円の株（値幅300円）を3つ、元手30万円で。1株の注文に 1,300円の余力が要るので、1晩目は2つ、残りは次の晩に株数を減らして買う
    T, N = 8, 3
    one = np.ones((T, N))
    m = S.Mkt(cal=pd.bdate_range("2020-01-06", periods=T), codes=np.array(["1", "2", "3"]), o=one * 1000, c=one * 1000, seen=one > 0, fac=one, div=one * 0, can=one > 0,
              turn20=one * 1e9, sector=np.array(["a"] * N))
    sc = np.tile(np.array([3.0, 2.0, 1.0]), (T, 1))
    r = S.Rule(n=3, every=20, keep=3, depth=3, cost=0.0, capital=300_000)
    a, b = (S.simulate(m, sc, one > 0, S.replace(r, reserve=x), "2020-01-06", "2020-01-15") for x in (False, True))
    assert sorted(p[0] for p in a["open"].values()) == [100, 100, 100] and {p[2] for p in a["open"].values()} == {1}
    assert [b["open"][j][0] for j in (0, 1, 2)] == [100, 100, 76] and [b["open"][j][2] for j in (0, 1, 2)] == [1, 1, 2]
