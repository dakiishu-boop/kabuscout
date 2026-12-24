"""§168（短期の AI の版2の試し）の確かめ: 何も変えない口座が元の計算と1円も違わないこと、銘柄ごとの見直し・毎晩の買い・小さい銘柄のコスト、学び方、比べ方。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from research import short_167_audit as A
from research import short_168 as V
from research import slow_167 as S
from tests.test_slow_167 import _market


def _with_dividends(seed=0, T=420):
    m, score, elig = _market(T=T, seed=seed, splits=True)[2:]
    rng = np.random.default_rng(seed + 100)
    m.div[:] = np.where(rng.random(m.div.shape) < 0.01, m.c * 0.02, 0.0)
    m.seen[200:210, 5] = False                    # 途中で値段が無くなる銘柄（6営業日で現金にする）
    m.can[200:210, 5] = False
    return m, score, elig


def test_version_2_stays_frozen():
    """版2 は 2026-12-25 に固定した（JOURNAL §168）。前向きの記録が続く間は変えない。直す案は、別の名前の形にする。"""
    small = dict(small=0.002)
    assert V.V2 == V.Form(label="res", pool=False, kinds=("boost",), horizons=(5,), low=True, extra=False, days=3, five=replace(V.OLD, every=1, keep=50, refill=True, **small),
                          wide=replace(V.WIDE, every=1, keep=125, refill=True, **small))
    r = V.V2.five
    assert (r.n, r.every, r.keep, r.depth, r.cost, r.small, r.lot, r.capital, r.reserve, r.buy, r.swap, r.late, r.each) == (5, 1, 50, 25, 0.001, 0.002, 1, 1_000_000, True, "next_open", 0, False, False)
    assert V.DROP == ("earn_surprise",) and V.SMALL == 1e8


def test_the_starting_form_is_the_frozen_one():
    assert V.OLD.to_dict() == {**replace(A.RULE, reserve=True).to_dict(), "each": False, "refill": False, "small": 0.0, "swap": 0, "late": False}
    assert {k: v for k, v in V.SLOW.to_dict().items() if k in S.FINAL.rule.to_dict()} == S.FINAL.rule.to_dict()


@pytest.mark.parametrize("kw", [{}, dict(offset=3), dict(n=25, keep=40, depth=45, capital=3_000_000), dict(reserve=False, cost=0.002), dict(capital=60_000, offset=1)])
def test_unchanged_form_equals_the_original_to_the_yen(kw):
    m, score, elig = _with_dividends(seed=len(kw))
    r = replace(V.OLD, **kw)
    a = S.simulate(m, score, elig, S.Rule(**{k: v for k, v in r.to_dict().items() if k in S.Rule().to_dict()}), "2010-02-01", "2030-01-01")
    b = V.simulate(m, score, elig, r, "2010-02-01", "2030-01-01")
    np.testing.assert_array_equal(a["eq"].to_numpy(), b["eq"].to_numpy())
    pd.testing.assert_frame_equal(a["trades"].astype(float, errors="ignore"), b["trades"].astype(float, errors="ignore"))
    assert a["bought"] == b["bought"] and a["sells_per_reb"] == b["sells_per_reb"] and len(a["trades"]) > 20


def test_each_reviews_a_stock_every_five_days_after_its_own_purchase():
    m, score, elig = _market(seed=4)[2:]
    m.can[:] = True
    r = replace(V.OLD, n=10, keep=12, depth=40, each=True, refill=True, cost=0.0)
    res = V.simulate(m, score, elig, r, "2010-01-04", "2030-01-01")
    t = res["trades"]
    assert len(t) > 100 and ((t["i1"] - t["i0"]) % 5 == 0).all()              # 売るのは、買った朝からちょうど 5・10・15… 営業日後の朝
    first = t[t["i0"] <= 5].groupby("i0").size()
    assert first.max() <= 2 and t["i0"].mod(5).value_counts(normalize=True).max() < 0.5      # 始めの1週間で2銘柄ずつ買い、入れ替えが毎晩に散らばる
    assert (res["inv"] <= 1 + 1e-9).all() and res["inv"].iloc[20:].mean() > 0.8


def test_nightly_review_refills_the_next_night_and_never_borrows():
    m, score, elig = _market(seed=5)[2:]
    r = replace(V.OLD, every=1, keep=20, depth=25, refill=True)
    res = V.simulate(m, score, elig, r, "2010-01-04", "2030-01-01")
    assert (res["inv"] <= 1 + 1e-9).all() and res["inv"].iloc[10:].mean() > 0.7
    t = res["trades"]
    assert t["i0"].nunique() > 60 and res["nights"] > 1.5 and res["orders"] >= res["nights"]
    held = np.zeros(len(m.cal), int)
    for a, b in zip(t["i0"], t["i1"]):
        held[a:b] += 1
    assert held.max() <= 5


def test_one_swap_a_night_sells_the_worst_name_first():
    """§169 の案B: 1晩に売りに出すのは1銘柄まで。50位より下の銘柄が2つ以上あれば、順位のいちばん悪いものから。"""
    m, score, elig = _market(seed=5)[2:]
    m.can[:] = True
    r = replace(V.OLD, every=1, keep=20, depth=25, refill=True)
    a, b = (V.simulate(m, score, elig, q, "2010-01-04", "2030-01-01") for q in (r, replace(r, swap=1)))
    n = b["trades"].groupby("i1").size()
    assert a["trades"].groupby("i1").size().max() >= 2 and n.max() == 1 and len(n) > 60
    assert b["inv"].iloc[10:].mean() > a["inv"].iloc[10:].mean() and b["orders"] < a["orders"]
    held = lambda i: {int(t.j) for t in b["trades"].itertuples() if t.i0 <= i < t.i1} | {j for j, p in b["open"].items() if p[2] <= i}  # noqa: E731
    seen = 0
    for t in b["trades"].itertuples():                                           # 売りを決めた晩に、もっと順位の悪い銘柄を持ったままにしていない
        i = t.i1 - 1
        h = held(i)
        s = np.where(elig[i] | np.isin(np.arange(elig.shape[1]), list(h)), score[i], np.nan)      # 順位は、対象の銘柄と、持っている銘柄の中で付ける
        rk = {int(j): q for q, j in enumerate(np.argsort(-np.nan_to_num(s, nan=-9), kind="stable"))}
        others = [rk[j] for j in h if j != t.j and np.isfinite(s[j])]
        if np.isfinite(s[int(t.j)]) and others:
            assert rk[int(t.j)] >= 20 and rk[int(t.j)] > max(others)
            seen += sum(q >= 20 for q in others) > 0
    assert seen > 5


@pytest.mark.parametrize("form", ["OLD", "NIGHT"])
def test_late_cash_waits_one_more_night_to_buy(form):
    """監査: 売れた代金が次の晩からしか使えないと、入れ替えの買いは、売れた朝の2営業日後の寄付になる（ふつうは次の寄付）。"""
    m, score, elig = _market(seed=6)[2:]
    m.can[:] = True
    r = replace(getattr(V, form), n=1, keep=5, depth=25, reserve=False)
    a, b = (V.simulate(m, score, elig, replace(r, late=x), "2010-01-04", "2030-01-01") for x in (False, True))
    for q, wait in ((a, 1), (b, 2)):
        t = q["trades"].sort_values("i0")
        w = t["i0"].to_numpy()[1:] - t["i1"].to_numpy()[:-1]
        assert len(w) > 20 and np.median(w) == wait and w.min() == wait
    assert b["inv"].mean() < a["inv"].mean()


def test_buy_order_changes_only_which_of_the_top_names_is_bought():
    """N1: 買う順番に元の点数を渡せば何も変わらない。別の点数を渡すと、上位 depth の中から、その点数の高い順に買う。"""
    m, score, elig = _with_dividends(seed=7)
    r = replace(V.SLOW, n=5, every=5, keep=30, depth=15, capital=3_000_000)
    a = V.simulate(m, score, elig, r, "2010-02-01", "2030-01-01")
    same = V.simulate(m, score, elig, r, "2010-02-01", "2030-01-01", order=score)
    np.testing.assert_array_equal(a["eq"].to_numpy(), same["eq"].to_numpy())
    other = np.random.default_rng(9).random(score.shape)
    b = V.simulate(m, score, elig, r, "2010-02-01", "2030-01-01", order=other)
    assert not np.array_equal(a["eq"].to_numpy(), b["eq"].to_numpy())
    for j, i in zip(b["trades"]["j"], b["trades"]["i0"]):                        # 買った銘柄は、前の晩の順位で上位15に入っていた
        s = np.where(elig[i - 1], score[i - 1], np.nan)
        assert (s > s[j]).sum() < 15
    first = b["trades"][b["trades"]["i0"] == b["trades"]["i0"].min()]["j"]
    i = int(b["trades"]["i0"].min()) - 1
    top = np.argsort(-np.where(elig[i], score[i], -1), kind="stable")[:15]
    assert set(first) <= set(top[np.argsort(-other[i, top])[:6]])                # 上位15の中で、別の点数の高いものから買っている


def test_extra_cost_applies_only_to_small_stocks():
    m, score, elig = _market(seed=6)[2:]
    same = V.simulate(m, score, elig, replace(V.OLD, small=0.002), "2010-01-04", "2030-01-01")["eq"]
    base = V.simulate(m, score, elig, V.OLD, "2010-01-04", "2030-01-01")["eq"]
    np.testing.assert_array_equal(same.to_numpy(), base.to_numpy())             # 全部が大きい銘柄なら変わらない
    m.turn20[:] = 5e7
    small = V.simulate(m, score, elig, replace(V.OLD, small=0.002), "2010-01-04", "2030-01-01")["eq"]
    whole = V.simulate(m, score, elig, replace(V.OLD, cost=0.003), "2010-01-04", "2030-01-01")["eq"]
    np.testing.assert_allclose(small.to_numpy(), whole.to_numpy(), rtol=1e-12)  # 全部が小さい銘柄なら、往復0.3% と同じ
    assert not np.array_equal(small.to_numpy(), base.to_numpy())


def _table(T=900, N=60, seed=0):
    m = _market(T=T, N=N)[2]
    rng = np.random.default_rng(seed)
    ii, jj = (x.ravel().astype("int32") for x in np.indices((T, N)))
    X = rng.random((len(ii), 3)).astype("float32")
    y = (0.5 * X[:, 1] + 0.5 * X[:, 2]).astype("float32")
    r = (0.02 * (X[:, 1] - 0.5) + rng.normal(0, 0.01, len(ii))).astype("float32")
    return dict(X=X, names=["a", "b", "c"], ii=ii, jj=jj, elig=np.ones(len(ii), bool), y5=y, r5=r), m


def test_walk_learns_from_the_same_rows_as_the_original():
    from autotrade.model import make_model
    d, m = _table()
    y = int(m.cal[-1].year)
    a = S.walk_forward(d, m, "y5", 5, y - 1, y, 4, 3)
    b = V.walk(d, m, d["y5"] - np.float32(0.5), 5, y - 1, y, 4, lambda s: make_model(None, s))
    np.testing.assert_array_equal(a, b)
    d["y5"] = np.where(d["ii"] >= int(np.searchsorted(m.cal, pd.Timestamp(f"{y}-01-01"))) - 7, 9.0, d["y5"])       # 答えの期間がテストの年にかかる行を変えても、点数は同じ
    np.testing.assert_array_equal(b[m.cal.year.to_numpy()[d["ii"]] == y], V.walk(d, m, d["y5"] - np.float32(0.5), 5, y, y, 4, lambda s: make_model(None, s))[m.cal.year.to_numpy()[d["ii"]] == y])


@pytest.mark.parametrize("make", [V.forest, V.line])
def test_other_models_find_the_signal(make):
    d, m = _table()
    y = int(m.cal[-1].year)
    p = V.walk(d, m, d["y5"] - np.float32(0.5), 5, y, y, 0, make)
    te = m.cal.year.to_numpy()[d["ii"]] == y
    assert np.isnan(p[~te]).all() and np.corrcoef(p[te], d["y5"][te])[0, 1] > 0.9


def test_top_daily_picks_by_score_without_peeking():
    d, m = _table()
    sc = S.to_wide(d, d["X"][:, 1], m)
    e = np.ones(sc.shape, bool)
    d["r5"] = np.where(d["jj"] == 3, np.nan, d["r5"])                            # 騰落の無い銘柄は、選んだ後に平均から外す
    q = V.top_daily(d, m, sc, e, "2010-06-01", "2012-12-31", N=5)
    i = int(m.cal.searchsorted(q.index[7]))
    k = np.argsort(-sc[i])[:5]
    assert q.iloc[7] == pytest.approx(np.nanmean(S.to_wide(d, d["r5"], m)[i, k]), rel=1e-6) and q.mean() > 0.005


def test_compare_uses_the_registered_lines():
    cal = pd.bdate_range("2012-01-02", "2015-12-31")
    rng = np.random.default_rng(0)
    base = [pd.Series(rng.normal(0, 0.01, len(cal)), cal) for _ in range(3)]
    mo = pd.period_range("2012-01", "2015-12", freq="M")
    acc = lambda up: pd.DataFrame([dict(after_tax=0.1 + up, dd=-0.4, month=pd.Series(rng.normal(up / 12, 0.001, len(mo)), mo)) for _ in range(4)])  # noqa: E731
    a = dict(top=base, wide=acc(0.0), five=acc(0.0))
    good = dict(top=[x + 0.002 + rng.normal(0, 0.001, len(cal)) for x in base], wide=acc(0.03), five=acc(0.03))
    c = V.compare(a, good)
    assert c["ok"] and c["ok_turn"] and c["wide"] == pytest.approx(0.03) and c["top"] == pytest.approx(0.002, abs=2e-4)
    half = dict(good, top=[x + np.where(cal.year < 2014, -0.001, 0.005) for x in base])
    assert not V.compare(a, half)["ok"]                                          # 前半がマイナスなら採らない
    assert not V.compare(a, dict(good, wide=acc(-0.01)))["ok"]                   # 口座がマイナスなら採らない
    assert V.luck([0.10, 0.12, 0.14]) == pytest.approx(0.02 * np.sqrt(2 / 3))


def test_accounts_give_the_same_rows_in_parallel():
    m, score, elig = _with_dividends(seed=2, T=200)
    ew = S.ew_monthly(m, elig, "2010-02-01", "2030-01-01")
    a = V.accounts(m, [score, -score], elig, V.OLD, "2010-02-01", "2030-01-01", ew, workers=1)
    b = V.accounts(m, [score, -score], elig, V.OLD, "2010-02-01", "2030-01-01", ew, workers=2)
    assert len(a) == 10 and a["after_tax"].tolist() == b["after_tax"].tolist() and a[["k", "offset"]].values.tolist() == b[["k", "offset"]].values.tolist()


def test_residual_features_remove_the_sector_move_and_use_only_the_past():
    m = _market(T=300, N=60)[2]
    rng = np.random.default_rng(1)
    m.sector = np.array([str(j % 6) for j in range(60)])
    keep = rng.random((300, 60)) < 0.9
    ii, jj = (x.astype("int32") for x in np.nonzero(keep))
    names = ["vol60", "beta120", "turn_log"]
    d = dict(X=rng.random((len(ii), 3)).astype("float32"), names=names, ii=ii, jj=jj, elig=rng.random(len(ii)) < 0.5)
    a = V.residual_features(d, m)
    assert a.shape == (len(ii), 4) and np.isfinite(a[ii >= 20]).mean() > 0.99 and np.nanmin(a) > 0 and np.nanmax(a) <= 1
    move = np.where(np.arange(60) % 6 == 2, 0.3, 0.0)                             # 200日目に、業種2だけがそろって 30% 上がる
    up = replace(m, c=m.c * np.exp(np.where(np.arange(300)[:, None] >= 200, move, 0.0)))
    b = V.residual_features(d, up)
    t = ii == 200
    np.testing.assert_allclose(a[t][:, :3], b[t][:, :3], atol=0.12)               # 銘柄だけの残りは、ほとんど変わらない（両端を切る分だけ動く）
    assert b[t & (jj % 6 == 2)][:, 3].min() > 0.8                                 # 業種の騰落は、その業種が一番上になる
    np.testing.assert_array_equal(a[ii < 200], b[ii < 200])                       # 先の値段が変わっても、前の日の値は変わらない
    e = V.add_features(d, V.RESID, a)
    assert e["names"] == names + V.RESID and e["X"].shape[1] == 7 and d["X"].shape[1] == 3


def test_front_target_averages_one_to_five_days_and_leaves_the_rest_alone():
    """§169 の案A: 1〜5営業日後の騰落の平均の「残り」。5日後だけの res とは違う値で、5日後の寄付より先の値段は使わない。"""
    d, m = _random_table()
    y = V.target(d, m, "front")
    np.testing.assert_array_equal(V.target(d, m, "res"), S.label(d, "res", 5, m.sector))
    o = m.o.astype("float64")
    assert not (m.div > 0).any()
    hand, last = np.full(o.shape, np.nan), np.full(o.shape, np.nan)              # 平均 と、5営業日後だけ
    for i in range(len(o) - 6):
        hand[i], last[i] = np.mean([o[i + 1 + h] / o[i + 1] - 1 for h in range(1, 6)], axis=0), o[i + 6] / o[i + 1] - 1
    lab = lambda v: S.label({**d, "rq": v[d["ii"], d["jj"]].astype("float32")}, "res", "q", m.sector)  # noqa: E731
    np.testing.assert_allclose(y, lab(hand), atol=1e-3)
    ok = np.isfinite(y)
    assert ok.sum() > 1000 and not np.isfinite(y[d["ii"] > len(m.cal) - 7]).any() and 0.6 < np.corrcoef(y[ok], lab(last)[ok])[0, 1] < 0.99
    late = replace(m, o=np.where(np.arange(len(o))[:, None] > 300, m.o * 7, m.o))            # 300日目より後の値段を変えても、294日目までの答えは変わらない
    np.testing.assert_array_equal(y[d["ii"] <= 294], V.target(d, late, "front")[d["ii"] <= 294])


def test_one_set_and_table_run_end_to_end(monkeypatch, tmp_path):
    """作り物の表で、組1つの計算 → JSON → まとめの表まで通す。強い手がかりを1本入れ、どの案の口座も動くことと、表に全部の案が並ぶことを見る。"""
    import json
    T, N = 780, 140
    m = _market(T=T, N=N)[2]
    rng = np.random.default_rng(3)
    ii, jj = (x.ravel().astype("int32") for x in np.indices((T, N)))
    names = ["vol60", "beta120", "turn_log", "x", "earn_surprise"]
    X = rng.random((len(ii), 5)).astype("float32")
    d = dict(X=X, names=names, ii=ii, jj=jj, elig=np.ones(len(ii), bool), fixes=[])
    for hz in (5, 20):
        r = 0.02 * (X[:, 3] - 0.5) + rng.normal(0, 0.02, len(ii))
        d[f"r{hz}"] = r.astype("float32")
        d[f"y{hz}"] = pd.Series(r).groupby(ii).rank(pct=True).to_numpy("float32")
    monkeypatch.setattr(S, "build", lambda cfg, horizons, end, events, fund: (d, m))
    monkeypatch.setattr(V, "forest", V.line)                                     # 速くするため（木の集まりは上のテストで見た）
    sets = [V.one_set({}, k, "2012-03-01", "2012-12-20", workers=1) for k in (0, 1)]
    assert sets[0]["cols"] == 4                                                  # earn_surprise は使わない
    for s in sets:
        (tmp_path / f"v2_{s['k']}.json").write_text(json.dumps(s, ensure_ascii=False))
    back = [json.loads(f.read_text()) for f in sorted(tmp_path.glob("v2_*.json"))]
    txt = V.table(back, split=2013)
    assert all(f"| {V.NAMES[n]} | " in txt for n in V.NAMES) and "何も変えない比べ" in txt
    a = V.gather(back, "base")
    assert len(a["top"]) == 2 and len(a["five"]) == 10 and np.nanmean(a["top"][0]) > 0.004
    assert V.main(["table", "--out", str(tmp_path)]) == 0
    monkeypatch.setattr(m, "cal", m.cal + pd.DateOffset(years=9))
    with pytest.raises(RuntimeError, match="2019年以降"):                          # 設計の期間の計算に、後の株価が混じっていたら止まる
        V.one_set({}, 0, "2012-01-04", "2018-12-31", workers=1)


def _random_table(T=780, N=140, seed=3):
    m = _market(T=T, N=N)[2]
    rng = np.random.default_rng(seed)
    ii, jj = (x.ravel().astype("int32") for x in np.indices((T, N)))
    X = rng.random((len(ii), 4)).astype("float32")
    d = dict(X=X, names=["vol60", "beta120", "turn_log", "x"], ii=ii, jj=jj, elig=np.ones(len(ii), bool), fixes=[])
    for hz in (5, 20):
        r = 0.02 * (X[:, 3] - 0.5) + rng.normal(0, 0.02, len(ii))
        d[f"r{hz}"], d[f"y{hz}"] = r.astype("float32"), pd.Series(r).groupby(ii).rank(pct=True).to_numpy("float32")
    return d, m


def test_combined_form_with_one_change_equals_that_trial(monkeypatch):
    """組んだ形の道具に案を1つだけ入れると、案ごとの計算と同じ点数になる。何も入れなければ元の形と同じ。"""
    monkeypatch.setattr(V, "forest", V.line)
    d, m = _random_table(N=50)
    one = V.scores(d, m, 1, 2012, 2012)
    for name, f in {"base": V.Form(), "c1": V.Form(label="res"), "c3": V.Form(kinds=("boost", "forest", "line")), "c4": V.Form(horizons=(5, 20)), "c8": V.Form(extra=True)}.items():
        got = V.form_scores(d, m, f, [1], 2012, 2012)[0]
        np.testing.assert_allclose(got, one[name], rtol=0, atol=1e-6, err_msg=name)
    pool = V.form_scores(d, m, V.Form(pool=True), [0, 1], 2012, 2012, groups=range(3))              # 案2: その組を除いた残りの平均
    each = [S.walk_forward(d, m, "y5", 5, 2012, 2012, q, 3, d["names"]) for q in range(9)]
    np.testing.assert_allclose(pool[1], S.to_wide(d, np.mean([each[q] for q in (0, 1, 2, 6, 7, 8)], axis=0), m), rtol=0, atol=1e-6)


def test_daily_training_uses_one_model_per_set_on_every_day():
    """案9: 1組 = 毎日の行で学ぶモデル1つ（種は組の番号）。案2 と組むと、その組を除いた残りの組の平均。学ぶ行の合計は元の形と同じ。"""
    d, m = _random_table(N=50)
    daily = [S.to_wide(d, S.walk_forward(d, m, "y5", 5, 2012, 2012, q, 1, d["names"]), m) for q in range(3)]
    got = V.form_scores(d, m, V.Form(days=1), [0, 2], 2012, 2012)
    np.testing.assert_allclose(got[0], daily[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(got[1], daily[2], rtol=0, atol=1e-6)
    both = V.form_scores(d, m, V.Form(days=1, pool=True), [1], 2012, 2012, groups=range(3))[0]
    np.testing.assert_allclose(both, (daily[0] + daily[2]) / 2, rtol=0, atol=1e-6)
    assert not np.allclose(got[0], V.form_scores(d, m, V.Form(), [0], 2012, 2012)[0], equal_nan=True)      # 元の形とは別の点数
    assert V.Form(days=1) != V.Form() and V.Form().days == 3


def test_the_two_small_stock_audits_change_only_small_stocks():
    """小さい銘柄の往復1.0% は、小さい銘柄の売買にだけかかる。「1億円以上だけを買う」は、小さい銘柄を1つも買わない。"""
    d, m = _random_table(N=50)
    m.turn20[:, :25] = 5e7
    sc, el = S.to_wide(d, d["X"][:, 3], m), np.ones((len(m.cal), 50), bool)
    r = replace(V.NIGHT, n=3, keep=10, depth=10, small=0.002)
    run = lambda e, q: V.simulate(m, sc, e, q, "2012-03-01", "2012-12-20")  # noqa: E731
    both, big = run(el, r), run(el & (m.turn20 >= V.SMALL), r)
    assert (both["trades"]["j"] < 25).any() and (big["trades"]["j"] >= 25).all() and len(big["trades"]) > 20
    dear = run(el, replace(r, small=0.01 - r.cost))
    k = dear["trades"].set_index(["j", "i0", "i1"]).join(both["trades"].set_index(["j", "i0", "i1"]), rsuffix="_", how="inner")
    small = k.index.get_level_values("j") < 25
    assert small.any() and (~small).any()
    np.testing.assert_allclose((k["e"] / k["e_"]).to_numpy(), np.where(small, 1.005 / 1.0015, 1.0), rtol=1e-12)                 # 片道 0.15% → 0.5%


def test_a_missed_night_places_no_order():
    """見られない晩: その晩は売りも買いも出さない（次の寄付で売買が起きない）。選ぶ晩は組の番号だけで決まる。"""
    d, m = _random_table(N=50)
    sc = S.to_wide(d, d["X"][:, 3], m)
    a = V.missed(sc, 3)
    off = ~np.isfinite(a).any(axis=1)
    np.testing.assert_array_equal(a, V.missed(sc, 3))
    assert 0.15 < off.mean() < 0.25 and np.isfinite(a[~off]).all() and (off != ~np.isfinite(V.missed(sc, 4)).any(axis=1)).any()
    el = np.ones(sc.shape, bool)
    q = replace(V.NIGHT, n=3, keep=10, depth=10)
    full, less = (V.simulate(m, x, el, q, "2012-03-01", "2012-12-20") for x in (sc, a))
    bad = set(np.nonzero(off)[0] + 1)
    t = less["trades"]
    assert len(t) and not (set(t["i0"]) | set(t["i1"])) & bad and less["orders"] < full["orders"]


def test_wider_universe_adds_only_small_stocks():
    d, m = _random_table(T=300, N=60)
    small = d["jj"] < 20                                     # 20銘柄を、元の対象の外（売買代金が小さい）にする
    d["elig"] = ~small
    for hz in (5,):
        d[f"r{hz}"] = np.where(small, np.nan, d[f"r{hz}"]).astype("float32")
    w = V.widen(d, m, (5,))
    assert w["elig"].all() and not d["elig"].all() and w["X"] is d["X"]
    f = S.forward_total_return(pd.DataFrame(m.o), pd.DataFrame(np.where(m.seen, m.c, np.nan)), pd.DataFrame(m.div), 5).to_numpy()[d["ii"], d["jj"]]
    np.testing.assert_allclose(w["r5"], f.astype("float32"), equal_nan=True)
    g = pd.Series(f).groupby(d["ii"]).rank(pct=True).to_numpy("float32")
    np.testing.assert_allclose(w["y5"], g, equal_nan=True)
    d["elig"] = np.ones(len(small), bool)
    m2 = replace(m, fac=m.fac * 1e-9)                        # 株価が100円に届かない銘柄は入らない
    with pytest.raises(RuntimeError):
        V.widen(d, m2, (5,))


def test_reference_run_puts_both_forms_through_the_same_audits(monkeypatch, tmp_path):
    """参考の計算: 元の形と版2 を同じ監査に通し、決めた線で文を選ぶ。版2 が元の形と同じなら、差は 0。"""
    import json
    d, m = _random_table(N=140)
    d = {**d, "names": ["vol60", "beta120", "turn_log", "earn_surprise"]}         # 抜く特徴量が、手がかりそのもの → 元の形は当たらない
    monkeypatch.setattr(S, "build", lambda cfg, horizons, end, events, fund: (d, m))
    cal = m.cal[(m.cal >= "2012-03-01") & (m.cal <= "2012-12-20")]
    flat = pd.Series(np.linspace(1, 1.1, len(cal)), index=cal)
    monkeypatch.setattr(S, "indices", lambda cfg, c: {"S&P500（円建て・配当込み）": flat, "TOPIX（1306、配当込み）": flat})
    small = replace(V.OLD, n=3, keep=15, depth=12)
    monkeypatch.setattr(V, "OLD", small)
    got = V.ref_set({}, [0], "2012-03-01", "2012-12-20", f=V.Form(five=small, wide=replace(V.WIDE, n=10, keep=20, depth=20)), workers=1)
    monkeypatch.setattr(V, "WIDE", replace(V.WIDE, n=10, keep=20, depth=20))
    back = json.loads(json.dumps(got, ensure_ascii=False))
    assert {r["way"] for r in back["rows"]} >= set(V.AUDITS) and len(back["rows"]) == 2 * 15 and back["cols"] == 3
    row = lambda side, way: next(r["rows"] for r in back["rows"] if (r["side"], r["way"]) == (side, way))  # noqa: E731
    assert row("元の形", "そのまま") == row("版2", "そのまま")
    assert np.mean([x["after_tax"] for x in row("版2", "往復コスト 0%")]) > np.mean([x["after_tax"] for x in row("版2", "往復コスト 0.3%")])
    txt = V.ref_table([back], 0.02)
    e = {q["side"]: pd.Series({pd.Timestamp(t): v for t, v in q["day"]}) for q in back["edge"]}                                    # 選ぶ力 = 上位25の5日の騰落 − その晩の対象の平均
    r = pd.Series(d["r5"]).groupby(m.cal[d["ii"]]).mean()
    assert e["元の形"].equals(e["版2"]) and len(e["版2"]) > 150 and "差 +0.000%（t=0.00）" in txt
    sc, el = np.random.default_rng(1).random((len(m.cal), 140)), np.ones((len(m.cal), 140), bool)
    np.testing.assert_allclose(V.edge_daily(d, m, sc, el, "2012-03-01", "2012-12-20"), V.top_daily(d, m, sc, el, "2012-03-01", "2012-12-20") - r.loc["2012-03-01":"2012-12-20"], atol=1e-6)
    assert "→ 最悪の年（1組 × 5通りの中で一番悪いもの、税の前）" in txt
    g = (pd.Series(dict(next(r["month"] for r in back["rows"] if (r["side"], r["way"]) == ("版2", "そのまま")))) - pd.Series(dict(back["ew"]))).dropna().iloc[1:]
    assert f"12か月で {100 * (0.05 - 2 * g.std() * np.sqrt(12)):+.0f}pt" in txt and txt.count("前向きの見直しの線") == 2
    assert "強くなったとは言えない" in txt and "| S&P500（円建て・配当込み） |" in txt and all(f"| {w} | " in txt for w in V.AUDITS)
    for r in back["rows"]:                                    # 版2 を良くすると、文が変わる
        if r["side"] == "版2":
            r["rows"] = [{**x, "after_tax": x["after_tax"] + 0.05} for x in r["rows"]]
            r["month"] = [(k, v + 0.004 + 0.001 * (q % 2)) for q, (k, v) in enumerate(r["month"])]
    assert "過去の計算では版2 の方が強い" in V.ref_table([back], 0.02) and "強くなったとは言えない" in V.ref_table([back], 0.06)
    more = V.ref_set({}, [0], "2012-03-01", "2012-12-20", f=V.Form(five=small, wide=V.WIDE), workers=1, also=("c5",))              # 段2: 案5 だけの形を並べる
    assert [r["way"] for r in more["rows"] if r["side"] == "案5 だけ"] == ["そのまま", "25銘柄"] and len(more["rows"]) == 2 * 15 + 2
    old = lambda x: [r["rows"] for r in x["rows"] if r["side"] != "案5 だけ" and (r["side"], r["way"]) != ("元の形", "25銘柄")]     # 並べても、元の形と版2 の数字は変わらない（WIDE は、このテストの途中で変えた）  # noqa: E731
    np.testing.assert_equal(old(more), old(got))
    two = V.ref_table([json.loads(json.dumps(more, ensure_ascii=False))], 0.02)
    assert two.count("案5 だけ") == 3 and two.count("→ 25銘柄の口座（物差し B）") == 2 and "| 案5 だけ（25銘柄の口座） |" in two
    with pytest.raises(RuntimeError, match="2019年以降は"):
        V.ref_set({}, [0], "2019-01-04", "2019-12-30", also=("c5",))
    for r in back["rows"]:                                    # 広げた分を除くと負ける形なら、「強い」とは書かない
        if (r["side"], r["way"]) == ("版2", V.BIG):
            r["rows"] = [{**x, "after_tax": x["after_tax"] - 0.2} for x in r["rows"]]
    assert "小さい銘柄の分だけ" in V.ref_table([back], 0.02) and "強くなったとは言えない" in V.ref_table([back], 0.06)
    with pytest.raises(SystemExit, match="元の形のまま"):         # 版2 を固定する前は、2019年以降を計算できない
        monkeypatch.setattr(V, "V2", V.Form())
        V.main(["ref", "--set", "0", "--out", str(tmp_path)])
