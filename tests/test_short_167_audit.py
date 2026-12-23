"""§167 の続き B の監査の確かめ: 制限値幅との比べ方、買わない期間の作り方、読み方の文。"""
import numpy as np
import pandas as pd
import pytest

from research import short_167 as B
from research import short_167_audit as A
from research import slow_167 as S


def _mkt(c, o=None, fac=None, seen=None):
    c = np.asarray(c, float)
    T, N = c.shape
    one = np.ones((T, N))
    return S.Mkt(cal=pd.bdate_range("2020-01-06", periods=T), codes=np.array([f"{1000 + j}" for j in range(N)]), o=c.copy() if o is None else np.asarray(o, float), c=c,
                 seen=one > 0 if seen is None else np.asarray(seen, bool), fac=one if fac is None else np.asarray(fac, float), div=one * 0, can=one > 0, turn20=one * 1e9, sector=np.array(["a"] * N))


def test_moves_are_measured_in_the_day_limit_and_across_splits():
    # 1,000円の株の値幅は300円。寄付が上限の1,300円、終値は1,150円
    op, cl = A.moves(_mkt([[1000.0], [1150.0]], o=[[1000.0], [1300.0]]))
    assert np.isnan(op[0, 0]) and op[1, 0] == 1.0 and cl[1, 0] == 0.5
    # 2分割の日: 分割の前は fac=2（実際は 2,000円）。分割の後の基準は 1,000円なので、1,000円のままなら動きは0
    op, cl = A.moves(_mkt([[1000.0], [1000.0]], fac=[[2.0], [1.0]]))
    assert op[1, 0] == 0 and cl[1, 0] == 0
    # 値の付かなかった日の終値は数えない
    assert np.isnan(A.moves(_mkt([[1000.0], [1000.0]], seen=[[1], [0]]))[1][1, 0])


def test_no_buying_when_an_impossible_move_is_near():
    f = np.zeros((10, 1), bool)
    f[6] = True
    assert A.soon(f, ahead=3)[:, 0].tolist() == [False, False, False, True, True, True, False, False, False, False]   # 6日目が、次の日から3日以内に入る晩だけ


def test_trades_holding_through_an_impossible_move_are_marked():
    c = np.full((8, 2), 1000.0)
    c[4:, 0] = 1500.0                                   # 1,000円の株が1日で +500円（値幅は300円）
    m = _mkt(c)
    res = dict(eq=pd.Series(np.full(8, 1_000_000.0), index=m.cal), trades=pd.DataFrame([(0, 1, 6, 1000.0, 1500.0, 100.0, "順位"), (0, 5, 7, 1500.0, 1500.0, 10.0, "順位"), (1, 1, 6, 1000.0, 1000.0, 100.0, "順位")],
                                                                                    columns=["j", "i0", "i1", "e", "x", "u", "why"]))
    t = A.trade_rows(m, res, *A.moves(m), {1: [3]})
    assert t["odd"].tolist() == [True, False, False] and t["fixed"].tolist() == [False, False, True]
    assert abs(t["part"][0] - 0.05) < 1e-12 and t["d0"][0] == str(m.cal[1].date())


def _sets(both, late, real=.195):
    rows = [dict(form=f, k=k, offset=0, cagr=.28, after_tax={A.AS_IS: .22, A.BOTH: both, A.LATE: late, A.REAL: real}.get(f, .2), dd=-.4) for k in (0, 1) for f in A.ORDER]
    sh = dict(n=100, ret=.005, part=1.0)
    mon = lambda k: [dict(month=q, start=f"2019-{q:02d}-01", after_tax=.2 + .01 * (q > 6), **(dict(nisa=.205, taxed=.19) if k == 0 else {})) for q in range(1, 13)]  # noqa: E731
    return [dict(k=k, start="2019-01-04", end="2026-12-18", rows=[r for r in rows if r["k"] == k], all=sh, odd=dict(n=1, ret=.5, part=.1), fixed=dict(n=0, ret=0., part=0.), stuck_buy=1, stuck_sell=2,
                 top=[["1234", "2020-01-06", "2020-01-14", 500.0, .4, .08, False, False]], months=mon(k)) for k in (0, 1)]


def test_reading_follows_the_lines_written_before_the_run():
    a = A.table(_sets(.215, .20))
    assert "1.0pt 以上は下がらない" in a and "NISA の S&P500 には届かない" in a and "特定口座の S&P500 は下回らない" in a and "NISA の S&P500 に勝ったのは 12/24" in a and "| 1234 | 2020-01-06 | 2020-01-14 | 500円 | +40% | +8.0% | 2 | — | — |" in a
    b = A.table(_sets(.205, .18, real=.18))
    assert "1.0pt 以上下がった" in b and "決めた朝に必ず注文できる人だけの候補" in b and "特定口座の S&P500 に届かない" in b
    assert "NISA の S&P500 も上回る" in A.table(_sets(.22, .2, real=.206))


def test_audit_uses_the_same_rule_as_the_main_row():
    assert A.RULE == B.FORMS[B.MAIN]


def test_forward_reading_of_the_frozen_form():
    """凍結した形の読み: 始めた月を除き、12か月そろってから線と比べる。先を見て除く形は並べるだけ。"""
    def sets(n, gap, odd=0.0):
        mon = [str(p) for p in pd.period_range("2026-12", periods=n + 1, freq="M")]
        hold, real = [[k, 0.01 + gap / 12] for k in mon], [[k, 0.01 + (gap + odd) / 12] for k in mon]
        hold[0][1] = real[0][1] = -0.5                                                  # 始めた月（途中から）は数えない
        out = _sets(.21, .2)
        for s in out:
            s.update(start="2026-12-24", end="2027-12-30", ew=[[k, 0.01] for k in mon], by_month={A.HOLD: [hold, hold], A.REAL: [real, real]})
        return out
    bad = A.table(sets(12, -0.18))
    assert "等金額との差 -18.0pt（2027-01〜2027-12 の12か月、4口座の平均" in bad and "手動の候補から外す" in bad and "1件ずつ見る" not in bad
    assert "線より悪くない" in A.table(sets(14, -0.10)) and "2027-01〜2027-12" in A.table(sets(14, -0.10))
    assert "12か月そろうまでは決めない" in A.table(sets(6, -0.30)) and "まるごと終わった月がまだない" in A.table(sets(0, 0.0))
    assert "1件ずつ見る" in A.table(sets(12, 0.02, odd=0.05))
    assert "凍結した形の読み方" not in A.table(_sets(.21, .2))                               # 過去の監査の表は変わらない


def test_compare_finds_values_that_change_when_later_data_arrive():
    """先の情報の点検: 後のデータが入ると変わる値と、欠けの食い違いを見つける。同じなら0。"""
    m, short = _mkt(np.full((6, 3), 1000.0)), _mkt(np.full((4, 3), 1000.0))
    ii, jj = (q.ravel() for q in np.mgrid[0:6, 0:3])
    X = np.column_stack([(jj + 1) / 3, (ii % 2) / 2.0]).astype("float32")
    full = dict(X=X, names=["a", "earn_age"], ii=ii, jj=jj)
    k = ii < 4
    cut = dict(X=X[k].copy(), names=["a", "earn_age"], ii=ii[k], jj=jj[k])
    t = A.compare(cut, short, full, m, days=2)
    assert t.attrs["rows"] == 6 and (t[["diff", "miss", "codes"]].to_numpy() == 0).all()
    cut["X"][-1, 1] += 0.2                                  # 最後の日の1銘柄だけ値が違う
    cut["X"][-2, 0] = np.nan                                # 別の1銘柄は、途中までのデータでは値が無い
    cut["X"][0, 0] = 9.0                                    # 比べる期間より前は見ない
    t = A.compare(cut, short, full, m, days=2).set_index("feature")
    assert abs(t.at["earn_age", "diff"] - 1 / 6) < 1e-9 and t.at["earn_age", "miss"] == 0 and t.at["earn_age", "codes"] == 1
    assert t.at["a", "diff"] == 0 and abs(t.at["a", "miss"] - 1 / 6) < 1e-9 and t.at["a", "codes"] == 1


def test_one_set_and_table_run_end_to_end(monkeypatch):
    """作り物の株価で、1組の計算から表まで通す（年の途中から始めたときに、同じ始まりの日を何度も数えないことも見る）。"""
    from tests.test_slow_167 import _market
    _, _, m, score, elig = _market(T=420, seed=2)
    m.cal = pd.bdate_range("2026-10-01", periods=420)
    monkeypatch.setattr(S, "build", lambda cfg, **k: (dict(fixes=[], names=[]), m))
    monkeypatch.setattr(S, "elig_wide", lambda d, m: elig)
    monkeypatch.setattr(B, "model_score", lambda d, m, k, y0, y1, drop=(), swap=None: score.astype("float32"))
    monkeypatch.setattr(S, "indices", lambda cfg, cal: {"S&P500（円建て・配当込み）": pd.Series(np.linspace(1.0, 1.2, len(cal)), index=cal)})
    s = [A.one_set({}, k, "2026-12-24", "2027-12-30") for k in (0, 1)]
    assert [x["start"] for x in s[0]["months"]] == ["2026-12-24"] and len(s[0]["by_month"][A.HOLD]) == len(B.OFFS)
    txt = A.table(s)
    assert "（2027-01〜2027-12 の12か月、10口座の平均" in txt and "| 2026-12-24 |" in txt
    assert "抜いたもの: なし。使い始めの晩だけ隠したもの: なし" in txt.splitlines()[0]          # 何を使って計算したかが、表に残る
    with pytest.raises(ValueError, match="使った特徴量が違います"):
        A.table([s[0], {**s[1], "used": dict(s[1]["used"], drop=["earn_surprise"])}])
    past = A.one_set({}, 0, "2027-01-01", "2027-12-30")
    assert len(past["months"]) == 12


def test_lead_counts_earnings_used_before_they_were_published():
    cal = pd.bdate_range("2024-05-01", "2024-05-31")
    y = pd.DataFrame(dict(code=["1", "2", "3", "4", "5"], date=pd.to_datetime(["2024-05-10", "2024-05-09", "2024-05-09", "2024-05-13", "2024-05-20"]), surprise=[1.0, 2.0, np.nan, 3.0, 4.0]))
    t = pd.DataFrame(dict(code=["1", "2", "3", "4"], pubdate=pd.to_datetime(["2024-05-10 15:00", "2024-05-10 15:30", "2024-05-10 13:00", "2024-05-10 15:00"])))
    q = A.lead(y, t, cal).set_index("code")
    assert q.at["1", "early"] == 0                          # 同じ日: 翌営業日の引けから使う（発表は前の日の15時）→ 正しい
    assert q.at["2", "early"] == 1 and q.at["2", "gap"] == -1    # Yahoo が1日早く、発表は引けの後: 発表の日の引けで使ってしまう
    assert q.at["3", "early"] == 0                          # Yahoo が1日早いが、発表は13時: その日の引けには出ている
    assert q.at["4", "early"] == -1                         # Yahoo が遅い: 遅れて使うだけ
    assert np.isnan(q.at["5", "early"])                     # TDnet に無い


def test_unseen_hides_only_the_first_night_and_reranks_that_day():
    age = pd.DataFrame([[0, 3, 5, np.nan], [1, 4, 0, 0]], dtype="float32")
    sur = pd.DataFrame([[10., 20., 30., np.nan], [10., 20., 30., 40.]], dtype="float32")
    ii, jj = np.array([0, 0, 0, 0, 1, 1, 1]), np.array([0, 1, 2, 3, 0, 1, 2])          # 2日目の4銘柄目は表に無い
    on = pd.DataFrame(np.nan, index=range(2), columns=range(4))
    for i, j in zip(ii, jj):
        on.iloc[i, j] = sur.iloc[i, j]
    col = on.rank(axis=1, pct=True).to_numpy("float32")[ii, jj]
    d = dict(X=np.column_stack([col]), names=["earn_surprise"], ii=ii, jj=jj)
    out = A.unseen(d, {"earn_age": age, "earn_surprise": sur})
    np.testing.assert_allclose(out, [np.nan, .5, 1., np.nan, .5, 1., np.nan], rtol=1e-6)
    d["X"] = d["X"] + 0.01
    with pytest.raises(RuntimeError, match="作り直せませんでした"):
        A.unseen(d, {"earn_age": age, "earn_surprise": sur})


def test_blind_passes_the_hidden_column_only_to_the_scoring(monkeypatch):
    """--blind: 表を作る途中の値を控えて、使い始めの晩だけ欠けた列を、点を付けるときの差し替えとして渡す。表の列はそのまま。"""
    from autotrade import features as F
    from tests.test_slow_167 import _market
    _, _, m, score, elig = _market(T=420, seed=2)
    m.cal = pd.bdate_range("2026-10-01", periods=420)
    shape = score.shape
    age = pd.DataFrame(np.tile(np.arange(shape[0])[:, None] % 60, (1, shape[1]))).astype("float32")
    sur = pd.DataFrame(np.random.default_rng(0).normal(size=shape)).astype("float32")
    ii, jj = (x.ravel() for x in np.indices(shape))
    col = sur.rank(axis=1, pct=True).to_numpy("float32")[ii, jj]
    monkeypatch.setattr(F, "event_features", lambda *a: dict(earn_age=age, earn_surprise=sur))

    def build(cfg, **k):
        F.event_features(cfg, None, None, None)
        return dict(fixes=[], names=["earn_surprise"], X=col[:, None].copy(), ii=ii, jj=jj), m
    monkeypatch.setattr(S, "build", build)
    monkeypatch.setattr(S, "elig_wide", lambda d, m: elig)
    monkeypatch.setattr(S, "indices", lambda cfg, cal: {"S&P500（円建て・配当込み）": pd.Series(np.linspace(1.0, 1.2, len(cal)), index=cal)})
    got = {}

    def score_(d, m, k, y0, y1, drop=(), swap=None):
        got.update(swap or {}, x=d["X"][:, 0].copy())
        return score.astype("float32")
    monkeypatch.setattr(B, "model_score", score_)
    out = A.one_set({}, 1, "2026-12-24", "2027-12-30", blind=("earn_surprise",))
    assert out["used"] == dict(cols=1, drop=[], blind=["earn_surprise"])
    first = age.to_numpy()[ii, jj] == 0
    assert np.isnan(got["earn_surprise"][first]).all() and not np.isnan(got["earn_surprise"][~first]).any()
    np.testing.assert_array_equal(got["earn_surprise"][~first], col[~first])          # 同じ日は全銘柄が同じ age なので、ほかの日の順位は変わらない
    np.testing.assert_array_equal(got["x"], col)
    got.clear()
    A.one_set({}, 1, "2026-12-24", "2027-12-30")
    assert list(got) == ["x"]
