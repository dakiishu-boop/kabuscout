"""§173 の計算（海外の株で、版2 と3つの形をくらべる）。人工の数字だけで確かめる。"""
import json
import types

import numpy as np
import pandas as pd
import pytest

from research import slow_167 as S
from research import world_170 as W
from research import world_next as N

MO = pd.period_range("2010-01", "2026-12", freq="M").astype(str)
ALL = list(W.CC)


def market(T=900, n=120, start="2012-01-02", seed=0, lag=0.0, groups=6):
    """仲間（groups 組）で動く市場。lag があれば、仲間の動きの一部が1日おくれて入る。"""
    g = np.random.default_rng(seed)
    grp, f = np.arange(n) % groups, g.standard_normal((T, groups)) * 0.012
    r = g.standard_normal((T, 1)) * 0.01 + f[:, grp] * (1 - lag) + g.standard_normal((T, n)) * 0.01
    r[1:] += lag * f[:-1][:, grp]
    c = 1000 * np.exp(np.cumsum(r, 0))
    o = np.vstack([c[:1], c[:-1]]) * (1 + g.normal(0, 0.002, c.shape))
    m = types.SimpleNamespace(cal=pd.bdate_range(start, periods=T), c=c, o=o, seen=np.ones_like(c, bool), can=np.ones_like(c, bool), div=np.zeros_like(c))
    el = g.random((T, n)) < 0.95
    ii, jj = np.nonzero(el)
    return dict(ii=ii.astype("int32"), jj=jj.astype("int32")), m, r


def add_ex(m, seed=1):
    """1年に1回か2回の権利落ち。寄付は、配当の分と、もう少し下がる。"""
    g = np.random.default_rng(seed)
    T, n = m.c.shape
    for j in range(0, n, 2):
        for a in range(int(g.integers(5, 250)), T, 261 if j % 4 else 130):
            m.div[a, j] = 10.0
            m.o[a, j] = m.c[a - 1, j] * (1 - 0.01 * (1 + j % 3)) - 10.0
    return m


def wide(d, m, x):
    out = np.full(m.c.shape, np.nan)
    out[d["ii"], d["jj"]] = x
    return out


def test_days_to_ex_counts_calendar_days_to_last_years_date():
    d, m, _ = market(700)
    m.div[:] = 0
    m.div[100, 7] = 5.0
    x = wide(d, m, N.exdiv_features(d, m)[:, 0])[:, 7]
    left = ((m.cal[100] + pd.Timedelta(days=365)) - m.cal).days.to_numpy()
    want = np.where((left >= 0) & (left <= 84), left / 84, np.nan)
    seen = np.isfinite(wide(d, m, np.ones(len(d["ii"])))[:, 7])
    assert np.allclose(x[seen], want[seen], equal_nan=True) and np.isfinite(want).sum() > 50
    assert np.isnan(N.exdiv_features(d, m)[d["jj"] != 7]).all()                                    # 配当の無い銘柄は空欄


def test_ex_extra_waits_sixty_days_and_needs_two_times():
    d, m, _ = market(900)
    calm = np.zeros(m.c.shape[1])
    m.o[1:] = m.c[:-1]                                                                             # 寄付は、いつも前の日の終値と同じ
    for k, a in enumerate((100, 300, 500)):
        for j, more in ((3, 0.03), (4, 0.0), (5, -0.02)):
            m.div[a, j] = m.c[a - 1, j] * 0.01
            m.o[a, j] = m.c[a - 1, j] * (1 - 0.01 - more)
    x = wide(d, m, N.exdiv_features(d, m)[:, 1])
    row = lambda t: x[t, [3, 4, 5]]  # noqa: E731
    assert np.isnan(x[:360, 3:6]).all()                                                            # 2回目（300日目）から60営業日たつまでは空欄
    t = next(t for t in range(360, 420) if np.isfinite(row(t)).all())
    assert row(t)[0] > row(t)[1] > row(t)[2] and np.isnan(x[:, :3]).all() and calm.sum() == 0       # 配当のほかに下がった銘柄ほど上


def test_no_look_ahead_in_features():
    """ある晩より後の値段・配当を全部書き換えても、その晩までの値は1つも変わらない。そこで切ったデータで作っても同じ。"""
    d, m, _ = market(900)
    add_ex(m)
    g = np.random.default_rng(5)
    for f in (N.exdiv_features, N.peer_features):
        full = f(d, m)
        assert np.isfinite(full).mean() > 0.05
        for t in (420, 611, 777):
            k = d["ii"] <= t
            m2 = types.SimpleNamespace(**{a: (b.copy() if isinstance(b, np.ndarray) else b) for a, b in vars(m).items()})
            m2.c[t + 1:] *= np.exp(g.standard_normal(m2.c[t + 1:].shape) * 0.3)
            m2.o[t + 1:] *= np.exp(g.standard_normal(m2.o[t + 1:].shape) * 0.3)
            m2.div[t + 1:] = np.where(g.random(m2.div[t + 1:].shape) < 0.02, 30.0, 0.0)
            m2.seen[t + 1:] = g.random(m2.seen[t + 1:].shape) < 0.5
            assert np.array_equal(full[k], f(d, m2)[k], equal_nan=True)
            cut = types.SimpleNamespace(**{a: b[:t + 1] for a, b in vars(m).items()})
            assert np.array_equal(full[k], f(dict(ii=d["ii"][k], jj=d["jj"][k]), cut), equal_nan=True)


def test_peers_lead_only_when_the_market_has_a_lag():
    def ic(lag, seed):
        d, m, r = market(900, lag=lag, seed=seed)
        x = N.peer_features(d, m)[:, 0]
        k = (d["ii"] + 1 < len(r)) & np.isfinite(x)
        q = pd.DataFrame(dict(i=d["ii"][k], x=x[k], y=r[d["ii"][k] + 1, d["jj"][k]]))
        return q.groupby("i").apply(lambda z: np.corrcoef(z.x, z.y)[0, 1], include_groups=False).mean()
    assert ic(0.4, 0) > 0.1 and abs(ic(0.0, 1)) < 0.03


def rows(T=1100, n=60, seed=3):
    g = np.random.default_rng(seed)
    cal = pd.bdate_range("2007-01-02", periods=T)
    ii, jj = np.nonzero(np.ones((T, n), bool))
    X = g.random((len(ii), 4)).astype("float32")
    y = (0.2 * (X[:, 0] - 0.5) + g.normal(0, 0.3, len(ii))).astype("float32")
    y[g.random(len(ii)) < 0.05] = np.nan
    return dict(ii=ii.astype("int32"), jj=jj.astype("int32"), X=X, names=list("abcd"), elig=g.random(len(ii)) < 0.9), types.SimpleNamespace(cal=cal), y


def test_walk_is_the_frozen_walk_when_nothing_is_added():
    d, m, y = rows()
    a = S.walk_forward(d, m, y, W.H, W.Y0, W.Y1, 1, N.V.B.EVERY)
    assert np.isfinite(a).any() and np.array_equal(a, N.walk(d, m, y, 1), equal_nan=True)
    more = N.V.add_features(d, N.FEATS["same"], N.features("same", d, m))
    assert more["X"].shape[1] == 6 and np.array_equal(a, N.walk(more, m, y, 1), equal_nan=True)
    assert not np.array_equal(a, N.walk(d, m, y, 1, half=0.5), equal_nan=True)


def test_weight_halves_every_eight_years():
    ii, purge = np.array([0, 1960, 3920]), 3921
    w = N.weight(ii, purge, 8)
    assert w.mean() == pytest.approx(1) and w[2] / w[1] == pytest.approx(2) and w[1] / w[0] == pytest.approx(2)
    assert N.weight(ii, purge, None) is None


def country(cc, mus, seed, late=None):
    """案ごとの、月の差の平均が mus の国。late があれば 2019年からの平均。"""
    r = np.random.default_rng(seed)
    x, new = r.normal(0, 0.03, len(MO)), np.array([str(q) >= "2019" for q in MO])
    month, sums = {f"v2_{k}": dict(zip(MO, x)) for k in ("acc25", "acc5", "edge")}, {f"v2_{n}": dict(after_tax=0.1, dd=-0.4, turnover=70) for n in ("25", "5")}
    for f, mu in mus.items():
        e = r.normal(0, 0.01, len(MO))
        e = e - np.where(new, e[new].mean(), e[~new].mean()) + np.where(new, mu if late is None else late, mu)
        month.update({f"{f}_{k}": dict(zip(MO, x + e)) for k in ("acc25", "acc5", "edge")})
        sums.update({f"{f}_{n}": dict(after_tax=0.1, dd=-0.4, turnover=75) for n in ("25", "5")})
    return dict(cc=cc, name=W.CC[cc].name, month=month, sums=sums)


def world(mu, late=None, ccs=ALL):
    return [country(c, {f: mu for f in N.LINES}, k, late) for k, c in enumerate(ccs)]


def test_judge_uses_the_lines_of_173():
    assert N.LINES == {"exdiv": 2.7, "recent": 2.9, "peer": 3.0} and N.NEW == 1.0
    for f in N.LINES:
        assert N.judge(world(0.004), f)["ok"] and not N.judge(world(0.0), f)["ok"]
        old = N.judge(world(0.008, late=0.0001), f)                                                # 前半だけ良い形は、2019年からの t で落ちる
        assert old["t"] >= 3 and old["halves"]["2019〜26"] >= 0 and old["t_new"] < 1 and not old["ok"]
        assert not N.judge(world(0.02, ccs=ALL[:5]), f)["ok"]                                      # 5か国では読まない
    t = N.judge(world(0.004), "peer")["t"]
    N.LINES["peer"], keep = t + 0.01, N.LINES["peer"]
    try:
        assert not N.judge(world(0.004), "peer")["ok"]
    finally:
        N.LINES["peer"] = keep


def test_each_idea_is_read_against_version_two():
    rs = [country(c, dict(exdiv=0.004, recent=0.0, peer=-0.004), k) for k, c in enumerate(ALL)]
    assert [N.judge(rs, f)["ok"] for f in N.LINES] == [True, False, False]
    q = N.text(rs)
    assert q.count("**合格**") == 1 and q.count("**不採用**") == 2 and q.index("**合格**") < q.index("**不採用**")


def test_result_is_read_once_and_only_when_six_countries_are_ready(tmp_path, capsys):
    for r in world(0.004, ccs=ALL[:5]):
        (tmp_path / f"{r['cc']}.json").write_text(json.dumps(r))
    with pytest.raises(SystemExit) as e:
        N.main(["judge", "--out", str(tmp_path)])
    assert "数字は出さない" in str(e.value) and not (tmp_path / "result.md").exists() and "pt" not in capsys.readouterr().out
    for r in world(0.004):
        (tmp_path / f"{r['cc']}.json").write_text(json.dumps(r))
    N.main(["judge", "--out", str(tmp_path)])
    first = capsys.readouterr().out
    for r in world(-0.01):
        (tmp_path / f"{r['cc']}.json").write_text(json.dumps(r))
    N.main(["judge", "--out", str(tmp_path)])
    assert capsys.readouterr().out == first and first.count("**合格**") == 3
