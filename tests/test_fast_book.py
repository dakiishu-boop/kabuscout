"""§168 の版2 の毎晩の一覧（research/fast_book.py）の確かめ: 一覧から計算し直した口座が、全部の点数で計算した口座と同じになること。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from research import fast_book as F
from research import short_168 as V
from research import slow_167 as S
from research import slow_book as B
from tests.test_short_168 import _random_table
from tests.test_slow_167 import _market

RULE = replace(V.NIGHT, n=5, keep=12, depth=10, small=0.002)


def _data(T=160, seed=0, splits=True):
    m, score, elig = _market(T=T, seed=seed, splits=splits)[2:]
    m.turn20[:] = np.where(np.arange(m.c.shape[1]) % 3 == 0, 5e7, 5e8)                  # 3銘柄に1つは小さい銘柄
    return m, score, elig


def _lists(m, score, elig, days, rows=20):
    out = {}
    for i in days:
        t = B.shortlist({"s0": score[i], B.AVG: -score[i]}, elig[i], m.codes, rows)
        j = pd.Index(m.codes).get_indexer(t["code"])
        t.insert(1, "name", "x"), t.insert(2, "small", (m.turn20[i, j] < V.SMALL).astype(int))
        out[m.cal[i]] = (t, {})
    return out


def _cut(m, n):
    return S.Mkt(cal=m.cal[:n], codes=m.codes, sector=m.sector, **{k: getattr(m, k)[:n] for k in ("o", "c", "seen", "fac", "div", "can", "turn20")})


@pytest.mark.parametrize("splits,skip", [(False, ()), (True, ()), (True, (41, 42, 77))])
def test_book_from_nightly_lists_equals_full_scores(splits, skip):
    """口座は、一覧（上の銘柄だけ）から計算しても、全部の点数から計算したものと同じ。一覧の無い晩は、点数の無い晩と同じ。"""
    m, score, elig = _data(splits=splits)
    sc = score.astype(float).copy()
    sc[list(skip)] = np.nan
    a = V.simulate(m, sc, elig, RULE, str(m.cal[30].date()), "2030-01-01")
    b = F.replay(m, _lists(m, score, elig, [i for i in range(30, len(m.cal)) if i not in skip]), "s0", RULE)
    assert len(a["trades"]) > 30 and len(b["trades"]) == len(a["trades"])
    np.testing.assert_allclose(b["eq"].to_numpy(), a["eq"].to_numpy(), rtol=1e-6)       # 仮の営業日を1日足すので、最後の日まで同じ
    small = a["trades"]["j"] % 3 == 0
    assert small.any() and (~small).any()


def test_orders_tonight_are_what_happens_next():
    """今夜の注文として出した売り・買いが、次の営業日の株価が入ったときの口座の動きと合う。"""
    m, score, elig = _data(T=120, seed=5)
    m.can[:] = True
    ls = _lists(m, score, elig, range(30, 119))
    first = F.replay(_cut(m, 31), {k: v for k, v in ls.items() if k <= m.cal[30]}, "s0", RULE)
    assert first["buy"] and not first["sell"] and not first["held"] and first["eq"].iloc[-1] == RULE.capital
    seen = 0
    for n in range(40, 80):
        now = F.replay(_cut(m, n), {k: v for k, v in ls.items() if k <= m.cal[n - 1]}, "s0", RULE)
        nxt = F.replay(_cut(m, n + 1), {k: v for k, v in ls.items() if k <= m.cal[n - 1]}, "s0", RULE)       # 次の日の株価だけが増えた（一覧はまだ無い）
        assert set(nxt["held"]) == set(now["held"]) - {c for c, _ in now["sell"]} | {c for c, _ in now["buy"]}
        assert not nxt["sell"] and not nxt["buy"]
        seen += len(now["sell"]) + len(now["buy"])
    assert seen > 10


def test_due_only_on_trading_nights_without_a_list():
    assert F.due({}, pd.Timestamp("2026-12-25")) == "decide" and F.due({pd.Timestamp("2026-12-25"): 0}, pd.Timestamp("2026-12-25")) == "none"
    assert F.due({}, pd.Timestamp("2026-12-26")) == "none" and F.due({}, pd.Timestamp("2027-01-01")) == "none"


def test_list_uses_the_same_scores_as_the_reference_run(monkeypatch, tmp_path):
    """一覧の順位は、版2 の点数（組ごとの3つのモデルの平均）の順位。買ってはいけない銘柄は、買ってよい印を外す。書いた一覧は読み直せて、書き換えられない。"""
    d, m = _random_table(T=780, N=60)
    m.turn20[:] = np.where(np.arange(60) < 20, 5e7, 5e8)
    small = d["jj"] < 20
    d["elig"] = ~small
    d["r5"] = np.where(small, np.nan, d["r5"]).astype("float32")
    seeds = []

    def fake(q, mk, y, hz, y0, y1, seed, every, cols):                    # 速くするため（学び方は test_short_168 で見た）
        assert q["elig"].all() and every == 3 and y0 == y1 == mk.cal[-1].year and "earn_surprise" not in cols
        seeds.append(seed)
        return (q["X"][:, 3] + 0.01 * seed * q["X"][:, 0]).astype("float32")
    monkeypatch.setattr(S, "walk_forward", fake)
    monkeypatch.setattr(S, "build", lambda cfg, horizons, end, events, fund: (d, m) if events and not fund else None)
    monkeypatch.setattr(B, "do_not_buy", lambda cfg, day: {m.codes[7]: "監理"})
    monkeypatch.setattr(B, "names", lambda cfg: {m.codes[0]: "会社"})
    f = V.Form(label="res", low=True, five=RULE, wide=V.LOW_WIDE)
    t, info = F.decide({}, f=f)
    assert sorted(seeds) == list(range(21)) and info["day"] == str(m.cal[-1].date()) and info["can_buy"] == 59
    X = d["X"][d["ii"] == len(m.cal) - 1]
    s2 = X[:, 3] + 0.01 * 7 * X[:, 0]                                     # 組2 = 種 6・7・8 の平均
    got = t.sort_values("s2")["code"].tolist()
    assert got == [m.codes[j] for j in np.argsort(-s2, kind="stable")]
    assert t.set_index("code").loc[m.codes[7], "elig"] == 0 and set(t.loc[t["small"] == 1, "code"]) == set(m.codes[:20]) and list(t.columns[:4]) == ["code", "name", "small", "elig"]
    p = B.write_list(t, info, tmp_path)
    back = B.read_lists(tmp_path)
    assert list(back) == [m.cal[-1]] and back[m.cal[-1]][0]["code"].tolist() == t["code"].tolist() and p.name == f"{info['day']}.csv"
    with pytest.raises(FileExistsError):
        B.write_list(t, info, tmp_path)


def test_report_shows_orders_and_the_hand_list(monkeypatch, tmp_path):
    m, score, elig = _data(T=120, seed=2)
    monkeypatch.setattr(F, "COLS", ["s0", B.AVG])
    monkeypatch.setattr(V, "V2", V.Form(five=RULE))
    monkeypatch.setattr(B, "market", lambda cfg, start, end: m)
    monkeypatch.setattr(B, "names", lambda cfg: {})
    monkeypatch.setattr(B, "since_start", lambda cfg, cal: ["| S&P500 | — | +1.00% | 0.0% | — | — |"])
    for day, (t, _) in _lists(m, score, elig, range(100, 120)).items():
        B.write_list(t, dict(day=str(day.date())), tmp_path)
    txt = F.report({}, tmp_path)
    ok = pd.DataFrame(dict(code=m.codes, s=-score[119]))[elig[119]].sort_values("s", ascending=False)["code"].tolist()          # 「平均」の列は score の逆の順
    assert "持ち続けてよい銘柄（12位以内、上から順）: " + ok[0] in txt and txt.count("（小さい）") > 0 and f"| 1 | {ok[0]} |" in txt and f"| 10 | {ok[9]} |" in txt and "| 11 | " not in txt
    assert "一覧の無い晩 0回" in txt and "| S&P500 |" in txt and "注意" not in txt
    (tmp_path / f"{m.cal[119].date()}.csv").unlink()
    late = F.report({}, tmp_path)
    assert "晩の一覧がまだありません" in late and "自分の口座で回すとき" not in late and "一覧の無い晩 1回" in late
