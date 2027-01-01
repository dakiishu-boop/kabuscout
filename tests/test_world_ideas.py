"""§171 の追加2 の計算（海外の株で、版2 と学ぶ答えだけを変えた形をくらべる）。人工の数字だけで確かめる。"""
import json

import numpy as np
import pandas as pd
import pytest

from research import world_170 as W
from research import world_ideas as I
from research import world_views as X

MO = pd.period_range("2010-01", "2026-12", freq="M").astype(str)
ALL = list(W.CC)


def country(cc, mu, seed, late=None):
    """月ごとの差の平均が mu の国。late があれば 2019年からの平均。"""
    r = np.random.default_rng(seed)
    x, d = r.normal(0, 0.03, len(MO)), r.normal(0, 0.01, len(MO))
    m = np.where(MO.astype(str) >= "2019", mu if late is None else late, mu)
    new = MO.astype(str) >= "2019"
    d = d - np.where(new, d[new].mean(), d[~new].mean())
    q = dict(zip(MO, x)), dict(zip(MO, x + d + m))
    return dict(cc=cc, name=W.CC[cc].name, month={f"{t}_{k}": v for t, v in zip("ab", q) for k in ("acc25", "acc5", "edge")},
                sums={f"{t}_{n}": dict(after_tax=0.1, dd=-0.4, turnover=70 + 5 * (t == "b")) for t in "ab" for n in ("25", "5")})


def world(good, plus=0.012, minus=-0.001, ccs=ALL):
    return [country(c, plus if c in good else minus, k) for k, c in enumerate(ccs)]


def test_judge_needs_t_countries_and_both_halves():
    assert I.judge([country(c, 0.004, k) for k, c in enumerate(ALL)])["ok"]
    assert not I.judge([country(c, 0.0, k) for k, c in enumerate(ALL)])["ok"]
    # 前半だけ良い・4か国だけ良い、はどちらも不合格
    a = I.judge([country(c, 0.008, k, late=-0.002) for k, c in enumerate(ALL)])
    assert a["t"] >= I.LINE and a["halves"]["2019〜26"] < 0 and not a["ok"]
    b = I.judge(world(ALL[:4]))
    assert b["t"] >= I.LINE and len(b["pos"]) == 4 and not b["ok"]
    assert I.judge(world(ALL[:5]))["ok"]                                                # 5/7 でちょうど合格


def test_six_countries_need_five_and_fewer_are_not_read(capsys, tmp_path):
    six = ALL[1:]
    assert I.judge(world(six[:5], ccs=six))["ok"] and not I.judge(world(six[:4], ccs=six))["ok"]
    five = [country(c, 0.02, k) for k, c in enumerate(ALL[:5])]
    assert not I.judge(five)["ok"]
    for r in five:
        (tmp_path / f"{r['cc']}.json").write_text(json.dumps(r))
    with pytest.raises(SystemExit) as e:
        I.main(["judge", "--out", str(tmp_path)])
    assert "数字は出さない" in str(e.value) and "%" not in capsys.readouterr().out and not (tmp_path / "result.md").exists()


def test_seen_us_years_do_not_count():
    """米国の 2010〜18年は、案1・案7・案A を決めるときに見た期間なので、平均にも、プラスの国の数にも、合否にも入らない。"""
    rs = world(["kr", "tw", "cn", "hk"])                                                # 米国を入れなければ 4/7
    q = I.judge(rs)
    us = next(r for r in rs if r["cc"] == "us")
    for t in us["month"]["b_acc25"]:
        if t < "2019":
            us["month"]["b_acc25"][t] += 5.0
    z = I.judge(rs)
    assert z["mean"] == pytest.approx(q["mean"]) and z["pos"] == q["pos"] and "us" not in z["pos"] and not z["ok"]


def test_second_reading_counts_countries_without_the_seen_years():
    """読み2（版2 は元の形より強いか）の「プラスの国の数」にも、米国の 2010〜18年を入れない。"""
    def base(r):
        return dict(r, month={k.replace("a_", "base_").replace("b_", "v2_"): v for k, v in r["month"].items()})
    good = [base(r) for r in world(ALL[1:6])]                                            # 米国とカナダのほかの5か国がプラス
    us = good[0]
    for t in us["month"]["v2_acc25"]:
        if t < "2019":
            us["month"]["v2_acc25"][t] += 5.0
    assert "プラスの国 5/7" in X.second(good) and "効いたとは言えない" in X.second(good)          # 75% は 6か国から
    assert "海外でも効く" in X.second([base(r) for r in world(ALL[:6])])


def test_first_reading_is_final(tmp_path, capsys):
    """2回目に呼んでも、最初に読んだ結果のまま（後から組や国を足して読み直さない）。"""
    for k, c in enumerate(ALL):
        (tmp_path / f"{c}.json").write_text(json.dumps(country(c, 0.004, k)))
    I.main(["judge", "--out", str(tmp_path)])
    a = capsys.readouterr().out
    (tmp_path / "us.json").write_text(json.dumps(country("us", -0.5, 0)))
    I.main(["judge", "--out", str(tmp_path)])
    assert capsys.readouterr().out == a and "合格（版3 の候補）" in a and "7か国" in a


def test_only_the_first_three_seeds_are_used(tmp_path):
    for s in range(6):
        np.save(tmp_path / f"uk_v2_{s}.npy", np.full(4, float(s)))
    assert I.score("uk", tmp_path, "v2").tolist() == [1.0] * 4


def test_front_label_uses_only_the_answer(monkeypatch, tmp_path):
    """学び直す案で変わるのは答えだけ（表・種・学ぶ日の間隔は版2 と同じ引数）。"""
    got = {}
    monkeypatch.setattr(W, "load", lambda cc, d: ("b", "w", "m", {"v2": "res"}, None))
    monkeypatch.setattr(I.V, "target", lambda w, m, kind: (w, m, kind))
    monkeypatch.setattr(I.S, "walk_forward", lambda *a: got.update(a=a) or np.zeros(3))
    I.train("uk", tmp_path, "front", 2)
    assert (tmp_path / "uk_front_2.npy").exists() and not list(tmp_path.glob("tmp*"))
    assert got["a"] == ("w", "m", ("w", "m", "front"), W.H, W.Y0, W.Y1, 2, I.V.B.EVERY)
