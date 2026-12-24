"""§170: 海外の株で版2 をそのまま試す計算の、部品の確かめ（作り物の株価だけ。通信しない）。"""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from research import short_168 as V, world_170 as W  # noqa: E402


def market(n=150, days=900, seed=0, edge=0.0):
    """作り物の市場。edge > 0 なら、前の日に大きく下がった銘柄が、次の日の日中に少し戻る。"""
    g = np.random.default_rng(seed)
    cal = pd.bdate_range("2008-01-01", periods=days)
    raw, sec = {}, {}
    z = g.normal(0, 0.02, (days, n))
    for j in range(n):
        r = z[:, j].copy()
        r[1:] += np.where(z[:-1, j] < -0.02, edge, 0)
        c = 50 * np.exp(np.cumsum(r))
        o = np.r_[50, c[:-1]] * np.exp(g.normal(0, 0.003, days))
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.005, "low": np.minimum(o, c) * 0.995, "close": c, "volume": g.uniform(1e5, 1e6, days)}, index=cal)
        raw[f"A{j:03d}"] = (df, pd.Series({cal[300]: 0.5}, dtype="float64"), pd.Series({cal[500]: 2.0} if j % 10 == 0 else {}, dtype="float64"))
        sec[f"A{j:03d}"] = f"s{j % 5}"
    ix = pd.DataFrame({"close": 1000 * np.exp(np.cumsum(z.mean(axis=1)))}, index=cal)
    return ix, raw, sec


def test_parse_uses_the_exchange_day_and_reads_splits():
    t = [1293760800, 1294020000]      # 2010-12-31 と 2011-01-03 の、ソウルの昼（UTC では前の日の深夜にもなる時間帯を含む）
    j = {"meta": {"exchangeTimezoneName": "Asia/Seoul"}, "timestamp": t, "indicators": {"quote": [{k: [1.0, 2.0] for k in ("open", "high", "low", "close", "volume")}]},
         "events": {"dividends": {"a": {"date": t[1], "amount": 3}}, "splits": {"b": {"date": t[1], "numerator": 5, "denominator": 1}, "c": {"date": t[0], "numerator": 1, "denominator": 0}}}}
    df, div, spl = W.parse(j)
    assert [str(x.date()) for x in df.index] == ["2010-12-31", "2011-01-03"]
    assert div.to_dict() == {pd.Timestamp("2011-01-03"): 3.0} and spl.to_dict() == {pd.Timestamp("2011-01-03"): 5.0}
    assert W.parse({"meta": {}}) is None


def test_panel_drops_broken_names_and_wrong_dividends(monkeypatch):
    monkeypatch.setattr(W, "START", "2008-01-01")
    ix, raw, _ = market(n=12)
    df, div, spl = raw["A001"]
    bad = df.copy()
    bad.iloc[400:, :4] *= 100                                       # ペンスとポンドの取り違えのような段差
    raw["A001"] = (bad, div, spl)
    raw["A002"] = (raw["A002"][0], pd.Series({df.index[300]: 40.0}), spl)   # 株価とほぼ同じ配当 = 単位の誤り
    px, mkt, fac, dv, info = W.panel(raw, ix)
    assert "A001" not in px["close"] and info["jump"] == 1 and info["div"] == 1 and dv["A002"].sum() == 0 and dv["A003"].sum() == 0.5
    assert fac["A000"].iloc[499] == 2 and fac["A000"].iloc[500] == 1 and (fac["A003"] == 1).all()      # 分割の前の日は、調整後 × 2 が実際の値段


def test_fetch_keeps_liquid_names_and_the_index_table(tmp_path, monkeypatch):
    """取る → 表にする、までを偽の通信で通す（韓国は .KS が無ければ .KQ を見る）。"""
    monkeypatch.setattr(W, "START", "2008-01-01")
    ix, raw, _ = market(n=3)
    thin = raw["A002"][0].assign(volume=1.0)

    class Net:
        bad = 0

        def prices(self, code):
            return {"^KS11": (ix, None, None), "000010.KS": raw["A000"], "000020.KQ": raw["A001"], "000030.KS": (thin, *raw["A002"][1:])}.get(code)

        def sector(self, code):
            return "x"
    monkeypatch.setattr(W, "LIST", tmp_path / "l.csv")
    W.LIST.write_text("cc,n,symbol\nkr,0,000010\nkr,1,000020\nkr,2,000030\nkr,3,000040\nuk,0,ZZ.L\n")
    monkeypatch.setitem(W.CC, "kr", W.replace(W.CC["kr"], turn=1e6))
    W.fetch("kr", tmp_path, y=Net())
    index, got, sec = pickle.load((tmp_path / "kr_raw.pkl").open("rb"))
    assert sorted(got) == ["000010.KS", "000020.KQ"] and sec == {"000010.KS": "x", "000020.KQ": "x"}
    assert len(W.panel(got, index)[0]["close"]) == len(ix)


def test_form_and_country_lines():
    assert W.FORMS["v2"] == V.V2 and W.FORMS["base"] == V.Form()
    for c in W.CC.values():
        wide, five = W.rules("v2", c)
        assert not wide.reserve and not five.reserve and wide.every == 1 and wide.keep == 125 and five.keep == 50 and five.small == 0.002
        assert W.narrow(c) == pytest.approx(c.turn * 10 / 3)


def test_until_stops_new_training(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(W, "load", lambda *a: pytest.fail("時刻を過ぎたのに始めた"))
    W.train("uk", tmp_path, "v2", 0, until="00:00")
    assert "始めない" in capsys.readouterr().out


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """fetch の後の全部の手順を、作り物の2か国で通す（1組、2年分）。"""
    mp = pytest.MonkeyPatch()
    d, out = tmp_path_factory.mktemp("w"), tmp_path_factory.mktemp("out")
    for k, v in dict(START="2008-01-01", Y0=2010, Y1=2011, F0="2010-02-01", F1="2011-05-31", SETS=1).items():
        mp.setattr(W, k, v)
    keep = V.SMALL
    for q, cc in enumerate(("uk", "ca")):
        mp.setitem(W.CC, cc, W.replace(W.CC[cc], turn=5e5, floor=1.0, usd=1.0))
        pickle.dump(market(seed=q, edge=0.02), (d / f"{cc}_raw.pkl").open("wb"))
        W.build(cc, d)
        for form in W.FORMS:
            for s in range(3):
                W.train(cc, d, form, s)
        W.read(cc, d, out, workers=1)
    yield d, out
    V.SMALL = keep
    mp.undo()


def test_whole_run_finds_a_planted_edge(run):
    d, out = run
    r = json.loads((out / "uk.json").read_text())
    assert r["sets"] == 1 and set(r["sums"]) == {"base_25", "base_5", "v2_25", "v2_5"}
    e = W.col(r, "v2_edge")
    assert len(e) == 16 and e.mean() > 0.001 and W.col(r, "v2_ic").mean() > 0
    assert not any(k.startswith("A0") for k in json.dumps(r))        # 銘柄の名前は成果物に入らない
    assert "A00" not in (out / "uk.json").read_text()


def test_small_line_follows_the_country(run):
    assert V.SMALL == pytest.approx(W.narrow(W.CC["ca"]))


def fake(cc, before, after, acc=0.002, noise=0.001, seed=0):
    g, ix = np.random.default_rng(seed), pd.period_range("2010-01", "2026-12", freq="M")
    e = np.where(ix.year >= 2025, after, before) + g.normal(0, noise, len(ix))
    f = lambda v: {str(k): float(x) for k, x in zip(ix, v)}  # noqa: E731
    return dict(cc=cc, name=W.CC[cc].name, sets=3, info={}, sums={}, month={"v2_edge": f(e), "base_edge": f(e / 2), "v2_ic": f(e * 10), "v2_spread": f(e * 0 + 0.05),
                                                                            "v2_acc25": f(acc + g.normal(0, noise, len(ix))), "base_acc25": f(g.normal(0, noise, len(ix)))})


@pytest.mark.parametrize("before,after,acc,want", [
    (0.005, 0.001, 0.002, ("たまたまではない", "海外でも効く", "世界中で弱く")),
    (0.005, 0.005, -0.002, ("たまたまではない", "とは言えない", "日本だけ")),
    (0.0, 0.0, 0.0, ("確かめられなかった", "とは言えない", "")),
])
def test_verdict_follows_the_lines_written_beforehand(before, after, acc, want):
    rs = [fake(cc, before, after, acc, seed=k) for k, cc in enumerate(W.CC)]
    v = W.verdict(rs)
    assert len(v) == 3 and all(w in x for w, x in zip(want, v))


def test_pool_leaves_out_the_period_seen_before():
    rs = [fake("us", 1.0, 1.0), fake("kr", 0.0, 0.0), fake("tw", 0.0, 0.0), fake("cn", 0.0, 0.0), fake("hk", 0.0, 0.0)]
    x = W.pool(rs, "v2_edge")
    assert abs(x["2012-01"]) < 0.01 and x["2020-01"] == pytest.approx(0.2, abs=0.01)


def test_table_prints_every_country(run):
    _, out = run
    t = W.table(out)
    assert "英国" in t and "カナダ" in t and "読み3" in t
