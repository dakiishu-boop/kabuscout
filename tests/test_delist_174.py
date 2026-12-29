"""§174（上場をやめた会社も入れて、フクロウを測り直す道具）の確かめ: 足さなければ今までの表と同じこと、足しても上場している会社の値が変わらないこと、
見えなくした口座は足さない口座と1円も違わないこと、差の分けまえの合計、途中で消えた会社の値段、配当の日、買収の発表の扱い。"""
import json
import sqlite3
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kabuscout.data import PriceStore
from research import delist_174 as D
from research import short_168 as V
from research import slow_167 as S
from tests.test_slow_167 import _market

T0 = "2022-01-03"


def _walk(rng, cal, n, start=1000.0, vol=0.02):
    c = start * np.exp(np.cumsum(rng.normal(0, vol, (len(cal), n)), axis=0))
    o = c * np.exp(rng.normal(0, 0.004, c.shape))
    return dict(open=o, high=np.maximum(o, c) * 1.004, low=np.minimum(o, c) * 0.996, close=c, volume=np.full(c.shape, 2e5))


def _store(cfg, T=640, N=60, seed=0):
    """作り物の本番の株価（60銘柄と日経平均）・業種・適時開示。"""
    rng, cal = np.random.default_rng(seed), pd.bdate_range(T0, periods=T)
    codes = [f"{1000 + j}" for j in range(N)]
    px = _walk(rng, cal, N)
    pan = {k: pd.DataFrame(v, cal, codes) for k, v in px.items()}
    for k in pan:
        pan[k]["^N225"] = 30000.0 * np.exp(np.cumsum(np.random.default_rng(9).normal(0, 0.01, T))) if k != "volume" else 0.0
    zero = pd.DataFrame(0.0, cal, codes)
    zero.iloc[300, 3] = 20.0
    PriceStore(cfg["data"]["price_dir"]).save({**pan, "dividends": zero, "splits": pd.DataFrame(np.nan, cal, codes)})
    with sqlite3.connect(str(cfg["data"]["db_path"])) as con:
        pd.DataFrame({"code": codes, "name": codes, "sector33": ["化学", "小売業"] * (N // 2)}).to_sql("universe", con, index=False)
    pd.DataFrame({"pubdate": pd.to_datetime(["2023-05-10 15:00", "2023-05-11 15:00"]), "code": ["1003", "2001"], "title": ["決算短信"] * 2, "events": ["earnings"] * 2}).to_parquet(
        cfg["data"]["db_path"].parent / "tdnet.parquet")
    return cal, codes


def _gone(cfg, cal, firms=("20010", "20020", "20030", "10009", "10050")):
    """作り物の J-Quants の分: 2001 = 買収（+40% の後は動かない）、2002 = つぶれる、2003 = 途中で2分割。1000 の新株予約権（末尾9）と、今も上場している 1005 は入らないはず。"""
    rng, folder = np.random.default_rng(7), cfg["data"]["db_path"].parent / "jquants"
    folder.mkdir(parents=True, exist_ok=True)
    out, end = [], {"20010": 560, "20020": 600, "20030": 620, "10009": 630, "10050": 630}
    for f in firms:
        n = end[f] - 100
        c = 1000 * np.exp(np.cumsum(rng.normal(0, 0.03 if f == "20030" else 0.01, n)))
        if f == "20010":
            c[-60:] = c[-61] * 1.4
        if f == "20020":
            c[-40:] = c[-41] * np.linspace(0.8, 0.01, 40)
        o = c.copy()
        raw = c.copy()
        if f == "20030":
            raw[:300] = c[:300] * 2
        out.append(pd.DataFrame({"Date": cal[100:end[f]].strftime("%Y-%m-%d"), "Code": f, "O": raw, "H": raw * 1.01, "L": raw * 0.99, "C": raw, "Vo": 2e5,
                                 "AdjO": o, "AdjH": c * 1.01, "AdjL": c * 0.99, "AdjC": c, "AdjVo": 2e5}))
    cols = ["Date", "Code", "O", "H", "L", "C", "Vo", "AdjO", "AdjH", "AdjL", "AdjC", "AdjVo"]
    pd.concat([*out, pd.DataFrame({"Code": ["20040"]})])[cols].astype(str).replace("nan", None).to_parquet(folder / "delisted_bars.parquet")
    pd.DataFrame({"Code": [*firms, "20040"], "CoName": "x", "S33Nm": "情報･通信業", "MktNm": "スタンダード"}).to_parquet(folder / "delisted_list.parquet")
    fy = dict(Code="20030", DiscTime="15:00", CurFYSt="2022-04-01", CurFYEn="2023-03-31", Div1Q="", Div3Q="")
    pd.DataFrame([dict(fy, DiscDate="2022-11-10", Div2Q="10", DivFY=""), dict(fy, DiscDate="2023-05-10", Div2Q="10", DivFY="30"), dict(fy, Code="99990", DiscDate="2023-05-10", Div2Q="5", DivFY="5")]).to_parquet(
        folder / "fins_summary.parquet")
    return folder


def _build(cfg):
    return S.build(cfg, horizons=(5,), events=True, fund=False)


def test_without_gone_firms_the_tables_are_exactly_the_old_ones(cfg):
    cal, _ = _store(cfg)
    folder = _gone(cfg, cal, firms=("10009",))                                     # 新株予約権だけ → 1社も入らない
    d0, m0 = _build(cfg)
    with D.injected(folder) as box:
        d1, m1 = _build(cfg)
    assert len(box["gone"].kind) == 0
    for k in ("X", "ii", "jj", "elig", "y5", "r5"):
        np.testing.assert_array_equal(d0[k], d1[k], err_msg=k)
    for k in ("o", "c", "seen", "fac", "div", "can", "turn20", "sector", "codes"):
        np.testing.assert_array_equal(getattr(m0, k), getattr(m1, k), err_msg=k)
    d2, _ = _build(cfg)                                                            # 抜けた後は元の作り方に戻っている
    np.testing.assert_array_equal(d0["X"], d2["X"])


def test_gone_firms_are_added_and_the_listed_ones_keep_their_prices(cfg):
    cal, codes = _store(cfg)
    folder = _gone(cfg, cal)
    d0, m0 = _build(cfg)
    with D.injected(folder) as box:
        d1, m1 = _build(cfg)
    g, N = box["gone"], len(codes)
    assert list(m1.codes) == codes + ["2001", "2002", "2003"]                       # 株でないもの・今も上場しているコード・値段の無い会社は入らない
    for k in ("o", "c", "seen", "fac", "div", "can", "turn20", "sector"):
        np.testing.assert_array_equal(getattr(m0, k), getattr(m1, k)[..., :N] if k != "sector" else m1.sector[:N], err_msg=k)
    assert set(m1.sector[N:]) == {"情報・通信業"} and g.kind.to_dict() == {"2001": "張り付き", "2002": "悪い", "2003": "その他"}
    raw = m1.c * m1.fac
    j = N + 2
    assert raw[399, j] / raw[400, j] > 1.8 and abs(m1.c[400, j] / m1.c[399, j] - 1) < 0.1      # 分割は、調整後の値段では段差にならない
    on = d1["jj"] >= N
    assert on.sum() > 300 and np.isfinite(d1["X"][on][:, [d1["names"].index(k) for k in ("ret20", "vol60", "turn_log", "div_yield", "beta120")]]).mean() > 0.95
    first = np.array([d1["ii"][d1["jj"] == q].min() for q in range(N, N + 3)])
    assert (first == 100 + 224).all()                                               # 225日分の値段がそろった晩から
    late = d1["ii"][d1["jj"] == N].max()
    assert late == 559                                                              # 最後の値段の日まで
    n = d0["names"].index("earn_age")
    assert np.isfinite(d1["X"][(d1["jj"] == N) & (d1["ii"] == 360)][:, n]).all()    # 消えた会社の決算の日も、適時開示から入る


def test_dividends_go_to_the_ex_date_once(cfg):
    cal, _ = _store(cfg)
    g = D.read_gone(_gone(cfg, cal), cal, have=[str(1000 + j) for j in range(60)])
    x = g.div["2003"]
    assert {str(t.date()): v for t, v in x[x > 0].items()} == {"2022-09-29": 5.0, "2023-03-30": 15.0}      # 基準日（9/30 と 3/31）の1営業日前。後の2分割の分、半分にする
    assert list(g.div.columns) == ["2001", "2002", "2003"] and g.div[["2001", "2002"]].to_numpy().sum() == 0
    f = pd.DataFrame([dict(Code="20010", DiscDate="2025-10-10", DiscTime="15:00", CurFYSt="2024-09-01", CurFYEn="2025-08-31", Div1Q="", Div2Q="", Div3Q="", DivFY="12")])
    c = pd.bdate_range("2025-01-01", "2025-12-31")
    got = D.dividends(f, ["2001"], c, pd.Series({"2001": len(c) - 1}))
    assert [str(t.date()) for t in got.index[got["2001"] > 0]] == ["2025-08-28"]     # 8/31 は日曜 → 最後の営業日 8/29 の前の日
    assert D.dividends(f, ["2001"], c, pd.Series({"2001": 100})).to_numpy().sum() == 0       # 値段が終わった後の配当は無い


def test_a_vanished_stock_is_valued_at_its_last_close_and_a_halt_at_the_next_open():
    m = _market(T=60, N=4)[2]
    m.div[:] = 0.0
    m.o[:], m.c[:] = 100.0, 100.0
    m.c[30, 0], m.o[30, 0] = 70.0, 80.0
    m.seen[31:, 0], m.c[31:, 0] = False, 70.0                                        # 30日目が最後。終値 70
    m.seen[40:42, 1], m.o[42, 1] = False, 130.0                                      # 2日寄らず、42日目に 130 で寄る
    r = D.forward(m)
    assert r[27, 0] == pytest.approx(-0.30) and r[24, 0] == pytest.approx(-0.20)     # 33日目に売るはず → 最後の終値、30日目に売る → その日の寄付
    assert r[34, 1] == pytest.approx(0.30) and r[39, 1] == pytest.approx(100 / 130 - 1)       # 40日目に売るはず → 42日目の寄付。40日目に買うはず → 42日目の寄付で買う
    np.testing.assert_allclose(r[:50, 2:], 0.0)
    base = S.forward_total_return(*(pd.DataFrame(x, m.cal, m.codes) for x in (m.o, m.c, m.div)), 5).to_numpy()
    np.testing.assert_allclose(r[:54, 2:], base[:54, 2:])


def test_hidden_accounts_equal_accounts_without_the_columns():
    m, score, elig = _market(T=300, N=80, seed=2)[2:]
    gone = np.arange(80) >= 70
    small = replace(m, codes=m.codes[:70], sector=m.sector[:70], **{k: getattr(m, k)[:, :70] for k in ("o", "c", "seen", "fac", "div", "can", "turn20")})
    for r in (V.V2.five, V.V2.wide):
        a = V.simulate(m, np.where(gone, np.nan, score), elig & ~gone, r, "2010-02-01", "2030-01-01")
        b = V.simulate(small, score[:, :70], elig[:, :70], r, "2010-02-01", "2030-01-01")
        np.testing.assert_array_equal(a["eq"].to_numpy(), b["eq"].to_numpy())
        c = V.simulate(m, score, elig, r, "2010-02-01", "2030-01-01")
        assert any(j >= 70 for j in {*c["trades"]["j"], *c["open"]}) and not np.array_equal(a["eq"].to_numpy(), c["eq"].to_numpy())


@pytest.mark.parametrize("n", [25, None])
def test_the_shares_of_the_gap_add_up_to_the_gap(n):
    rng = np.random.default_rng(5)
    sc, el, r = rng.random((40, 400)), rng.random((40, 400)) < 0.8, rng.normal(0, 0.05, (40, 400))
    gone = np.arange(400) >= 360
    q = D.paired(sc, el, gone, r, np.arange(5, 35), n)
    np.testing.assert_allclose(q["part"].sum(axis=1), q["c"] - q["b"], atol=1e-12)
    assert q["part"].shape == (30, 40) and q["hit"].any() and (q["size"] == 25).all() if n else (q["size"] > 25).all()
    none = D.paired(sc, el, np.zeros(400, bool), r, np.arange(5, 35), n)
    np.testing.assert_array_equal(none["b"], none["c"])
    i = 7                                                                            # 1晩を手で確かめる
    k = [j for j in np.argsort(-np.where(el[i], sc[i], -1), kind="stable")][:int(q["size"][2])]
    assert q["c"][2] == pytest.approx(r[i, k].mean())


def test_announced_buyouts_are_skipped_from_that_night_until_they_fail():
    m = _market(T=60, N=4)[2]
    td = pd.DataFrame({"pubdate": [m.cal[20] + pd.Timedelta(hours=16), m.cal[40] + pd.Timedelta(hours=16)], "code": ["1001", "1001"], "events": ["tob_target", "tob_end"]})
    b = D.banned(td, m, 5, 55)
    assert b[20:40, 1].all() and not b[:20, 1].any() and not b[40:, 1].any() and not b[:, [0, 2, 3]].any()
    m.c[:] = 100.0
    m.c[30:, 2] = 140.0
    p = D.pinned(m, 5, 55)
    assert not p[:35, 2].any() and p[35:55, 2].all() and not p[:, [0, 1, 3]].any()


def test_spread_and_reading_follow_the_registered_lines():
    lo, hi = D.spread(np.r_[np.full(50, -0.1), np.zeros(94)])
    assert -8 < lo < -5 < hi < -2 and D.spread(np.zeros(0)) == (0.0, 0.0) and D.spread(np.ones(9)) == (9.0, 9.0)
    assert "水増しがあった" in D.read_line(-1.5, -2, -0.1, 9) and "どちらとも" in D.read_line(-0.5, -0.9, -0.1, 9) and "どちらとも" in D.read_line(-3, -7, 1, 9)
    assert "上げない" in D.read_line(2, 0.5, 4, 9) and "足りない" in D.read_line(-3, -5, -1, 4)


def test_coverage_counts_announcements_before_the_jump(cfg):
    cal, _ = _store(cfg)
    g = D.read_gone(_gone(cfg, cal), cal)
    day = cal[500]                                                                   # 2001 が跳ねた日
    td = lambda t: pd.DataFrame({"pubdate": [t], "code": ["2001"], "events": ["tob_target"]})  # noqa: E731
    a, b, c = (D.coverage(g.px["close"], g.kind, td(t), "2022-01-01", "2030-01-01") for t in (cal[499] + pd.Timedelta(hours=16), day + pd.Timedelta(hours=11), cal[503]))
    assert (a["firms"], a["before_or_same_day"], a["before"]) == (1, 1, 1) and (b["before_or_same_day"], b["before"]) == (1, 0) and c["before_or_same_day"] == 0


def test_run_and_table_end_to_end(cfg, tmp_path):
    cal, _ = _store(cfg, T=760, N=130)
    _gone(cfg, cal)
    kw = dict(ks=[0, 1], workers=1, start="2024-01-04", split="2024-03-01", end="2024-07-10", y=(2024, 2024), data_end="2030-01-01")
    res = {"with": D.run(cfg, True, **kw), "without": D.run(cfg, False, **kw)}
    res = json.loads(json.dumps(res))
    w = res["with"]
    assert w["nights"] == 135 and w["firms"] == {"悪い": 1, "張り付き": 1, "その他": 1} and 0 < w["gone"] < 3 and w["stocks"] > 120
    t = w["top"]["除外なし・上位25"]
    assert np.mean(t["c"]) - np.mean(t["b"]) == pytest.approx(t["全体"]["d"] / 5000) and t["empty"] == 0
    assert len(w["accounts"]["除外あり・5銘柄・C"]) == 10 and set(k.split("・")[2] for k in res["without"]["accounts"]) == {"A"}
    txt = D.table(res)
    assert "読み方（§174" in txt and "nan" not in txt.replace("nan倍", "") and "2001" not in txt
