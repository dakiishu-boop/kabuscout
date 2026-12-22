"""research/manual_orders.py（ジャーナル §153）: 売りの結果の手計算・口座の計算が backtest.simulate と同じこと・税と読み方。"""
import numpy as np
import pandas as pd
import pytest

from kabuscout import backtest, learner
from research import manual_orders as mo
from tests.conftest import FakeStore

H = 3


def _path(bars, H=H):
    """bars: 約定日からの (始, 高, 安, 終)。H+1 日に足りない分は空（データの終わり）。"""
    a = np.full((H + 1, 4), np.nan)
    a[:len(bars)] = bars
    p = {k: a[:, i:i + 1].astype("float32") for i, k in enumerate("ohlc")}
    return {**p, "entry": a[0, :1].copy(), "fac": np.ones(1)}


def _run(bars, form, close0=100.0, atr=10.0, beyond=False):
    r = mo.exits(_path(bars), [close0], [atr], 2.0, 1.0, H, form, np.array([beyond]))
    return round(float(bars[0][0] * (1 + r["ret"][0])), 3), int(r["exit_days"][0]), str(r["why"][0])


FLAT = (100, 101, 99, 100)


def test_m1_fixed_from_signal_close():
    # 利確 120・損切 90（シグナルの日の終値 100 から）
    assert _run([(88, 130, 80, 100)] + [FLAT] * 3, "M1") == (87, 1, "stop")      # 寄付がもう損切以下 → 1ティック不利ですぐ売れる
    assert _run([(125, 130, 80, 100)] + [FLAT] * 3, "M1") == (125, 1, "take")    # 寄付が利確以上 → 寄付で売れる（後で下げても）
    assert _run([(105, 121, 89, 100)] + [FLAT] * 3, "M1") == (89, 1, "stop")     # 同じ日に両方 → 損切
    assert _run([(105, 121, 95, 100)] + [FLAT] * 3, "M1") == (120, 1, "take")
    assert _run([FLAT, (85, 95, 84, 90), FLAT, FLAT], "M1") == (84, 2, "stop")   # 2日目に窓を開けて下
    assert _run([FLAT, FLAT, FLAT, (97, 130, 50, 60)], "M1") == (97, 4, "time")  # 期限の翌営業日の寄付


def test_m2_no_orders_on_the_entry_day():
    # 寄付 100 → 利確 120・損切 90。1日目は何に触れても売らない
    assert _run([(100, 130, 80, 95), FLAT, FLAT, FLAT], "M2") == (100, 4, "time")
    assert _run([(100, 101, 80, 85), (88, 95, 86, 90), FLAT, FLAT], "M2") == (87, 2, "stop")
    assert _run([(100, 130, 99, 125), (123, 126, 99, 100), FLAT, FLAT], "M2") == (123, 2, "take")


def test_real_forms_when_the_stop_cannot_be_placed():
    # 終値 100 → 制限値幅は 50円、101〜199円も 50円。atr 60 で損切 40・利確 220（どちらも翌日の値幅の外）
    kw = dict(atr=60.0)
    d1 = (100, 110, 39, 100)
    assert _run([d1, FLAT, FLAT, FLAT], "M1", **kw) == (39, 1, "stop")            # §153: 値幅の外でも置いてあるものとしていた
    assert _run([d1, FLAT, FLAT, FLAT], "M1R", **kw) == (100, 4, "time")          # 置けないので売れない。終値は損切より上
    assert _run([(100, 110, 30, 38), (45, 50, 42, 48), FLAT, FLAT], "M1R", **kw) == (45, 2, "under")  # 終値が損切以下 → 翌朝の寄付（1ティック引かない）
    assert _run([(100, 101, 60, 80), (70, 75, 39, 60), FLAT, FLAT], "M1R", **kw) == (100, 4, "time")  # 終値 80 → 下限 50。まだ置けない
    assert _run([(100, 101, 60, 65), (60, 65, 39, 60), FLAT, FLAT], "M1R", **kw) == (39, 2, "stop")   # 終値 65 → 下限 35。同じ値段で置き直せる
    r = mo.exits(_path([d1, FLAT, FLAT, FLAT]), [100.0], [60.0], 2.0, 1.0, H, "M1R", np.array([False]))
    assert r["touched"][0] and r["out_nights"][0] == 3


def test_real_forms_same_as_before_when_orders_fit():
    for bars in ([(88, 130, 80, 100)] + [FLAT] * 3, [(105, 121, 89, 100)] + [FLAT] * 3, [FLAT, (85, 95, 84, 90), FLAT, FLAT], [FLAT] * 4):
        assert _run(bars, "M1R") == _run(bars, "M1")
        assert _run(bars, "M2R") == _run(bars, "M2")
    # M2R: 買った日の終値がもう損切以下なら、翌朝の寄付で売る（§153 の M2 は、寄付が損切より上なら損切の値段まで待っていた）
    assert _run([(100, 101, 80, 85), (95, 96, 86, 90), FLAT, FLAT], "M2") == (89, 2, "stop")
    assert _run([(100, 101, 80, 85), (95, 96, 86, 90), FLAT, FLAT], "M2R") == (95, 2, "under")


def test_verdict_real_wording():
    assert mo.verdict_real(-0.005, 0.30, -0.009, 0.0) == (True, "実際どおりにしても線を満たす")
    assert mo.verdict_real(-0.012, 0.30, -0.03, 0.01) == (False, "実際どおりにすると線を割る（決めきれない）")
    assert mo.verdict_real(-0.005, 0.40, -0.009, 0.0) == (False, "実際どおりにすると線を割る")


def test_end_of_data_stays_open_and_gap_is_cashed():
    assert _run([FLAT, FLAT], "M1", beyond=True)[1:] == (mo.OPEN_END, "")
    assert _run([FLAT, (98, 99, 97, 98)], "M1") == (98, 3, "gone")               # 値段の途切れ → 最後の終値


def test_renewals_count():
    assert mo.renewals([1, 15, 16, 30, 31, 61], 60, "M1").tolist() == [0, 0, 1, 1, 2, 3]
    assert mo.renewals([1, 16, 17, 61], 60, "M2").tolist() == [0, 0, 1, 3]


def test_limit_width_table():
    assert mo.limit_width([99, 100, 199, 1000, 2999, 3000]).tolist() == [30, 50, 50, 300, 500, 700]


class PxStore(FakeStore):
    def __init__(self, px):
        self.px, self.close = px, px["close"]

    def load(self, start=None, end=None, codes=None, fields=None):
        return {f: self.px[f][list(codes)] for f in (fields or ("open", "high", "low", "close"))}

    def split_factor(self, index, codes):
        return pd.DataFrame(1.0, index=index, columns=list(codes))

    def load_dividends(self, codes=None):
        d = pd.DataFrame(0.0, index=self.close.index, columns=list(codes))
        d.iloc[30] = 1.0
        return d


@pytest.fixture
def world(cfg):
    """作り物の株価40銘柄×260日と、毎日10件の候補。"""
    rng = np.random.default_rng(1)
    cal = pd.bdate_range("2024-01-04", periods=260)
    codes = [f"{1000 + i}" for i in range(40)]
    c = pd.DataFrame(rng.uniform(300, 2500, 40) * np.exp(np.cumsum(rng.normal(0, 0.025, (260, 40)), axis=0)), index=cal, columns=codes).round()
    o = (c.shift(1).fillna(c) * np.exp(rng.normal(0, 0.01, c.shape))).round()
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, c.shape)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, c.shape)))
    store = PxStore(dict(open=o, high=hi, low=lo, close=c))
    rows = []
    for i in range(0, 256):
        for k in rng.choice(40, 10, replace=False):
            rows.append(dict(date=cal[i], code=codes[k], ti=i, ci=k, close=float(np.float32(c.iat[i, k])), atr=float(c.iat[i, k] * 0.03), prob=rng.random(),
                             agreement=rng.random(), strategies="squeeze", sector="ABC"[k % 3], crisis=int(i % 50 == 0), mkt_dev75=0.1 if i % 7 else -0.1, mkt_ret20=0.0))
    d = pd.DataFrame(rows)
    cfg["labeling"]["per_strategy"] = {"squeeze": dict(tp_atr=2.0, sl_atr=1.0, horizon_days=20)}
    arr = [x.to_numpy("float32") for x in (o, hi, lo, c)]
    p = learner.forward_paths(*arr, d["ti"].to_numpy(), d["ci"].to_numpy(), 20, fac=np.ones(c.shape))
    r = learner.outcomes(p, d["atr"].to_numpy(), 2.0, 1.0, 20)
    d = d.assign(entry=r["entry"], ret=r["ret"], exit_days=r["exit_days"])[r["complete"]].reset_index(drop=True)
    return cfg, store, cal, backtest.with_stops(d, cfg)


def test_rows_and_account_match_backtest(world):
    cfg, store, cal, d = world
    rows, chk = mo.build_rows(cfg, d, store, chunk=500)
    assert (chk["entry_diff"], chk["close_diff"], chk["p_ret_diff"], chk["p_exit_diff"]) == (0, 0, 0, 0)
    assert set(rows["M1_why"]) >= {"stop", "take", "time"} and (rows["M2_exit"] > 1).all()
    days = mo.day_table(d, cfg)
    ret = {"P": (d["ret"], d["exit_days"]), "M1": (rows["M1_ret"], rows["M1_exit"]), **{f: (rows[f"{f}_ret"], rows[f"{f}_exit"]) for f in ("M2", "M1R", "M2R")}}
    for cost in (0.0, 0.002, 0.005):
        for r, x in ret.values():
            a = mo.account(days, r.to_numpy(), x.to_numpy(), rows["limit_px"].to_numpy(), store.close, cal, cfg, cost)
            b = backtest.simulate(d.assign(ret=r, exit_days=x), cal, cfg, "ai", store=store, cost=cost)
            assert np.allclose(a["equity"], b["equity"], rtol=1e-12)
            assert np.allclose(a["trades"]["net"], b["trades"]["net"]) and len(a["trades"]) > 50
            assert a["counts"]["orders"] >= len(a["trades"])


def test_after_tax_paths_same_as_backtest():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2019-01-04", "2026-12-07")
    for _ in range(20):
        eq = pd.Series(1e6 * np.exp(np.cumsum(rng.normal(0, 0.012, len(idx)))), index=idx)
        m = mo.month_ratio(eq)
        g = m.groupby(m.index.year).prod().to_numpy()
        years = (idx[-1] - idx[0]).days / 365.25
        assert mo.after_tax_paths(g[None], years)[0] == pytest.approx(backtest.after_tax(eq), abs=1e-12)


def test_boot_is_zero_when_forms_are_equal_and_repeatable():
    rng = np.random.default_rng(0)
    m = np.exp(rng.normal(0.005, 0.04, (4, 24)))
    lab = [str(x) for x in pd.period_range("2019-01", periods=24, freq="M")]
    a = mo.boot_diff({"P": m, "M1": m, "M2": m * 0.99}, lab, 2.0, n=200)
    assert np.all(a["M1"] == 0) and np.all(a["M2"] < 0) and len(a["M2"]) == 200
    assert np.array_equal(a["M2"], mo.boot_diff({"P": m, "M1": m, "M2": m * 0.99}, lab, 2.0, n=200)["M2"])


def test_verdict_wording():
    assert mo.verdict(-0.005, 0.30, -0.009, 0.0) == (True, "再現できる")
    assert "決めきれない" in mo.verdict(-0.005, 0.30, -0.02, 0.01)[1]
    assert mo.verdict(-0.01, 0.389, -0.01, 0.0)[0]
    assert mo.verdict(-0.005, 0.40, -0.009, 0.0) == (False, "再現できない（最大下落が線を超える）")
    ok, t = mo.verdict(-0.012, 0.30, -0.03, 0.01)
    assert not ok and "届かない" in t and "決めきれない" in t


def test_cut_prices_undoes_later_splits(tmp_path, monkeypatch):
    idx = pd.bdate_range("2026-12-03", "2026-12-10")
    px = pd.DataFrame({"A": 500.0, "B": 300.0}, index=idx, dtype="float32")  # A は 12/9 に1→2分割（過去の値が半分に書き換わっている）
    sp = pd.DataFrame({"A": 0.0, "B": 0.0}, index=idx)
    sp.loc["2026-12-09", "A"] = 2.0
    sp.loc["2026-12-08", "B"] = 3e-6  # 上場廃止に伴う株式併合。過去の株価は調整されていないので使わない
    for k, t in dict(close=px, volume=px, splits=sp).items():
        t.to_parquet(tmp_path / f"{k}.parquet")
    with pytest.raises(SystemExit):
        mo.cut_prices(str(tmp_path), "2026-12-07")
    monkeypatch.setenv("MO_ALLOW_CUT", "1")
    r = mo.cut_prices(str(tmp_path), "2026-12-07")
    c, v = (pd.read_parquet(tmp_path / f"{k}.parquet") for k in ("close", "volume"))
    assert r["late_splits"] == {"A": 2.0} and r["ignored_splits"] == {"B": [3e-6]} and c.index.max() == pd.Timestamp("2026-12-07")
    assert (c["A"] == 1000).all() and (c["B"] == 300).all() and (v["A"] == 250).all()
