"""休場日の行・株価の欠けた日を外す（ジャーナル §111）。"""
import numpy as np
import pandas as pd

from kabuscout import learner
from kabuscout.data import PriceStore, closed_days

N = 60  # 銘柄数（STALE_MIN_CODES 以上）


def _panel():
    """平日10日。3日目=日経平均が空の祝日行、5日目=日経平均も写しの祝日行、
    7日目=取引日だが銘柄の株価が取れていない日、9日目=出来高だけ欠けた本物の取引日、10日目=最新（日経平均が未更新）。"""
    idx = pd.bdate_range("2024-01-01", periods=10)
    rng = np.random.default_rng(0)
    codes = [f"{1000 + i}" for i in range(N)]
    c = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (10, N)), axis=0), index=idx, columns=codes)
    nk = pd.Series(30000 * np.cumprod(1 + rng.normal(0, 0.01, 10)), index=idx)
    for d in (2, 4, 6):            # 前の日の終値の写し
        c.iloc[d] = c.iloc[d - 1]
    nk.iloc[2] = np.nan            # 祝日（日経平均が空）
    nk.iloc[4] = nk.iloc[3]        # 祝日（日経平均も写し）
    nk.iloc[9] = np.nan            # 最新の日は日経平均の更新が遅れている
    c["^N225"] = nk
    o = c * 1.001
    o["^N225"] = nk
    v = pd.DataFrame(1000.0, index=idx, columns=c.columns)
    v.iloc[[2, 4, 6]] = 0
    v.iloc[8] = np.nan             # 出来高だけ欠けた日（値段は本物）
    return dict(open=o, high=c * 1.01, low=c * 0.99, close=c, volume=v), idx


def test_closed_days_rule():
    p, idx = _panel()
    got = closed_days(p["close"])
    assert list(got) == [idx[2], idx[4], idx[6]]


def test_proxy_missing_but_prices_moved_is_kept():
    """日経平均だけ取り漏れた取引日（銘柄の値は動いている）は外さない。"""
    p, idx = _panel()
    c = p["close"].copy()
    c.loc[idx[7], "^N225"] = np.nan
    assert idx[7] not in closed_days(c)


def test_no_proxy_column_means_nothing_dropped():
    p, _ = _panel()
    assert len(closed_days(p["close"].drop(columns=["^N225"]))) == 0


def test_store_load_drops_closed_days(tmp_path):
    p, idx = _panel()
    st = PriceStore(tmp_path)
    st.save(p)
    out = st.load()
    assert list(out["close"].index) == [idx[i] for i in (0, 1, 3, 5, 7, 8, 9)]
    # 期間を区切って読んでも同じ日を外す（期間の最初の日も判定できる）
    part = st.load(start=str(idx[4].date()), fields=["close"])
    assert idx[4] not in part["close"].index and idx[6] not in part["close"].index
    # 保存し直す時（clean=False）は外さない
    assert len(st.load(clean=False)["close"]) == 10
    assert len(st.load(drop_closed=False)["close"]) == 10


def test_signal_before_closed_day_buys_next_real_open(tmp_path):
    p, idx = _panel()
    st = PriceStore(tmp_path)
    st.save(p)
    out = st.load()
    o, h, l, c = (out[k].to_numpy("float32") for k in ("open", "high", "low", "close"))
    ti = np.array([out["close"].index.get_loc(idx[1])])  # 祝日の前の日のシグナル
    fp = learner.forward_paths(o, h, l, c, ti, np.array([0]), 3)
    assert np.isclose(fp["entry"][0], p["open"].iloc[3, 0])  # 翌営業日（4日目）の寄付で買う
    assert not np.isclose(fp["entry"][0], p["close"].iloc[1, 0])


def test_autotrade_panel_drops_closed_days_and_keeps_dividends(tmp_path, monkeypatch):
    """autotrade の暦からも休場日を外す。外した日の配当は次の営業日に寄せる（§112）。"""
    from autotrade import data as AD
    p, idx = _panel()
    st = PriceStore(tmp_path)
    st.save(p)
    div = pd.DataFrame(np.nan, index=idx, columns=p["close"].columns.drop("^N225"))
    div.iloc[2, 0] = 5.0   # 祝日の行に付いた配当
    div.iloc[3, 0] = 1.0   # 次の営業日にもともとある配当
    div.iloc[5, 1] = 2.0
    monkeypatch.setattr(PriceStore, "load_dividends", lambda self, start=None, end=None: div)
    cfg = {"data": {"price_dir": str(tmp_path)}, "universe": {"market_proxy": "^N225"}}
    px, mkt, fac, splits, d = AD.load_panel(cfg, start=str(idx[0].date()))
    assert list(px["close"].index) == [idx[i] for i in (0, 1, 3, 5, 7, 8, 9)]
    assert d.loc[idx[3]].iloc[0] == 6.0 and d.loc[idx[5]].iloc[1] == 2.0
    assert d.notna().sum().sum() == 2
