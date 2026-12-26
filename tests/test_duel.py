"""Webの「直感 vs AI」タブに渡すデータ（kabuscout/duel.py）。"""
import json

import pandas as pd

from kabuscout import db, duel, report, site
from kabuscout.data import PriceStore


def _prices(cfg, n=14):
    days = [d for d in pd.bdate_range("2026-11-02", periods=40) if duel.next_trading_day((d - pd.Timedelta(days=1)).strftime("%Y-%m-%d")) == d.strftime("%Y-%m-%d")][:n]
    idx = pd.DatetimeIndex(days)
    c = pd.DataFrame({"1111": [100.0 + i for i in range(n)], "2222": [200.0 - i for i in range(n)]}, index=idx)
    st = PriceStore(cfg["data"]["price_dir"])
    for f in ("open", "high", "low", "close", "volume"):
        x = c - 0.5 if f == "open" else c * 0 + 1000 if f == "volume" else c
        x.to_parquet(st._path(f))
    return [d.strftime("%Y-%m-%d") for d in idx]


def _sig(dates):
    return pd.DataFrame([dict(date=d, code=c) for d in dates for c in ("1111", "2222", "9999")])


def test_hold_returns_use_next_open_and_tenth_close(cfg):
    d = _prices(cfg)
    r = duel.hold_returns(cfg, _sig([d[0], d[3], d[4]]))
    assert set(r) == {d[0]}  # d[4] は10営業日目がまだ無い。d[3] は 9999 の株価が欠けているので数日待つ
    assert set(duel.hold_returns(cfg, _sig([d[3]]).query("code != '9999'"))) == {d[3]}  # そろっていればその日に出す
    assert (r[d[0]]["entry"], r[d[0]]["exit"]) == (d[1], d[10])
    assert r[d[0]]["ret"] == {"1111": round(110 / 100.5 - 1, 6), "2222": round(190 / 198.5 - 1, 6)}  # 株価の無い 9999 は入れない


def test_pick_day_skips_weekend_and_new_year():
    assert duel.next_trading_day("2026-12-11") == "2026-12-14"
    assert duel.next_trading_day("2026-12-30") == "2027-01-04"


def test_broken_prices_do_not_stop_the_page(cfg, monkeypatch):
    con = db.connect(cfg["data"]["db_path"])
    monkeypatch.setattr(duel, "hold_returns", lambda *a: 1 / 0)
    assert duel.collect(con, cfg, _sig(["2026-12-11"])) is None
    assert site.collect(con, cfg)["duel"] is None  # 候補がまだ無い


def test_page_keeps_picks_in_the_browser_only():
    t = site.TEMPLATE.read_text()
    js = t[t.index("// 選択はこのブラウザの"):]
    assert "localStorage.setItem(DKEY" in js
    for word in ("fetch(", "XMLHttpRequest", "sendBeacon", "WebSocket", "new Image"):
        assert word not in js
