"""5分足の蓄積（kabuscout/intraday.py）: ネットにつながらず、作り物の yfinance の表で確かめる。"""
import numpy as np
import pandas as pd

from kabuscout import intraday


def fake_download(times_utc, tickers=("7203.T", "^N225")):
    idx = pd.DatetimeIndex(times_utc, tz="UTC", name="Datetime")
    cols = pd.MultiIndex.from_product([list(tickers), ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
                                      names=["Ticker", "Price"])
    v = np.arange(len(idx) * len(cols), dtype=float).reshape(len(idx), len(cols)) + 100
    df = pd.DataFrame(v, index=idx, columns=cols)
    df.iloc[-1, :6] = np.nan  # 最後の足は値が無い（取引の無い銘柄・時刻）
    return df


def test_to_long_converts_to_japan_time_and_codes():
    df = fake_download(["2026-11-04 00:00", "2026-11-04 00:05", "2026-11-04 06:25"])
    lg = intraday.to_long(df)
    assert set(lg["code"]) == {"7203", "^N225"}
    assert lg["datetime"].min() == pd.Timestamp("2026-11-04 09:00")  # UTC 0:00 = 日本時間 9:00
    assert lg["datetime"].dt.tz is None
    assert len(lg[lg["code"] == "7203"]) == 2  # 値の無い足は捨てる
    assert list(lg.columns) == ["datetime", "code", "open", "high", "low", "close", "volume"]


def test_to_long_drops_today_before_the_close():
    df = fake_download(["2026-11-04 05:00", "2026-11-05 01:00", "2026-11-05 01:05"])
    lg = intraday.to_long(df, now=pd.Timestamp("2026-11-05 11:00"))
    assert lg["datetime"].dt.normalize().max() == pd.Timestamp("2026-11-04")
    lg2 = intraday.to_long(df, now=pd.Timestamp("2026-11-05 16:45"))
    assert lg2["datetime"].dt.normalize().max() == pd.Timestamp("2026-11-05")


def test_merge_save_overwrites_same_bar_and_splits_by_month(tmp_path):
    a = intraday.to_long(fake_download(["2026-10-30 05:00", "2026-11-04 00:00", "2026-11-04 00:05"]))
    intraday.merge_save(a, tmp_path)
    b = a[a["datetime"] == pd.Timestamp("2026-11-04 09:00")].assign(close=1.0)
    counts = intraday.merge_save(b, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == ["2026-10.parquet", "2026-11.parquet"]
    nov = pd.read_parquet(tmp_path / "2026-11.parquet")
    assert counts["2026-11"] == len(nov) and not nov.duplicated(["datetime", "code"]).any()
    assert (nov.loc[nov["datetime"] == pd.Timestamp("2026-11-04 09:00"), "close"] == 1.0).all()


def _bars(day_counts: dict) -> pd.DataFrame:
    rows = [(pd.Timestamp(f"{d} 10:00"), f"{i:04d}") for d, n in day_counts.items() for i in range(n)]
    return pd.DataFrame(rows, columns=["datetime", "code"])


def test_auto_period_reaches_back_to_thin_days(tmp_path):
    days = {f"2026-11-{d:02d}": 100 for d in (24, 25, 26, 27, 30)}
    days.update({"2026-12-01": 100, "2026-12-02": 100, "2026-12-03": 100, "2026-12-04": 100, "2026-12-07": 100})
    full = _bars(days)
    full[full["datetime"].dt.month == 11].to_parquet(tmp_path / "2026-11.parquet")
    dec = _bars({**{k: v for k, v in days.items() if k.startswith("2026-12")}, "2026-12-08": 70, "2026-12-09": 75,
                 "2026-12-10": 50, "2026-12-11": 10})
    dec.to_parquet(tmp_path / "2026-12.parquet")
    # 12/8 から取りこぼしが続いた → 12/8 まで戻る（12/14 − 12/8 = 6日 + 3 = 9日）
    assert intraday.auto_period(tmp_path, pd.Timestamp("2026-12-14 16:45")) == "9d"
    # 取りこぼしが無ければ今まで通り最短 8日
    _bars(days).loc[lambda x: x["datetime"].dt.month == 12].to_parquet(tmp_path / "2026-12.parquet")
    assert intraday.auto_period(tmp_path, pd.Timestamp("2026-12-08 16:45")) == "8d"


def test_collect_retries_missing_tickers_once(tmp_path, monkeypatch):
    import sys
    import types
    codes = [f"{1000 + i}" for i in range(30)]
    calls = []

    def fake(yf, part, period):
        calls.append(list(part))
        ok = part if len(calls) > 1 else part[:5]  # 1回目は5銘柄だけ取れる、取り直しでは全部取れる
        return fake_download(["2026-12-11 00:00", "2026-12-11 00:05", "2026-12-11 00:10"], tickers=tuple(ok))

    monkeypatch.setitem(sys.modules, "yfinance", types.ModuleType("yfinance"))
    monkeypatch.setattr(intraday, "_download", fake)
    monkeypatch.setattr(intraday, "universe_codes", lambda cfg: codes)
    monkeypatch.setattr(intraday, "out_dir", lambda cfg: tmp_path)
    cfg = {"universe": {"market_proxy": "^N225"}}
    res = intraday.collect(cfg, period="8d", chunk=100, pause=0, retry_pause=0)
    assert res["retried"] == 27 and res["recovered"] == 27 and res["missing"] == 0
    assert len(calls) == 2 and "1000.T" not in calls[1]
