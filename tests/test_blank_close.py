"""Yahoo が夜中に前の営業日の終値だけを空にする（ジャーナル §125）ときの埋め方。"""
import numpy as np
import pandas as pd

from kabuscout import data


def _out(close_last, n=6):
    idx = pd.to_datetime(["2026-12-01", "2026-12-02"])
    codes = [f"{1000 + i}" for i in range(n)]
    o = pd.DataFrame([[100.0] * n, [101.0] * n], index=idx, columns=codes)
    c = pd.DataFrame([[100.5] * n, close_last], index=idx, columns=codes)
    return {"open": o, "high": o + 2, "low": o - 2, "close": c, "volume": o * 0 + 1000}, codes


def test_fills_blanked_close_from_hourly_bars():
    out, codes = _out([np.nan] * 6)
    calls = []
    def hourly(cs, day, batch):
        calls.append((list(cs), day))
        return {cd: 102.0 + i for i, cd in enumerate(cs) if cd != "1005"}  # 1銘柄は最後の取引の値も取れない
    res = data.fill_blank_close(out, 50, source=hourly)
    day = pd.Timestamp("2026-12-02")
    assert calls == [(codes, day)]
    assert res["close"].loc[day, "1000"] == 102.0 and res["close"].loc[day, "1004"] == 106.0
    assert np.isnan(res["close"].loc[day, "1005"])  # 取れなければ空のまま（揃っていない日として後で扱う）
    assert res["close"].loc[pd.Timestamp("2026-12-01"), "1000"] == 100.5  # 前の日は触らない


def test_leaves_normal_days_alone():
    # 終値がある日（昼・夕方の普通の取得）と、空が少しだけの日は1時間足を使わない
    for last in ([101.5] * 6, [101.5] * 5 + [np.nan]):
        out, _ = _out(last)
        res = data.fill_blank_close(out, 50, source=lambda *a: (_ for _ in ()).throw(AssertionError("呼ばない")))
        assert res["close"].equals(out["close"])


def test_download_keeps_the_blanked_day(monkeypatch):
    """_download は終値が全部空の日を落としていた。埋めれば始値・出来高と一緒に残る。"""
    idx = pd.to_datetime(["2026-12-01", "2026-12-02"])
    cols = pd.MultiIndex.from_product([["7203.T", "6758.T", "8306.T"], ["Open", "High", "Low", "Close", "Volume"]])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    raw.loc[idx[1], (slice(None), "Close")] = np.nan
    monkeypatch.setattr(data.yf, "download", lambda *a, **k: raw.copy())
    monkeypatch.setattr(data, "_meta_last_price", lambda codes, day, batch: {c: 5.0 for c in codes})
    out = data._download(["7203", "6758", "8306"], 50, start="2026-11-30")
    assert list(out["close"].index) == list(idx)
    assert (out["close"].loc[idx[1]] == 5.0).all() and (out["open"].loc[idx[1]] == 1.0).all()
