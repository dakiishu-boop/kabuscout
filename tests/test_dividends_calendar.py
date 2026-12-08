"""dividends.wide_features の days_to_ex が、データの終わりで切っても全期間と同じになること（ゲートの検証 B）。"""
import numpy as np
import pandas as pd

from kabuscout import dividends


def _jpx(start, end):
    d = dividends.jpx_business_days(pd.Timestamp(start), 400)
    return d[d <= pd.Timestamp(end)]


def test_jpx_business_days_skip_holidays_and_new_year():
    d = dividends.jpx_business_days(pd.Timestamp("2018-12-28"), 5)
    assert [x.strftime("%m-%d") for x in d] == ["12-28", "01-04", "01-07", "01-08", "01-09"]
    feb = dividends.jpx_business_days(pd.Timestamp("2019-02-08"), 2)
    assert [x.strftime("%m-%d") for x in feb] == ["02-08", "02-12"]  # 2/11 建国記念の日


def test_days_to_ex_same_when_truncated_at_the_case_of_2019():
    """2019-01-31 で切ると、2/11・3/21 の祝日の分だけ日数が多くなっていた（直す前は 42 vs 40）。"""
    idx = _jpx("2018-01-04", "2019-06-28")
    close = pd.DataFrame({"5401": 1000.0}, index=idx)
    div = pd.DataFrame({"5401": [30.0, 30.0]}, index=pd.to_datetime(["2018-03-28", "2018-09-26"]))
    full = dividends.wide_features(div, close)["days_to_ex"]
    cut = pd.Timestamp("2019-01-31")
    part = dividends.wide_features(div, close.loc[:cut])["days_to_ex"]
    d = pd.Timestamp("2019-01-29")
    assert full.loc[d, "5401"] == 40
    assert part.loc[d, "5401"] == 40
    a, b = full.loc[:cut, "5401"].to_numpy(), part["5401"].to_numpy()
    assert np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1))


# ユーザーの決定（2026-12-08 の 2）: 本番の経路（その日までのデータ）と検証の経路（全期間のデータ）で、同じ日付の
# days_to_ex が完全に一致すること。年末年始・GW・2〜3月の祝日・シルバーウィークの前後を必ず入れる。
PARITY_CUTS = [
    "2018-12-21", "2018-12-28", "2019-01-04", "2019-01-29", "2019-01-31", "2019-02-08", "2019-03-19",
    "2019-04-25", "2019-04-26", "2019-05-07", "2019-09-13", "2019-12-20", "2019-12-27", "2020-01-06",
    "2023-04-28", "2023-12-28", "2024-01-04", "2024-02-09", "2024-04-26", "2024-05-07", "2025-02-21",
    "2025-04-30", "2025-12-25", "2025-12-26", "2026-01-05", "2026-04-30", "2026-12-01",
]


def _many_dividends(idx):
    """3・6・9・12月末の権利落ち（毎年）と、年の途中の権利落ちを持つ銘柄をいくつか。"""
    cols = {}
    for code, months in (("1001", (3, 9)), ("1002", (12,)), ("1003", (6, 12)), ("1004", (3, 6, 9, 12)), ("1005", (2, 8))):
        ex = []
        for y in range(idx[0].year - 1, idx[-1].year + 1):
            for m in months:
                last = idx[(idx.year == y) & (idx.month == m)]
                if len(last) >= 2:
                    ex.append(last[-2])  # 月末の1営業日前（権利落ち日）
        cols[code] = pd.Series(25.0, index=pd.DatetimeIndex(ex))
    return pd.DataFrame(cols)


_JPX_LONG = dividends.jpx_business_days(pd.Timestamp("2017-01-04"), 2600)
_JPX_LONG = _JPX_LONG[_JPX_LONG <= pd.Timestamp("2027-03-31")]


def _check_parity(cuts):
    idx = _JPX_LONG  # 本物の JPX の暦（古い数え方に戻すテストでも暦は変えない）
    close = pd.DataFrame(1000.0, index=idx, columns=["1001", "1002", "1003", "1004", "1005"])
    div = _many_dividends(idx)
    div = div[div.index <= idx[-1]]
    full = dividends.wide_features(div, close)["days_to_ex"]
    bad = []
    for c in cuts:
        cut = pd.Timestamp(c)
        assert cut in idx, c
        live = dividends.wide_features(div[div.index <= cut], close.loc[:cut])["days_to_ex"]
        a, b = full.loc[cut].to_numpy(), live.loc[cut].to_numpy()  # その日の本番の値と検証の値
        if not np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1)):
            bad.append((c, a.tolist(), b.tolist()))
    return bad


def test_days_to_ex_live_equals_backtest_around_holidays():
    assert _check_parity(PARITY_CUTS) == []


def test_parity_check_catches_the_old_weekday_counting(monkeypatch):
    """古い数え方（平日で足す）に戻すと、このテストの日付のどこかで食い違う（テストが空振りでない確認）。"""
    monkeypatch.setattr(dividends, "jpx_business_days", lambda start, n: pd.bdate_range(start, periods=n))
    bad = _check_parity(PARITY_CUTS)
    assert len(bad) >= 5
    assert {"2018-12-21", "2019-04-25"} & {b[0] for b in bad}
