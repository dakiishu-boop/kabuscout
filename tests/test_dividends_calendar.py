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
