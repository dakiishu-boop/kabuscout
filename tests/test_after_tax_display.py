"""2019年以降の比べる表に、AI の税引後と、日経平均を NISA で持った場合の概算を並べる（ジャーナル §120、§108 の T-02）。"""
import pytest

from kabuscout import report


def test_nikkei_nisa_adds_dividend_minus_fee():
    assert report.nikkei_nisa(0.152) == pytest.approx(1.152 * 1.0155 - 1)
    assert report.nikkei_nisa(0.0) == pytest.approx(0.017 - 0.0015)


def test_weekly_report_shows_after_tax_and_nisa_line():
    bt = dict(since=dict(start="2019-01-01",
                         ai=dict(cagr=0.155, after_tax=0.125, max_dd=-0.25, sharpe=1.0),
                         index=dict(cagr=0.152, max_dd=-0.31, sharpe=0.76)))
    v = report._baseline_fields(bt)[0]["value"]
    assert "AI 年率 **+15.5%**（税引後 +12.5%）" in v
    assert "日経平均（配当なし） 年率 +15.2%" in v
    assert "NISA で（配当込み・非課税の概算） 年率 +17.0%" in v
    del bt["since"]["ai"]["after_tax"]  # 古い backtest.json でも落ちない
    assert "税引後" not in report._baseline_fields(bt)[0]["value"].split("\n")[0]
