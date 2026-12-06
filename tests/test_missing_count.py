"""ほぼ揃った日に、その日だけ株価が欠けた銘柄の数を数えて知らせる（ジャーナル §116、§108 の T-09）。"""
import json

import numpy as np
import pandas as pd

from kabuscout import db, pipeline, report, site

DAYS = pd.bdate_range("2026-11-02", "2026-11-27")


class _Store:
    def __init__(self, close, volume):
        self.c, self.v = close, volume

    def load(self, start=None, end=None, codes=None, fields=None, **kw):
        k = (self.c.index >= pd.Timestamp(start)) & (self.c.index <= pd.Timestamp(end))
        cols = [c for c in codes if c in self.c.columns]
        return {"close": self.c.loc[k, cols], "volume": self.v.loc[k, cols]}


def _store():
    c = pd.DataFrame(100.0, index=DAYS, columns=["1111", "2222", "3333", "4444", "5555"])
    v = pd.DataFrame(1e6, index=DAYS, columns=c.columns)
    v["2222"] = 10.0                       # 売買代金が小さい銘柄
    c.loc[DAYS[-1], ["1111", "2222"]] = np.nan  # 最後の日だけ欠けた
    c.loc[DAYS[-8]:, "3333"] = np.nan        # ずっと前から無い（上場廃止など）→ 数えない
    return _Store(c, v)


def test_counts_only_codes_missing_on_that_day():
    got = pipeline.missing_on(_store(), ["1111", "2222", "3333", "4444", "5555"], DAYS[-1], min_turnover=1e7)
    assert (got["have"], got["expected"], got["missing"]) == (2, 4, 2)
    assert got["codes"] == ["1111", "2222"]
    assert (got["target_expected"], got["target_missing"], got["target_codes"]) == (3, 1, ["1111"])
    full = pipeline.missing_on(_store(), ["4444", "5555"], DAYS[-1])
    assert full["missing"] == 0 and "target_missing" not in full


def test_report_line_warns_only_when_many_target_codes_are_missing():
    assert report.coverage_line({}) == "" and report.coverage_line({"coverage": dict(missing=0)}) == ""
    few = {"coverage": dict(missing=3, expected=3700, codes=["1", "2", "3"], target_missing=1, target_codes=["1"])}
    assert report.coverage_line(few).startswith("ℹ️ 株価が欠けた銘柄 3/3,700（売買代金の基準を満たす銘柄では 1）: 1。")
    assert report.coverage_line(few, warn_only=True) == ""  # 短い通知（ntfy）には ⚠️ のときだけ
    many = {"coverage": dict(missing=40, expected=3700, codes=[str(i) for i in range(20)],
                             target_missing=report.COVERAGE_WARN, target_codes=[str(i) for i in range(12)])}
    assert report.coverage_line(many).startswith("⚠️") and "ほか" in report.coverage_line(many, warn_only=True)


def test_status_file_carries_the_count(cfg, tmp_path):
    con = db.connect(cfg["data"]["db_path"])
    con.execute("INSERT INTO runs VALUES ('2026-11-27','','','ok','')")
    got = json.loads(site.write_status(con, tmp_path).read_text())
    assert got["coverage"] is None and got["next_needed"] == "2026-11-30"  # 古い日の記録には無い
    cov = dict(day="2026-11-27", have=3690, expected=3694, missing=4, codes=["1111"])
    con.execute("INSERT INTO summaries VALUES ('2026-11-27', ?)", (json.dumps(dict(coverage=cov)),))
    assert json.loads(site.write_status(con, tmp_path).read_text())["coverage"] == cov
