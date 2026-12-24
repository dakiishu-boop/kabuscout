"""research/data_weak_167.py（段0・段1 の読むだけの道具）のテスト。"""
import numpy as np
import pandas as pd

from research import data_weak_167 as W


def _fact(code, ctx, v, title, pub="2026-11-19"):
    return dict(element="DividendPerShare", context=ctx, value=v, code=code, pubdate=pd.Timestamp(pub), title=title)


def _facts():
    r = "CurrentYearDuration_{}_NonConsolidatedMember_{}"
    return pd.DataFrame([
        _fact("8766", r.format("SecondQuarterMember", "ResultMember"), 122.5, "2027年3月期 第2四半期（中間期）決算短信〔ＩＦＲＳ〕（連結）"),
        _fact("8766", r.format("YearEndMember", "ForecastMember"), 8.17, "2027年3月期 第2四半期（中間期）決算短信〔ＩＦＲＳ〕（連結）"),
        _fact("8766", "PriorYearDuration_YearEndMember_NonConsolidatedMember_ResultMember", 112.5, "2027年3月期 第2四半期（中間期）決算短信"),
        _fact("8011", r.format("SecondQuarterMember", "ResultMember"), 76.0, "2027年２月期 第２四半期（中間期）決算短信〔日本基準〕（連結）", "2026-10-06"),
        _fact("4616", r.format("YearEndMember", "ForecastMember"), 150.0, "2026年11月期　第３四半期決算短信〔日本基準〕（連結）", "2026-10-15"),
        _fact("4616", r.format("YearEndMember", "PreviousMember_ForecastMember"), 99.0, "2026年11月期　第３四半期決算短信", "2026-10-20"),
    ])


def test_disclosed_periods():
    d = W.disclosed(None, _facts()).set_index(["code", "rec"])
    assert d.loc[("8766", pd.Timestamp("2026-09-30")), ["dps", "kind"]].tolist() == [122.5, "実績"]
    assert d.loc[("8766", pd.Timestamp("2026-03-31")), ["dps", "kind"]].tolist() == [112.5, "前の年の実績"]
    assert d.loc[("8766", pd.Timestamp("2027-03-31")), "kind"] == "予想"
    assert d.loc[("8011", pd.Timestamp("2026-08-31")), "dps"] == 76
    assert d.loc[("4616", pd.Timestamp("2026-11-30")), "dps"] == 150        # 直す前の予想（PreviousMember）は使わない


def test_disclosed_prefers_result_and_earliest():
    f = pd.DataFrame([
        dict(Code="13010", DiscDate="2025-05-10", CurFYEn="2025-03-31", Div2Q="40", DivFY="60", FDivFY="", NxFDivFY="30"),
        dict(Code="13010", DiscDate="2024-11-10", CurFYEn="2025-03-31", Div2Q="80", DivFY="", FDivFY="55", NxFDivFY="")])
    d = W.disclosed(f, None).set_index("rec")
    assert d.loc["2024-09-30", "dps"] == 80        # 実績は、最も早い開示（後の分割で書き直される前）
    assert d.loc["2025-03-31", ["dps", "kind"]].tolist() == [60, "実績"]
    assert d.loc["2026-03-31", ["dps", "kind"]].tolist() == [30, "予想"]


def test_check_dividend():
    assert W.check_dividend(122.5, 122.5, [15.0])[0] == "誤り"
    assert abs(W.check_dividend(122.5, 122.5, [15.0])[1] - 8.1667) < 1e-3
    assert W.check_dividend(8.17, 122.5, [15.0])[0] == "正しい"
    assert W.check_dividend(50, 50, [2.0])[0] == "誤り"                      # 2分割も見分ける
    assert W.check_dividend(50, 50, [])[0] == "正しい"
    assert W.check_dividend(25, 100, [2.0, 4.0])[0] == "誤り"                # 2回の分割の片方（2分割）だけが入っていない
    assert W.check_dividend(12.5, 100, [2.0, 4.0])[0] == "正しい"
    assert W.check_dividend(415, 300, [])[0] == "合わない"                    # 特別配当などは直さない
    assert W.check_dividend(6, 30, [5.0])[0] == "正しい"


def test_dividend_rows_and_list():
    idx = pd.to_datetime(["2026-03-30", "2026-08-28", "2026-09-29", "2026-11-27"])
    div = pd.DataFrame({"8766": [7.5, np.nan, 122.5, np.nan], "8011": [23.33, 76, np.nan, np.nan], "4616": [np.nan, np.nan, np.nan, 150]}, index=idx)
    sp = pd.DataFrame({"8766": [np.nan, 15, np.nan], "8011": [3, np.nan, np.nan], "4616": [np.nan, np.nan, 3]}, index=pd.to_datetime(["2026-08-28", "2026-09-29", "2026-11-27"]))
    r = W.dividend_rows(div, sp, W.disclosed(None, _facts()))
    got = {(a.code, f"{a.ex:%m-%d}"): (a.status, round(a.right, 2)) for a in r.itertuples()}
    assert got == {("8766", "03-30"): ("正しい", 7.5), ("8766", "09-29"): ("誤り", 8.17), ("8011", "08-28"): ("誤り", 25.33), ("4616", "11-27"): ("誤り", 50.0)}
    rule = [("8766", pd.Timestamp("2026-09-29"), 122.5, 8.1667), ("8766", pd.Timestamp("2026-03-30"), 7.5, 1.0), ("9999", pd.Timestamp("2015-09-28"), 30, 10)]
    o = W.build_list(r, rule, W.price_steps(pd.DataFrame(), pd.DataFrame()))
    assert r["note"].eq("").all() and r.set_index("code").loc[["8011"], "later"].all()       # 分割の後の開示でも、前後の配当に近い方へ直す
    assert "株式分割前の株式数を基準" in o[o["銘柄"] == "4616"]["根拠"].iloc[0]
    assert o["扱いの案"].value_counts().to_dict() == {"直す": 4, "直さない": 1}
    assert "見本の決まり" in o[(o["銘柄"] == "8766") & (o["扱いの案"] == "直す")]["根拠"].iloc[0]


def test_price_steps_only_when_split_is_recorded():
    idx = pd.bdate_range("2026-02-02", periods=30)
    c = np.where(np.arange(30) < 12, 11040.0, 3713.0)
    close = pd.DataFrame({"8227": c, "1111": c, "2222": 3713.0, "3333": np.where(np.arange(30) < 12, 1500.0, 1000.0)}, index=idx)
    sp = pd.DataFrame({"8227": 3.0, "2222": 3.0, "3333": 1.5}, index=[idx[13]])
    r = W.price_steps(close, sp).set_index("code")
    assert list(r.index) == ["8227", "3333"] and bool(r.loc["8227", "sure"]) and not bool(r.loc["3333", "sure"])
    assert r.loc["8227", "d1"] == idx[12] and abs(r.loc["8227", "r"] - 0.3363) < 1e-3


def _rec():
    d = pd.Timestamp("2026-11-10")
    return pd.DataFrame(dict(date=d, code=["1", "2", "3", "4"], earn_age=[0.0, 0, 0, 0], earn_surprise=[np.nan, 5.0, 8.0, 8.0], s_earnings_drift=[1, 1, 1, 1],
                             n_strat=[1, 1, 2, 1], strategies=["earnings_drift", "earnings_drift", "squeeze,earnings_drift", "earnings_drift"],
                             now=[-3.0, 5.2, -8.0, -9.0], same=[True, True, True, False], start=[7, 7, 7, 7]))


def test_seen_counts_each_result_once():
    r = _rec()
    s = W.seen(pd.concat([r, r]), 0)
    assert s == dict(晩=0, 決算=3, 欠け=1, 見えた=2, 違い=1, 符号が逆=1)       # 使い始めの日が変わった行（same=False）は比べない


def test_with_now_drops_rows_that_no_strategy_picks():
    x = W.with_now(_rec(), 0.0).set_index("code")
    assert list(x.index) == ["2", "3", "4"]
    assert x.loc["3", "strategies"] == "squeeze" and x.loc["3", "n_strat"] == 1 and x.loc["3", "s_earnings_drift"] == 0
    assert x.loc["4", "earn_surprise"] == 8.0


def test_merge_keeps_the_fixable_price_and_reads_the_log():
    ours = pd.DataFrame([["株価", "8227", "2026-02-18", 11040, 3713, 2.97, "", "分割", "直す"], ["配当", "0123", "2026-09-29", 10, 5, 2, "", "開示", "直す"]], columns=W.COLS)
    log = "\n".join(f"2026-12-28T13:40:00.1234567Z {x}" for x in ["前", "#####CSV", *ours.to_csv(index=False).strip().split("\n"), "#####END"])
    got = W.from_log(log)
    assert got["銘柄"].tolist() == ["8227", "0123"]
    steps = pd.DataFrame({"銘柄": ["8227", "9201", "2323", "1783"], "段差の日": ["2026-02-18", "2010-01-13", "2005-09-01", "2008-07-01"], "前の終値": [1.0, 2, 3, 8],
                          "段差の日の終値": [3.0, 1, 30, 67], "比": [3, 0.3, 10, 8.4], "近くの分割の記録": [None, None, "x", None], "本物とみたもの(推測)": [None, "日本航空", None, None]})
    left = pd.DataFrame({"code": ["9201", "2323", "1783", "7777"], "d0": "2000-01-04", "d1": ["2010-01-13", "2005-09-01", "2008-07-01", "2026-12-25"],
                         "c0": [2, 3, 8, 10], "c1": [1, 30, 67, 40], "r": [0.3, 10, 8.4, 4.0], "left": [True, True, False, True]})
    m = W.merge(got, steps, left)
    assert len(m) == 6 and (m["銘柄"] == "8227").sum() == 1 and list(m.columns) == W.COLS
    how = m.set_index("銘柄")["扱いの案"]
    assert how["9201"].startswith("残す") and how["2323"].startswith("またぐ行") and how["1783"] == "掃除で消える" and how["7777"].startswith("またぐ行")


def _one(x, dps, ratio, others, disc="2026-11-10", kind="実績"):
    idx = pd.to_datetime(["2025-09-29", "2026-03-30", "2026-09-29"])
    div = pd.DataFrame({"1": [*others, x]}, index=idx)
    sp = pd.DataFrame({"1": [float(ratio)]}, index=[idx[2]])
    d = pd.DataFrame([dict(code="1", rec=pd.Timestamp("2026-09-30"), dps=dps, disc=pd.Timestamp(disc), kind=kind)])
    r = W.dividend_rows(div, sp, d)
    return W.build_list(r, [], W.price_steps(pd.DataFrame(), pd.DataFrame()))["扱いの案"].tolist(), r["note"].iloc[0]


def test_restated_disclosure_is_not_fixed():
    how, note = _one(12, 12, 5, [11, 12])                       # 正しい12円・開示も12円（分割後の単位）・5分割
    assert how == ["迷う"] and "前後の配当に近い" in note
    assert _one(60, 60, 5, [11, 12])[0] == ["直す"]              # 本当に分割前の単位のまま
    assert _one(60, 60, 5, [3, 2])[0] == ["迷う"]                # 直しても前後から離れている
    assert _one(60, 60, 5, [np.nan, np.nan])[1].startswith("前後の配当が無く")
    assert _one(50, 50, 2, [25, 50])[0] == ["迷う"]              # どちらとも言えない2分割
    assert _one(12, 12, 5, [11, 12], disc="2026-09-01")[0] == ["直す"]          # 実績が分割の前に出ていれば、書き直しは無い
    assert _one(12, 12, 5, [11, 12], disc="2026-09-01", kind="予想")[0] == ["迷う"]


def test_after_clean():
    from kabuscout.data import clean_panel
    idx = pd.bdate_range("2026-01-05", periods=40)
    spike, step = np.full(40, 100.0), np.where(np.arange(40) < 20, 100.0, 1000.0)
    spike[20] = 1000.0
    raw = pd.DataFrame({"1": spike, "2": step}, index=idx)
    r = W.after_clean(raw, clean_panel({"close": raw})["close"])
    assert r[r["code"] == "2"]["left"].tolist() == [True]
    assert not r[r["code"] == "1"]["left"].any() and len(r) == 3


def test_restated_disclosure_with_an_old_unit_value_is_listed_once():
    idx = pd.to_datetime(["2025-09-29", "2026-03-30", "2026-09-29"])
    div, sp = pd.DataFrame({"1": [11, 12, 60.0]}, index=idx), pd.DataFrame({"1": [5.0]}, index=[idx[2]])
    d = pd.DataFrame([dict(code="1", rec=pd.Timestamp("2026-09-30"), dps=12.0, disc=pd.Timestamp("2026-11-10"), kind="実績")])
    none = W.price_steps(pd.DataFrame(), pd.DataFrame())
    o = W.build_list(W.dividend_rows(div, sp, d), [("1", idx[2], 60.0, 12.0)], none)          # 見本の決まりにも当たる
    assert len(o) == 1 and o["扱いの案"][0] == "迷う" and o["直した値"][0] == 12 and "書き直し後の単位" in o["根拠"][0]
    early = W.dividend_rows(div, sp, d.assign(disc=pd.Timestamp("2026-09-01")))               # 分割の前に出た実績なら、書き直しとはみない
    assert early["status"].tolist() == ["合わない"]
