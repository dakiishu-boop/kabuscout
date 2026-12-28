"""§167 の前向きの記録（research/slow_book.py）の確かめ: 一覧から計算し直した口座が、全部の点数で計算した口座と同じになること。"""
import json

import numpy as np
import pandas as pd
import pytest

from research import slow_167 as S
from research import slow_book as B
from tests.test_slow_167 import _market

RULE = S.Rule(n=8, every=20, keep=20, depth=15, lot=1, capital=1_000_000)


def _lists(m, score, elig, days, rows=30):
    out = {}
    for i in days:
        t = B.shortlist({"s0": score[i], B.AVG: -score[i]}, elig[i], m.codes, rows)
        out[m.cal[i]] = (t, {})
    return out


def _cut(m, n):
    return S.Mkt(cal=m.cal[:n], codes=m.codes, sector=m.sector, **{k: getattr(m, k)[:n] for k in ("o", "c", "seen", "fac", "div", "can", "turn20")})


@pytest.mark.parametrize("splits,reserve", [(False, False), (True, False), (False, True)])
def test_book_from_lists_equals_full_scores(splits, reserve):
    RULE = S.replace(globals()["RULE"], reserve=reserve)
    _, _, m, score, elig = _market(T=200, splits=splits)
    days = list(range(30, 200, 20))
    froze, ok = score.copy(), elig.copy()
    for i in days:                                                 # 2晩目からも1晩目の一覧のまま
        for q in range(i + 1, min(i + 1 + B.BUY_NIGHTS, len(froze))):
            froze[q], ok[q] = score[i], elig[i]
    a = S.simulate(m, froze, ok, RULE, str(m.cal[30].date()), "2030-01-01")
    b = B.replay(m, _lists(m, score, elig, days), "s0", RULE)
    assert len(a["trades"]) > 20
    np.testing.assert_allclose(b["eq"].to_numpy(), a["eq"].to_numpy(), rtol=1e-12)
    assert len(b["trades"]) == len(a["trades"]) and set(b["held"]) == {m.codes[j] for j in a["open"]}


def test_orders_tonight_are_what_happens_next():
    """今夜の注文として出した売り・買いが、株価が1日ずつ増えたときの口座の動きと合う。"""
    _, _, m, score, elig = _market(T=120, seed=5)
    m.can[:] = True
    ls = _lists(m, score, elig, [30, 50, 70])
    first = B.replay(_cut(m, 31), {k: v for k, v in ls.items() if k <= m.cal[30]}, "s0", RULE)
    assert len(first["buy"]) == RULE.n and not first["sell"] and not first["held"] and first["eq"].iloc[-1] == 1_000_000
    eve = B.replay(_cut(m, 51), {k: v for k, v in ls.items() if k <= m.cal[50]}, "s0", RULE)
    assert eve["sell"] and not eve["buy"] and len(eve["buy2"]) == len(eve["sell"])       # 1晩目は売りだけ、2晩目に同じ数を買う
    nxt = B.replay(_cut(m, 52), {k: v for k, v in ls.items() if k <= m.cal[50]}, "s0", RULE)
    assert set(nxt["held"]) == set(eve["held"]) - {c for c, _ in eve["sell"]}
    assert [c for c, _ in nxt["buy"]] == [c for c, _ in eve["buy2"]] and not nxt["sell"]
    after = B.replay(_cut(m, 53), {k: v for k, v in ls.items() if k <= m.cal[50]}, "s0", RULE)
    assert set(after["held"]) == set(nxt["held"]) | {c for c, _ in nxt["buy"]} and not (after["sell"] or after["buy"])


def test_orders_that_do_not_fit_the_buying_power_wait_for_the_next_nights():
    """最初の晩: 余力は値幅の上限で押さえられるので、全部は注文できない。残りは次の晩からの一覧に回り、最後は同じ数を持つ。"""
    _, _, m, score, elig = _market(T=80, seed=5)
    m.can[:], r = True, S.replace(RULE, reserve=True)
    ls = _lists(m, score, elig, [30, 50, 70])
    now = {k: v for k, v in ls.items() if k <= m.cal[30]}
    px = dict(zip(m.codes, m.c[30] * m.fac[30]))
    one = B.replay(_cut(m, 31), now, "s0", r)
    assert 0 < len(one["buy"]) < RULE.n and one["buy2"]
    assert sum(B.held(n, px[c]) for c, n in one["buy"]) <= 1_000_000                         # 今夜の分は、押さえられても余力に入る
    assert sum(n * px[c] for c, n in one["buy"] + one["buy2"]) <= 1_000_000
    two = B.replay(_cut(m, 32), now, "s0", r)
    assert [c for c, _ in two["buy"]] == [c for c, _ in one["buy2"]]
    assert len(B.replay(_cut(m, 36), now, "s0", r)["held"]) == RULE.n
    assert B.RULE == S.replace(S.FINAL.rule, reserve=True) and not S.FINAL.rule.reserve


def test_list_is_written_once_and_read_back(tmp_path):
    _, _, m, score, elig = _market(T=60)
    t = B.shortlist({"s0": score[40], B.AVG: score[40]}, elig[40], m.codes, 10)
    t.insert(1, "name", "名前, カンマ入り")
    info = dict(day=str(m.cal[40].date()), x=1)
    B.write_list(t, info, tmp_path)
    with pytest.raises(FileExistsError):
        B.write_list(t, info, tmp_path)
    (got, meta), = B.read_lists(tmp_path).values()
    pd.testing.assert_frame_equal(got, t)
    assert meta == info


def test_list_off_the_schedule_stops_instead_of_being_skipped():
    _, _, m, score, elig = _market(T=80)
    with pytest.raises(ValueError):
        B.replay(m, _lists(m, score, elig, [30, 51]), "s0", RULE)


def test_shortlist_keeps_every_name_that_can_matter():
    rng = np.random.default_rng(1)
    p, q, elig = rng.random(200), rng.random(200), rng.random(200) < 0.6
    p[:20] = np.nan
    t = B.shortlist({"s0": p, B.AVG: q}, elig, np.array([f"{i}" for i in range(200)]), 25)
    for k, x in (("s0", p), (B.AVG, q)):
        top = pd.Series(np.where(elig, x, np.nan)).nlargest(25).index
        assert set(map(str, top)) <= set(t["code"])
        z = t[t[k] >= 0].sort_values(k)["code"].astype(int)
        assert (np.diff(x[z]) < 0).all()                             # 並びの番号は点数の高い順
    assert (t.loc[t["code"].astype(int) < 20, "s0"] == -1).all()


def test_decision_nights_follow_the_trading_calendar():
    first = pd.Timestamp("2026-12-23")
    assert B.next_decision(first, first, 20) == (True, pd.Timestamp("2027-01-25"))        # 12/31〜1/3 と 1/11（成人の日）は休み
    assert B.next_decision(first, pd.Timestamp("2026-12-24"), 20) == (False, pd.Timestamp("2027-01-25"))
    assert B.next_decision(first, pd.Timestamp("2027-01-25"), 20)[0] and not B.next_decision(first, pd.Timestamp("2027-01-26"), 20)[0]
    assert not B.next_decision(first, pd.Timestamp("2027-01-24"), 20)[0]


def test_skip_supervised_and_takeover_names(tmp_path):
    cfg = {"data": {"db_path": tmp_path / "kabuscout.db", "price_dir": tmp_path}}
    assert B.do_not_buy(cfg, pd.Timestamp("2026-12-23")) == {}
    (tmp_path / "alerts.json").write_text(json.dumps({"date": "2026-12-23", "codes": {"1234": "監理・整理銘柄"}}))
    pd.DataFrame({"pubdate": [pd.Timestamp("2026-11-02")], "code": ["5678"], "title": ["ＭＢＯの実施"], "events": ["tob_target"]}).to_parquet(tmp_path / "tdnet.parquet")
    assert set(B.do_not_buy(cfg, pd.Timestamp("2026-12-23"))) == {"1234", "5678"}


def test_unreadable_exclusion_files_stop_instead_of_being_ignored(tmp_path):
    cfg = {"data": {"db_path": tmp_path / "kabuscout.db", "price_dir": tmp_path}}
    (tmp_path / "alerts.json").write_text("{壊れた")
    with pytest.raises(ValueError):
        B.do_not_buy(cfg, pd.Timestamp("2027-01-25"))
    (tmp_path / "alerts.json").write_text(json.dumps({"codes": {}}))
    pd.DataFrame({"別の列": [1]}).to_parquet(tmp_path / "tdnet.parquet")
    with pytest.raises(KeyError):
        B.do_not_buy(cfg, pd.Timestamp("2027-01-25"))


def test_last_full_day_ignores_a_day_with_few_prices():
    seen = np.ones((30, 100), bool)
    seen[-1, 10:] = False
    assert B.last_full_day(seen) == 28


def test_night_and_work_of_the_day():
    assert B.night_of(pd.Timestamp("2027-01-25 22:41")) == B.night_of(pd.Timestamp("2027-01-26 04:41")) == pd.Timestamp("2027-01-25")
    ls = {pd.Timestamp("2026-12-23"): None}
    w = lambda d, x=ls: B.work_tonight(x, pd.Timestamp(d), 20)  # noqa: E731
    assert w("2026-12-23", {}) == "decide" and w("2026-12-23") == "none"
    assert w("2026-12-24") == w("2026-12-25") == w("2026-12-28") == w("2026-12-29") == "report"            # 買いが続くことのある4晩
    assert w("2027-01-05") == "none" and w("2026-12-30") == "report" and w("2027-01-08") == "report"      # 週の最後の営業日（12/31 は休み）
    assert w("2027-01-23") == "none"                                # 土曜
    assert w("2027-01-25") == "decide" and w("2027-01-25", {**ls, pd.Timestamp("2027-01-25"): None}) == "none"
    assert w("2027-01-26", {**ls, pd.Timestamp("2027-01-25"): None}) == "report"


def test_by_hand_list_gives_the_same_trades_as_the_book():
    """手で回す人の決まり（一覧に無いものを売る → 空いた数だけ上から買う）が、口座の計算と同じ売買になる。"""
    _, _, m, score, elig = _market(T=120, seed=5)
    m.can[:], elig[:] = True, True
    ls = _lists(m, score, elig, [30, 50, 70])
    for t, _ in ls.values():
        t.insert(1, "name", "x")
        t.insert(2, "close", [float(m.c[30, list(m.codes).index(c)]) for c in t["code"]])
    eve = B.replay(_cut(m, 51), {k: v for k, v in ls.items() if k <= m.cal[50]}, "s0", RULE)
    L = B.by_hand(ls[m.cal[50]][0], RULE, "s0", top=20)
    keep = next(x for x in L if x.startswith("持ち続けてよい")).split(": ")[1].split()
    assert {c for c, _ in eve["sell"]} == set(eve["held"]) - set(keep)
    cand = [x.split("|")[2].strip() for x in L if x.startswith("| ") and x.split("|")[1].strip().isdigit()]
    after = set(eve["held"]) & set(keep)
    assert [c for c in cand if c not in after][:len(eve["sell"])] == [c for c, _ in eve["buy2"]]


def test_orders_of_100_shares_or_more_are_split():
    """S株は1回に1〜99株まで。"""
    assert B.shares(86) == "86" and B.shares(99.0000001) == "99"
    assert B.shares(442) == "442（通常 400＋S株 42）" and B.shares(1200) == "1,200（通常 1,200）"


def test_hand_list_shows_shares_and_buying_power_for_the_full_and_half_amount():
    t = pd.DataFrame({"code": ["1111", "2222"], "name": ["あ", "い"], "close": [1000.0, 30000.0], B.AVG: [1, 2], "elig": [1, 1]})
    L = B.by_hand(t, S.replace(B.RULE, keep=2))
    assert "| 1 | 1111 | あ | 1,000円 | 50 | 65,000円 | 25 | 32,500円 |" in L          # 1,000円の株の値幅は300円
    assert "| 2 | 2222 | い | 30,000円 | 1 | 37,000円 | 0 | — |" in L                   # 半分の金額では1株も買えない


def test_review_lines_use_whole_months_only():
    """見直しの線: 始めた月と、一覧の晩までの途中の月は数えない。12か月そろうまでは「線より悪い」と書かない。最大下落の線は知らせるだけ。"""
    cal = pd.bdate_range("2026-12-23", "2028-02-25")
    eq = pd.Series(1_000_000 * 0.985 ** (np.arange(len(cal)) / 21), index=cal)                    # 毎月 約 −1.5%
    ew = [[str(k), 0.0] for k in pd.period_range("2026-12", "2028-02", freq="M")]
    txt = B.review(eq, ew)
    assert "2027-01〜2027-12 の12か月" in txt and "線より悪い。止めて調べる" in txt and "超えました" not in txt      # 差は約 −18pt、最大下落は −20% 台
    young = B.review(eq[:"2027-06-20"], ew[:7])
    assert "2027-01〜2027-05 の5か月" in young and "線より悪い" not in young and "超えました" not in young
    deep = eq.copy()
    deep.iloc[60] *= 0.6
    assert "超えました。ユーザーに知らせる" in B.review(deep, None) and "等金額" not in B.review(deep, None)


def test_report_reads_two_years_before_the_first_list(tmp_path, monkeypatch):
    """分割の日の配当の単位の誤りは、前の配当と比べて直すので、口座の計算でも2年より前から株価を読む。"""
    t = pd.DataFrame({"code": ["1111"], "name": ["あ"], "close": [1000.0], "elig": [1], B.AVG: [0]})
    B.write_list(t, dict(day="2026-12-23"), tmp_path)
    seen = {}

    def market(cfg, start, end=None):
        seen["start"] = start
        raise KeyboardInterrupt
    monkeypatch.setattr(B, "market", market)
    with pytest.raises(KeyboardInterrupt):
        B.report({}, tmp_path)
    assert pd.Timestamp("2026-12-23") - pd.Timestamp(seen["start"]) >= pd.Timedelta(days=2 * 365)


def test_report_warns_when_a_listed_stock_has_no_prices(tmp_path, monkeypatch):
    """一覧の銘柄が株価のデータから消えたとき（保存データを作り直したときなど）、黙って飛ばさずに、表の上に書く。"""
    _, _, m, score, elig = _market(T=40, seed=3)
    m.cal = pd.bdate_range(end="2026-12-25", periods=40)
    i = 37                                                         # 最初の一覧の晩（この後に2営業日ある）
    t = B.shortlist({**{f"s{k}": score[i] for k in B.SEEDS}, B.AVG: score[i]}, elig[i], m.codes)
    t.insert(1, "name", "")
    t.insert(2, "close", 1000.0)
    B.write_list(t, dict(day=str(m.cal[i].date())), tmp_path)
    monkeypatch.setattr(B, "market", lambda cfg, start, end=None: m)
    monkeypatch.setattr(B, "names", lambda cfg: {})
    monkeypatch.setattr(B, "since_start", lambda cfg, cal: [])
    assert "注意" not in B.report({}, tmp_path)
    p = next(tmp_path.glob("*.csv"))
    p.write_text(p.read_text(encoding="utf-8").replace(f"\n{t['code'][0]},", "\n9999,"), encoding="utf-8")
    txt = B.report({}, tmp_path)
    assert "株価のデータに無い銘柄が 1件" in txt and "9999" in txt.split("| 口座 |")[0]


def test_dividend_yield_is_kept_with_the_list_and_checked_later(tmp_path, monkeypatch, capsys):
    """一覧に残す配当利回りは特徴量と同じ値で、後から配当が直された銘柄だけを知らせる。株式分割では知らせない。最初の一覧（列が無い）は別のファイルから読む。"""
    _, _, m, score, elig = _market(T=300, seed=4)
    m.cal = pd.bdate_range(end="2026-12-23", periods=281).append(pd.bdate_range("2026-12-24", periods=19))
    rng = np.random.default_rng(0)
    m.div = np.where(rng.random(m.c.shape) < 0.01, np.round(m.c * 0.012, 2), 0.0)
    i = 280
    feature = pd.DataFrame(m.div).rolling(250, min_periods=1).sum().to_numpy()[i] / m.c[i]
    y = B.yields(m, i, m.codes)
    np.testing.assert_allclose(y, 100 * feature, atol=1e-4)
    assert (y > 0).sum() > 10 and np.isnan(B.yields(m, i, ["無い銘柄"])).all()
    t = B.shortlist({"s0": score[i], B.AVG: -score[i]}, elig[i], m.codes)
    t.insert(1, "div", B.yields(m, i, t["code"]))
    lists = {m.cal[i]: (t, {})}
    assert B.dividend_check(m, lists) == [f"配当の値の点検: {m.cal[i].date()} の晩の一覧 {len(t)}件のうち、配当利回りが後から 1% 以上変わったもの 0件"]
    col = {c: j for j, c in enumerate(m.codes)}
    paid = [c for c, v in zip(t["code"], t["div"]) if v > 0]
    a, b = col[paid[0]], col[paid[1]]
    m.div[:i + 1, a] *= 1.05                                       # 後から額が直された
    m.div[:, b], m.c[:, b] = m.div[:, b] / 3, m.c[:, b] / 3          # 後で3分割された（割合は同じ）
    out = B.dividend_check(m, lists)
    assert len(out) == 1 and "1% 以上変わったもの 1件" in out[0] and paid[0] in out[0] and paid[1] not in out[0]
    p = B.write_list(t.drop(columns="div"), dict(day="2026-12-23"), tmp_path)
    assert "div" not in B.read_lists(tmp_path)[pd.Timestamp("2026-12-23")][0]
    monkeypatch.setattr(B, "market", lambda *k: _cut(m, i + 1))
    B.main(["div", "--book", str(tmp_path), "--end", "2026-12-23"])
    body = capsys.readouterr().out.split("=====SLOWDIV 2026-12-23=====\n")[1].split("=====END")[0]
    p.with_name("div_2026-12-23.csv").write_text("# 出どころ\n" + body, encoding="utf-8")
    back = B.read_lists(tmp_path)
    assert list(back) == [pd.Timestamp("2026-12-23")] and back[pd.Timestamp("2026-12-23")][0]["code"].tolist() == t["code"].tolist()
    assert "変わったもの 0件" in B.dividend_check(m, back)[0]


def test_only_a_missed_decision_night_can_be_made_later():
    """手動で指定できるのは、もう来ている入れ替えの晩で、一覧がまだ無いものだけ。"""
    ls = {pd.Timestamp("2026-12-23"): None}
    pick = lambda night, now, x=ls: B.pick_night(x, night, pd.Timestamp(now), 20)  # noqa: E731
    assert pick("2027-01-25", "2027-01-26 10:00") == pick(" 2027-01-25 ", "2027-01-25 22:00") == pd.Timestamp("2027-01-25")
    assert pick("2027-01-25", "2027-02-25 22:41") == pd.Timestamp("2027-01-25")         # 次の回が過ぎた後でも作れる
    for night, now in (("2027-01-26", "2027-01-27 10:00"), ("2027-01-23", "2027-01-27 10:00"), ("2026-12-23", "2027-01-27 10:00"), ("2026-11-24", "2027-01-27 10:00"),
                       ("2027-01-25", "2027-01-25 12:00"), ("2027-02-24", "2027-01-27 10:00"), ("あした", "2027-01-27 10:00")):
        with pytest.raises(SystemExit):
            pick(night, now)
    with pytest.raises(SystemExit):
        pick("2027-01-25", "2027-01-26 10:00", {**ls, pd.Timestamp("2027-01-25"): None})


def test_list_made_after_the_next_open_is_marked_late():
    late = lambda day, now: B.made_late(pd.Timestamp(day), pd.Timestamp(now))  # noqa: E731
    assert not late("2027-01-25", "2027-01-25 22:41") and not late("2027-01-25", "2027-01-26 09:00") and late("2027-01-25", "2027-01-26 09:01")
    assert not late("2026-12-30", "2027-01-04 08:00") and late("2026-12-30", "2027-01-04 09:30")          # 年末年始をはさむ


def test_missed_night_gets_a_table_the_next_night():
    """一覧を作れなかった晩の次の晩にも、表（と警告）を作り直す。"""
    ls = {pd.Timestamp("2026-12-23"): None}
    assert B.missed_nights(ls, pd.Timestamp("2027-01-25"), 20) == [] and B.missed_nights(ls, pd.Timestamp("2027-01-26"), 20) == [pd.Timestamp("2027-01-25")]
    assert B.missed_nights(ls, pd.Timestamp("2027-03-01"), 20) == [pd.Timestamp("2027-01-25"), pd.Timestamp("2027-02-24")]
    assert [B.work_tonight(ls, pd.Timestamp(f"2027-01-{d}"), 20) for d in (25, 26, 27, 28, 29)] == ["decide"] + ["report"] * 4
    assert B.work_tonight(ls, pd.Timestamp("2027-02-01"), 20) == "none"


def test_warnings_come_before_everything_in_the_table(tmp_path, monkeypatch):
    from kabuscout.pipeline import is_trading_day
    _, _, m, score, elig = _market(T=80, seed=3)
    m.cal = pd.DatetimeIndex([d for d in pd.date_range("2026-10-01", "2027-03-31") if is_trading_day(d)][:80])
    i = m.cal.get_loc(pd.Timestamp("2026-12-23"))
    t = B.shortlist({**{f"s{k}": score[i] for k in B.SEEDS}, B.AVG: score[i]}, elig[i], m.codes)
    t.insert(1, "name", "")
    t.insert(2, "close", 1000.0)
    B.write_list(t, dict(day="2026-12-23"), tmp_path)
    monkeypatch.setattr(B, "market", lambda cfg, start, end=None: m)
    monkeypatch.setattr(B, "names", lambda cfg: {})
    monkeypatch.setattr(B, "since_start", lambda cfg, cal: [])
    assert B.report({}, tmp_path, tonight=pd.Timestamp("2027-01-25")).startswith("## カメ")
    txt = B.report({}, tmp_path, tonight=pd.Timestamp("2027-01-26"))
    assert txt.startswith("**警告: 入れ替えの晩 2027-01-25 の一覧がありません。**")
    B.write_list(t, dict(day="2027-01-25", made_at="2027-01-27 22:50 JST", late=True), tmp_path)
    txt = B.report({}, tmp_path, tonight=pd.Timestamp("2027-01-27"))
    assert txt.startswith("**後から作成: 2027-01-25 の晩の一覧は、2027-01-27 22:50 JST に作りました。**") and "警告" not in txt


def test_due_prints_the_chosen_night_or_fails(tmp_path, monkeypatch, capsys):
    t = pd.DataFrame({"code": ["1111"], "name": ["あ"], "close": [1000.0], "elig": [1], B.AVG: [0]})
    B.write_list(t, dict(day="2026-12-23"), tmp_path)
    monkeypatch.setattr(B, "now_jst", lambda: pd.Timestamp("2027-01-27 22:50"))
    B.main(["due", "--book", str(tmp_path), "--night", "2027-01-25"])
    assert capsys.readouterr().out == "work=decide\nday=2027-01-25\n"
    B.main(["due", "--book", str(tmp_path), "--night", ""])
    assert capsys.readouterr().out == "work=report\nday=2027-01-27\n"
    with pytest.raises(SystemExit):
        B.main(["due", "--book", str(tmp_path), "--night", "2027-01-26"])
