"""§168 の版2 の毎晩の一覧（research/fast_book.py）の確かめ: 一覧から計算し直した口座が、全部の点数で計算した口座と同じになること。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from research import fast_book as F
from research import short_168 as V
from research import slow_167 as S
from research import slow_book as B
from tests.test_short_168 import _random_table
from tests.test_slow_167 import _market

RULE = replace(V.NIGHT, n=5, keep=12, depth=10, small=0.002)


def _data(T=160, seed=0, splits=True):
    m, score, elig = _market(T=T, seed=seed, splits=splits)[2:]
    m.turn20[:] = np.where(np.arange(m.c.shape[1]) % 3 == 0, 5e7, 5e8)                  # 3銘柄に1つは小さい銘柄
    return m, score, elig


def _lists(m, score, elig, days, rows=20):
    out = {}
    for i in days:
        t = B.shortlist({"s0": score[i], B.AVG: -score[i]}, elig[i], m.codes, rows)
        j = pd.Index(m.codes).get_indexer(t["code"])
        t.insert(1, "name", "x"), t.insert(2, "small", (m.turn20[i, j] < V.SMALL).astype(int))
        out[m.cal[i]] = (t, {})
    return out


def _cut(m, n):
    return S.Mkt(cal=m.cal[:n], codes=m.codes, sector=m.sector, **{k: getattr(m, k)[:n] for k in ("o", "c", "seen", "fac", "div", "can", "turn20")})


@pytest.mark.parametrize("splits,skip", [(False, ()), (True, ()), (True, (41, 42, 77))])
def test_book_from_nightly_lists_equals_full_scores(splits, skip):
    """口座は、一覧（上の銘柄だけ）から計算しても、全部の点数から計算したものと同じ。一覧の無い晩は、点数の無い晩と同じ。"""
    m, score, elig = _data(splits=splits)
    sc = score.astype(float).copy()
    sc[list(skip)] = np.nan
    a = V.simulate(m, sc, elig, RULE, str(m.cal[30].date()), "2030-01-01")
    b = F.replay(m, _lists(m, score, elig, [i for i in range(30, len(m.cal)) if i not in skip]), "s0", RULE)
    assert len(a["trades"]) > 30 and len(b["trades"]) == len(a["trades"])
    np.testing.assert_allclose(b["eq"].to_numpy(), a["eq"].to_numpy(), rtol=1e-6)       # 仮の営業日を1日足すので、最後の日まで同じ
    small = a["trades"]["j"] % 3 == 0
    assert small.any() and (~small).any()


def test_orders_tonight_are_what_happens_next():
    """今夜の注文として出した売り・買いが、次の営業日の株価が入ったときの口座の動きと合う。"""
    m, score, elig = _data(T=120, seed=5)
    m.can[:] = True
    ls = _lists(m, score, elig, range(30, 119))
    first = F.replay(_cut(m, 31), {k: v for k, v in ls.items() if k <= m.cal[30]}, "s0", RULE)
    assert first["buy"] and not first["sell"] and not first["held"] and first["eq"].iloc[-1] == RULE.capital
    seen = 0
    for n in range(40, 80):
        now = F.replay(_cut(m, n), {k: v for k, v in ls.items() if k <= m.cal[n - 1]}, "s0", RULE)
        nxt = F.replay(_cut(m, n + 1), {k: v for k, v in ls.items() if k <= m.cal[n - 1]}, "s0", RULE)       # 次の日の株価だけが増えた（一覧はまだ無い）
        assert set(nxt["held"]) == set(now["held"]) - {c for c, _ in now["sell"]} | {c for c, _ in now["buy"]}
        assert not nxt["sell"] and not nxt["buy"]
        seen += len(now["sell"]) + len(now["buy"])
    assert seen > 10


def test_due_only_on_trading_nights_without_a_list():
    assert F.due({}, pd.Timestamp("2026-12-25")) == "decide" and F.due({pd.Timestamp("2026-12-25"): 0}, pd.Timestamp("2026-12-25")) == "none"
    assert F.due({}, pd.Timestamp("2026-12-26")) == "none" and F.due({}, pd.Timestamp("2027-01-01")) == "none"


def test_list_uses_the_same_scores_as_the_reference_run(monkeypatch, tmp_path):
    """一覧の順位は、版2 の点数（組ごとの3つのモデルの平均）の順位。買ってはいけない銘柄は、買ってよい印を外す。書いた一覧は読み直せて、書き換えられない。"""
    d, m = _random_table(T=780, N=60)
    m.turn20[:] = np.where(np.arange(60) < 20, 5e7, 5e8)
    small = d["jj"] < 20
    d["elig"] = ~small
    d["r5"] = np.where(small, np.nan, d["r5"]).astype("float32")
    seeds = []

    def fake(q, mk, y, hz, y0, y1, seed, every, cols):                    # 速くするため（学び方は test_short_168 で見た）
        assert q["elig"].all() and every == 3 and y0 == y1 == mk.cal[-1].year and "earn_surprise" not in cols
        seeds.append(seed)
        return (q["X"][:, 3] + 0.01 * seed * q["X"][:, 0]).astype("float32")
    monkeypatch.setattr(S, "walk_forward", fake)
    monkeypatch.setattr(S, "build", lambda cfg, horizons, end, events, fund: (d, m) if events and not fund else None)
    monkeypatch.setattr(B, "do_not_buy", lambda cfg, day: {m.codes[7]: "監理・整理銘柄"})
    monkeypatch.setattr(B, "names", lambda cfg: {m.codes[0]: "会社"})
    monkeypatch.setattr(F, "bought_out", lambda cfg, cal, i: {m.codes[3]: "買収の発表 12/15", "9999": "買収の発表 12/15"} if cal is m.cal and i == len(cal) - 1 else None)
    f = V.Form(label="res", low=True, five=RULE, wide=V.LOW_WIDE)
    t, info = F.decide({}, f=f)
    assert sorted(seeds) == list(range(21)) and info["day"] == str(m.cal[-1].date()) and info["can_buy"] == 59
    assert info["sell"] == {m.codes[7]: "上場廃止のおそれ", m.codes[3]: "買収の発表 12/15"} and t.set_index("code").loc[m.codes[3], "elig"] == 1   # 一覧にある銘柄だけを残し、点数と買ってよい印には触れない
    X = d["X"][d["ii"] == len(m.cal) - 1]
    s2 = X[:, 3] + 0.01 * 7 * X[:, 0]                                     # 組2 = 種 6・7・8 の平均
    got = t.sort_values("s2")["code"].tolist()
    assert got == [m.codes[j] for j in np.argsort(-s2, kind="stable")]
    assert t.set_index("code").loc[m.codes[7], "elig"] == 0 and set(t.loc[t["small"] == 1, "code"]) == set(m.codes[:20]) and list(t.columns[:4]) == ["code", "name", "small", "elig"]
    p = B.write_list(t, info, tmp_path)
    back = B.read_lists(tmp_path)
    assert list(back) == [m.cal[-1]] and back[m.cal[-1]][0]["code"].tolist() == t["code"].tolist() and p.name == f"{info['day']}.csv"
    with pytest.raises(FileExistsError):
        B.write_list(t, info, tmp_path)


def test_report_shows_orders_and_the_hand_list(monkeypatch, tmp_path):
    m, score, elig = _data(T=120, seed=2)
    monkeypatch.setattr(F, "COLS", ["s0", B.AVG])
    monkeypatch.setattr(V, "V2", V.Form(five=RULE))
    monkeypatch.setattr(B, "market", lambda cfg, start, end: m)
    monkeypatch.setattr(B, "names", lambda cfg: {})
    monkeypatch.setattr(B, "since_start", lambda cfg, cal: ["| S&P500 | — | +1.00% | 0.0% | — | — |"])
    for day, (t, _) in _lists(m, score, elig, range(100, 120)).items():
        B.write_list(t, dict(day=str(day.date())), tmp_path)
    txt = F.report({}, tmp_path)
    ok = pd.DataFrame(dict(code=m.codes, s=-score[119]))[elig[119]].sort_values("s", ascending=False)["code"].tolist()          # 「平均」の列は score の逆の順
    assert "持ち続けてよい銘柄（12位以内、上から順）: " + ok[0] in txt and txt.count("（小さい）") > 0 and f"| 1 | {ok[0]} |" in txt and f"| 10 | {ok[9]} |" in txt and "| 11 | " not in txt
    assert "一覧の無い晩 0回" in txt and "| S&P500 |" in txt and "注意" not in txt
    (tmp_path / f"{m.cal[119].date()}.csv").unlink()
    late = F.report({}, tmp_path)
    assert "晩の一覧がまだありません" in late and "自分の口座で回すとき" not in late and "一覧の無い晩 1回" in late


# ---------------------------------------------------------------- 買収の発表があった銘柄は、持っていても売る（手で回す人の一覧だけ）
def test_bought_out_waits_for_five_trading_days_after_the_first_news(monkeypatch):
    """最初の発表の次の営業日から数えて5日目の晩から入る。続きの発表では数え直さない。不成立の後と、半年より空いた後の新しい話は数え直す。"""
    from kabuscout import tdnet
    from kabuscout.pipeline import is_trading_day
    cal = pd.DatetimeIndex([d for d in pd.date_range("2026-11-02", "2027-01-08") if is_trading_day(d)])
    ev = [("A", "2026-12-15 15:30", "tob_target"), ("A", "2026-12-21 16:00", "tob_target"),
          ("C", "2026-11-10 15:30", "tob_target"), ("C", "2026-11-20 15:30", "tob_end"), ("C", "2026-12-21 15:30", "buyback,tob_target"),
          ("D", "2026-12-01 15:30", "tob_target"), ("D", "2026-12-18 15:30", "tob_end"), ("E", "2026-12-01 15:30", "earnings"),
          ("B", "2026-01-29 15:30", "tob_target"), ("B", "2026-12-21 15:30", "tob_target"), ("B", "2026-12-24 15:30", "tob_target"),   # 前の話が、不成立の発表なしで残っている
          ("G", "2026-12-25 15:30", "tob_target")]                                                  # 年末年始をはさむ
    td = pd.DataFrame([dict(code=c, pubdate=pd.Timestamp(d), events=e) for c, d, e in ev])
    monkeypatch.setattr(tdnet, "load", lambda cfg: td)
    on = lambda day: F.bought_out({}, cal, int(cal.get_loc(pd.Timestamp(day))))  # noqa: E731
    assert on("2026-12-21") == {} and on("2026-12-22") == {"A": "買収の発表 12/21"} and on("2026-12-28") == {"A": "買収の発表 12/21", "C": "買収の発表 12/21", "B": "買収の発表 12/24"}
    assert "G" not in on("2027-01-04") and on("2027-01-05")["G"] == "買収の発表 12/25"
    assert on("2026-12-17") == {"D": "買収の発表 12/1", "B": "買収の発表 1/29"} and "B" not in on("2026-12-25")          # B は、新しい発表から数え直す
    assert set(on("2027-01-08")) == {"A", "B", "C", "G"}                                                # D は、不成立の後は入らない
    monkeypatch.setattr(tdnet, "load", lambda cfg: None)
    assert on("2026-12-28") == {}


def test_delisting_risk_is_sold_at_once_but_a_buyout_waits():
    """監理・整理銘柄と上場廃止予定は、その晩から売る。買収の発表があるものは、日数を待つ方（bought_out）にまかせる。"""
    bad = {"1": "監理・整理銘柄", "2": "上場廃止予定（2027/01/27・上場維持基準への不適合）", "3": "買収の発表あり（2026/12/15）"}
    assert F.delisting(bad) == {"1": "上場廃止のおそれ", "2": "上場廃止のおそれ"} and F.delisting({}) == {}


def test_bought_out_companies_leave_only_the_hand_list(monkeypatch, tmp_path):
    """手で回す人の「持ち続けてよい銘柄」からだけ抜く。候補の順番と、ペーパーの口座は変わらない。"""
    m, score, elig = _data(T=120, seed=2)
    monkeypatch.setattr(F, "COLS", ["s0", B.AVG])
    monkeypatch.setattr(V, "V2", V.Form(five=RULE))
    monkeypatch.setattr(B, "market", lambda cfg, start, end: m)
    monkeypatch.setattr(B, "names", lambda cfg: {})
    monkeypatch.setattr(B, "since_start", lambda cfg, cal: [])
    lists = _lists(m, score, elig, range(100, 120))
    last = max(lists)
    t = lists[last][0]
    keep = t[(t[B.AVG] >= 0) & (t["elig"] == 1)].sort_values(B.AVG)["code"].tolist()[:12]
    far = t.sort_values(B.AVG)["code"].tolist()[-1]                                                  # 12位より下の銘柄は、もともと「持ち続けてよい」に無い
    texts = []
    for name, sell in (("a", None), ("b", {keep[0]: "買収の発表 12/15", keep[5]: "買収の発表 12/1", far: "買収の発表 12/1"})):
        for day, (x, _) in lists.items():
            B.write_list(x, dict(day=str(day.date()), **({"sell": sell} if sell and day == last else {})), tmp_path / name)
        texts.append(F.report({}, tmp_path / name).split("持ち続けてよい銘柄（"))
    (top0, end0), (top1, end1) = texts
    assert top0 == top1 and "※ 順位に関係なく売る銘柄" not in end0
    line = lambda s: s.split("\n")[0].split(": ")[1].split()  # noqa: E731
    assert [c for c in line(end0) if c not in (keep[0], keep[5])] == line(end1)
    assert f"※ 順位に関係なく売る銘柄（持っていたら）: {keep[0]}（買収の発表 12/15） {keep[5]}（買収の発表 12/1）\n" in end1 and far not in end1


# ---------------------------------------------------------------- 版2 の凍結・朝おそい回・版3 の候補（§172）
def test_frozen_form_is_the_one_in_the_first_list():
    """版2 の形が、最初の一覧（12/24 の晩）に書いた形から変わっていない。版3 の候補は、学ぶ答えだけが違う。"""
    first = B.read_lists(F.ROOT / "research" / "fast_book")[pd.Timestamp("2026-12-24")][1]
    assert first["form"] == repr(V.V2) and V.V2.label == "res"
    assert F.V3 == replace(V.V2, label="front") and F.form_of("v2") is V.V2 and F.form_of("v3") is F.V3


@pytest.mark.parametrize("now,form,late", [
    ("2026-12-25 22:43", "v2", False), ("2026-12-28 04:43", "v2", False), ("2026-12-28 05:59", "v2", False), ("2026-12-28 06:00", "v2", True),
    ("2026-12-28 08:47", "v2", True), ("2026-12-28 15:29", "v2", True), ("2026-12-28 15:30", "v2", False), ("2026-12-28 06:30", "v3", False), ("2026-12-28 06:45", "v3", True),
    ("2026-12-26 08:47", "v2", False), ("2027-01-01 09:00", "v2", False)])                       # 土曜と元日の朝は、次の寄付がまだ先
def test_late_morning_runs_make_no_list(now, form, late):
    assert F.too_late(pd.Timestamp(now), form) is late


def test_due_command_says_none_when_late(monkeypatch, tmp_path, capsys):
    class Now(pd.Timestamp):
        at = "2026-12-29 08:47"

        @classmethod
        def now(cls, tz=None):
            return pd.Timestamp(cls.at, tz=tz)
    monkeypatch.setattr(F.pd, "Timestamp", Now)
    F.main(["due", "--book", str(tmp_path)])
    assert capsys.readouterr().out == "work=none\nday=2026-12-28\nopen=yes\ntoday_open=yes\n"
    Now.at = "2026-12-29 04:43"
    F.main(["due", "--book", str(tmp_path)])
    assert capsys.readouterr().out == "work=decide\nday=2026-12-28\nopen=yes\ntoday_open=yes\n"


def test_next_form_learns_the_early_days_and_nothing_else_changes(monkeypatch):
    """版3 の候補の一覧は、答えだけが 1〜5営業日後の平均の残り。学ぶ行・特徴量・種・対象は版2 と同じ。"""
    d, m = _random_table(T=780, N=60)
    m.turn20[:] = np.where(np.arange(60) < 20, 5e7, 5e8)
    d["elig"] = ~(d["jj"] < 20)
    got = {}

    def fake(q, mk, y, hz, y0, y1, seed, every, cols):
        got.setdefault(name, []).append((seed, hz, every, tuple(cols), q["elig"].copy(), y))
        return q["X"][:, 3].astype("float32")
    monkeypatch.setattr(S, "walk_forward", fake)
    monkeypatch.setattr(S, "build", lambda cfg, horizons, end, events, fund: (d, m))
    monkeypatch.setattr(B, "do_not_buy", lambda cfg, day: {})
    monkeypatch.setattr(F, "bought_out", lambda cfg, cal, i: {})
    monkeypatch.setattr(B, "names", lambda cfg: {})
    info = {}
    for name in ("v2", "v3"):
        info[name] = F.decide({}, f=F.form_of(name))[1]
    a, b = got["v2"], got["v3"]
    assert len(a) == len(b) == 21 and [x[:4] for x in a] == [x[:4] for x in b] and all((x[4] == z[4]).all() for x, z in zip(a, b))
    want = {n: V.target(V.widen(d, m), m, lab, V.H) for n, lab in (("v2", "res"), ("v3", "front"))}
    np.testing.assert_array_equal(a[0][5], want["v2"]), np.testing.assert_array_equal(b[0][5], want["v3"])
    ok = np.isfinite(want["v2"]) & np.isfinite(want["v3"])
    assert ok.mean() > 0.5 and not np.allclose(want["v2"][ok], want["v3"][ok])
    assert info["v3"]["form"] == repr(F.V3) != info["v2"]["form"]


def test_next_report_compares_common_nights_and_never_shows_an_order_table(monkeypatch, tmp_path):
    m, score, elig = _data(T=120, seed=2)
    five = V.Form(five=RULE)
    monkeypatch.setattr(V, "V2", five)
    monkeypatch.setattr(F, "V3", replace(five, label="front"))
    monkeypatch.setattr(B, "market", lambda cfg, start, end: m)
    mine, base = tmp_path / "mine", tmp_path / "base"
    rng = np.random.default_rng(0)
    other = score + rng.normal(0, 0.5 * np.nanstd(score), score.shape).astype(score.dtype)
    for folder, sc, days, form in ((base, score, range(100, 119), V.V2), (mine, other, range(103, 120), F.V3)):
        for day, (t, _) in _lists(m, sc, elig, days).items():
            B.write_list(t, dict(day=str(day.date()), form=repr(form)), folder)
    txt = F.report_next({}, mine, base)
    assert txt.startswith("**候補の控えです。この一覧で注文しないでください。**") and "自分の口座で回すとき" not in txt and "今夜の買い" not in txt and "持ち続けてよい" not in txt
    assert "一覧 17回、版2 の一覧もある晩 16回" in txt
    nights = [m.cal[i] for i in range(103, 119)]
    b, a = B.read_lists(base), B.read_lists(mine)
    x, y = (F.replay(m, {d: q[d] for d in nights}, B.AVG, RULE) for q in (b, a))
    assert f"| 約定した注文 | {2 * len(x['trades']) + len(x['held'])}件 | {2 * len(y['trades']) + len(y['held'])}件 |" in txt
    assert f"| 資産 | {x['eq'].iloc[-1]:,.0f}円 | {y['eq'].iloc[-1]:,.0f}円 |" in txt
    share = np.mean([len(F.top(b[d][0], 5) & F.top(a[d][0], 5)) for d in nights])
    assert f"上位5のうち {share:.1f}" in txt and 0 < share < 5
    for f in base.glob("*.csv"):                                          # 版2 の一覧がまだ無くても止まらない
        f.unlink()
    assert "版2 の一覧もある晩 0回" in F.report_next({}, mine, base)
    with pytest.raises(SystemExit, match="別の形"):                         # 版3 の候補の一覧で、注文の表を作らない
        F.report({}, mine)


def _night(folder, day="2026-12-30"):
    t = pd.DataFrame(dict(code=["1111", "2222", "3333"], name=["甲", "乙", "丙"], small=0, elig=[1, 0, 1], **{c: [2, 1, 3] for c in F.COLS}))
    folder.mkdir(exist_ok=True)
    return B.write_list(t, {"day": day}, folder)


def test_notice_says_the_deadline_after_the_holidays(tmp_path):
    _night(tmp_path / "book")
    t = B.read_lists(tmp_path / "book")[pd.Timestamp("2026-12-30")][0]
    title, text = F.notice(t, pd.Timestamp("2026-12-30"), "https://example.test/")
    assert "12/30（水）の晩" in title and "1/4（月）" in text and "https://example.test/" in text  # 12/31〜1/3 は休み
    assert "1111 甲、3333 丙" in text and "2222" not in text  # 買えない銘柄は書かない


def test_notify_sends_only_for_tonight(tmp_path, monkeypatch, capsys):
    from kabuscout import notify
    sent = []
    monkeypatch.setattr(notify, "send_text", lambda cfg, title, text: sent.append(title) or ["discord"])
    _night(tmp_path / "book")
    assert F.main(["notify", "--book", str(tmp_path / "book"), "--end", "2026-12-30"]) == 0
    assert len(sent) == 1 and "discord" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # 今夜の一覧が無いのに「できました」と送らない
        F.main(["notify", "--book", str(tmp_path / "book"), "--end", "2027-01-04"])
    assert len(sent) == 1
