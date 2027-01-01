"""autotrade の Discord 通知のカード（autotrade/card.py）と送信（live.send）。Discord には送らない（requests.post を差し替える）。"""
from __future__ import annotations

import copy
import json
import logging

import pandas as pd
import pytest
import requests

from autotrade import card, live
from autotrade.broker import Fill, Order, PaperBroker, Position
from autotrade.risk import RiskGuard, RiskLimits
from tests.test_autotrade import _hold_then_gap, _save_proxy_gap, _save_synth, _small_settings, synth  # noqa: F401

HOOK = "https://discord.example/api/webhooks/1/secret-token"
NAMES = {"1433": "ベステラ", "1911": "住友林業", "4202": "ダイセル", "5706": "三井金属", "5016": "ＪＸ金属", "8789": "フィンテック"}
CLOSE = {"1433": 1355.0, "1911": 1060.0, "4202": 1600.5, "5706": 1244.5}
D = "2026-12-21"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """差し替え忘れで本物に送らないように、既定では必ず失敗させる。"""
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("ネットに送ろうとした"))


def make(monkeypatch, *, orders=(), blocked=None, items=(), asked=(), days=1, halted=False, peak=1_029_662.0, names=NAMES,
         positions=None, close=CLOSE, events=(), prev=("2026-12-18", 1_022_545.0), shadows=True):
    """12/21 の本番の数字で、live.report を通して rep を作る。"""
    monkeypatch.setattr(live, "_names", lambda s: names)
    b = PaperBroker(1_000_000)
    b._cash = 503_662.0
    pos = {"4202": (100, 1545.544), "5706": (100, 1313.8125), "1433": (100, 1331.33), "1911": (100, 1041.04)} if positions is None else positions
    b._pos = {c: Position(c, n, px, {"4202": "2026-11-30", "5706": "2026-12-07"}.get(c, D)) for c, (n, px) in pos.items()}
    st = dict(peak=peak, guard=dict(halted=halted, halt_reason="最高値から -60.0%（上限 −58%）" if halted else ""),
              equity=[["2026-11-27", 1_000_000], [D, 1_029_662]])
    s = live.load_settings()
    rep = live.report(st, b, close, list(orders), blocked or {}, list(events), pd.Timestamp(D), s, items=list(items), asked=list(asked), days=days)
    rep["prev"] = dict(date=prev[0], equity=prev[1]) if prev else None
    if shadows:
        eq = dict(frozen=1_007_565, weak5=1_026_335, daily=1_011_374, blend_sp500=1_011_721, blend_acwi=1_006_293, index_sp500=1_032_112,
                  index_acwi=1_021_257)
        rep["shadows"] = {k: dict(equity=v, positions=[], orders=[], since="2026-11-27", halted=False, dd_review=False, notices=[]) for k, v in eq.items()}
    return rep


def fills():
    return [live._fill_item(f, "fill") for f in (
        Fill(D, "8789", "sell", 1800, 108.891, 109.0, "順位低下", -392.4, -0.001998),
        Fill(D, "5016", "sell", 100, 1993.005, 1995.0, "順位低下", 15116.50000000004, 0.08207),
        Fill(D, "1433", "buy", 100, 1331.33, 1330.0, "順位3"),
        Fill(D, "1911", "buy", 100, 1041.04, 1040.0, "順位4"))]


def parts(rep):
    """{head, orders, holdings, events, compare}: 各カード。上限も必ず確かめる。"""
    E = card.payload(rep)["embeds"]
    json.dumps(E)
    assert len(E) <= 10 and card.total(E) <= 6000
    for e in E:
        assert len(e["title"]) <= 256 and card.size(e.get("description", "")) <= 4096 and len(e.get("fields", [])) <= 25
        assert all(f["name"] and f["value"] and len(f["name"]) <= 256 and len(f["value"]) <= 1024 for f in e.get("fields", []))
    assert len({e["color"] for e in E}) == 1
    return dict(zip(("head", "orders", "holdings", "events", "compare"), E))


# ---------------------------------------------------------------- カードの中身
def test_normal_day(monkeypatch):
    P = parts(make(monkeypatch))
    h = P["head"]
    assert h["title"] == "🤖 autotrade 12/21(月) 引け後" and h["color"] == card.GREEN and "description" not in h
    f = {x["name"]: x["value"] for x in h["fields"]}
    assert f["資産"] == "**1,029,662円**\n始めてから +3.0%" and f["前日比"] == "+7,117円\n12/18の1,022,545円から"
    assert f["最高値から"].startswith("0.0%") and f["現金"] == "503,662円"
    assert P["orders"]["description"] == "なし" and P["events"]["description"] == "なし"
    assert P["holdings"]["title"] == "📦 保有 4銘柄（含み損益 +2,827円）"
    assert P["holdings"]["description"].split("\n") == [  # 損益の%が高い順
        "🟢 4202 ダイセル　+3.6%　+5,496円", "🟢 1911 住友林業　+1.8%　+1,896円", "🟢 1433 ベステラ　+1.8%　+2,367円", "🔴 5706 三井金属　-5.3%　-6,931円"]
    assert P["compare"]["footer"]["text"] == "仮想の口座の記録です。投資助言ではありません。"


def test_compare_is_sorted_with_main_in_bold_and_no_raw_settings(monkeypatch):
    rep = make(monkeypatch)
    rep["shadows"]["new_one"] = dict(rep["shadows"]["frozen"], equity=900_000)
    c = parts(rep)["compare"]
    L = c["description"].split("\n")
    assert L[0] == "1位 S&P500だけ　+3.2%　1,032,112円" and L[1] == "2位 **本番　+3.0%　1,029,662円**"
    assert [x.split("　")[0].split(" ", 1)[1] for x in L[2:]] == [
        "弱い相場でも減らさない", "全世界株だけ", "S&P500と半々", "毎日入れ替え", "弱い相場で半分に減らす", "全世界株と半々", "new\\_one"]
    assert "{" not in c["description"] and "11/27 から" in c["title"] and "⚠️" not in c["description"]


def test_compare_says_so_when_an_account_started_on_another_day(monkeypatch):
    rep = make(monkeypatch)
    rep["shadows"]["daily"]["since"] = "2026-12-01"
    rep["shadow_failed"] = ["weak5"]
    c = parts(rep)["compare"]
    assert "そのまま比べられません" in c["description"] and "毎日入れ替え　+1.1%　1,011,374円（12/1から）" in c["description"]
    assert "計算できなかった口座: 弱い相場でも減らさない" in c["description"] and "11/27 から" not in c["title"]


def test_orders_and_fills(monkeypatch):
    od = [Order("5706", "sell", 100, 1244.5, "順位低下"), Order("5016", "buy", 100, 1995.0, "順位1")]
    items = fills() + [dict(date=D, kind="dividend", yen=1234.4, codes=["4202"]), dict(date=D, kind="split", ratios={"4202": 2.0, "1911": 0.1}),
                       live._fill_item(Fill(D, "8789", "sell", 100, 9.99, 10.0, "値段の途切れ（上場廃止など）", -5000.0, -0.9), "cash_out")]
    P = parts(make(monkeypatch, orders=od, items=items))
    assert P["orders"]["description"].split("\n") == ["**売り** 5706 三井金属　100株　目安 1,244.5円　順位低下", "**買い** 5016 ＪＸ金属　100株　目安 1,995.0円　順位1"]
    ev = P["events"]["description"].split("\n")
    assert ev[1] == "**売り** 5016 ＪＸ金属　100株 × 1,995.0円　損益 +15,117円（+8.2%）　順位低下"
    assert ev[2] == "**買い** 1433 ベステラ　100株 × 1,330.0円　順位3"
    assert ev[4] == "**配当** 4202 ダイセル　+1,234円（税引き後）"
    assert ev[5] == "**分割** 4202 ダイセル　1株 → 2株" and ev[6] == "**併合** 1911 住友林業　1株 → 0.1株"
    assert ev[7].startswith("**現金化** 8789 フィンテック") and "-5,000円（-90.0%）" in ev[7]
    assert "buy" not in str(P) and "sell" not in str(P)


def test_several_days_at_once(monkeypatch):
    """何日分かをまとめて処理した日は、前日比と言わず、当日でない約定に日付を付ける。"""
    items = fills()
    items[0]["date"] = "2026-12-18"
    P = parts(make(monkeypatch, items=items, days=2, prev=("2026-12-17", 1_000_000.0)))
    assert [x["name"] for x in P["head"]["fields"]][1] == "前回比" and P["events"]["title"] == "🔁 約定（2営業日分・4件）"
    assert P["events"]["description"].startswith("12/18 **売り** 8789")


def test_no_holdings_no_prev_no_names(monkeypatch):
    P = parts(make(monkeypatch, positions={}, prev=None, shadows=False))
    assert P["holdings"]["description"] == "なし" and "保有 0銘柄（含み損益 0円）" in P["holdings"]["title"]
    assert not any("比" in f["name"] for f in P["head"]["fields"])
    P = parts(make(monkeypatch, names={}, orders=[Order("5016", "buy", 100, 1995.0, "順位1")], close={k: v for k, v in CLOSE.items() if k != "1433"}))
    assert "**買い** 5016 （銘柄名なし）" in P["orders"]["description"]
    assert "⚪ 1433 （銘柄名なし）　今日の値段なし（取得価格で計算）" in P["holdings"]["description"]


def test_halted_is_red_and_review_is_yellow(monkeypatch):
    P = parts(make(monkeypatch, halted=True, peak=2_500_000, blocked={"5016": "停止中: 最高値から -60.0%"}, asked=[Order("5016", "buy", 100, 1995.0, "順位1")]))
    L = P["head"]["description"].split("\n")
    assert P["head"]["color"] == card.RED and L[0].startswith("⚠️ **新規の買いを停止中（2段目）") and "人が戻すまで止まったまま" in L[0]
    assert L[1] == "⚠️ **安全装置で止めた注文: 買い 5016 ＪＸ金属 100株（停止中: 最高値から -60.0%）**"
    P = parts(make(monkeypatch, peak=2_000_000))
    assert P["head"]["color"] == card.YELLOW and "（1段目）" in P["head"]["description"]


def test_every_notice_is_shown_on_top_in_bold(monkeypatch):
    rep = make(monkeypatch, blocked={"*": "データが古い"})
    kinds = ["rebalance", "index", "late", "proxy", "data", "stale", "review", "halted", "unknown"]
    rep["notices"] = [dict(kind=k, text=f"注意-{k}") for k in kinds]
    for n in ("blend_sp500", "index_sp500"):
        rep["shadows"][n]["notices"] = [dict(kind="index", text="指数のデータが古い")]
    rep["shadows"]["blend_acwi"]["notices"] = [dict(kind="rebalance", text="指数の比率を戻す: +12,000円")]
    L = parts(rep)["head"]["description"].split("\n")
    assert all("**" in x for x in L) and len(L) == len(kinds) + 3
    assert [x for x in kinds if not any(f"注意-{x}" in y for y in L)] == []
    assert L[0] == "⚠️ **注意-halted**" and "⚠️ **比較用の口座（S&P500と半々、S&P500だけ）: 指数のデータが古い**" in L
    assert "🔁 **比較用の口座（全世界株と半々）: 指数の比率を戻す: +12,000円**" in L and L[-1] == "⚠️ **安全装置で止めた注文: データが古い**"


def test_limits_are_kept_without_dropping_notices_or_orders(monkeypatch):
    long = "あ" * 32
    codes = [str(1000 + i) for i in range(120)]
    od = [Order(c, "buy", 100, 1000.0, "順位1") for c in codes[:20]]  # 1日の注文数の上限（max_orders_per_day）
    rep = make(monkeypatch, names={c: long for c in codes}, orders=od, asked=[Order(c, "buy", 100, 1000.0, "") for c in codes[20:40]],
               blocked={c: "1日の注文数の上限" for c in codes[20:40]}, positions={c: (100, 1000.0) for c in codes},
               close={c: 1000.0 + i for i, c in enumerate(codes)},
               items=[live._fill_item(Fill(D, c, "sell", 100, 990.0, 1000.0, "順位低下", -1000.0, -0.01), "fill") for c in codes])
    P = parts(rep)
    assert P["orders"]["description"].count("**買い**") == 20 and "ほか" not in P["orders"]["description"]
    assert all(c in P["head"]["description"] for c in codes[20:40])
    for k in ("holdings", "events"):
        L = P[k]["description"].split("\n")
        assert L[-1] == f"ほか {120 - (len(L) - 1)} 件" and "120" in P[k]["title"]


def test_even_absurd_input_never_cuts_silently(monkeypatch):
    codes = [str(1000 + i) for i in range(500)]
    rep = make(monkeypatch, names={c: "あ" * 32 for c in codes}, orders=[Order(c, "buy", 100, 1000.0, "順位1") for c in codes])
    rep["notices"] = [dict(kind="data", text="い" * 100) for _ in range(100)]
    P = parts(rep)
    assert "ほか" in P["orders"]["description"].split("\n")[-1] and "ほか" in P["head"]["description"].split("\n")[-1]


def test_text_is_the_same_as_the_production_log_of_20261221(monkeypatch):
    """文面（rep["text"]）は変えない: 変更前のコードが 2026-12-21 の本番（run 50754176842）で出したものと1字ずつ同じ。"""
    ev = [f"{D} 約定 sell 8789 1800株 @109.0 損益 -392円（-0.2%）順位低下", f"{D} 約定 sell 5016 100株 @1,995.0 損益 +15,117円（+8.2%）順位低下",
          f"{D} 約定 buy 1433 100株 @1,330.0 順位3", f"{D} 約定 buy 1911 100株 @1,040.0 順位4"]
    assert make(monkeypatch, events=ev, items=fills())["text"] == """# 自動売買（ペーパートレード） 2026-12-21 引け後
資産 1,029,662円（+3.0%）・現金 503,662円・最高値から +0.0%

## 保有
- 1433 ベステラ 100株 取得 1,331.3 → 1,355.0（+1.8%）2026-12-21〜
- 1911 住友林業 100株 取得 1,041.0 → 1,060.0（+1.8%）2026-12-21〜
- 4202 ダイセル 100株 取得 1,545.5 → 1,600.5（+3.6%）2026-11-30〜
- 5706 三井金属 100株 取得 1,313.8 → 1,244.5（-5.3%）2026-12-07〜

## 翌営業日の寄付の成行注文
- なし

## 今回の処理
- 2026-12-21 約定 sell 8789 1800株 @109.0 損益 -392円（-0.2%）順位低下
- 2026-12-21 約定 sell 5016 100株 @1,995.0 損益 +15,117円（+8.2%）順位低下
- 2026-12-21 約定 buy 1433 100株 @1,330.0 順位3
- 2026-12-21 約定 buy 1911 100株 @1,040.0 順位4

※ 仮想の口座の記録です。投資助言ではありません。"""


# ---------------------------------------------------------------- 送信
class Resp:
    def __init__(self, code):
        self.status_code = code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error for url: {HOOK}", response=self)


def post_with(monkeypatch, *results):
    calls = []
    def post(url, json=None, **k):
        calls.append(json)
        r = results[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return Resp(r)
    monkeypatch.setattr(requests, "post", post)
    return calls


CFG = {"notify": {"discord_webhook": HOOK}}


def test_send_card_once(monkeypatch):
    calls = post_with(monkeypatch, 204)
    live.send(CFG, make(monkeypatch))
    assert len(calls) == 1 and "embeds" in calls[0] and "content" not in calls[0]


def test_send_text_only_rep_as_before(monkeypatch):
    calls = post_with(monkeypatch, 204)
    live.send(CFG, {"text": "x" * 3000})
    assert len(calls) == 1 and len(calls[0]["content"]) == 1990 and calls[0]["content"].endswith("（長いので、ここまで）")


@pytest.mark.parametrize("second", [204, 400])
def test_rejected_card_is_resent_once_as_text(monkeypatch, caplog, second):
    calls = post_with(monkeypatch, 400, second)
    rep = make(monkeypatch)
    with caplog.at_level(logging.INFO):
        live.send(CFG, rep)  # 2回目も断られても例外は外に出ない
    assert len(calls) == 2 and calls[1] == {"content": rep["text"][:1990]}
    assert "secret-token" not in caplog.text and "HTTP 400" in caplog.text


@pytest.mark.parametrize("err", [requests.Timeout(HOOK), requests.ConnectionError(HOOK), 500, 502, 504, 408])
def test_unknown_delivery_is_not_sent_twice(monkeypatch, caplog, err):
    calls = post_with(monkeypatch, err)
    with caplog.at_level(logging.INFO):
        live.send(CFG, make(monkeypatch))
    assert len(calls) == 1 and "secret-token" not in caplog.text and "通知に失敗" in caplog.text


def test_broken_card_falls_back_to_text(monkeypatch):
    calls = post_with(monkeypatch, 204, 204)
    rep = make(monkeypatch)
    monkeypatch.setattr(card, "payload", lambda rep: 1 / 0)
    live.send(CFG, rep)
    live.send(CFG, {**rep, "card": None})
    assert calls == [{"content": rep["text"][:1990]}] * 2


def test_ntfy_text_is_unchanged(monkeypatch):
    from kabuscout import notify
    got = []
    monkeypatch.setattr(notify, "ntfy", lambda *a: got.append(a))
    rep = make(monkeypatch)
    live.send({"notify": {"ntfy_topic": "t"}}, rep)
    assert got == [("https://ntfy.sh", "t", "自動売買（ペーパー）", rep["text"][:3900])]


# ---------------------------------------------------------------- 毎日の運用を通して
def _run(cfg, s, day, monkeypatch, notify=True):
    sent = []
    monkeypatch.setattr(live, "send", lambda cfg, rep: sent.append(copy.deepcopy(rep)))
    rep = live.daily(cfg, s, notify=notify, today=day)
    return rep, sent


def test_daily_builds_cards_with_prev_and_fills(cfg, synth, monkeypatch):
    c, s = synth[3], _small_settings()
    s["shadow_accounts"] = {"daily": {"rebalance_every": 1}}
    _save_synth(cfg, synth, 850)
    r1, sent = _run(cfg, s, c.index[849], monkeypatch)
    assert r1["prev"] is None and parts(sent[0])["orders"]["description"].count("買い") == len(r1["orders"]) > 0
    _save_synth(cfg, synth, 851)
    r2, sent = _run(cfg, s, c.index[850], monkeypatch)
    assert r2["prev"] == dict(date=r1["date"], equity=r1["equity"]) and r2["since"] == r1["date"] == r2["shadows"]["daily"]["since"]
    P = parts(sent[0])
    assert P["events"]["description"].count("**買い**") == len(r1["orders"]) and "前日比" in str(P["head"]["fields"])
    r3, sent = _run(cfg, s, c.index[850], monkeypatch)  # 同じ日の2回目は送らない・前日比は出さない
    assert sent == [] and r3["prev"] is None
    assert "新しく処理した営業日はありません" in parts(r3)["events"]["description"]
    _save_synth(cfg, synth, 852)
    r4, _ = _run(cfg, s, c.index[851], monkeypatch)  # 2回目の後の日も、前の営業日から計算する
    assert r4["prev"] == dict(date=r2["date"], equity=r2["equity"])


@pytest.mark.parametrize("body", [None, "壊れ", "[]", '{"date": "2099-01-01", "equity": 1}', '{"date": "2020-01-01"}', '{"date": "2020-01-01", "equity": NaN}'])
def test_prev_is_omitted_when_unusable(tmp_path, body):
    p = tmp_path / "report.json"
    if body is not None:
        p.write_text(body)
    assert live._prev(p, D) is None


def test_daily_stale_proxy_and_late_notices(cfg, synth, monkeypatch):
    from kabuscout import pipeline
    c, s = synth[3], _small_settings()
    _save_synth(cfg, synth, 851, partial_last=2)
    r, _ = _run(cfg, s, c.index[855], monkeypatch)
    P = parts(r)
    assert P["head"]["color"] == card.YELLOW and "まだ揃っていない" in P["head"]["description"] and "新しい営業日を処理できていません" in P["head"]["description"]
    assert "安全装置で止めた注文: 買い" in P["head"]["description"] and "データが古い" in P["head"]["description"]
    s["strategy"].update(stop_loss=0.10)
    for f in live.state_dir(cfg).glob("*.json"):
        f.unlink()
    _hold_then_gap(cfg, synth, s)
    monkeypatch.setattr(pipeline, "order_window", lambda now=None: (False, "時間帯の外のテスト"))
    r, _ = _run(cfg, s, c.index[851], monkeypatch)
    d = parts(r)["head"]["description"]
    assert "日経平均（^N225）" in d and "新規の買い注文は出していません" in d and "時間帯の外のテスト" in d and "安全装置で止めた注文: 売り" in d


def test_card_does_not_change_orders_state_or_text(cfg, synth, monkeypatch, tmp_path):
    """カードの値を作れなくても、注文・state・文面は同じ（カードは運用に影響しない）。"""
    from tests.conftest import make_cfg
    c = synth[3]
    out = []
    for broken in (False, True):
        cf = make_cfg(tmp_path / str(broken))
        if broken:
            monkeypatch.setattr(live, "_card_values", lambda *a, **k: None)
        s = _small_settings()
        s["shadow_accounts"] = {"daily": {"rebalance_every": 1}}
        days = []
        for n in (850, 851, 852):
            _save_synth(cf, synth, n)
            r = live.daily(cf, s, notify=False, today=c.index[n - 1])
            days.append((r["orders"], r["positions"], r["blocked"], r["text"], *((live.state_dir(cf) / f).read_text() for f in ("state.json", "state_daily.json", "report.md"))))
        out.append(days)
    assert out[0] == out[1]
