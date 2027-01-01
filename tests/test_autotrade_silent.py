"""自動売買が黙って失敗する所を見えるようにする直し（2027-01-01）のテスト。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from autotrade import live
from autotrade.broker import Order, PaperBroker, Position
from autotrade.risk import RiskGuard, RiskLimits

CODES = [f"{1000 + j}" for j in range(8)]
DAYS = pd.bdate_range("2017-01-02", periods=420)


def _save(cfg, n, edit=None, split=None):
    """ほぼ動かない株価を n 日分おく。edit(close, open): 値を書き換える。split: (日, 銘柄, 比率)。"""
    from kabuscout.data import PriceStore
    rng = np.random.default_rng(1)
    c = pd.DataFrame(500 * np.exp(np.cumsum(rng.normal(0, 0.005, (len(DAYS), len(CODES))), 0)), DAYS, CODES)
    o = c.copy()
    if edit:
        edit(c, o)
    v = pd.DataFrame(1e6, DAYS, CODES)
    P = {k: x.iloc[:n].assign(**{"^N225": 20000.0 if k != "volume" else 0.0})
         for k, x in dict(open=o, high=np.maximum(o, c) * 1.01, low=np.minimum(o, c) * 0.99, close=c, volume=v).items()}
    sp = pd.DataFrame(np.nan, index=DAYS[:n], columns=CODES + ["^N225"])
    if split:
        sp.loc[split[0], split[1]] = split[2]
    P["splits"], P["dividends"] = sp, pd.DataFrame()
    PriceStore(cfg["data"]["price_dir"]).save(P)


@pytest.fixture
def s(cfg, monkeypatch):
    """点数はいつも 1000 が1番・1001 が2番…。一覧（alerts.json）は新しい。"""
    monkeypatch.setattr(live, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(live, "score", lambda b, rows: -rows["code"].astype(int))
    _alerts(cfg, str(DAYS[-1].date()))
    s = live.load_settings()
    s["strategy"].update(n_hold=2, keep_rank=3, regime_ma=0, rebalance_every=1)
    s["risk"].update(max_order_value=1e9, max_order_frac=1.0)
    s["shadow_accounts"] = {}
    return s


def _alerts(cfg, date, codes=None):
    p = Path(cfg["data"]["db_path"]).parent / "alerts.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(date=date, codes=codes or {})))
    return p


def _run(cfg, s, n, **kw):
    return live.daily(cfg, s, notify=False, today=DAYS[n - 1], **kw)


def _kinds(rep):
    return [x["kind"] for x in rep["notices"]]


# ---- 1. 値段の離れすぎ
def test_a_jump_from_the_previous_close_stops_the_buy(cfg, s):
    def jump(c, o):
        c.loc[DAYS[399]:, "1000"] *= 1.4
    _save(cfg, 400, jump)
    r = _run(cfg, s, 400)
    assert "1000" not in {o["code"] for o in r["orders"]} and "離れすぎ" in r["blocked"]["1000"]
    assert "1001" in {o["code"] for o in r["orders"]}


def test_a_split_is_not_a_jump(cfg, s):
    _save(cfg, 400, split=(DAYS[399], "1000", 2.0))
    r = _run(cfg, s, 400)
    assert "1000" in {o["code"] for o in r["orders"]} and r["blocked"] == {}


def test_a_crash_does_not_stop_the_sell_but_is_told(cfg, s):
    _save(cfg, 400)
    _run(cfg, s, 400)

    def crash(c, o):
        c.loc[DAYS[401]:, "1000"] *= 0.5
    _save(cfg, 401, crash)
    _run(cfg, s, 401)
    _alerts(cfg, str(DAYS[-1].date()), {"1000": "監理・整理銘柄"})
    _save(cfg, 402, crash)
    r = _run(cfg, s, 402)
    assert ("1000", "sell") in {(o["code"], o["side"]) for o in r["orders"]} and "moved" in _kinds(r)


# ---- 2. 途中で止まったときの知らせ
def test_failed_is_told_even_when_the_daily_code_cannot_be_imported(cfg, monkeypatch):
    import autotrade
    from autotrade import __main__ as M
    from kabuscout import config, notify
    sent = []
    monkeypatch.setattr(notify, "send_text", lambda c, title, text: sent.append((title, text)))
    monkeypatch.setattr(config, "load_config", lambda p: cfg)
    monkeypatch.delattr(autotrade, "live", raising=False)
    monkeypatch.setitem(sys.modules, "autotrade.live", None)  # import すると ImportError
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    M.main(["failed"])
    assert len(sent) == 1 and "止まりました" in sent[0][0] and "/actions/runs/123" in sent[0][1]


def test_the_workflow_tells_when_the_step_did_not_succeed():
    steps = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/daily.yml").read_text())["jobs"]["screen"]["steps"]
    i = next(k for k, x in enumerate(steps) if x.get("run") == "python -m autotrade daily")
    tell = steps[i + 1]
    assert steps[i]["id"] == "autotrade" and steps[i]["continue-on-error"] is True
    assert tell["run"] == "python -m autotrade failed" and tell["if"] == "steps.autotrade.outcome != 'success'"
    assert tell["continue-on-error"] is True and set(tell["env"]) == {"DISCORD_WEBHOOK_URL", "NTFY_TOPIC"}


# ---- 8. 営業日の数え方
@pytest.mark.parametrize("a,b,n", [("2027-04-30", "2027-05-06", 1), ("2026-12-30", "2027-01-04", 1), ("2027-01-08", "2027-01-12", 1),
                                   ("2027-01-15", "2027-01-18", 1), ("2027-01-12", "2027-01-12", 0), ("2027-01-12", "2027-01-18", 4)])
def test_holidays_are_not_counted(a, b, n):
    assert live._busdays_between(pd.Timestamp(a), pd.Timestamp(b)) == n


# ---- 4. 監理・整理銘柄の一覧
def test_a_missing_broken_or_old_delisting_list_is_told_without_stopping_buys(cfg, s):
    _save(cfg, 400)
    p = _alerts(cfg, str((DAYS[399] - pd.Timedelta(days=8)).date()))
    r = _run(cfg, s, 400)
    assert "alerts" in _kinds(r) and "のままです" in r["text"] and r["orders"]
    day = DAYS[399]
    assert live._danger_problem(cfg, day - pd.Timedelta(days=1)) == ""  # ちょうど7日は古くない
    for body in ("{", "{}", '{"date": "x", "codes": {}}', '{"date": "2018-01-01"}'):
        p.write_text(body)
        assert "読めません" in live._danger_problem(cfg, day)
    p.unlink()
    assert "ありません" in live._danger_problem(cfg, day)


# ---- 7. 口座の記録が無い
def test_a_new_account_is_told_once(cfg, s):
    _save(cfg, 400)
    assert "new" in _kinds(_run(cfg, s, 400))
    _save(cfg, 401)
    assert "new" not in _kinds(_run(cfg, s, 401))
    (live.state_dir(cfg) / "state.json").unlink()
    _save(cfg, 402)
    r = _run(cfg, s, 402)
    assert "new" in _kinds(r) and "新しい口座を作りました" in r["text"]


# ---- 9・14. 約定しなかった注文・同じ売りの重なり・100株単位でない保有
def test_orders_that_did_not_fill_are_left_in_the_record(cfg, s):
    def no_open(c, o):
        o.loc[DAYS[400], "1000"] = np.nan
        o.loc[DAYS[402]:, "1001"] = np.nan
    _save(cfg, 400, no_open)
    _run(cfg, s, 400)
    _save(cfg, 401, no_open)
    r = _run(cfg, s, 401)
    assert [(e["code"], e["side"], e["text"]) for e in r["card"]["events"] if e["kind"] == "unfilled"] == [("1000", "buy", "寄付の値段が無く取り消し")]
    _alerts(cfg, str(DAYS[-1].date()), {"1001": "監理・整理銘柄"})  # 1001 を売ろうとするが、ずっと寄らない
    _save(cfg, 402, no_open)
    _run(cfg, s, 402)
    for n in (403, 404):
        _save(cfg, n, no_open)
        r = _run(cfg, s, n)
        assert ("1001", "翌日に持ち越し") in {(e["code"], e["text"][-7:]) for e in r["card"]["events"] if e["kind"] == "unfilled"}
        pend = [(o["code"], o["side"]) for o in json.loads((live.state_dir(cfg) / "state.json").read_text())["broker"]["pending"]]
        assert pend.count(("1001", "sell")) == 1 and ("1001", "sell") in {(o["code"], o["side"]) for o in r["orders"]}


def test_unfilled_says_when_cash_was_short():
    b = PaperBroker(100_000, cost=0.0)
    b.submit([Order("A", "buy", 300, 300.0), Order("B", "buy", 100, 300.0)])
    before = b.open_orders()
    fills = b.execute_open("2027-01-04", {"A": 400.0, "B": 300.0})
    assert [(x["code"], x["text"]) for x in live._unfilled(before, fills, b, {"A": 400.0, "B": 300.0}, "2027-01-04")] == [
        ("A", "現金が足りず 200株に減らした"), ("B", "現金が足りず取り消し")]


def test_a_holding_that_is_not_a_multiple_of_100_is_told(cfg, s):
    _save(cfg, 400)
    _run(cfg, s, 400)
    _save(cfg, 401)
    _run(cfg, s, 401)
    st = live.state_dir(cfg) / "state.json"
    d = json.loads(st.read_text())
    next(p for p in d["broker"]["positions"] if p["code"] == "1000")["shares"] = 150  # 1株 → 1.5株の分割のあと
    st.write_text(json.dumps(d))
    _alerts(cfg, str(DAYS[-1].date()), {"1000": "監理・整理銘柄"})
    _save(cfg, 402)
    r = _run(cfg, s, 402)
    assert "100株単位でない" in r["blocked"]["1000"] and "1000" not in {o["code"] for o in r["orders"]}


# ---- 13・15. 長い文・送れなかった通知
def test_a_long_text_says_it_was_cut():
    assert live._cut("あ" * 100, 100) == "あ" * 100
    x = live._cut("あ" * 101, 100)
    assert len(x) == 100 and x.endswith("（長いので、ここまで）")


def test_a_message_that_was_not_sent_is_told_next_time(cfg, s, monkeypatch):
    ok = []
    monkeypatch.setattr(live, "send", lambda c, r: ok.append(r) or len(ok) > 1)
    for n in (400, 401, 402):
        _save(cfg, n)
        live.daily(cfg, s, notify=True, today=DAYS[n - 1])
    assert ["unsent" in _kinds(r) for r in ok] == [False, True, False]
    assert str(DAYS[399].date()) in next(x["text"] for x in ok[1]["notices"] if x["kind"] == "unsent")


def test_send_says_whether_it_worked(cfg, monkeypatch):
    from kabuscout import notify
    cfg = {**cfg, "notify": {"ntfy_topic": "x"}}
    monkeypatch.setattr(notify, "ntfy", lambda *a, **k: None)
    assert live.send(cfg, {"text": "a"}) is True
    monkeypatch.setattr(notify, "ntfy", lambda *a, **k: 1 / 0)
    assert live.send(cfg, {"text": "a"}) is False


def test_guard_check_lets_sells_through_on_a_big_move():
    g = RiskGuard(RiskLimits(max_price_move=0.3))
    ok, why = g.check([Order("A", "sell", 100, 500.0), Order("B", "buy", 100, 500.0)], 1e6, 1e6, {"A": 1000.0, "B": 1000.0}, 0)
    assert [o.code for o in ok] == ["A"] and set(why) == {"B"}


def test_the_card_shows_the_new_notices(cfg, s):
    from autotrade import card
    _save(cfg, 400, lambda c, o: o.__setitem__("1000", np.nan))
    _run(cfg, s, 400)
    _save(cfg, 401, lambda c, o: o.__setitem__("1000", np.nan))
    _alerts(cfg, "2018-01-01")
    text = json.dumps(card.payload(_run(cfg, s, 401)), ensure_ascii=False)
    assert "監理・整理銘柄の一覧が" in text and "寄付の値段が無く取り消し" in text
