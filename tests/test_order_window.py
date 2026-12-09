"""注文を出す処理の時間帯（§128、ユーザーの決定 2026-12-08）。取引日の 8:45〜15:40 JST の起動は何もせずに終わり、ログと通知だけ出す。"""
from datetime import datetime

import pytest

from kabuscout import pipeline
from kabuscout.pipeline import JST, order_window
from tests.test_autotrade import synth  # noqa: F401  （作り物の株価のフィクスチャ）

REAL_ORDER_WINDOW = pipeline.order_window


@pytest.mark.parametrize("when, ok", [
    ("2026-12-08 10:00", False),   # 火曜の場中（遅れて動いた定時実行）
    ("2026-12-08 08:45", False),   # 寄り付きの15分前からは止める
    ("2026-12-08 08:44", True),
    ("2026-12-08 15:39", False),   # 15:40 前は前の営業日の分を処理することになる
    ("2026-12-08 15:40", True),
    ("2026-12-08 21:17", True),    # cron-job.org の夜の起動
    ("2026-12-09 05:16", True),    # 夜中に遅れて動いた定時実行（前の日の分、寄り付き前）
    ("2026-12-05 13:21", True),    # 土曜（次の寄り付きは月曜）
    ("2026-11-23 10:00", True),    # 祝日（勤労感謝の日）
    ("2026-11-24 10:00", False),   # 祝日の翌日の場中
])
def test_order_window(when, ok):
    now = datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=JST)
    got, why = order_window(now)
    assert got is ok
    assert (why == "") is ok
    if not ok:
        assert "時間帯" in why and "の外です" in why


def test_order_window_accepts_utc():
    from datetime import timezone
    assert order_window(datetime(2026, 12, 8, 1, 0, tzinfo=timezone.utc))[0] is False   # 10:00 JST
    assert order_window(datetime(2026, 12, 8, 12, 17, tzinfo=timezone.utc))[0] is True  # 21:17 JST


class _Stop(Exception):
    pass


def test_run_daily_outside_window_does_nothing_but_log_and_notify(cfg, monkeypatch, caplog):
    sent = []
    monkeypatch.setattr(pipeline, "order_window", lambda now=None: (False, "時間帯の外の起動のテスト"))
    monkeypatch.setattr(pipeline.notify, "send_text", lambda cfg, title, text: sent.append((title, text)) or ["discord"])
    def boom(*a, **k):
        raise AssertionError("時間帯の外で処理が動いた")
    for name in ("connect", "wait_for_close_data"):
        monkeypatch.setattr(pipeline, name, boom)
    monkeypatch.setattr(pipeline.data, "update_prices", boom)
    monkeypatch.setattr(pipeline.paper, "step", boom)
    with caplog.at_level("WARNING"):
        assert pipeline.run_daily(cfg) is None
    assert len(sent) == 1 and sent[0][0] == "⏸ KabuScout 時間帯の外の起動" and sent[0][1].startswith("時間帯の外の起動のテスト")
    assert "時間帯の外の起動のテスト" in caplog.text
    sent.clear()
    assert pipeline.run_daily(cfg, notify_on=False) is None and sent == []  # 通知を切った実行はログだけ


def test_run_daily_inside_window_runs_as_usual(cfg, monkeypatch):
    monkeypatch.setattr(pipeline, "order_window", lambda now=None: (True, ""))
    def reached(*a, **k):
        raise _Stop
    monkeypatch.setattr(pipeline, "wait_for_close_data", reached)
    with pytest.raises(_Stop):  # いつも通り、引け後のデータ待ちから始まる
        pipeline.run_daily(cfg)


def test_autotrade_daily_outside_window_places_no_orders(cfg, tmp_path, monkeypatch):
    from autotrade import __main__ as am
    from autotrade import live
    sent, ran = [], []
    monkeypatch.setattr(pipeline, "order_window", lambda now=None: (False, "時間帯の外の起動のテスト"))
    monkeypatch.setattr(live, "daily", lambda *a, **k: ran.append(1))
    monkeypatch.setattr(live, "send", lambda cfg, rep: sent.append(rep["text"]))
    am.main(["daily", "--config", str(tmp_path / "config.yaml")])
    assert ran == [] and len(sent) == 1 and "時間帯の外の起動のテスト" in sent[0]
    monkeypatch.setattr(pipeline, "order_window", lambda now=None: (True, ""))
    am.main(["daily", "--config", str(tmp_path / "config.yaml")])
    assert ran == [1] and len(sent) == 1  # 時間帯の中はいつも通り


def _clock(*hhmm):
    """order_window を、決めた時刻の列で呼ぶ偽の時計（呼ぶたびに次の時刻。最後の時刻のまま止まる）。本物の判定を使う。"""
    real = REAL_ORDER_WINDOW
    times = [datetime.strptime(f"2026-12-08 {t}", "%Y-%m-%d %H:%M").replace(tzinfo=JST) for t in hhmm]
    calls = []
    def fake(now=None):
        t = times[min(len(calls), len(times) - 1)]
        calls.append(t)
        return real(t)
    return fake, calls


def test_kabuscout_order_gate_blocks_when_the_clock_passes_845(cfg, monkeypatch):
    """8:44 に起動（起動の確認は通る）→ 注文の直前の確認が 8:45 になった: 注文の処理に進まず、runs を late にし、通知する。"""
    from kabuscout.db import connect
    fake, calls = _clock("08:44", "08:45")
    monkeypatch.setattr(pipeline, "order_window", fake)
    sent = []
    monkeypatch.setattr(pipeline.notify, "send_text", lambda cfg, title, text: sent.append((title, text)) or [])
    assert pipeline.order_window()[0] is True  # 起動の時の確認（8:44）
    con = connect(cfg["data"]["db_path"])
    con.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?)", ("2026-12-07", "x", None, "running", None))
    assert pipeline.orders_allowed(cfg, con, "2026-12-07", True) is False  # 注文の直前（8:45）
    st, msg = con.execute("SELECT status, message FROM runs WHERE data_date='2026-12-07'").fetchone()
    assert st == "late" and "注文を出す直前の確認" in msg
    assert len(sent) == 1 and "注文の直前" in sent[0][0]
    # 時間帯の中なら通す
    fake2, _ = _clock("21:17")
    monkeypatch.setattr(pipeline, "order_window", fake2)
    assert pipeline.orders_allowed(cfg, con, "2026-12-07", True) is True


def test_run_daily_checks_the_window_right_before_every_account_step():
    """run_daily の中で、注文の直前の確認（orders_allowed）が、口座を進める paper.step のどれよりも前にあり、
    確認に落ちたら return する。起動の時の確認（order_window）も最初に残っている。"""
    import inspect
    src = inspect.getsource(pipeline.run_daily)
    gate = src.index("if not orders_allowed(")
    assert src.index("ok, why = order_window()") < src.index("connect(")
    assert all(gate < i for i in [src.index("paper.step("), src.index("_rev_account(")])
    assert src[gate:gate + 120].count("return None") == 1


def test_autotrade_started_844_but_order_time_845_places_no_orders(cfg, synth, monkeypatch):
    """8:44 に起動して、注文の直前が 8:45 以降になった: 新しい注文は出ず、通知に理由が出る。約定・時価評価は進む。"""
    import json
    from autotrade import live
    from tests.test_autotrade import _save_synth, _small_settings
    c = synth[3]
    s = _small_settings()
    _save_synth(cfg, synth, 850)
    fake, calls = _clock("08:44", "08:45")
    monkeypatch.setattr(pipeline, "order_window", fake)
    sent = []
    monkeypatch.setattr(live, "send", lambda cfg, rep: sent.append(rep["text"]))
    assert pipeline.order_window()[0] is True  # 起動の時の確認（8:44、autotrade/__main__ と同じ）
    r = live.daily(cfg, s, notify=True, today=c.index[849])
    assert r["orders"] == [] and r["late"] and r["new_day"]
    assert len(sent) == 1 and "注文を出す直前の確認で時間帯の外" in sent[0]
    st = json.loads((live.state_dir(cfg) / "state.json").read_text())
    assert st["last_date"] == str(c.index[849].date()) and st["since_reb"] > 0  # 入れ替えは済んだことにしない
    # 次の日、時間帯の中なら普段どおり注文が出る
    _save_synth(cfg, synth, 851)
    fake2, _ = _clock("21:17")
    monkeypatch.setattr(pipeline, "order_window", fake2)
    r2 = live.daily(cfg, s, notify=False, today=c.index[850])
    assert not r2["late"] and any(x["side"] == "buy" for x in r2["orders"])


def test_run_daily_checks_the_window_again_before_each_later_account():
    """本番の口座の後の口座（指数の部分・比較用の口座3つ）も、それぞれ進める直前に時間帯を確かめる（reviewer の指摘、§128）。"""
    import inspect
    src = inspect.getsource(pipeline.run_daily)
    for name, step in [("指数の部分", "core.step("), ("比較用の口座 paper_swap", 'acct="paper_swap"'),
                       ("比較用の口座 paper_conf", 'acct="paper_conf"'), ("比較用の口座 revnet", "_rev_account(")]:
        chk = src.index(f'still_open("{name}")')
        assert chk < src.index(step) and src.index("paper.step(con, cfg, ind, buy, last, crisis=crisis)") < chk


def test_autotrade_no_late_notice_when_there_were_no_orders(cfg, synth, monkeypatch):
    """出す注文が無い日は、時間帯の外でも「注文を止めた」とは言わない（通知が増えないように）。"""
    from autotrade import live
    c = synth[3]
    from tests.test_autotrade import _save_synth, _small_settings
    s = _small_settings()
    _save_synth(cfg, synth, 850)
    live.daily(cfg, s, notify=False, today=c.index[849])  # 時間帯の中で買う
    _save_synth(cfg, synth, 851)
    monkeypatch.setattr(live, "decide", lambda *a, **k: [])  # 次の日は出す注文が無い
    fake, _ = _clock("08:45")
    monkeypatch.setattr(pipeline, "order_window", fake)
    r = live.daily(cfg, s, notify=False, today=c.index[850])
    assert r["orders"] == [] and not r["late"]


def test_autotrade_proxy_missing_and_outside_window_does_not_count_as_rebalanced(cfg, synth, monkeypatch):
    """^N225 が欠けていて、しかも注文の直前が時間帯の外の日: 注文は出ず、入れ替えたことにもしない（since_reb を 0 に戻さない）。
    通知には両方の理由が出る。PR 68（^N225）と §128（時間帯）を main で合わせた所の確認（ユーザーの段取り 2026-12-09 の段3）。"""
    import json
    from autotrade import live
    from tests.test_autotrade import _hold_then_gap, _small_settings
    c = synth[3]
    s = _small_settings()
    s["strategy"].update(stop_loss=0.10, keep_rank=2)  # 損切り・順位低下の売りが出る形（出す注文があるので時間帯の確認が走る）
    _hold_then_gap(cfg, synth, s)
    before = json.loads((live.state_dir(cfg) / "state.json").read_text())["since_reb"]
    fake, _ = _clock("08:45")
    monkeypatch.setattr(pipeline, "order_window", fake)
    sent = []
    monkeypatch.setattr(live, "send", lambda cfg, rep: sent.append(rep["text"]))
    r = live.daily(cfg, s, notify=True, today=c.index[851])
    assert r["new_day"] and r["proxy_missing"] and r["late"]
    assert r["orders"] == []
    st = json.loads((live.state_dir(cfg) / "state.json").read_text())
    assert st["since_reb"] > 0 and st["since_reb"] >= before  # 入れ替えは済んだことにしない
    assert len(sent) == 1 and "日経平均（^N225）" in sent[0] and "⏸" in sent[0]
