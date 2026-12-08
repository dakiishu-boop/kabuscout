"""注文を出す処理の時間帯（§128、ユーザーの決定 2026-12-08）。取引日の 8:45〜15:40 JST の起動は何もせずに終わり、ログと通知だけ出す。"""
from datetime import datetime

import pytest

from kabuscout import pipeline
from kabuscout.pipeline import JST, order_window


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
        assert "時間帯" in why and "外なので" in why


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
    assert sent == [("⏸ KabuScout 時間帯の外の起動", "時間帯の外の起動のテスト")]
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
