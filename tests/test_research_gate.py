"""研究用の実行の時間帯の確認（.github/scripts/research_gate.py、§130、ユーザーの決定 2026-12-09 昼）。"""
import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("research_gate", Path(__file__).resolve().parents[1] / ".github/scripts/research_gate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def at(s):
    return datetime.fromisoformat(s).replace(tzinfo=g.JST)


@pytest.mark.parametrize("now,minutes,ok", [
    ("2026-12-09T11:40", 90, True),     # 水曜の昼: 13:10 に終わる
    ("2026-12-09T14:10", 90, True),     # 15:40 ちょうどに終わる（重ならない）
    ("2026-12-09T14:11", 90, False),    # 終わりが 15:41 で本番にかかる → 始めない
    ("2026-12-09T15:40", 5, False),     # 本番の時間帯の中
    ("2026-12-09T22:29", 5, False),
    ("2026-12-09T22:30", 330, True),    # 22:30 から翌 4:00 まで
    ("2026-12-09T22:30", 600, False),   # 翌朝 8:00 にかかる
    ("2026-12-10T08:44", 1, False),
    ("2026-12-10T08:45", 60, True),
    ("2026-12-12T09:00", 350, True),    # 土曜の研究（週末は終日よい）
    ("2026-12-13T22:00", 601, False),   # 日曜の夜から月曜 8:00 にかかる（600 分ならちょうど 8:00 に終わる）
])
def test_time_window(now, minutes, ok):
    assert g.time_ok(at(now), minutes)[0] is ok


def test_main_prints_reason_and_exit_code(capsys):
    assert g.main(["--minutes", "90", "--now", "2026-12-09T14:30", "--no-api"]) == 1
    assert "始めません" in capsys.readouterr().out
    assert g.main(["--minutes", "60", "--now", "2026-12-09T23:00", "--no-api"]) == 0


def test_runs_check_stops_while_production_is_queued_or_research_is_full(monkeypatch):
    runs = {"queued": [dict(name="daily-screening", id=1)], "in_progress": []}
    monkeypatch.setattr(g, "_api", lambda path: {"workflow_runs": runs.get(path.split("status=")[1].split("&")[0], [])}
                        if path.startswith("actions/runs?") else {"jobs": []})
    assert g.runs_ok(10)[0] is False
    runs["queued"] = []
    runs["in_progress"] = [dict(name="lab-pall", id=2)]
    monkeypatch.setattr(g, "_api", lambda path: {"workflow_runs": runs.get(path.split("status=")[1].split("&")[0], [])}
                        if path.startswith("actions/runs?") else {"jobs": [dict(status="in_progress")] * 10})
    assert g.runs_ok(10)[0] is False
    monkeypatch.setattr(g, "_api", lambda path: {"workflow_runs": runs.get(path.split("status=")[1].split("&")[0], [])}
                        if path.startswith("actions/runs?") else {"jobs": [dict(status="in_progress")] * 9})
    assert g.runs_ok(10)[0] is True


def test_does_not_start_when_the_api_cannot_be_read(monkeypatch, capsys):
    """本番の状態を GitHub の API で読めないとき（通信の失敗・権限なしなど）は「始めない」（ユーザーの指示 2026-12-09）。"""
    def boom(path):
        raise OSError("HTTP 403")
    monkeypatch.setattr(g, "_api", boom)
    monkeypatch.setenv("GITHUB_REPOSITORY", "x/y")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    assert g.main(["--minutes", "30", "--now", "2026-12-09T23:00"]) == 1   # 時刻は問題ない時間帯
    assert "読めませんでした" in capsys.readouterr().out


def test_does_not_start_without_a_token(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_REPOSITORY", "x/y")
    assert g.main(["--minutes", "30", "--now", "2026-12-09T23:00"]) == 1
    assert "止めます" in capsys.readouterr().out


def test_default_cap_is_8(monkeypatch):
    runs = {"in_progress": [dict(name="lab-pall", id=2)]}
    monkeypatch.setattr(g, "_api", lambda path: {"workflow_runs": runs.get(path.split("status=")[1].split("&")[0], [])}
                        if path.startswith("actions/runs?") else {"jobs": [dict(status="in_progress")] * 8})
    monkeypatch.setenv("GITHUB_REPOSITORY", "x/y")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    assert g.main(["--minutes", "30", "--now", "2026-12-09T23:00"]) == 1


# ---------------------------------------------------------------- 例外 --after-daily（毎晩の一覧だけ、ユーザーの決定 2026-12-25）
def _daily(created="2026-12-28T12:17:09Z", status="completed", conclusion="success"):
    return dict(created_at=created, status=status, conclusion=conclusion)


def _gate(monkeypatch, daily, now="2026-12-28T21:45", args=("--after-daily",), busy=(), minutes="75"):
    def api(path):
        if path.startswith("actions/workflows/daily.yml/"):
            assert "event=workflow_dispatch" in path
            return {"workflow_runs": daily}
        return {"workflow_runs": list(busy) if "status=in_progress" in path else []}
    monkeypatch.setattr(g, "_api", api)
    return g.main(["--minutes", minutes, "--now", now, *args])


def test_the_nightly_list_may_start_once_tonights_production_is_done(monkeypatch):
    assert _gate(monkeypatch, [_daily()]) == 0
    assert _gate(monkeypatch, [_daily()], now="2026-12-28T22:15") == 0      # 2つ目の仕事（控え）
    assert _gate(monkeypatch, [_daily()], args=()) == 1                     # ほかの研究用の仕事は、今までどおり始めない


@pytest.mark.parametrize("daily", [
    [], [_daily(status="in_progress", conclusion=None)], [_daily(conclusion="failure")],
    [_daily("2026-12-28T07:47:08Z")],                                       # 夕方 16:47 の回だけ
    [_daily("2026-12-25T12:17:08Z")],                                       # 前の営業日の夜の回だけ
])
def test_the_nightly_list_waits_for_tonights_production(monkeypatch, daily):
    assert _gate(monkeypatch, daily) == 1


@pytest.mark.parametrize("now", ["2026-12-28T15:40", "2026-12-28T17:30", "2026-12-28T21:29", "2026-12-28T08:10"])
def test_the_exception_is_only_for_the_late_evening(monkeypatch, now):
    assert _gate(monkeypatch, [_daily()], now=now) == 1


def test_the_exception_keeps_the_other_stops(monkeypatch, capsys):
    assert _gate(monkeypatch, [_daily()], busy=[dict(name="daily-screening", id=9)]) == 1     # 本番がもう一度動いている
    assert _gate(monkeypatch, [_daily()], minutes="700") == 1                                  # 終わりが翌朝の本番にかかる
    assert g.main(["--minutes", "75", "--now", "2026-12-28T21:45", "--after-daily", "--no-api"]) == 1
    monkeypatch.setattr(g, "_api", lambda path: (_ for _ in ()).throw(OSError("HTTP 403")))
    assert g.main(["--minutes", "75", "--now", "2026-12-28T21:45", "--after-daily"]) == 1
    assert "読めませんでした" in capsys.readouterr().out


def test_after_half_past_ten_nothing_changes(monkeypatch):
    assert _gate(monkeypatch, [], now="2026-12-28T22:43") == 0
    assert _gate(monkeypatch, [], now="2026-12-29T04:43") == 0


def test_only_the_nightly_list_uses_the_exception():
    d = Path(__file__).resolve().parents[1] / ".github/workflows"
    assert {f.name for f in d.glob("*.yml") if "--after-daily" in f.read_text(encoding="utf-8")} == {"fast-book.yml"}
