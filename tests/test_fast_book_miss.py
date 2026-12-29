"""一覧ができなかった晩の知らせ（.github/scripts/fast_book_miss.py と、fast-book.yml の miss の仕事）。"""
import ast
import importlib.util
import io
import json
import sys
import urllib.error
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".github/scripts/fast_book_miss.py"
spec = importlib.util.spec_from_file_location("fast_book_miss", SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MON = date(2026, 12, 28)


def at(s):
    return datetime.fromisoformat(s).replace(tzinfo=m.JST)


def run(utc, end):
    return {"created_at": utc, "conclusion": end}


@pytest.mark.parametrize("now,is_open,today_open,there,result,others,want", [
    ("2026-12-28T21:49", True, True, False, "failure", [], "まだ"),
    ("2026-12-28T21:49", True, True, False, "cancelled", [], "まだ"),
    ("2026-12-28T22:15", True, True, True, "success", [], None),                                        # できた
    ("2026-12-28T22:15", True, True, True, "failure", [], None),                                        # 後のところで失敗しても、一覧はある
    ("2026-12-28T21:49", True, True, None, "failure", [], "まだ"),                                      # 有り無しを読めないときは、仕事の結果で決める
    ("2026-12-28T21:49", True, True, None, "success", [], None),
    ("2026-12-28T21:49", False, False, False, "failure", [], None),                                     # 休みの晩
    ("2026-12-29T04:50", True, True, False, "failure", [run("2026-12-28T12:45:00Z", "failure")], None),  # 2回目の失敗は、もう言わない
    ("2026-12-29T04:50", True, True, False, "failure", [run("2026-12-25T12:45:00Z", "failure")], "まだ"),  # 前の週の失敗は別の晩
    ("2026-12-29T07:10", True, True, False, "success", [run("2026-12-28T12:45:00Z", "failure")], "なし"),  # 6:00 を過ぎた回は作らずに終わる
    ("2026-12-29T10:40", True, True, False, "success", [run("2026-12-28T22:10:00Z", "success")], None),    # 7:10 の回がもう知らせた
    ("2026-12-29T07:10", True, True, True, "success", [], None),
    ("2027-01-01T09:00", True, False, False, "failure", [], "まだ"),                                    # 休みの日の朝は、次の寄付までまだ作れる
])
def test_when_to_tell(now, is_open, today_open, there, result, others, want):
    day = MON if now < "2026-12-31" else date(2026, 12, 30)
    assert m.decide(at(now), day, is_open, today_open, there, result, others) == want


def test_the_two_clocks_match_the_list_maker():
    """晩の数え方と、作るのをやめる時刻は、一覧を作る側と同じ。"""
    sys.path.insert(0, str(ROOT / "research"))
    import fast_book as F
    import pandas as pd
    for s in ("2026-12-28T15:29", "2026-12-28T15:30", "2026-12-29T00:10", "2026-12-29T07:00"):
        assert m.night_of(at(s)) == F.B.night_of(pd.Timestamp(s)).date()
    assert pd.Timedelta(hours=m.LATE.hour, minutes=m.LATE.minute) == F.LATE["v2"]


def test_words_say_what_to_do():
    title, text = m.words("まだ", MON, m.WHY[0][1], "https://example.com/1")
    assert title == "🦉 12/28（月）の晩の一覧が、まだできていません"
    assert "いまは注文しないでください" in text and "朝7:00 まで" in text and "そのまま持ちます" in text
    title, text = m.words("なし", MON, "", "https://example.com/1")
    assert "できませんでした" in title and "今日は注文しないでください" in text


def test_reason_reads_the_step_names_of_the_workflow():
    """失敗した所の名前から、わけを言う。名前は fast-book.yml のものなので、変えたらここで分かる。"""
    steps = [s.get("name") or "Run " + s.get("uses", s.get("run", "")) for s in _yml()["jobs"]["book"]["steps"]]
    for key, why in m.WHY:
        name = next(s for s in steps if key in s)
        jobs = [{"name": "miss", "steps": []}, {"name": "book", "steps": [{"name": "Set up job", "conclusion": "success"}, {"name": name, "conclusion": "failure"}]}]
        assert m.reason(jobs) == why
    assert m.reason([{"name": "book", "steps": [{"name": "Run pip install", "conclusion": "failure"}]}]) == "作る作業が途中で止まりました"
    assert m.reason([]) == "作る作業が途中で止まりました"


def _yml():
    return yaml.safe_load((ROOT / ".github/workflows/fast-book.yml").read_text(encoding="utf-8"))


def test_workflow_always_checks_and_never_writes():
    jobs = _yml()["jobs"]
    j = jobs["miss"]
    assert j["needs"] == "book" and "always()" in j["if"] and j["permissions"] == {"actions": "read", "contents": "read"}
    assert not any("setup-python" in str(s) or "pip" in str(s) for s in j["steps"])
    for name in ("book", "next"):                      # 試し送りの回は、一覧の仕事を動かさない
        assert "test_notice != 'true'" in jobs[name]["if"]
    assert "always()" not in jobs["next"]["if"]


def test_script_needs_only_the_standard_library():
    names = {a.name.split(".")[0] for n in ast.walk(ast.parse(SRC.read_text(encoding="utf-8"))) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(ast.parse(SRC.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom)}
    assert names <= set(sys.stdlib_module_names)


@pytest.fixture
def web(monkeypatch):
    """GitHub と Discord の代わり。sent に送った中身が貯まる。"""
    class Web:
        sent, runs, jobs, listed, refuse = [], [], [], False, False

        def __call__(self, req, timeout=None):
            u = req.full_url
            if "api.github.com" not in u:
                if self.refuse:
                    raise urllib.error.HTTPError(u, 404, "Not Found " + u, {}, None)
                self.sent.append((u, dict(req.headers), req.data))
                return io.BytesIO(b"")
            if "/contents/" in u:
                if not self.listed:
                    raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
                return io.BytesIO(b"{}")
            return io.BytesIO(json.dumps({"jobs": self.jobs} if "/jobs" in u else {"workflow_runs": self.runs}).encode())
    w = Web()
    w.sent = []
    monkeypatch.setattr(m.urllib.request, "urlopen", w)
    for k, v in {"GITHUB_REPOSITORY": "o/r", "GITHUB_TOKEN": "t", "GITHUB_RUN_ID": "100", "DISCORD_WEBHOOK_URL": "https://discord.example/SECRET", "NTFY_TOPIC": "TOPIC"}.items():
        monkeypatch.setenv(k, v)
    return w


NIGHT = ["--result", "failure", "--day", "2026-12-28", "--open", "yes", "--today-open", "yes", "--now", "2026-12-28T21:49"]


def test_sends_once_with_the_reason(web, capsys):
    web.jobs = [{"name": "book", "steps": [{"name": "一覧を作る（…）", "conclusion": "failure"}]}]
    assert m.main(NIGHT) == 0
    (u, h, body), (u2, h2, body2) = web.sent
    c = json.loads(body)["content"]
    assert u == "https://discord.example/SECRET" and "まだできていません" in c and "株価がまだそろっていないか" in c and "/runs/100" in c and len(c) < 2000
    assert u2 == "https://ntfy.sh/TOPIC" and "**" not in body2.decode() and h2["Title"].encode("latin-1").decode().startswith("🦉")
    web.sent.clear()
    web.runs = [{"id": 99, "created_at": "2026-12-28T12:40:00Z", "conclusion": "failure"}, {"id": 101, "created_at": "2026-12-28T12:50:00Z", "conclusion": "failure"}]
    assert m.main(NIGHT) == 0 and not web.sent           # 前の回がもう知らせた
    web.runs = web.runs[1:]
    assert m.main(NIGHT) == 0 and len(web.sent) == 2     # 後から始まった回は数えない
    assert "SECRET" not in capsys.readouterr().out


def test_quiet_when_the_list_is_there_or_closed(web):
    web.listed = True
    assert m.main(NIGHT) == 0 and not web.sent
    web.listed = False
    assert m.main([x if x != "yes" else "no" for x in NIGHT]) == 0 and not web.sent
    assert m.main(["--result", "failure", "--now", "2026-12-26T21:49"]) == 0 and not web.sent     # 暦の答えが無くても、土曜は送らない


def test_secrets_stay_out_of_the_log(web, capsys):
    web.refuse = True
    assert m.main(NIGHT) == 1                              # 送れなかったことは、赤い印で残す
    out = capsys.readouterr().out
    assert "HTTP 404" in out and "SECRET" not in out and "TOPIC" not in out


def test_trial_is_marked(web, capsys):
    web.listed = True
    assert m.main(["--test", "--now", "2026-12-27T12:00"]) == 0
    c = json.loads(web.sent[0][2])["content"]
    assert "試しの知らせ" in c and "まだできていません" in c
    assert "一覧があるか = True" in capsys.readouterr().out      # 本物の GitHub を読めるかも、試しの回で分かる
