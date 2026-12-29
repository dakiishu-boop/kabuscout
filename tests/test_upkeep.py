"""自己保守（upkeep、ジャーナル §105）のテスト。ネットにつながらない（PyPI・GitHub・取得元はすべて作り物）。"""
import json
import re
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests

from kabuscout import tdnet, upkeep as u

NOW = pd.Timestamp("2026-12-02")
REQ = """# コメント
yfinance==1.2.0
pandas==2.3.3
numpy==2.0.2
requests
xlrd>=2.0.1  # 注記
"""


def _rel(day, rp=None):
    return dict(uploaded=pd.Timestamp(day), requires_python=rp)


OK = lambda req, py: (True, "")
FAKE_PYPI = {
    "yfinance": dict(name="yfinance", latest="1.9.0", releases={
        "1.2.0": _rel("2026-01-01"), "1.8.0": _rel("2026-11-03"), "1.9.0": _rel("2026-11-30"), "2.0.0b1": _rel("2026-11-01")}),
    "pandas": dict(name="pandas", latest="3.1.2", releases={
        "2.3.3": _rel("2025-09-01", ">=3.9"), "3.1.2": _rel("2026-11-01", ">=3.11")}),
    "numpy": dict(name="numpy", latest="2.5.5", releases={
        "2.0.2": _rel("2024-08-26", ">=3.9"), "2.1.0": _rel("2024-09-01", ">=3.10"), "2.5.5": _rel("2026-11-15", ">=3.12")}),
}


def test_parse_and_apply_requirements_keep_other_lines():
    rows = u.parse_requirements(REQ)
    assert [(r["name"], r["op"], r["version"]) for r in rows] == [
        ("yfinance", "==", "1.2.0"), ("pandas", "==", "2.3.3"), ("numpy", "==", "2.0.2"), ("requests", "", ""), ("xlrd", ">=", "2.0.1")]
    new = u.apply_candidates(REQ, [dict(name="yfinance", line=1, frm="1.2.0", to="1.8.0")])
    assert new == REQ.replace("yfinance==1.2.0", "yfinance==1.8.0")


def test_deps_proposes_only_fetch_libraries_old_enough_for_both_pythons():
    d = u.deps_check(REQ, ["3.11"], "3.9", fetch=lambda n: FAKE_PYPI[n], now=NOW, resolve=OK)
    # yfinance: 1.9.0 は出て2日なので待つ。試験版（2.0.0b1）は選ばない
    assert d["candidates"] == [dict(name="yfinance", line=1, frm="1.2.0", to="1.8.0", cloud_only=False)]
    text = "\n".join(d["notices"])
    assert "yfinance の最新 1.9.0 は出てから7日たっていない" in text
    assert "pandas の最新 3.1.2 は手元の Mac の Python 3.9 では入らない" in text
    assert "numpy の最新 2.5.5 はクラウドの Python 3.11 でも入らない" in text
    assert all(c["name"] != "numpy" for c in d["candidates"])   # 数値計算系は自動では上げない


def test_deps_checks_that_dependencies_install_on_the_macs_python():
    """2026-12-02: yfinance 1.3.0 以降は curl_cffi>=0.14（Python 3.10 以上）が要り、Mac の 3.9 に入らない。yfinance 自身は対応する Python を書いていない。"""
    tried = []

    def resolve(req, py):
        tried.append((re.search(r"yfinance==(\S+)", req).group(1), py))
        return (py != "3.9", "curl_cffi>=0.17 (from yfinance)")
    d = u.deps_check(REQ, ["3.11"], "3.9", fetch=lambda n: FAKE_PYPI[n], now=NOW, resolve=resolve)
    assert d["candidates"] == [] and tried[0] == ("1.8.0", "3.9")          # 厳しい手元から先に試す（1.9.0 は出て7日たっていない）
    assert any("依存まで含めると手元の Mac の Python 3.9 では入らない: curl_cffi>=0.17" in x for x in d["notices"])
    # 取得が壊れたとき（repair）だけ: クラウドで入る版を「手元には入らない」印つきで候補にする
    d = u.deps_check(REQ, ["3.11"], "3.9", repair=True, fetch=lambda n: FAKE_PYPI[n], now=NOW, resolve=resolve)
    assert d["candidates"] == [dict(name="yfinance", line=1, frm="1.2.0", to="1.9.0", cloud_only=True)]
    # yfinance が「3.10 以上」と表示するようになっても、取得が壊れたときはクラウドで入る版を出せる
    pypi = {"yfinance": dict(name="yfinance", latest="1.9.0", releases={
        "1.2.0": _rel("2026-01-01"), "1.8.0": _rel("2026-11-03", ">=3.10"), "1.9.0": _rel("2026-11-20", ">=3.10")})}
    d = u.deps_check("yfinance==1.2.0\n", ["3.11"], "3.9", repair=True, fetch=lambda n: pypi[n], now=NOW, resolve=OK)
    assert d["candidates"] == [dict(name="yfinance", line=0, frm="1.2.0", to="1.9.0", cloud_only=True)]
    assert u.deps_check("yfinance==1.2.0\n", ["3.11"], "3.9", fetch=lambda n: pypi[n], now=NOW, resolve=OK)["candidates"] == []
    # 新しい版がだめでも、入る版があればそれを候補にする
    d = u.deps_check(REQ, ["3.11"], "3.9", repair=True, fetch=lambda n: FAKE_PYPI[n], now=NOW,
                     resolve=lambda req, py: ("yfinance==1.8.0" in req, "x"))
    assert d["candidates"][0]["to"] == "1.8.0"


def test_deps_repair_mode_takes_the_newest_release_at_once():
    d = u.deps_check(REQ, ["3.11"], "3.9", repair=True, fetch=lambda n: FAKE_PYPI[n], now=NOW, resolve=OK)
    assert d["candidates"][0]["to"] == "1.9.0"


def test_numeric_library_update_is_only_a_notice():
    req = "numpy==2.0.2\n"
    pypi = {"numpy": dict(name="numpy", latest="2.0.3", releases={"2.0.2": _rel("2024-01-01"), "2.0.3": _rel("2026-01-01", ">=3.9")})}
    d = u.deps_check(req, ["3.11"], "3.9", fetch=lambda n: pypi[n], now=NOW, resolve=OK)
    assert d["candidates"] == [] and "numpy 2.0.2 → 2.0.3（数値・モデルに関わる" in d["notices"][0]
    assert u.deps_item(d)["status"] == "info"


def test_compare_closes():
    a = {"2026-12-01": {"7203": 3443.0, "6758": 4329.0}}
    assert u.compare_closes(a, a)[0]
    assert not u.compare_closes(a, {"2026-12-01": {"7203": 3443.0 * 1.01, "6758": 4329.0}})[0]
    assert not u.compare_closes(a, {})[0]


def _canary(**ok):
    return dict(probes=[dict(name=n, ok=v, detail="") for n, v in ok.items()])


def test_canary_regressions_ignore_sources_already_down():
    base = _canary(**{"JPX 銘柄一覧": False, "Yahoo 株価": True, "TDnet 適時開示": True})
    assert u.canary_regressions(base, _canary(**{"JPX 銘柄一覧": False, "Yahoo 株価": True, "TDnet 適時開示": True})) == []
    assert u.canary_regressions(base, _canary(**{"JPX 銘柄一覧": False, "Yahoo 株価": True, "TDnet 適時開示": False}))
    # Yahoo は今の版で取れなくても、新しい版では取れることを求める（修復の目的）
    broken = _canary(**{"Yahoo 株価": False})
    assert u.canary_regressions(broken, _canary(**{"Yahoo 株価": False}))
    assert u.canary_regressions(broken, _canary(**{"Yahoo 株価": True})) == []
    assert u.canary_regressions(base, None)


@pytest.mark.parametrize("steps, tail, kind, repair", [
    (["research: Research"], "yfinance: possibly delisted\n##[error]The job has exceeded the maximum execution time of 350 minutes.", "timeout", False),
    (["screen: Back up irreplaceable data"], "fatal: something", "backup", False),
    (["screen: Run actions/cache/restore@v4"], "", "cache", False),
    (["screen: Run screening"], "yfinance.exceptions.YFRateLimitError: Too Many Requests", "yahoo", True),
    (["screen: Run screening"], "requests.exceptions.ConnectionError: Max retries exceeded with url: /markets/", "network", False),
    (["screen: Run screening"], "RuntimeError: JPXの銘柄一覧ファイルが見つかりません", "source", False),
    (["screen: Run screening"], "Traceback (most recent call last):\n  KeyError: 'x'", "code", False),
    (["screen: Run screening"], "something odd", "unknown", False),
    # §159: lock から入れるときのハッシュの不一致・固定の漏れは、新しい版を試さない（インストールの失敗より先に見る）
    (["screen: Run pip install --require-hashes -r requirements.lock"],
     "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE. If you have updated the package versions, please update the hashes.\n"
     "    idna==3.22 from https://files.pythonhosted.org/x/idna-3.22-py3-none-any.whl:\n        Expected sha256 00\n             Got        31", "hash", False),
    (["screen: Run pip install --require-hashes -r requirements.lock"],
     "ERROR: In --require-hashes mode, all requirements must have their versions pinned with ==. These do not:\n    charset_normalizer<4,>=2", "lock", False),
    (["screen: Run pip install --require-hashes -r requirements.lock"],
     "ERROR: No matching distribution found for numpy==2.0.2", "install", True),
])
def test_classify_failure(steps, tail, kind, repair):
    c = u.classify_failure(steps, tail)
    assert c["kind"] == kind and c["repair"] == repair


def test_classification_uses_only_the_failing_step():
    """2026-11-26 の autotrade-lab: 前の手順のキャッシュの出力で「キャッシュが無い」と誤分類していた。本当はプログラムのエラー。"""
    log = "\n".join(["##[group]Run actions/cache/restore@v4", "Cache not found for input keys: kabuscout-data-none",
                     "Cache restored from key: kabuscout-data-1", "##[group]Run python -m autotrade.lab", "Traceback (most recent call last):",
                     "AttributeError: 'str' object has no attribute 'read_text'", "##[error]Process completed with exit code 1.",
                     "##[group]Run post", "Cleaning up"])
    ex = u.error_excerpt(log)
    assert ex.startswith("##[group]Run python -m autotrade.lab") and "Cleaning up" not in ex
    assert u.classify_failure(["lab: Lab"], ex)["kind"] == "code"


def test_error_excerpt_keeps_the_lines_before_the_error():
    log = "\n".join([f"2026-12-01T06:53:00.0000000Z line {i}" for i in range(200)] + ["2026-12-01T06:53:00.0000000Z ##[error]boom"]
                    + [f"post {i}" for i in range(100)])
    ex = u.error_excerpt(log, 5)
    assert ex.splitlines()[:5] == [f"line {i}" for i in range(195, 200)] and "##[error]boom" in ex and "post 50" not in ex


def _bt(edge_last):
    """週ごとの資産。AI はランダムより毎週 0.3% 良く、最後の104週だけ edge_last に変える。"""
    dates = pd.date_range("2008-01-04", periods=900, freq="W-FRI")
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.02, len(dates))
    edge = np.full(len(dates), 0.003) + rng.normal(0, 0.004, len(dates))
    edge[-104:] = edge_last
    ai = 1e6 * np.exp(np.cumsum(r + edge))
    rnd = 1e6 * np.exp(np.cumsum(r))
    to = lambda x: [[d.strftime("%Y-%m-%d"), float(v)] for d, v in zip(dates, x)]
    return dict(start="2008-01-04", end=dates[-1].strftime("%Y-%m-%d"), curve=dict(ai=to(ai), random=to(rnd), index=to(rnd)))


def test_edge_report_follows_the_preregistered_rule():
    assert u.edge_report(_bt(0.003))["status"] == "ok"
    bad = u.edge_report(_bt(-0.004))
    assert bad["status"] == "alert" and all(w["percentile"] < 0.025 for w in bad["windows"])
    assert u.edge_report(None)["status"] == "info"


def test_should_notify_rules():
    items = [u.item("canary", "a", "alert", ""), u.item("runtime", "b", "caution", ""), u.item("edge", "c", "caution", ""),
             u.item("deps", "d", "caution", "", new_proposal=False)]
    keys = lambda prev, streak=1: [i["key"] for i in u.should_notify(items, prev, streak)]
    assert keys({}) == ["canary", "runtime"]                                     # 🟡 の AI の効きは1回では知らせない
    assert keys({"statuses": {"runtime": "caution"}, "edge_streak": 3}, 4) == ["canary", "edge"]   # 4週続いたら知らせる
    assert keys({"statuses": {"runtime": "caution"}, "edge_streak": 4}, 5) == ["canary"]           # その後は毎週は知らせない
    items[3]["new_proposal"] = True
    assert "deps" in keys({"statuses": {"deps": "caution"}})


def test_edge_streak_counts_weeks_not_runs():
    e = lambda st, end: u.item("edge", "c", st, "", end=end)
    assert u.edge_streak({}, e("caution", "2026-11-27")) == 1
    assert u.edge_streak({"edge_streak": 1, "edge_end": "2026-11-27"}, e("caution", "2026-11-27")) == 1   # 同じ週の手動の実行
    assert u.edge_streak({"edge_streak": 1, "edge_end": "2026-11-27"}, e("caution", "2026-12-04")) == 2
    assert u.edge_streak({"edge_streak": 3, "edge_end": "2026-12-11"}, e("ok", "2026-12-18")) == 0


def test_state_roundtrip():
    body = u.with_state("# report", {"edge_streak": 2, "statuses": {"edge": "caution"}})
    assert u.read_state({"body": body}) == {"edge_streak": 2, "statuses": {"edge": "caution"}}
    assert u.read_state(None) == {} and u.read_state({"body": "no state"}) == {}


def test_runtime_and_keepalive():
    eol = lambda v: ({"3.9": date(2025, 10, 31), "3.11": date(2027, 10, 31), "3.12": date(2028, 10, 31)}[v], "test")
    assert u.runtime_item(["3.12"], "3.12", today=date(2026, 12, 2), eol=eol)["status"] == "ok"
    r = u.runtime_item(["3.11"], "3.9", today=date(2026, 12, 2), eol=eol)
    assert r["status"] == "caution" and len(r["details"]) == 2
    assert u.runtime_item(["3.9"], "3.9", today=date(2026, 12, 2), eol=eol)["status"] == "alert"   # クラウドが期限切れ
    assert [u.keepalive_item(d)["status"] for d in (10, 46, 56, None)] == ["ok", "caution", "alert", "error"]


def test_workflow_uses_and_pythons(tmp_path):
    w = tmp_path / ".github" / "workflows"
    w.mkdir(parents=True)
    (w / "a.yml").write_text("steps:\n  - uses: actions/checkout@v4\n  - uses: actions/cache/restore@v4\n"
                             "  - uses: actions/setup-python@v5\n    with:\n      python-version: \"3.11\"\n")
    (w / "b.yml").write_text("  - uses: actions/checkout@v5\n")
    uses = u.workflow_uses(tmp_path)
    assert uses["actions/checkout"]["major"] == 4 and uses["actions/cache"]["major"] == 4 and set(uses) == {"actions/checkout", "actions/cache", "actions/setup-python"}
    assert u.workflow_pythons(tmp_path) == ["3.11"]


def test_tdnet_items_unwraps_both_shapes():
    js = {"items": [{"Tdnet": {"title": "a", "pubdate": "2026-12-01 15:00:00", "company_code": "72030"}},
                    {"title": "b", "pubdate": "2026-12-01 15:30:00", "company_code": "67580"}]}
    assert [t["title"] for t in tdnet.items(js)] == ["a", "b"]
    assert tdnet.items({}) == []


class FakeGH(u.GitHub):
    def __init__(self, responses, texts=None, dry_run=True):
        super().__init__(repo="o/r", token="", dry_run=dry_run)
        self.responses, self.texts = responses, texts or {}

    def get(self, path, **params):
        if path not in self.responses:
            raise requests.HTTPError("404")
        return self.responses[path]

    def text(self, path):
        return self.texts[path]


def test_triage_reads_failed_steps_and_logs(cfg, monkeypatch):
    gh = FakeGH({
        "repos/o/r/actions/runs/7": dict(name="daily-screening", html_url="https://x/7", event="schedule", head_branch="main",
                                         run_attempt=1, created_at="2026-12-01T06:53:00Z", conclusion="failure"),
        "repos/o/r/actions/runs/7/jobs": dict(jobs=[
            dict(id=1, name="check", conclusion="success", steps=[]),
            dict(id=2, name="screen", conclusion="failure", steps=[dict(name="Run screening", conclusion="failure"), dict(name="x", conclusion="skipped")])]),
        "repos/o/r/issues": [],
    }, texts={"repos/o/r/actions/jobs/2/logs": "2026-12-01T06:53:00.0Z requests.exceptions.ReadTimeout: HTTPSConnectionPool\n##[error]Process completed with exit code 1."})
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    sent = []
    monkeypatch.setattr(u, "_notify", lambda c, t, x, d: sent.append((t, x)))
    res = u.triage_cmd(cfg, 7, dry_run=True)
    t = res["triage"]
    assert t["kind"] == "network" and t["failed_steps"] == ["screen: Run screening"]
    assert gh.writes[0]["method"] == "POST" and gh.writes[0]["body"]["title"] == u.FAILURE_TITLE
    assert "ReadTimeout" in gh.writes[0]["body"]["body"] and sent and "daily-screening" in sent[0][0]


def test_triage_reports_before_repair_and_survives_a_failing_repair(cfg, monkeypatch):
    gh = FakeGH({
        "repos/o/r/actions/runs/8": dict(name="daily-screening", html_url="https://x/8", conclusion="failure", created_at="t"),
        "repos/o/r/actions/runs/8/jobs": dict(jobs=[dict(id=3, name="screen", conclusion="failure", steps=[dict(name="Run screening", conclusion="failure")])]),
        # 他人が同じ題名で作った Issue は使わない
        "repos/o/r/issues": [dict(number=1, title=u.FAILURE_TITLE, user=dict(login="stranger"), html_url="https://x/i/1")],
    }, texts={"repos/o/r/actions/jobs/3/logs": "##[group]Run python -m kabuscout daily\nyfinance.exceptions.YFRateLimitError: Too Many Requests\n##[error]exit 1"})
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    order = []
    monkeypatch.setattr(u, "_notify", lambda c, t, x, d: order.append("notify"))
    def boom(c):
        order.append("repair")
        raise RuntimeError("network down")
    monkeypatch.setattr(u, "canary", boom)
    res = u.triage_cmd(cfg, 8, dry_run=True)
    assert res["triage"]["kind"] == "yahoo" and order == ["notify", "repair"]
    assert gh.writes[0]["path"] == "repos/o/r/issues" and gh.writes[0]["body"]["title"] == u.FAILURE_TITLE   # 新しく作る
    assert "途中で失敗した" in gh.writes[-1]["body"]["body"]


def test_cancelled_runs_count_only_when_they_hit_the_time_limit(cfg, monkeypatch):
    def gh_for(log):
        return FakeGH({"repos/o/r/actions/runs/9": dict(name="weekly-research", html_url="u", conclusion="cancelled", created_at="t"),
                       "repos/o/r/actions/runs/9/jobs": dict(jobs=[dict(id=4, name="research", conclusion="cancelled",
                                                                        steps=[dict(name="Research", conclusion="cancelled")])]),
                       "repos/o/r/issues": []}, texts={"repos/o/r/actions/jobs/4/logs": log})
    monkeypatch.setattr(u, "_notify", lambda *a: None)
    gh = gh_for("##[error]The operation was canceled.")
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    assert u.triage_cmd(cfg, 9, dry_run=True)["triage"]["kind"] == "none" and gh.writes == []
    gh = gh_for("##[error]The job running on runner X has exceeded the maximum execution time of 350 minutes.")
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    assert u.triage_cmd(cfg, 9, dry_run=True)["triage"]["kind"] == "timeout" and gh.writes


def test_weekly_survives_a_crashing_check(cfg, monkeypatch):
    gh = FakeGH({"repos/o/r/issues": []})
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    monkeypatch.setattr(u, "canary", lambda c: 1 / 0)
    monkeypatch.setattr(u, "run_deps", lambda *a, **k: (u.item("deps", "ライブラリ", "ok", "最新"), None))
    monkeypatch.setattr(u, "actions_item", lambda g: u.item("actions", "部品", "ok", ""))
    monkeypatch.setattr(u, "python_eol", lambda v: (date(2099, 1, 1), "test"))
    monkeypatch.setattr(u, "_notify", lambda *a: None)
    res = u.weekly(cfg, dry_run=True, verify=False)
    assert res["items"][0]["key"] == "canary" and res["items"][0]["status"] == "error" and len(res["items"]) == 6
    assert gh.writes and gh.writes[0]["body"]["title"] == u.REPORT_TITLE


def test_weekly_writes_one_report_issue_with_state(cfg, monkeypatch):
    gh = FakeGH({"repos/o/r/issues": []})
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    monkeypatch.setattr(u, "canary", lambda c: dict(ok=True, yahoo_ok=True, probes=[dict(name="Yahoo 株価", ok=True, detail="", seconds=1)]))
    monkeypatch.setattr(u, "run_deps", lambda *a, **k: (u.item("deps", "ライブラリ", "ok", "最新"), None))
    monkeypatch.setattr(u, "actions_item", lambda g: u.item("actions", "部品", "ok", ""))
    monkeypatch.setattr(u, "python_eol", lambda v: (date(2099, 1, 1), "test"))
    (cfg["data"]["db_path"].parent / "backtest.json").write_text(json.dumps(_bt(-0.004)))
    sent = []
    monkeypatch.setattr(u, "_notify", lambda c, t, x, d: sent.append(x))
    res = u.weekly(cfg, dry_run=True, verify=False)
    w = gh.writes[0]
    assert w["method"] == "POST" and w["body"]["title"] == u.REPORT_TITLE
    st = u.read_state({"body": w["body"]["body"]})
    assert st["statuses"]["edge"] == "alert" and st["edge_streak"] == 1
    assert "edge" in res["notified"] and sent and "AI の効き" in sent[0]


def test_propose_update_pushes_a_branch_and_returns(tmp_path):
    def git(*a, cwd=tmp_path / "work"):
        return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "origin.git")], check=True)
    (tmp_path / "work").mkdir()
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "work" / "requirements.txt").write_text(REQ)
    (tmp_path / "work" / "requirements.lock").write_text("yfinance==1.2.0 \\\n    --hash=sha256:aa\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    git("remote", "add", "origin", str(tmp_path / "origin.git"))
    head = git("rev-parse", "HEAD")

    class NoPR(FakeGH):
        def write(self, method, path, body):
            r = requests.Response()
            r.status_code = 403
            raise requests.HTTPError("403", response=r)

    gh = NoPR({}, dry_run=False)
    cands = [dict(name="yfinance", line=1, frm="1.2.0", to="1.8.0")]
    new_lock = "yfinance==1.8.0 \\\n    --hash=sha256:bb\n"
    v = dict(ok=True, steps=[dict(name="自動テスト（pytest）", ok=True, tail="")],
             lock=dict(text=new_lock, loose=False, changes=["yfinance 1.2.0 → 1.8.0"]))
    with pytest.raises(RuntimeError, match="lock が無い"):   # §159: lock の無い提案は本番に効かないので作らない
        u.propose_update(gh, tmp_path / "work", u.apply_candidates(REQ, cands), cands, {**v, "lock": None}, "一致")
    out = u.propose_update(gh, tmp_path / "work", u.apply_candidates(REQ, cands), cands, v, "一致")
    assert out["created"] and out["url"] is None and "Allow GitHub Actions to create" in out["note"]
    assert git("rev-parse", "HEAD") == head and "yfinance==1.2.0" in (tmp_path / "work" / "requirements.txt").read_text()
    shown = subprocess.run(["git", "--git-dir", str(tmp_path / "origin.git"), "show", "upkeep/deps-yfinance-1.8.0:requirements.txt"],
                           check=True, capture_output=True, text=True).stdout
    assert "yfinance==1.8.0" in shown
    shown_lock = subprocess.run(["git", "--git-dir", str(tmp_path / "origin.git"), "show", "upkeep/deps-yfinance-1.8.0:requirements.lock"],
                                check=True, capture_output=True, text=True).stdout
    assert shown_lock == new_lock and "sha256:aa" in (tmp_path / "work" / "requirements.lock").read_text()
    again = u.propose_update(gh, tmp_path / "work", u.apply_candidates(REQ, cands), cands, v, "一致")
    assert again["note"].startswith("同じ提案のブランチがもうある")


def test_triage_repair_with_hash_drift_notifies_and_makes_no_pr(cfg, monkeypatch):
    """§159 の直し: 修復で lock を作り直すとき、同じ版でハッシュが違えば PR を作らず、🚨 の通知を別に出す。"""
    gh = FakeGH({
        "repos/o/r/actions/runs/8": dict(name="daily-screening", html_url="https://x/8", conclusion="failure", created_at="t"),
        "repos/o/r/actions/runs/8/jobs": dict(jobs=[dict(id=3, name="screen", conclusion="failure", steps=[dict(name="Run screening", conclusion="failure")])]),
        "repos/o/r/issues": [],
    }, texts={"repos/o/r/actions/jobs/3/logs": "##[group]Run python -m kabuscout daily\nyfinance.exceptions.YFRateLimitError: Too Many Requests\n##[error]exit 1"})
    monkeypatch.setattr(u, "GitHub", lambda dry_run=False: gh)
    sent = []
    monkeypatch.setattr(u, "_notify", lambda c, t, x, d: sent.append((t, x)))
    monkeypatch.setattr(u, "canary", lambda c: dict(ok=False, yahoo_ok=False, probes=[]))
    monkeypatch.setattr(u, "canary_item", lambda c: dict(summary="Yahoo から取れない"))
    drift_item = dict(key="deps", status="alert", summary="🚨 ハッシュが今の lock と違う（版は同じ）: protobuf 7.37.0", action="人が確かめる",
                      details=["ハッシュの違い: protobuf"], hash_drift=[dict(name="protobuf")])
    monkeypatch.setattr(u, "run_deps", lambda *a, **k: (drift_item, None))
    res = u.triage_cmd(cfg, 8, dry_run=True)
    assert res["proposal"] is None and not any(w["method"] == "PR" for w in gh.writes)
    assert any(t.startswith("🚨 KabuScout: ハッシュが今の lock と違う") and "protobuf 7.37.0" in x for t, x in sent)
