"""研究用の実行の時間帯の確認（ユーザーの決定 2026-12-09 昼、§130）。研究用のジョブの最初に動かし、だめなら失敗で止める（後のステップは動かない）。

止める条件（どれか1つ）:
1. 今が本番の時間帯（平日 15:40〜22:30 JST、平日 8:00〜8:45 JST）の中。
2. 今から --minutes 分（そのジョブの timeout-minutes）以内に本番の時間帯が始まる（終わりが本番にかかる見込み）。
3. 本番（daily-screening）の実行が待ち・実行中。
4. 研究用のジョブが、このジョブを除いて既に --max-research 本（既定 10）以上動いている（本番用の枠を残す。無料の枠は同時 20 本）。
3・4 は GitHub の API を読むので、ワークフローに permissions: actions: read が要る。読めないときは止める側に倒す。

  python3 .github/scripts/research_gate.py --minutes 90 [--max-research 10] [--now 2026-12-09T15:00]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
WINDOWS = [(time(8, 0), time(8, 45)), (time(15, 40), time(22, 30))]  # 平日の本番の時間帯
PRODUCTION = {"daily-screening"}
NOT_RESEARCH = {"daily-screening", "upkeep", "tests", "backup-drill", "us-monthly"}


def windows_between(start: datetime, end: datetime):
    """start〜end（JST）と重なる本番の時間帯を返す。"""
    out = []
    d = start.date()
    while d <= end.date():
        if d.weekday() < 5:
            for a, b in WINDOWS:
                ws, we = datetime.combine(d, a, JST), datetime.combine(d, b, JST)
                if ws < end and start < we:
                    out.append((ws, we))
        d += timedelta(days=1)
    return out


def time_ok(now: datetime, minutes: int) -> tuple[bool, str]:
    hit = windows_between(now, now + timedelta(minutes=minutes))
    if not hit:
        return True, ""
    ws, we = hit[0]
    if ws <= now:
        return False, f"{now:%m-%d %H:%M} JST は本番の時間帯（{ws:%H:%M}〜{we:%H:%M}）の中です"
    return False, (f"{now:%m-%d %H:%M} JST から {minutes} 分（このジョブの上限）のうちに本番の時間帯（{ws:%m-%d %H:%M}〜）が"
                   f"始まるので始めません")


def _api(path: str):
    req = urllib.request.Request(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
                                 headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                                          "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def runs_ok(max_research: int) -> tuple[bool, str]:
    me = os.environ.get("GITHUB_RUN_ID")
    busy, research_jobs = [], 0
    for st in ("queued", "in_progress", "waiting", "pending", "requested"):
        for r in _api(f"actions/runs?status={st}&per_page=100").get("workflow_runs", []):
            if r["name"] in PRODUCTION:
                busy.append(f"{r['name']} {r['id']}（{st}）")
            elif r["name"] not in NOT_RESEARCH and st == "in_progress":
                jobs = _api(f"actions/runs/{r['id']}/jobs?per_page=100").get("jobs", [])
                research_jobs += sum(1 for j in jobs if j["status"] == "in_progress"
                                     and not (str(r["id"]) == me and j.get("runner_name") == os.environ.get("RUNNER_NAME")))
    if busy:
        return False, "本番の実行が待ち・実行中です: " + "、".join(busy)
    if research_jobs >= max_research:
        return False, f"研究用のジョブが既に {research_jobs} 本動いています（上限 {max_research} 本、本番用の枠を残すため）"
    return True, f"研究用のジョブ {research_jobs} 本"


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--minutes", type=int, required=True)
    a.add_argument("--max-research", type=int, default=10)
    a.add_argument("--now")
    a.add_argument("--no-api", action="store_true")
    o = a.parse_args(argv)
    now = datetime.fromisoformat(o.now).replace(tzinfo=JST) if o.now else datetime.now(JST)
    ok, why = time_ok(now, o.minutes)
    if ok and not o.no_api:
        try:
            ok, why = runs_ok(o.max_research)
        except Exception as e:  # 読めないときは止める側
            ok, why = False, f"実行の一覧を読めませんでした（{e}）"
    print(("OK: " if ok else "止めます: ") + (why or f"{now:%m-%d %H:%M} JST、上限 {o.minutes} 分は本番の時間帯にかかりません"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
