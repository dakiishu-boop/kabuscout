"""フクロウの一覧ができなかった晩に、Discord（と、設定してあれば ntfy）へ知らせる（fast-book.yml の最後の仕事）。

一覧がもうある晩・休みの晩は、何も送らない。送るのは1つの晩に多くて2回:
- まだ: 作る回が失敗したとき（その晩の最初の1回だけ）。後の回でできたら、いつもの「できました」が届く。
- なし: 取引のある日の朝6:00 を過ぎても無いとき（もう作らないので、今日は注文しない）。
部品の取り付けで止まった晩にも送れるように、Python に初めから入っているものだけで動かす。Webhook の住所と ntfy のトピックはログに出さない。

  python3 .github/scripts/fast_book_miss.py --result failure --day 2026-12-28 --open yes [--test] [--now 2026-12-28T21:47]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
CLOSE, LATE = time(15, 30), time(6, 0)      # 場が閉まる時刻より前は前の日の晩（slow_book.night_of と同じ）。6:00 からは作らない（fast_book.LATE と同じ）
BAD = {"failure", "cancelled", "timed_out", "startup_failure"}
WHY = (("時間帯の確認", "夕方のデータ集めがまだ終わっていないか、ほかの計算と重なりました"),
       ("cache", "貯めてあるデータを読めませんでした"),
       ("一覧を作る", "今日の株価がまだそろっていないか、計算が途中で止まりました"),
       ("ブランチに残す", "できた一覧を保存できませんでした"))


def night_of(t: datetime) -> date:
    return (t - timedelta(hours=CLOSE.hour, minutes=CLOSE.minute)).date()


def maybe_open(d: date) -> bool:
    """取引のある日か（一覧の仕事が暦を見る前に止まったときの代わり。祝日は分からないので、ありとみなす）。"""
    return d.weekday() < 5 and (d.month, d.day) not in {(12, 31), (1, 1), (1, 2), (1, 3)}


def say(d: date) -> str:
    return f"{d.month}/{d.day}（{'月火水木金土日'[d.weekday()]}）"


def decide(now: datetime, day: date, is_open: bool, today_open: bool, there: bool | None, result: str, others: list[dict]) -> str | None:
    """送るもの: "まだ" / "なし" / None（送らない）。others は、同じワークフローのほかの回（この回より前のもの）。"""
    if not is_open or there or (there is None and result not in BAD):
        return None
    same = [(datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")).astimezone(JST), r.get("conclusion")) for r in others]
    same = [(t, c) for t, c in same if night_of(t) == day]
    if now.date() > day and today_open and LATE <= now.time() < CLOSE:
        return None if any(t.date() == now.date() and t.time() >= LATE for t, _ in same) else "なし"
    return "まだ" if result in BAD and not any(c in BAD for _, c in same) else None


def words(kind: str, day: date, why: str, url: str) -> tuple[str, str]:
    if kind == "なし":
        return f"🦉 {say(day)}の晩の一覧は、できませんでした", "\n".join([
            "**今日は注文しないでください。** 持っている株は、そのまま持ちます。",
            "次の一覧は、次の取引の日の夜です。", f"作る作業の記録: {url}"])
    return f"🦉 {say(day)}の晩の一覧が、まだできていません", "\n".join([
        "**いまは注文しないでください。** できたら「できました」と、もう一度知らせます。",
        "次の取引の日の朝7:00 までに来なければ、注文はお休みです。持っている株は、そのまま持ちます。",
        f"わけ: {why}。", f"作る作業の記録: {url}"])


def reason(jobs: list[dict]) -> str:
    for j in jobs:
        for s in j.get("steps") or []:
            if j.get("name") == "book" and s.get("conclusion") in BAD:
                return next((w for k, w in WHY if k in s["name"]), "作る作業が途中で止まりました")
    return "作る作業が途中で止まりました"


def _api(path: str):
    req = urllib.request.Request(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
                                 headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _why(e: Exception) -> str:
    """例外の文には Webhook の住所が入ることがあるので、種類と HTTP の番号だけにする（Actions のログは公開）。"""
    return type(e).__name__ + (f"（HTTP {e.code}）" if isinstance(e, urllib.error.HTTPError) else "")


def _runs(me: str) -> list[dict]:
    return [r for r in _api("actions/workflows/fast-book.yml/runs?per_page=30").get("workflow_runs", []) if int(r["id"]) < int(me)]


def _jobs(me: str) -> list[dict]:
    return _api(f"actions/runs/{me}/jobs?per_page=30").get("jobs", [])


def there_is(day: date, branch: str) -> bool | None:
    try:
        _api(f"contents/{day}.csv?ref={branch}")
        return True
    except urllib.error.HTTPError as e:
        return False if e.code == 404 else None
    except Exception:
        return None


def send(title: str, text: str) -> list[str]:
    out = []
    hook, topic = os.environ.get("DISCORD_WEBHOOK_URL"), os.environ.get("NTFY_TOPIC")
    ways = [("discord", hook, json.dumps({"username": "KabuScout", "content": f"**{title}**\n{text}"}).encode(), {"Content-Type": "application/json"}),
            ("ntfy", topic and f"https://ntfy.sh/{topic}", text.replace("**", "").encode(), {"Title": title.encode().decode("latin-1")})]
    for name, url, body, head in ways:
        if not url:
            continue
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"User-Agent": "fast-book-notice/1.0", **head}, method="POST"), timeout=20).close()
            out.append(name)
        except Exception as e:
            print(f"{name} に送れませんでした: {_why(e)}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--result", default="", help="一覧を作る仕事の結果（success / failure / cancelled）")
    p.add_argument("--day", default="", help="その晩の日付（fast_book.py due の day。空なら時刻から決める）")
    p.add_argument("--open", default="", help="その晩が取引のある日か（due の open。空なら曜日だけで決める）")
    p.add_argument("--today-open", default="", help="今日が取引のある日か（due の today_open）")
    p.add_argument("--branch", default="fast-book")
    p.add_argument("--test", action="store_true", help="試しの文を送る（一覧の有り無しに関係なく）")
    p.add_argument("--now")
    a = p.parse_args(argv)
    now = datetime.fromisoformat(a.now).replace(tzinfo=JST) if a.now else datetime.now(JST)
    day = date.fromisoformat(a.day) if a.day else night_of(now)
    me = os.environ.get("GITHUB_RUN_ID", "0")
    url = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{me}"
    if a.test:                                            # GitHub を読むところも通して、結果だけログに出す
        for name, read in (("一覧があるか", lambda: there_is(day, a.branch)), ("前の回の数", lambda: len(_runs(me))), ("この回の仕事の数", lambda: len(_jobs(me)))):
            try:
                print(f"{day} の晩: {name} =", read())
            except Exception as e:
                print(f"{name} を読めませんでした:", _why(e))
        title, text = words("まだ", day, "これは試しなので、わけはありません", url)
        done = send("🔔 これは試しの知らせです。何もしなくて大丈夫です", "一覧ができなかった晩は、下の形で届きます。\n\n" + "\n".join("> " + x for x in (title, *text.split("\n"))))
        print("試しの知らせを送った先:", "・".join(done) or "なし")
        return 0 if done else 1
    is_open = a.open == "yes" if a.open else maybe_open(day)
    today_open = a.today_open == "yes" if a.today_open else maybe_open(now.date())
    try:
        others = _runs(me)
    except Exception as e:                                # 読めなければ、二重になっても送る側
        print("前の回を読めませんでした:", _why(e))
        others = []
    kind = decide(now, day, is_open, today_open, there_is(day, a.branch), a.result, others)
    if kind is None:
        print(f"{day} の晩: 知らせることはありません")
        return 0
    try:
        why = reason(_jobs(me))
    except Exception:
        why = reason([])
    done = send(*words(kind, day, why, url))
    print(f"{day} の晩: 「{kind}」を送った先:", "・".join(done) or "なし")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
