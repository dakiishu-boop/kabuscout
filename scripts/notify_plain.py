"""ライブラリを1つも入れられないときの、最後の知らせ（upkeep.yml の triage、JOURNAL §159）。

標準ライブラリだけを使う（pip で何も入れずに動く）。Discord（DISCORD_WEBHOOK_URL）と ntfy（NTFY_TOPIC）に、
決まった文を送るだけ。ログやエラーの文は送らない（鍵などが混ざらないように）。
    python scripts/notify_plain.py "<題>" "<本文>"
"""
import json
import os
import sys
import urllib.request

NTFY_SERVER = "https://ntfy.sh"   # config.yaml の notify.ntfy_server と同じ（yaml を読めない場面なので、ここに書く）


def post(url: str, data: bytes, headers: dict) -> None:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        r.read()


def main() -> int:
    title, text = sys.argv[1], sys.argv[2]
    sent = []
    hook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if hook:
        try:
            body = json.dumps({"username": "KabuScout", "content": f"**{title}**\n{text}"}).encode("utf-8")
            post(hook, body, {"Content-Type": "application/json", "User-Agent": "kabuscout-upkeep"})
            sent.append("discord")
        except Exception as e:   # 例外の文には URL が入りうるので、型だけ出す
            print(f"Discord に送れない（{type(e).__name__}）")
    topic = os.environ.get("NTFY_TOPIC", "")
    if topic:
        try:
            post(f"{NTFY_SERVER}/{topic}", text.encode("utf-8"), {"Title": title.encode("utf-8").decode("latin-1"), "Tags": "warning"})
            sent.append("ntfy")
        except Exception as e:
            print(f"ntfy に送れない（{type(e).__name__}）")
    print("送った先: " + ("・".join(sent) or "なし"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
