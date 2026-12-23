"""通知: Discord Webhook（カード表示）/ ntfy（スマホにプッシュ・OSS・アカウント不要）/ macOS 通知センター。"""
from __future__ import annotations

import logging
import os
import platform
import subprocess

import requests

from . import report

log = logging.getLogger(__name__)


def discord(webhook: str, payload: dict) -> None:
    r = requests.post(webhook, json=payload, timeout=20)
    r.raise_for_status()


def ntfy(server: str, topic: str, title: str, text: str, click: str = "") -> None:
    headers = {"Title": title.encode("utf-8"), "Tags": "chart_with_upwards_trend"}
    if click:
        headers["Click"] = click
    r = requests.post(f"{server.rstrip('/')}/{topic}", data=text.encode("utf-8")[:3900], timeout=20, headers=headers)
    r.raise_for_status()


def macos(title: str, text: str) -> bool:
    if platform.system() != "Darwin" or os.environ.get("CI"):
        return False
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(["osascript", "-e", f'display notification "{esc(text)}" with title "{esc(title)}" sound name "Glass"'],
                   check=False, timeout=10)
    return True


def send(cfg: dict, rep: dict) -> list[str]:
    """設定済みのチャネル全てに日次レポートを送る。送れたチャネル名を返す。"""
    title = f"KabuScout {rep['date_label']} 引け後スクリーニング"
    short = f"{len(rep['picks'])}件: " + ", ".join(f"{p['code']} {p['name']}" for p in rep["picks"][:5])
    return _send(cfg, title, short,
                 discord_payload=report.discord_payload(rep),
                 ntfy_body=report.ntfy_text(rep), click=rep["site_url"])


def send_research(cfg: dict, summary: dict | None, bt: dict) -> list[str]:
    title = "🔬 KabuScout 週末の研究レポート"
    payload = report.research_payload(summary, bt, cfg.get("site", {}).get("url", ""))
    return _send(cfg, title, "研究ループが完了しました", discord_payload=payload,
                 ntfy_body=report.research_text(summary, bt))


def send_text(cfg: dict, title: str, text: str) -> list[str]:
    return _send(cfg, title, text, discord_payload={"username": "KabuScout", "content": f"**{title}**\n{text}"},
                 ntfy_body=text)


def _why(e: Exception) -> str:
    """ログに書く失敗の理由。requests の例外の文には Webhook の URL や ntfy のトピックが入るので、種類と HTTP の番号だけにする
    （Actions のログは公開。autotrade/live.py の _why と同じ形）。"""
    code = getattr(getattr(e, "response", None), "status_code", None)
    return type(e).__name__ + (f"（HTTP {code}）" if code else "")


def _send(cfg, title, short, discord_payload, ntfy_body, click="") -> list[str]:
    n = cfg["notify"]
    sent = []
    if n.get("discord_webhook"):
        try:
            discord(n["discord_webhook"], discord_payload)
            sent.append("discord")
        except Exception as e:
            log.warning("Discord通知失敗: %s", _why(e))
    if n.get("ntfy_topic"):
        try:
            ntfy(n.get("ntfy_server", "https://ntfy.sh"), n["ntfy_topic"], title, ntfy_body, click)
            sent.append("ntfy")
        except Exception as e:
            log.warning("ntfy通知失敗: %s", _why(e))
    if n.get("macos"):
        try:
            if macos(title, short):
                sent.append("macos")
        except Exception as e:
            log.warning("macOS通知失敗: %s", _why(e))
    return sent
