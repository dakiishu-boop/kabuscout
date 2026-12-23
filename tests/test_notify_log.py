"""通知に失敗したときのログに、Webhook の URL と ntfy のトピックを書かない（Actions のログは公開される）。ネットには送らない。"""
from __future__ import annotations

import logging

import pytest
import requests

from kabuscout import notify

HOOK_PATH = "/api/webhooks/123456/secret-token"
CFG = {"notify": {"discord_webhook": "https://discord.example" + HOOK_PATH, "ntfy_topic": "secret-topic", "macos": True}}


def _http_error(url):
    r = requests.Response()
    r.status_code, r.url, r.reason = 404, url, "Not Found"
    return r


@pytest.mark.parametrize("kind, shown", [("http", "HTTPError（HTTP 404）"), ("connection", "ConnectionError"), ("timeout", "ReadTimeout")])
def test_failure_log_has_no_secrets(monkeypatch, caplog, kind, shown):
    def post(url, **k):
        if kind == "http":
            return _http_error(url)  # raise_for_status の本物の例外の文（URL が入る）
        # 接続の失敗の文には URL の後ろの部分だけが入るので、GitHub の伏せ字（Secrets と丸ごと同じ文字だけ）が効かない
        path = url.split("example")[-1]
        cls = requests.ConnectionError if kind == "connection" else requests.ReadTimeout
        raise cls(f"HTTPSConnectionPool(host='x', port=443): failed with url: {path}")
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(notify, "macos", lambda *a: (_ for _ in ()).throw(RuntimeError("secret-title")))
    with caplog.at_level(logging.DEBUG):
        assert notify.send_text(CFG, "題名", "本文") == []  # 失敗しても例外は外に出ない
    assert "secret" not in caplog.text and "webhooks" not in caplog.text
    assert f"Discord通知失敗: {shown}" in caplog.text and f"ntfy通知失敗: {shown}" in caplog.text
    assert "macOS通知失敗: RuntimeError" in caplog.text
