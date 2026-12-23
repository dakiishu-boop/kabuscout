"""lock（requirements*.lock、ジャーナル §147・§159）のテスト。ネットにつながらない（pip に解かせる所は作り物）。"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kabuscout import lockfile as lf, upkeep as u

ROOT = Path(__file__).resolve().parent.parent


def _item(name, ver, sha="ab" * 32):
    return dict(metadata=dict(name=name, version=ver),
                download_info=dict(url=f"https://files.pythonhosted.org/p/{name}-{ver}-py3-none-any.whl",
                                   archive_info=dict(hashes=dict(sha256=sha))))


CUR = "yfinance==1.2.0 \\\n    --hash=sha256:aa\ncurl-cffi==0.13.0 \\\n    --hash=sha256:bb\nprotobuf==7.37.0 \\\n    --hash=sha256:cc\n"


def test_make_keeps_other_versions_and_frees_only_the_named(tmp_path):
    seen = []

    def resolver(src, constraints, env, python):
        seen.append(constraints)
        return [_item("yfinance", "1.8.0"), _item("curl_cffi", "0.13.0"), _item("protobuf", "7.37.0")]
    res = lf.make(tmp_path / "requirements.txt", "requirements.lock", keep=CUR, free=("yfinance",), resolver=resolver)
    assert seen == ["curl-cffi==0.13.0\nprotobuf==7.37.0\n"]   # 上げる yfinance だけ、そろえない
    assert not res["loose"] and res["changes"] == ["yfinance 1.2.0 → 1.8.0"]
    assert "yfinance==1.8.0 \\\n    --hash=sha256:" + "ab" * 32 + "\n    # yfinance-1.8.0-py3-none-any.whl" in res["text"]


def test_make_frees_only_the_dependency_subtree_when_the_pins_conflict(tmp_path):
    """そろえると解けないときは、上げるものの依存（その先も）だけをそろえずに解き直す。関係ない pypdf は今の版のまま。"""
    calls = []
    cur = CUR + "pypdf==7.4.1 \\\n    --hash=sha256:dd\n"
    yf = _item("yfinance", "1.8.0")
    yf["metadata"]["requires_dist"] = ["curl_cffi<0.18,>=0.14", "protobuf>=3.19.0"]

    def resolver(src, constraints, env, python):
        calls.append(constraints)
        if "curl-cffi==0.13.0" in constraints:
            raise RuntimeError("pip が解けない: ResolutionImpossible")
        pdf = "7.4.1" if "pypdf==7.4.1" in constraints else "7.4.2"
        return [yf, _item("curl_cffi", "0.14.0"), _item("protobuf", "7.37.0" if "protobuf==7.37.0" in constraints else "7.37.1"),
                _item("pypdf", pdf)]
    res = lf.make(tmp_path / "r.txt", "requirements.lock", keep=cur, free=("yfinance",), resolver=resolver)
    assert len(calls) == 3 and calls[1] == "" and calls[2] == "pypdf==7.4.1\n"
    assert res["loose"] and "ResolutionImpossible" in res["loose_why"]
    assert res["changes"] == ["curl-cffi 0.13.0 → 0.14.0", "protobuf 7.37.0 → 7.37.1", "yfinance 1.2.0 → 1.8.0"]


def test_render_refuses_a_file_without_hash():
    it = _item("x", "1.0")
    it["download_info"]["archive_info"] = {}
    with pytest.raises(RuntimeError, match="ハッシュが無い"):
        lf.render([it], [])


def test_changes_lists_added_and_removed():
    assert lf.changes("a==1\nb==2\n", "a==1\nc==3\n") == ["c 足した 3", "b 外した 2"]


def test_verify_stops_before_installing_when_the_lock_cannot_be_made(monkeypatch, tmp_path):
    monkeypatch.setattr(u, "build_lock", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("クラウドと同じ Linux x86_64・Python 3.11 で作る")))
    ran = []
    monkeypatch.setattr(u.subprocess, "run", lambda *a, **k: ran.append(a) or subprocess.CompletedProcess(a, 0, "", ""))
    v = u.verify_requirements("yfinance==1.8.0\n", root=tmp_path)
    assert not v["ok"] and v["lock"] is None and [s["name"] for s in v["steps"]] == ["lock の作り直し"] and ran == []


def _pins(path):
    out = {}
    lines = (ROOT / path).read_text().splitlines()
    for i, line in enumerate(lines):
        m = lf.PIN_RE.match(line.strip())
        if m:
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            assert line.rstrip().endswith("\\") and nxt.startswith("--hash=sha256:"), f"{path}: {line} にハッシュが無い"
            out[lf.norm(m.group(1))] = (m.group(2), nxt)
    return out


def test_committed_locks_all_have_hashes_and_agree():
    """lock 同士で同じライブラリの版とハッシュが食い違わない（一緒に入れると pip が止まる・triage の分だけ別の版になる）。"""
    main, dev, upk, tri = (_pins(p) for p in ("requirements.lock", "requirements-dev.lock", "requirements-upkeep.lock", "requirements-triage.lock"))
    assert len(main) == 35 and tri and upk
    every = {}
    for d in (main, dev, upk, tri):
        for k, v in d.items():
            assert every.setdefault(k, v) == v, k
    assert set(tri) <= set(main) | set(upk)   # triage の分は、本番の lock と upkeep の lock の中から選ぶ


def test_notify_plain_needs_no_library_and_sends_nothing_without_secrets():
    env = {k: v for k, v in os.environ.items() if k not in ("DISCORD_WEBHOOK_URL", "NTFY_TOPIC")}
    p = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts" / "notify_plain.py"), "題", "本文"],
                       capture_output=True, text=True, env=env, timeout=30)
    assert p.returncode == 0 and "送った先: なし" in p.stdout
