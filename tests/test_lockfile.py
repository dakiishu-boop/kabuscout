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


H = "ab" * 32   # _item の既定のハッシュ（版が同じならハッシュも同じ、という今の lock）
CUR = "".join(f"{n}=={v} \\\n    --hash=sha256:{H}\n" for n, v in [("yfinance", "1.2.0"), ("curl-cffi", "0.13.0"), ("protobuf", "7.37.0")])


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
    cur = CUR + f"pypdf==7.4.1 \\\n    --hash=sha256:{H}\n"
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


# §159 の直し: 今の lock と版が同じなのに sha256 が違うものは、lock を作らずに止める（差し替えたファイルを更新の PR から入れない）
OLD = ("yfinance==1.2.0 \\\n    --hash=sha256:" + "aa" * 32 + "\n    # yfinance-1.2.0-py3-none-any.whl\n"
       "protobuf==7.37.0 \\\n    --hash=sha256:" + "cc" * 32 + "\n    # protobuf-7.37.0-py3-none-any.whl\n")


def _res(*items):
    return lambda src, constraints, env, python: list(items)


def test_same_version_with_a_different_hash_stops(tmp_path):
    with pytest.raises(lf.HashDrift) as e:
        lf.make(tmp_path / "r.txt", "requirements.lock", keep=OLD, free=("yfinance",),
                resolver=_res(_item("yfinance", "1.8.0", "11" * 32), _item("protobuf", "7.37.0", "dd" * 32)))
    d = e.value.drift
    assert [(x["name"], x["version"], x["old_sha"], x["new_sha"], x["same_file"]) for x in d] == [
        ("protobuf", "7.37.0", "cc" * 32, "dd" * 32, True)]   # 版の上がった yfinance は数えない
    assert "同じファイル名で中身が違う" in str(e.value) and "protobuf-7.37.0-py3-none-any.whl" in str(e.value)


def test_same_version_from_a_different_wheel_says_so(tmp_path):
    other = _item("protobuf", "7.37.0", "dd" * 32)
    other["download_info"]["url"] = "https://files.pythonhosted.org/p/protobuf-7.37.0-cp310-abi3-manylinux_2_28_x86_64.whl"
    with pytest.raises(lf.HashDrift) as e:
        lf.make(tmp_path / "r.txt", "requirements.lock", keep=OLD, resolver=_res(_item("yfinance", "1.2.0", "aa" * 32), other))
    assert not e.value.drift[0]["same_file"] and "ファイル名が違う" in str(e.value) and "別の wheel" in str(e.value)


def test_same_versions_and_hashes_pass_and_upgrades_may_change_hash(tmp_path):
    res = lf.make(tmp_path / "r.txt", "requirements.lock", keep=OLD,
                  resolver=_res(_item("yfinance", "1.2.0", "aa" * 32), _item("protobuf", "7.37.0", "cc" * 32)))
    assert res["changes"] == []
    res = lf.make(tmp_path / "r.txt", "requirements.lock", keep=OLD, free=("yfinance", "protobuf"),
                  resolver=_res(_item("yfinance", "1.8.0", "11" * 32), _item("protobuf", "7.38.0", "22" * 32)))
    assert res["changes"] == ["protobuf 7.37.0 → 7.38.0", "yfinance 1.2.0 → 1.8.0"]


def test_drift_also_stops_after_resolving_the_dependencies_again(tmp_path):
    calls = []

    def resolver(src, constraints, env, python):
        calls.append(constraints)
        if "protobuf==7.37.0" in constraints:
            raise RuntimeError("pip が解けない: ResolutionImpossible")
        return [_item("yfinance", "1.8.0", "11" * 32), _item("protobuf", "7.37.0", "dd" * 32)]
    with pytest.raises(lf.HashDrift):
        lf.make(tmp_path / "r.txt", "requirements.lock", keep=OLD, free=("yfinance",), resolver=resolver)
    assert len(calls) >= 2


def test_committed_locks_parse_with_hash_and_file():
    for p in ("requirements.lock", "requirements-dev.lock", "requirements-upkeep.lock", "requirements-triage.lock"):
        e = lf.entries((ROOT / p).read_text())
        assert e and all(len(v["sha"]) == 64 and v["file"].endswith(".whl") for v in e.values()), p


def test_drift_makes_no_pr_and_is_notified(monkeypatch):
    drift = [dict(name="protobuf", version="7.37.0", old_sha="cc" * 32, new_sha="dd" * 32,
                  old_file="protobuf-7.37.0-py3-none-any.whl", new_file="protobuf-7.37.0-py3-none-any.whl", same_file=True)]
    monkeypatch.setattr(u, "deps_check", lambda *a, **k: dict(candidates=[dict(name="yfinance", line=1, frm="1.2.0", to="1.8.0")],
                                                            notices=[], errors=[], rows=[], pythons=["3.11"], repair=False))
    monkeypatch.setattr(u, "verify_requirements", lambda *a, **k: dict(ok=False, steps=[dict(name="🚨 lock", ok=False, tail="")],
                                                                     canary=None, lock=None, hash_drift=drift))
    monkeypatch.setattr(u, "propose_update", lambda *a, **k: pytest.fail("PR を作ってはいけない"))
    it, prop = u.run_deps({"upkeep": {}}, object(), repair=False, verify=True, base_canary={"yahoo_ok": True, "probes": []})
    assert prop is None and it["status"] == "alert" and "ハッシュが今の lock と違う" in it["summary"] and "protobuf 7.37.0" in it["summary"]
    assert any("同じファイル名で中身が違う" in d for d in it["details"])
    assert it in u.should_notify([it], {"statuses": {"deps": "alert"}})   # 🔴 は毎週知らせる（前の週も同じでも）
