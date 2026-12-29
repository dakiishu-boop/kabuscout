"""前向きの記録で使う本番のコードを固定する道具（.github/scripts/slow_book_code.sh）の確かめ。"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / ".github" / "scripts" / "slow_book_code.sh"


def _git(d, *a):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.com", *a], check=True, capture_output=True, text=True).stdout.strip()


def _put(d, files):
    for k, v in files.items():
        p = d / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(v)
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "x")
    return _git(d, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    far, near = tmp_path / "far", tmp_path / "near"
    far.mkdir()
    _git(far, "init", "-q", "-b", "main")
    _git(far, "config", "uploadpack.allowAnySHA1InWant", "true")
    old = _put(far, {"autotrade/a.py": "old", "kabuscout/k.py": "old", "config.yaml": "old", "requirements.lock": "old", "research/r.py": "old"})
    _put(far, {"autotrade/a.py": "new", "kabuscout/k.py": "new", "kabuscout/added.py": "new", "config.yaml": "new", "requirements.lock": "new", "research/r.py": "new"})
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{far}", str(near)], check=True)       # Actions と同じ浅い写し
    (near / "data").mkdir()
    (near / "data" / "kabuscout.db").write_text("cache")
    return near, old


def test_only_the_four_paths_go_back_and_the_data_stays(repo, tmp_path):
    near, old = repo
    env = tmp_path / "env"
    subprocess.run(["bash", str(SH), old], cwd=near, check=True, env={"PATH": "/usr/bin:/bin", "GITHUB_ENV": str(env)})
    assert [(near / p).read_text() for p in ("autotrade/a.py", "kabuscout/k.py", "config.yaml", "requirements.lock")] == ["old"] * 4
    assert not (near / "kabuscout" / "added.py").exists() and (near / "research" / "r.py").read_text() == "new"
    assert (near / "data" / "kabuscout.db").read_text() == "cache" and env.read_text() == f"CODE_COMMIT={old}\n"


def test_unknown_commit_fails_and_leaves_no_mark(repo, tmp_path):
    near, _ = repo
    env = tmp_path / "env"
    r = subprocess.run(["bash", str(SH), "0" * 40], cwd=near, capture_output=True, env={"PATH": "/usr/bin:/bin", "GITHUB_ENV": str(env)})
    assert r.returncode and not env.exists()


def test_workflow_fixes_the_code_before_anything_uses_it():
    y = (ROOT / ".github" / "workflows" / "slow-book.yml").read_text(encoding="utf-8")
    at = re.search(r"slow_book_code\.sh ([0-9a-f]{40})\n", y)
    assert at and at.start() < y.index("pip install") < y.index("research/slow_book.py due")
