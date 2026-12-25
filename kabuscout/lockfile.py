"""クラウド用のハッシュ付き lock（requirements*.lock）を作る・読む（JOURNAL §147・§159）。

scripts/make_lock.py（人が月1回動かす）と、自己保守（upkeep.py）の版を上げる PR の両方が使う。
pip に「今この Python で入れるなら何を入れるか」を解かせ（--dry-run --report、何も入れない）、
選ばれた wheel のファイル名と sha256 をそのまま書く。uv pip compile --python-version 3.11 は
3.11.0 とみなして解くので、本番（3.11.x の最新）と違う版を選ぶことがある（2026-12-19、soupsieve で確かめた）。
このファイルは標準ライブラリだけを使う（入れる前の環境でも動くように）。
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CLOUD = ("Linux", "x86_64", (3, 11))
PIN_RE = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s\\;]+)")
HASH_RE = re.compile(r"--hash=sha256:([0-9a-fA-F]+)")


class HashDrift(RuntimeError):
    """今の lock と版が同じなのに sha256 が違うものがある（§159）。差し替えられたファイルを lock に入れないため、lock を作らずに止める。
    drift は [{name, version, old_sha, new_sha, old_file, new_file, same_file}]。"""

    def __init__(self, drift: list[dict]):
        self.drift = drift
        super().__init__("🚨 ハッシュが今の lock と違う（版は同じ）: " + "／".join(describe_drift(d) for d in drift))


def describe_drift(d: dict) -> str:
    head = f"{d['name']} {d['version']}: 前 sha256:{d['old_sha']}（{d['old_file'] or 'ファイル名不明'}）→ 今 sha256:{d['new_sha']}（{d['new_file']}）"
    if d["same_file"]:
        return head + "。同じファイル名で中身が違う（PyPI は同じ名前の上書きを許さないので、差し替え・途中の書き換えのおそれ）"
    return head + "。ファイル名が違う（同じ版に別の wheel が足された・別の wheel が選ばれた可能性。差し替えとは限らないが、自動では受け入れない）"


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def check_cloud() -> None:
    """クラウドと同じ Linux x86_64・Python 3.11 でなければ止める（違う環境で作ると、本番では入らない wheel を指す）。"""
    system, machine, ver = CLOUD
    if platform.system() != system or platform.machine() != machine or sys.version_info[:2] != ver:
        raise RuntimeError(f"クラウドと同じ Linux x86_64・Python 3.11 で作る（今は {platform.system()} {platform.machine()} "
                           f"{platform.python_version()}）")


def versions(lock_text: str) -> dict[str, str]:
    """lock（または == で固定した requirements）の {正規化した名前: 版}。"""
    out = {}
    for line in lock_text.splitlines():
        m = PIN_RE.match(line.strip())
        if m:
            out[norm(m.group(1))] = m.group(2)
    return out


def entries(lock_text: str) -> dict[str, dict]:
    """lock の {正規化した名前: {version, sha, file}}（file は「# ファイル名」の行。無ければ空）。"""
    out, cur = {}, None
    for line in lock_text.splitlines():
        s = line.strip()
        m = PIN_RE.match(s)
        if m:
            cur = out[norm(m.group(1))] = dict(version=m.group(2), sha="", file="")
            h = HASH_RE.search(s)
            if h:
                cur["sha"] = h.group(1).lower()
            continue
        if cur is None:
            continue
        h = HASH_RE.search(s)
        if h and not cur["sha"]:
            cur["sha"] = h.group(1).lower()
        elif s.startswith("#") and s.endswith(".whl") and not cur["file"]:
            cur["file"] = s.lstrip("# ").strip()
        elif not s or (not s.startswith("--") and not s.startswith("#")):
            cur = None
    return out


def hash_drift(old: str, items: list[dict]) -> list[dict]:
    """pip に解かせた一覧のうち、今の lock と版が同じなのに sha256 が違うもの。版が上がったものは見ない（ハッシュが違って当然）。"""
    cur = entries(old)
    out = []
    for it in items:
        k = norm(it["metadata"]["name"])
        e = cur.get(k)
        info = it["download_info"]
        sha = (info.get("archive_info", {}).get("hashes", {}).get("sha256") or "").lower()
        if e and e["sha"] and e["version"] == it["metadata"]["version"] and sha != e["sha"]:
            fn = info["url"].rsplit("/", 1)[-1]
            out.append(dict(name=it["metadata"]["name"], version=e["version"], old_sha=e["sha"], new_sha=sha,
                            old_file=e["file"], new_file=fn, same_file=(e["file"] == fn)))
    return out


def resolve(src: Path, constraints: str = "", env: dict | None = None, python: str | None = None) -> list[dict]:
    """pip に解かせた、入れるもの一覧（pip の --report の install）。constraints は「名前==版」の行（そろえたい版）。"""
    with tempfile.TemporaryDirectory() as d:
        report = Path(d) / "report.json"
        cmd = [python or sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
               "--disable-pip-version-check", "--report", str(report), "-r", str(src)]
        if constraints:
            (Path(d) / "constraints.txt").write_text(constraints)
            cmd += ["-c", str(Path(d) / "constraints.txt")]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
        if p.returncode != 0:
            raise RuntimeError("pip が解けない: " + " ".join((p.stdout + p.stderr).strip().splitlines()[-3:])[:400])
        return json.loads(report.read_text())["install"]


def render(items: list[dict], header: list[str]) -> str:
    lines = list(header)
    for it in sorted(items, key=lambda i: norm(i["metadata"]["name"])):
        info = it["download_info"]
        sha = info.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not sha:
            raise RuntimeError(f"{it['metadata']['name']} にハッシュが無い（wheel でない・ローカルのファイルなど）: {info}")
        fn = info["url"].rsplit("/", 1)[-1]
        lines += [f"{it['metadata']['name']}=={it['metadata']['version']} \\", f"    --hash=sha256:{sha}", f"    # {fn}"]
    return "\n".join(lines) + "\n"


def make(src: Path, dst_name: str, keep: str = "", free: tuple[str, ...] = (), env: dict | None = None,
         python: str | None = None, resolver=resolve) -> dict:
    """src（requirements*.txt）から lock の中身を作る。
    keep に今の lock を渡すと、free に挙げた名前（上げるもの）のほかは今の版にそろえて解く（関係ない依存まで上げないため）。
    それで解けないとき（上げる版が新しい依存を要るなど）だけ、上げるものの依存（その先も）をそろえずに解き直し、loose=True を返す。
    どちらでも、今の lock と版が同じなのに sha256 が違うものが1つでもあれば、lock を作らずに HashDrift で止める（§159）。"""
    freed = {norm(f) for f in free}
    pins = {k: v for k, v in versions(keep).items() if k not in freed}
    con = lambda drop: "".join(f"{k}=={v}\n" for k, v in sorted(pins.items()) if k not in drop)
    loose, why = False, ""
    try:
        items = resolver(src, con(set()), env, python)
    except RuntimeError as e:
        if not pins:
            raise
        # 上げるものの依存（その先も）だけをそろえずに解き直す。関係ないもの（例: yfinance を上げるときの pypdf）は今の版のまま
        loose, why = True, str(e)
        items = resolver(src, "", env, python)
        sub = subtree(items, freed)
        try:
            items = resolver(src, con(sub), env, python)
        except RuntimeError:
            pass   # それでも解けなければ、そろえずに解いた結果を使う（PR の本文に、変わった版が全部出る）
    drift = hash_drift(keep, items) if keep else []
    if drift:   # そろえて解いたときも、依存を解き直したときも同じに止める
        raise HashDrift(drift)
    header = [f"# {Path(src).name} から作った lock（Linux x86_64・Python {platform.python_version()}）。JOURNAL §147。",
              f"# 入れ方: pip install --require-hashes -r {dst_name}（テスト用・upkeep 用は requirements.lock と一緒に）",
              "# 手で版だけ書き換えない。更新は docs/RESTORE.md「ライブラリの版（lock）」の手順で、PR にして上げる。"]
    text = render(items, header)
    return dict(text=text, loose=loose, loose_why=why, changes=changes(keep, text) if keep else [])


def subtree(items: list[dict], roots: set[str]) -> set[str]:
    """pip の --report の一覧で、roots が（その先も含めて）依存するものの名前。条件（; のあと）は見ずに、名前だけでたどる。"""
    deps = {norm(i["metadata"]["name"]): {norm(re.split(r"[\s;<>=!~\[(]", r, maxsplit=1)[0]) for r in i["metadata"].get("requires_dist") or []}
            for i in items}
    out, todo = set(), list(roots)
    while todo:
        k = todo.pop()
        if k in out:
            continue
        out.add(k)
        todo += [d for d in deps.get(k, ()) if d in deps]
    return out


def changes(old: str, new: str) -> list[str]:
    """2つの lock の版の違い（「名前 前 → 後」「名前 足した 版」「名前 外した 版」）。"""
    a, b = versions(old), versions(new)
    out = [f"{k} {a[k]} → {b[k]}" for k in sorted(a.keys() & b.keys()) if a[k] != b[k]]
    out += [f"{k} 足した {b[k]}" for k in sorted(b.keys() - a.keys())]
    out += [f"{k} 外した {a[k]}" for k in sorted(a.keys() - b.keys())]
    return out
