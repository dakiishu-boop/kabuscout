"""requirements*.txt から、クラウド用のハッシュ付き lock を作る（JOURNAL §147、docs/RESTORE.md「ライブラリの版（lock）」）。

クラウドと同じ Linux x86_64・Python 3.11.x の使い捨ての仮想環境で動かす:
    python3.11 -m venv /tmp/lockenv
    /tmp/lockenv/bin/python scripts/make_lock.py requirements.txt requirements.lock
    /tmp/lockenv/bin/python scripts/make_lock.py requirements-dev.txt requirements-dev.lock

pip に「今この Python で入れるなら何を入れるか」を解かせ（--dry-run --report、何も入れない）、
選ばれた wheel のファイル名と sha256 をそのまま書く。uv pip compile --python-version 3.11 は
3.11.0 とみなして解くので、本番（3.11.x の最新）と違う版を選ぶことがある（2026-12-19、soupsieve で確かめた）。
"""
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


def main(src: str, dst: str) -> None:
    if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
        sys.exit(f"クラウドと同じ Linux x86_64・Python 3.11 で動かす（今は {platform.system()} {platform.machine()} {platform.python_version()}）")
    with tempfile.TemporaryDirectory() as d:
        report = Path(d) / "report.json"
        subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
                        "--report", str(report), "-r", src], check=True)
        items = json.loads(report.read_text())["install"]
    lines = [f"# {src} から scripts/make_lock.py で作った lock（Linux x86_64・Python {platform.python_version()}）。JOURNAL §147。",
             f"# 入れ方: pip install --require-hashes -r {dst}（テスト用は requirements.lock と一緒に）",
             "# 手で版だけ書き換えない。更新は docs/RESTORE.md「ライブラリの版（lock）」の手順で、PR にして上げる。"]
    for it in sorted(items, key=lambda i: i["metadata"]["name"].lower()):
        info = it["download_info"]
        sha = info.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not sha:
            sys.exit(f"{it['metadata']['name']} にハッシュが無い（wheel でない・ローカルのファイルなど）: {info}")
        fn = info["url"].rsplit("/", 1)[-1]
        lines += [f"{it['metadata']['name']}=={it['metadata']['version']} \\", f"    --hash=sha256:{sha}", f"    # {fn}"]
    Path(dst).write_text("\n".join(lines) + "\n")
    print(f"{dst}: {len(items)} 個")


if __name__ == "__main__":
    main(*sys.argv[1:3])
