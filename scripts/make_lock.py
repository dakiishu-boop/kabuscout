"""requirements*.txt から、クラウド用のハッシュ付き lock を作る（JOURNAL §147、docs/RESTORE.md「ライブラリの版（lock）」）。

クラウドと同じ Linux x86_64・Python 3.11.x の使い捨ての仮想環境で動かす:
    python3.11 -m venv /tmp/lockenv
    /tmp/lockenv/bin/python scripts/make_lock.py requirements.txt requirements.lock
    /tmp/lockenv/bin/python scripts/make_lock.py requirements-dev.txt requirements-dev.lock
    /tmp/lockenv/bin/python scripts/make_lock.py requirements-triage.txt requirements-triage.lock --keep requirements.lock

--keep に今の lock を渡すと、その版にそろえて解く（--free に挙げた名前だけ新しくしてよい）。
中身は kabuscout/lockfile.py（自己保守の版を上げる PR も同じものを使う）。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kabuscout import lockfile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep", action="append", default=[], help="この lock の版にそろえる（何度でも）")
    ap.add_argument("--free", action="append", default=[], help="--keep にそろえず、新しくしてよい名前")
    a = ap.parse_args()
    try:
        lockfile.check_cloud()
    except RuntimeError as e:
        sys.exit(str(e))
    keep = "".join(Path(k).read_text() for k in a.keep)
    res = lockfile.make(Path(a.src), Path(a.dst).name, keep=keep, free=tuple(a.free))
    Path(a.dst).write_text(res["text"])
    print(f"{a.dst}: {len(lockfile.versions(res['text']))} 個" + ("（--keep にそろえると解けないので、そろえずに解いた）" if res["loose"] else ""))
    for c in res["changes"]:
        print("  " + c)


if __name__ == "__main__":
    main()
