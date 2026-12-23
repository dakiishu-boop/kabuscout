"""§157: 夕方の daily のキャッシュ（A）と、同じ日の「処理済み」の daily のキャッシュ（B）の中身を比べる（読むだけ）。
  python research/cache_diff_157.py A のフォルダ B のフォルダ
出すのは、ファイル名・個数・日付・JSON の項目名だけ（口座の金額や銘柄は出さない）。"""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def files(root):
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frames(a, b):
    x, y = pd.read_parquet(a), pd.read_parquet(b)
    x.index, y.index = pd.to_datetime(x.index), pd.to_datetime(y.index)
    print(f"    列 {x.shape[1]} → {y.shape[1]}（増 {len(y.columns.difference(x.columns))}・減 {len(x.columns.difference(y.columns))}）、行 {len(x)} → {len(y)}")
    idx, cols = x.index.union(y.index), x.columns.union(y.columns)
    p, q = x.reindex(index=idx, columns=cols).to_numpy(float), y.reindex(index=idx, columns=cols).to_numpy(float)
    gone, came = ~np.isnan(p) & np.isnan(q), np.isnan(p) & ~np.isnan(q)
    diff = ~np.isnan(p) & ~np.isnan(q) & (p != q)
    print(f"    値が変わった {int(diff.sum())}・空→値 {int(came.sum())}・値→空 {int(gone.sum())}")
    if diff.any():
        r = np.abs(q[diff] / np.where(p[diff] == 0, np.nan, p[diff]) - 1)
        print(f"    変わった幅: 中央 {np.nanmedian(r):.2e}・最大 {np.nanmax(r):.2e}")
    d = pd.Series((diff | came | gone).sum(axis=1), index=idx)
    d = d[d > 0]
    print("    日付ごと: " + ", ".join(f"{k.date()}={v}" for k, v in d.tail(15).items()) + (f"（ほか {len(d) - 15} 日、最も古い {d.index.min().date()}）" if len(d) > 15 else ""))


def jdiff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [r for k in sorted(a.keys() | b.keys()) for r in jdiff(a.get(k), b.get(k), f"{path}.{k}")]
    return [] if a == b else [path]


def tables(a, b):
    ca, cb = sqlite3.connect(f"file:{a}?mode=ro&immutable=1", uri=True), sqlite3.connect(f"file:{b}?mode=ro&immutable=1", uri=True)
    q = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    for (t,) in cb.execute(q).fetchall():
        ra, rb = (sorted(map(repr, c.execute(f'SELECT * FROM "{t}"'))) for c in (ca, cb))
        if ra != rb:
            print(f"    表 {t}: {len(ra)} → {len(rb)} 行、中身が違う")


def main():
    A, B = files(Path(sys.argv[1])), files(Path(sys.argv[2]))
    print(f"ファイル {len(A)} → {len(B)}、大きさ {sum(p.stat().st_size for p in A.values()):,} → {sum(p.stat().st_size for p in B.values()):,} バイト")
    n = 0
    for k in sorted(A.keys() | B.keys()):
        if k not in A or k not in B:
            print(f"- {k}: {'B だけにある' if k not in A else 'A だけにある'}")
            continue
        if sha(A[k]) == sha(B[k]):
            n += 1
            continue
        print(f"- {k}: 違う（{A[k].stat().st_size:,} → {B[k].stat().st_size:,} バイト）")
        try:
            if k.startswith("prices/") and k.endswith(".parquet") or k in ("macro.parquet", "core_indices.parquet"):
                frames(A[k], B[k])
            elif k.endswith(".json"):
                print("    項目: " + ", ".join(jdiff(json.loads(A[k].read_text()), json.loads(B[k].read_text()))[:20]))
            elif k.endswith(".db"):
                tables(A[k], B[k])
        except Exception as e:
            print(f"    中身を比べられない: {type(e).__name__}: {e}")
    print(f"同じファイル {n} 個")


if __name__ == "__main__":
    main()
