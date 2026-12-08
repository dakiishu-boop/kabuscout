"""夜間 フェーズ3: 12/6 のデータ（キャッシュ A）の指紋を取る。読むだけ（data_fingerprints.jsonl にも書かない）。
  python research/fp_p3.py OUT.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402


def main(out: str) -> None:
    from kabuscout import pool, snapshot
    from kabuscout.config import load_config
    from kabuscout.pipeline import dataset
    cfg = load_config()
    pl = pool.load(cfg)
    ds = dataset(cfg, pl)
    files = {}
    for p in sorted(Path(cfg["data"]["price_dir"]).glob("*.parquet")) + [Path(cfg["data"]["pool_path"])]:
        files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    res = dict(pool=snapshot.fingerprint(pl), dataset=snapshot.fingerprint(ds), dataset_complete=int(ds["complete"].sum()),
               files_sha256=files)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print("=====FP_BEGIN=====")
    print(json.dumps(res))
    print("=====FP_END=====")


if __name__ == "__main__":
    main(sys.argv[1])
