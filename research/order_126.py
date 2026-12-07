"""ジャーナル §126: 同じ学習の行でも、行の並び順で AI が変わるかの確かめ（読むだけ。コードの挙動は変えない）。

  python research/order_126.py dump NAME   # 今の data/ から、walk_forward の 2008年の学習の行と判定の行を /tmp/NAME_*.parquet に書く
  python research/order_126.py compare     # A と B の行の集合・並び順を比べ、同じ学習を並び順だけ変えて作り直して予測を比べる
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

Y = 2008


def _split(cfg, ds):
    from kabuscout import learner
    H = learner.plan_horizon(cfg)
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    d = d[d["complete_plan"]].sort_values("date").reset_index(drop=True)  # walk_forward と同じ
    y0 = pd.Timestamp(f"{Y}-01-01")
    purge = np.sort(d.loc[d["date"] < y0, "date"].unique())[-H]
    return d[d["date"] < purge], d[d["date"].dt.year == Y]


def dump(name: str) -> None:
    from kabuscout import pool
    from kabuscout.config import load_config
    from kabuscout.pipeline import dataset
    cfg = load_config()
    tr, te = _split(cfg, dataset(cfg, pool.load(cfg)))
    tr.to_parquet(f"/tmp/{name}_tr.parquet")
    te.to_parquet(f"/tmp/{name}_te.parquet")
    print(name, len(tr), len(te))


def _h(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:16]


def compare() -> dict:
    from kabuscout import learner
    from kabuscout.config import load_config
    cfg = load_config()
    A, B = pd.read_parquet("/tmp/A_tr.parquet"), pd.read_parquet("/tmp/B_tr.parquet")
    teA, teB = pd.read_parquet("/tmp/A_te.parquet"), pd.read_parquet("/tmp/B_te.parquet")
    feats = learner.model_features(cfg)
    cols = ["date", "code", "label", "ret_plan"] + feats
    key = ["date", "code"]
    sA, sB = A[cols].sort_values(key).reset_index(drop=True), B[cols].sort_values(key).reset_index(drop=True)
    out = dict(rows=[len(A), len(B)], test_rows=[len(teA), len(teB)],
               same_row_set=_h(sA) == _h(sB), same_order=_h(A[cols].reset_index(drop=True)) == _h(B[cols].reset_index(drop=True)),
               same_test_set=_h(teA[cols].sort_values(key).reset_index(drop=True)) == _h(teB[cols].sort_values(key).reset_index(drop=True)),
               order_positions_differ=int((A[key].reset_index(drop=True) != B[key].reset_index(drop=True)).any(axis=1).sum()))
    te = teA.sort_values(key).reset_index(drop=True)
    p = dict(learner.model_params(cfg), random_state=42)

    def score(tr):
        _, sc = learner.predict(learner.fit_models(tr, cfg, params=p), te)
        return np.asarray(sc)

    a, b = score(A), score(B)
    a2 = score(A)  # 同じ行・同じ並びでもう一度（同じになるはず）
    BinA = A.set_index(key).loc[pd.MultiIndex.from_frame(B[key])].reset_index()  # A の行を B の並び順にしたもの
    ab = score(BinA)
    sA_ = score(A.sort_values(key, kind="mergesort").reset_index(drop=True))
    sB_ = score(B.sort_values(key, kind="mergesort").reset_index(drop=True))
    top = lambda s: set(te.assign(s=s).sort_values("s", ascending=False).groupby("date").head(2).index)  # noqa: E731
    out.update(A_vs_A_again=float(np.abs(a - a2).max()), A_vs_B=float(np.abs(a - b).max()), A_in_B_order_vs_B=float(np.abs(ab - b).max()),
               corr_A_B=float(np.corrcoef(a, b)[0, 1]), top2_overlap_A_B=len(top(a) & top(b)) / max(len(top(a)), 1),
               stable_sorted_A_vs_B=float(np.abs(sA_ - sB_).max()))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        r = compare()
        print("=====RESULT_BEGIN=====")
        print(json.dumps(r, default=str))
        print("=====RESULT_END=====")
