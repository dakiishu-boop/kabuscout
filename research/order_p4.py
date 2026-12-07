"""夜間 フェーズ4: 学習の行を日付・銘柄で安定に並べた（learner.order_rows "stable"）とき、
1日分のデータが足されると、それより前の日の予測が変わるかを確かめる。読むだけ（台帳・本番には書かない）。

  python research/order_p4.py run NAME OUT      # キャッシュのデータで walk_forward（種42、order=stable）→ 予測と口座の数字
  python research/order_p4.py compare DIR_A DIR_B OUT  # 2つの予測を (日付, 銘柄) で突き合わせる
A = 12/6 のキャッシュ（最終日 12/4）、B = 12/7 のキャッシュ（12/7 の1日が増えた。§126）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def run(name: str, out: str, order="stable") -> None:
    from kabuscout import backtest, learner, pool, snapshot
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.pipeline import dataset
    cfg = load_config()
    pl = pool.load(cfg)
    ds = dataset(cfg, pl)
    fp = snapshot.fingerprint(ds)
    p = dict(learner.model_params(cfg), random_state=42)
    res = {}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    for rep in (1, 2):  # 同じ条件で2回（完全一致の確かめ）
        pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, order=order)
        pr = pr[pr["complete"]]
        keep = pr[["date", "code", "prob", "win_prob"]].sort_values(["date", "code"]).reset_index(drop=True)
        keep.to_csv(o / f"preds_{name}_{rep}.csv.gz", index=False)
        res[f"rep{rep}_hash"] = snapshot.frame_sha256(keep)
        if rep == 1:
            pr = backtest.with_sectors(backtest.with_stops(pr, cfg), cfg)
            proxy = cfg["universe"]["market_proxy"]
            m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
            cal = m.index[m.index >= pr["date"].min()]
            r = backtest.simulate(pr, cal, cfg, "ai")
            st = backtest._stats(r["equity"], r["trades"])
            res["stats"] = dict(cagr=st["cagr"], max_dd=st["max_dd"], sharpe=st["sharpe"], trades=st["trades"])
    res.update(name=name, order=order, data=fp, reps_identical=res["rep1_hash"] == res["rep2_hash"])
    (o / f"run_{name}.json").write_text(json.dumps(res, default=float, indent=1))
    print("=====P4_BEGIN=====")
    print(json.dumps(res, default=float))
    print("=====P4_END=====")


def compare(a: str, b: str, out: str) -> None:
    A = pd.read_csv(next(Path(a).glob("preds_*_1.csv.gz")), dtype={"code": str}, parse_dates=["date"])
    B = pd.read_csv(next(Path(b).glob("preds_*_1.csv.gz")), dtype={"code": str}, parse_dates=["date"])
    m = A.merge(B, on=["date", "code"], how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    diff = both[~np.isclose(both["prob_a"], both["prob_b"], rtol=0, atol=0)]
    res = dict(rows_a=len(A), rows_b=len(B), only_a=int((m["_merge"] == "left_only").sum()),
               only_b=int((m["_merge"] == "right_only").sum()), common=len(both), differ=len(diff),
               differ_by_year={str(k): int(v) for k, v in diff["date"].dt.year.value_counts().sort_index().items()},
               differ_first=str(diff["date"].min().date()) if len(diff) else None,
               max_abs_diff=float((both["prob_a"] - both["prob_b"]).abs().max()) if len(both) else None,
               only_b_dates=sorted({str(d.date()) for d in m.loc[m["_merge"] == "right_only", "date"]})[:20])
    Path(out).write_text(json.dumps(res, indent=1))
    print("=====P4CMP_BEGIN=====")
    print(json.dumps(res))
    print("=====P4CMP_END=====")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
