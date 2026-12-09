"""本番の経路と検証の経路の特徴量の一致を、全営業日で確かめる（ユーザーの決定 2026-12-08 夜の 1、PR 66 のマージ条件）。読むだけ。

- 検証の経路: pool.build_full（3年ごとの区切り）。
- 本番の経路: その日 d を締め日にした pool.refresh と同じ窓 build_window(d−(RECENT_DAYS+WARMUP_DAYS), d)。その日の行だけ比べる
  （本番がその日の判定に使う値）。keep_from=d にしているのは計算を軽くするためで、その日の行の値は refresh と同じ。
- 比べるのは両方にある (日付, 銘柄) の行の、pool.FIELDS の全列。値が完全に同じ（両方 NaN も同じ）でなければ「ずれ」。

  python research/parity_all.py prep OUT                  → OUT/verify.parquet（検証の表の date・code・FIELDS）
  python research/parity_all.py shard I N VERIFY OUT      → 営業日の I 番目から N 個おきの日を比べ、OUT/mism_I.parquet・info_I.json
  python research/parity_all.py report DIR                → 列ごとのずれの数、3列のずれの全件（列・日付・銘柄・大きさ）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

THREE = ["breadth25", "sector_mom20", "rs_sector20"]


def _ctx():
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    return cfg, store, uni


def prep(out: str) -> None:
    from kabuscout import pool
    cfg, store, uni = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    full = pool.build_full(store, cfg, uni)
    cols = ["date", "code"] + [c for c in pool.FIELDS if c in full.columns]
    full[cols].to_parquet(o / "verify.parquet", compression="zstd")
    print(f"=====PREP===== rows={len(full)} days={full['date'].nunique()} first={full['date'].min().date()} last={full['date'].max().date()}"
          f" pool_version={pool.POOL_VERSION}", flush=True)


def _cmp(P: pd.DataFrame, V: pd.DataFrame, day, cols) -> pd.DataFrame:
    common = P.index.intersection(V.index)
    parts = []
    for c in cols:
        a = pd.to_numeric(P.loc[common, c], errors="coerce").astype("float64").to_numpy()
        b = pd.to_numeric(V.loc[common, c], errors="coerce").astype("float64").to_numpy()
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        if bad.any():
            parts.append(pd.DataFrame(dict(date=day, code=common[bad], col=c, prod=a[bad], verify=b[bad])))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "code", "col", "prod", "verify"])


def shard(i: int, n: int, verify: str, out: str) -> None:
    from kabuscout import pool
    cfg, store, uni = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    V = pd.read_parquet(verify)
    days = sorted(V["date"].unique())[i::n]
    cols = [c for c in pool.FIELDS if c in V.columns]
    Vg = {d: g.set_index("code").sort_index() for d, g in V[V["date"].isin(days)].groupby("date")}
    del V
    mism, info, t0 = [], [], time.time()
    for k, d in enumerate(days):
        d = pd.Timestamp(d)
        _, rec = pool.build_window(store, cfg, uni, (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                                   d.strftime("%Y-%m-%d"), keep_from=d.strftime("%Y-%m-%d"))
        P = rec[rec["date"] == d].set_index("code").sort_index() if len(rec) else pd.DataFrame(columns=cols)
        Vd = Vg[d]
        m = _cmp(P, Vd, d, cols)
        mism.append(m)
        info.append(dict(date=str(d.date()), rows_prod=len(P), rows_verify=len(Vd), common=len(P.index.intersection(Vd.index)),
                         only_prod=sorted(map(str, set(P.index) - set(Vd.index))), only_verify=sorted(map(str, set(Vd.index) - set(P.index))),
                         mism=int(len(m))))
        if k % 20 == 0:
            print(f"{k + 1}/{len(days)} {d.date()} {time.time() - t0:.0f}s ずれ {len(m)}", flush=True)
    M = pd.concat(mism, ignore_index=True)
    M["code"] = M["code"].astype(str)
    M.to_parquet(o / f"mism_{i}.parquet")
    (o / f"info_{i}.json").write_text(json.dumps(info, ensure_ascii=False))
    print(f"=====SHARD {i}===== days={len(days)} mism={len(M)} by_col={M.groupby('col').size().to_dict()} secs={time.time() - t0:.0f}", flush=True)


def report(d: str) -> None:
    D = Path(d)
    M = pd.concat([pd.read_parquet(p) for p in sorted(D.rglob("mism_*.parquet"))], ignore_index=True)
    info = [x for p in sorted(D.rglob("info_*.json")) for x in json.loads(p.read_text())]
    three = M[M["col"].isin(THREE)].copy()
    three["absdiff"] = (three["prod"] - three["verify"]).abs()
    res = dict(days=len(info), rows_compared=int(sum(x["common"] for x in info)),
               days_with_rows_only_one_side=sum(1 for x in info if x["only_prod"] or x["only_verify"]),
               rows_only_prod=int(sum(len(x["only_prod"]) for x in info)), rows_only_verify=int(sum(len(x["only_verify"]) for x in info)),
               first_day=min(x["date"] for x in info), last_day=max(x["date"] for x in info),
               mismatch_by_col=M.groupby("col").size().to_dict(),
               mismatch_days_by_col=M.groupby("col")["date"].nunique().to_dict(),
               three_all_equal=bool(three.empty),
               three_rows=three.sort_values(["col", "date", "code"]).head(500).astype({"date": str}).to_dict("records"),
               three_absdiff=three.groupby("col")["absdiff"].describe().to_dict("index") if len(three) else {})
    only = [dict(date=x["date"], only_prod=x["only_prod"][:20], only_verify=x["only_verify"][:20]) for x in info if x["only_prod"] or x["only_verify"]]
    res["one_side_rows_sample"] = only[:50]
    print("=====PALL_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====PALL_END=====")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep":
        prep(sys.argv[2])
    elif c == "shard":
        shard(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif c == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
