"""本番の経路と検証の経路の特徴量を、今いるフォルダのコード（main・PR 63 の前・PR 63）で書き出す（ユーザーの決定 2026-12-08 の追加の 1）。

カレントディレクトリの kabuscout を使う（このファイルは別のチェックアウトから呼んでよい）。読むだけ。台帳には書かない。
  cd <コード> && python <このファイル> run OUT        → OUT/parity_long.parquet（日付・銘柄・列・本番の値・検証の値）
  python <このファイル> compare A.parquet B.parquet [C.parquet]  → 3 列のずれが同じ日・同じ値かを突き合わせる
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATES = [  # featcheck_q3.PARITY_DATES と同じ 26 日
    "2010-12-24", "2013-12-24", "2019-12-20", "2019-12-27", "2020-01-06", "2022-12-27", "2023-12-28", "2024-01-04",
    "2025-12-25", "2025-12-26", "2026-01-05",
    "2019-04-26", "2019-05-07", "2023-04-28", "2024-04-26", "2025-04-30", "2026-04-30",
    "2019-01-29", "2019-01-31", "2024-02-09", "2025-02-21", "2026-02-20",
    "2015-09-18", "2019-09-13",
    "2026-12-01", "2026-12-03",
]
KNOWN = ["breadth25", "sector_mom20", "rs_sector20"]
LAST_DAY = pd.Timestamp("2026-12-06")


def run(out: str) -> None:
    from kabuscout import pool
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    cfg = load_config()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    store = PriceStore(cfg["data"]["price_dir"])
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    full = pool.build_full(store, cfg, uni)
    if full["date"].max() > LAST_DAY:
        raise SystemExit(f"12/7 以降の行がある: {full['date'].max()}")
    parts, info = [], []
    for ds in DATES:
        d = pd.Timestamp(ds)
        V = full[full["date"] == d].set_index("code").sort_index()
        if V.empty:
            info.append(dict(date=ds, skipped=True))
            continue
        _, recent = pool.build_window(store, cfg, uni,
                                      (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                                      d.strftime("%Y-%m-%d"), keep_from=(d - pd.Timedelta(days=pool.RECENT_DAYS)).strftime("%Y-%m-%d"))
        P = recent[recent["date"] == d].set_index("code").sort_index()
        common = P.index.intersection(V.index)
        cols = [c for c in pool.FIELDS if c in P.columns and c in V.columns]
        for c in cols:
            parts.append(pd.DataFrame(dict(date=ds, code=common, col=c,
                                           prod=pd.to_numeric(P.loc[common, c], errors="coerce").astype("float64").to_numpy(),
                                           verify=pd.to_numeric(V.loc[common, c], errors="coerce").astype("float64").to_numpy())))
        info.append(dict(date=ds, rows_prod=len(P), rows_verify=len(V), common=len(common),
                         only_prod=sorted(set(P.index) - set(V.index)), only_verify=sorted(set(V.index) - set(P.index))))
        print(f"{ds}: 本番 {len(P)} 行・検証 {len(V)} 行", flush=True)
    long = pd.concat(parts, ignore_index=True)
    long.to_parquet(o / "parity_long.parquet")
    (o / "parity_info.json").write_text(json.dumps(info, ensure_ascii=False))
    print("=====Q4INFO_BEGIN=====")
    print(json.dumps(dict(info=info, mismatch_by_col=_mismatch(long).groupby("col").size().to_dict()), ensure_ascii=False))
    print("=====Q4INFO_END=====")


def _mismatch(long: pd.DataFrame) -> pd.DataFrame:
    a, b = long["prod"].to_numpy(), long["verify"].to_numpy()
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return long[~same]


def compare(paths: list[str]) -> dict:
    L = {Path(p).parent.name: pd.read_parquet(p) for p in paths}
    names = list(L)
    res = dict(names=names, mismatch_by_col={n: _mismatch(v).groupby("col").size().to_dict() for n, v in L.items()})
    key = ["date", "code", "col"]
    base = names[0]
    for n in names[1:]:
        r = {}
        for c in KNOWN:
            A = _mismatch(L[base][L[base]["col"] == c]).set_index(key)
            B = _mismatch(L[n][L[n]["col"] == c]).set_index(key)
            ia, ib = A.index, B.index
            common = ia.intersection(ib)
            vals_same = bool(np.array_equal(A.loc[common, ["prod", "verify"]].to_numpy(),
                                            B.loc[common, ["prod", "verify"]].to_numpy(), equal_nan=True))
            r[c] = dict(n_a=len(ia), n_b=len(ib), only_a=len(ia.difference(ib)), only_b=len(ib.difference(ia)),
                        values_same=vals_same, same=bool(len(ia.difference(ib)) == 0 and len(ib.difference(ia)) == 0 and vals_same))
        # 3 列以外で、片方だけで違う列（例: PR 63 の前は days_to_ex）
        other = {}
        for nn in (base, n):
            m = _mismatch(L[nn])
            other[nn] = m[~m["col"].isin(KNOWN)].groupby("col").size().to_dict()
        r["other_columns_mismatch"] = other
        r["all_three_same"] = all(r[c]["same"] for c in KNOWN)
        res[f"{base}_vs_{n}"] = r
    return res



def extra(a: str, b: str) -> dict:
    """b にだけあるずれ（3 列）と、行の比べ方の違い（共通の行が増えた・減った）を全部出す。"""
    A, B = pd.read_parquet(a), pd.read_parquet(b)
    key = ["date", "code", "col"]
    out = {}
    for c in KNOWN:
        ma = _mismatch(A[A["col"] == c]).set_index(key)
        mb = _mismatch(B[B["col"] == c]).set_index(key)
        nb = mb.loc[mb.index.difference(ma.index)].reset_index()
        rows = []
        for _, r in nb.iterrows():
            in_a = A[(A["date"] == r["date"]) & (A["code"] == r["code"]) & (A["col"] == c)]
            rows.append(dict(date=r["date"], code=r["code"], prod=r["prod"], verify=r["verify"],
                             in_a_common=bool(len(in_a)), a_prod=float(in_a["prod"].iloc[0]) if len(in_a) else None,
                             a_verify=float(in_a["verify"].iloc[0]) if len(in_a) else None))
        out[c] = rows
    ka = set(map(tuple, A[["date", "code"]].drop_duplicates().to_numpy()))
    kb = set(map(tuple, B[["date", "code"]].drop_duplicates().to_numpy()))
    out["common_rows_only_a"] = sorted(ka - kb)
    out["common_rows_only_b"] = sorted(kb - ka)
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "compare":
        res = compare(sys.argv[2:])
        print("=====Q4CMP_BEGIN=====")
        print(json.dumps(res, ensure_ascii=False, default=str))
        print("=====Q4CMP_END=====")
    elif len(sys.argv) >= 4 and sys.argv[1] == "extra":
        print("=====Q4EXTRA_BEGIN=====")
        print(json.dumps(extra(sys.argv[2], sys.argv[3]), ensure_ascii=False, default=str))
        print("=====Q4EXTRA_END=====")
    else:
        raise SystemExit(__doc__)
