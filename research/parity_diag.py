"""lab-pall（run 48047019114）で残った本番/検証のずれの原因を確かめる（PR 66、12/9 夜間）。読むだけ。

  python research/parity_diag.py list ALLDIR OUT      → lab-pall の全区画の結果から、3列のずれの全件（日付・列・銘柄・大きさ）と、
                                                        ほかの列のずれ・片側だけの行の日の一覧を出し、OUT/days.json に調べる日を書く
  python research/parity_diag.py check DAYS PART N OUT [--noclean]
                                                      → 調べる日について本番の経路と検証の経路をもう一度比べる。--noclean のときは
                                                        data.clean_panel（前後1週間の中央値から外れた足を消す）を両方の経路で止める。
                                                        ずれが消えれば、原因は clean_panel の窓の端（検証は先の日を見て消す/残す）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

THREE = ["breadth25", "sector_mom20", "rs_sector20"]


def list_(alldir: str, out: str) -> None:
    M = pd.concat([pd.read_parquet(p) for p in Path(alldir).rglob("mism_*.parquet")], ignore_index=True)
    info = sum((json.loads(p.read_text()) for p in Path(alldir).rglob("info_*.json")), [])
    M["date"] = pd.to_datetime(M["date"]).dt.strftime("%Y-%m-%d")
    M["absdiff"] = (M["prod"] - M["verify"]).abs()
    t = M[M["col"].isin(THREE)]
    by = (t.groupby(["date", "col"]).agg(rows=("code", "size"), min=("absdiff", "min"), max=("absdiff", "max"))
          .reset_index())
    sec = t[t["col"] != "breadth25"].sort_values(["date", "col", "code"])
    other = M[~M["col"].isin(THREE + ["days_to_ex"])]
    oth = (other.groupby(["date", "code"]).agg(cols=("col", lambda s: ",".join(sorted(s))), max=("absdiff", "max"))
           .reset_index())
    one = [x for x in info if x["only_prod"] or x["only_verify"]]
    print("=====DIAGLIST_BEGIN=====")
    print(json.dumps(dict(three_by_day=by.to_dict("records"),
                          sector_rows=sec[["date", "col", "code", "prod", "verify", "absdiff"]].to_dict("records"),
                          other_by_stock=oth.to_dict("records"),
                          one_side=[dict(date=x["date"], only_prod=len(x["only_prod"]), only_verify=len(x["only_verify"]),
                                         codes=(x["only_prod"] + x["only_verify"])[:30]) for x in one]),
                     ensure_ascii=False, default=str))
    print("=====DIAGLIST_END=====", flush=True)
    days = sorted(set(by["date"]) | set(oth["date"]) | {x["date"] for x in one})
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "days.json").write_text(json.dumps(days))
    print(f"調べる日 {len(days)}（3列 {by['date'].nunique()}・ほかの列 {oth['date'].nunique()}・片側だけ {len(one)}）")


def _chunk(cfg, d):
    from kabuscout import pool
    start = pd.Timestamp(cfg["data"]["history_start"])
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    y = start
    while y < end:
        y2 = min(y + pd.DateOffset(years=3), end)
        if y <= d < y2 or (d == y2 and y2 == end):
            return y, y2
        y = y2
    raise ValueError(d)


def check(days_path: str, part: int, n: int, out: str, noclean: bool) -> None:
    from kabuscout import data, pool
    from research.parity_all import _ctx, _cmp
    if noclean:
        data.clean_panel = lambda panel: panel  # 両方の経路で、外れ値の足を消す処理を止める
    cfg, store, uni = _ctx()
    days = [pd.Timestamp(x) for x in json.loads(Path(days_path).read_text())][part::n]
    cols = list(pool.FIELDS)
    res, cache = [], {}
    for d in sorted(days, key=lambda x: _chunk(cfg, x)):
        y, y2 = _chunk(cfg, d)
        if (y, y2) not in cache:
            cache.clear()
            _, df = pool.build_window(store, cfg, uni, (y - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                                      (y2 + pd.Timedelta(days=pool._lookahead(cfg))).strftime("%Y-%m-%d"),
                                      keep_from=y.strftime("%Y-%m-%d"), keep_to=y2.strftime("%Y-%m-%d"))
            cache[(y, y2)] = df
        V = cache[(y, y2)]
        V = V[V["date"] == d].set_index("code").sort_index()
        _, rec = pool.build_window(store, cfg, uni, (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                                   d.strftime("%Y-%m-%d"), keep_from=d.strftime("%Y-%m-%d"))
        P = rec[rec["date"] == d].set_index("code").sort_index()
        cc = [c for c in cols if c in P.columns and c in V.columns]
        m = _cmp(P, V, d, cc)
        by = m.groupby("col").size().to_dict() if len(m) else {}
        r = dict(date=str(d.date()), by_col={k: int(v) for k, v in by.items() if k != "days_to_ex"},
                 days_to_ex=int(by.get("days_to_ex", 0)),
                 only_prod=len(set(P.index) - set(V.index)), only_verify=len(set(V.index) - set(P.index)))
        res.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    print(f"=====DIAG {part} noclean={noclean}=====" + json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "list":
        list_(a[1], a[2])
    elif a[0] == "check":
        check(a[1], int(a[2]), int(a[3]), a[4], "--noclean" in a)
