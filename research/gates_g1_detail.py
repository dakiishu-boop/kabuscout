"""権利取りの打ち切りテストの食い違いの中身を見るだけ（python -m kabuscout gates-g1-detail）。試行台帳には書かない。
gates_existing.truncation と同じ150銘柄・同じ切り方で、食い違った (日付, 銘柄) の特徴量を全期間版と打ち切り版で並べる。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gates_existing as ge  # noqa: E402
from kabuscout import pool  # noqa: E402
from kabuscout.data import PriceStore  # noqa: E402
from kabuscout.db import connect  # noqa: E402
from kabuscout.strategies import apply_flags, load_params  # noqa: E402

CUT = "2019-01-31"
COLS = ["days_to_ex", "div_yield", "close", "sma75"]


def main(cfg: dict) -> dict:
    from kabuscout.pipeline import params_path
    con = connect(cfg["data"]["db_path"])
    store = PriceStore(cfg["data"]["price_dir"])
    params = load_params(params_path(cfg))
    uni = pd.read_sql("SELECT code, sector33 FROM universe", con)
    rng = np.random.default_rng(0)  # gates_existing.truncation と同じ選び方
    u = uni.sort_values("code")
    u = u.iloc[np.sort(rng.choice(len(u), size=min(ge.TRUNC_CODES, len(u)), replace=False))]
    start = (pd.Timestamp(ge.TRUNC_FROM) - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d")
    _, full = pool.build_window(store, cfg, u, start, None, keep_from=ge.TRUNC_FROM)
    _, part = pool.build_window(store, cfg, u, start, CUT, keep_from=ge.TRUNC_FROM)
    ff, pf = apply_flags(full, params), apply_flags(part, params)
    c = pd.Timestamp(CUT)
    key = lambda f: {(d, k) for d, k in zip(f.loc[f["s_dividend_runup"] == 1, "date"], f.loc[f["s_dividend_runup"] == 1, "code"]) if d <= c}
    a, b = key(ff), key(pf)
    rows = []
    fi, pi = full.set_index(["date", "code"]), part.set_index(["date", "code"])
    for d, k in sorted(a ^ b):
        r = dict(date=str(d.date()), code=k, in_full=(d, k) in a, in_truncated=(d, k) in b)
        for col in COLS:
            r[f"full_{col}"] = float(fi.loc[(d, k), col]) if (d, k) in fi.index else None
            r[f"trunc_{col}"] = float(pi.loc[(d, k), col]) if (d, k) in pi.index else None
        rows.append(r)
    # 同じ日に全期間版と打ち切り版で days_to_ex が違う行の数（シグナルに関係なく）
    j = fi[["days_to_ex"]].join(pi[["days_to_ex"]], rsuffix="_t", how="inner")
    diff = j[(j["days_to_ex"].fillna(-1) != j["days_to_ex_t"].fillna(-1))]
    by_date = diff.reset_index().groupby("date").size()
    px = store.load(fields=["close"], codes=list(u["code"]))["close"]
    cal = px.index[(px.index >= pd.Timestamp("2019-01-20")) & (px.index <= pd.Timestamp("2019-04-05"))]
    out = dict(cut=CUT, mismatches=rows, days_to_ex_diff_by_date={str(k.date()): int(v) for k, v in by_date.items()},
               price_calendar_2019_q1=[str(x.date()) for x in cal], params=params["dividend_runup"])
    print("===G1-DETAIL-BEGIN===")
    print(json.dumps(out, ensure_ascii=False, default=str))
    print("===G1-DETAIL-END===")
    from kabuscout import site
    site.build(con, cfg)
    return out
