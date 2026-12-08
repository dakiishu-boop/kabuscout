"""片側にしか無い行（lab-pall: 検証だけ 18,894 行・本番だけ 225 行）の原因を調べる（ユーザーの決定 2026-12-09 朝の 1）。読むだけ。

その日 d について、本番の経路（build_window(d−800, d)）と検証の経路（build_full の3年の区切り）で、行を残すかどうかを決める
材料（緩い網の各シグナル・mask の3条件 turnover / px_actual / in_uni・修正好反応の網）を銘柄ごとに比べ、片側にしか無い銘柄で
どの材料が食い違うか、その材料の元の値（turnover・px_actual など）がどう違うかを出す。

  python research/oneside_diag.py DAY [DAY ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kabuscout import pool, revnet, strategies  # noqa: E402

CAP: dict = {}


def _capture():
    real = pool.detect_all

    def spy(ind, mask, params):
        sigs = real(ind, mask, params)
        CAP.update(ind=ind, mask=mask, sigs=sigs)
        return sigs
    pool.detect_all = spy


def _state(d):
    ind, mask, sigs = CAP["ind"], CAP["mask"], CAP["sigs"]
    out = {}
    def at(df):
        return df.loc[d] if d in df.index else pd.Series(dtype="float64")
    out["mask"] = at(mask)
    for k, m in sigs.items():
        out[f"sig:{k}"] = at(m)
    out["revnet"] = at(revnet.pool_mask(ind) & mask)
    for f in ("turnover", "px_actual", "close", "volume"):
        out[f] = at(ind[f])
    return pd.DataFrame(out)


def run(days):
    from research.parity_all import _ctx
    cfg, store, uni = _ctx()
    _capture()
    res = []
    for day in days:
        d = pd.Timestamp(day)
        pool.build_window(store, cfg, uni, (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                          d.strftime("%Y-%m-%d"), keep_from=d.strftime("%Y-%m-%d"))
        P = _state(d)
        start = pd.Timestamp(cfg["data"]["history_start"])
        y = start
        while not (y <= d < y + pd.DateOffset(years=3)):
            y = y + pd.DateOffset(years=3)
        y2 = y + pd.DateOffset(years=3)
        _, V_rows = pool.build_window(store, cfg, uni, (y - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                                      (y2 + pd.Timedelta(days=pool._lookahead(cfg))).strftime("%Y-%m-%d"),
                                      keep_from=y.strftime("%Y-%m-%d"), keep_to=y2.strftime("%Y-%m-%d"))
        V = _state(d)
        flags = [c for c in P.columns if c == "mask" or c.startswith("sig:") or c == "revnet"]
        anyP = P[[c for c in flags if c != "mask"]].fillna(False).astype(bool).any(axis=1)
        anyV = V[[c for c in flags if c != "mask"]].fillna(False).astype(bool).any(axis=1)
        codes = sorted(set(anyP[anyP].index) ^ set(anyV[anyV].index))
        detail = []
        for c in codes[:40]:
            diff = {}
            for f in P.columns:
                a, b = P[f].get(c, np.nan), V[f].get(c, np.nan)
                same = (a == b) or (pd.isna(a) and pd.isna(b))
                if not same:
                    diff[f] = [None if pd.isna(a) else (bool(a) if isinstance(a, (bool, np.bool_)) else float(a)),
                               None if pd.isna(b) else (bool(b) if isinstance(b, (bool, np.bool_)) else float(b))]
            detail.append(dict(code=c, in_prod=bool(anyP.get(c, False)), in_verify=bool(anyV.get(c, False)),
                               prod_has_col=c in P.index, verify_has_col=c in V.index, diff=diff))
        cnt = {}
        for x in detail:
            for f in x["diff"]:
                cnt[f] = cnt.get(f, 0) + 1
        r = dict(date=day, only_prod=int((anyP & ~anyV.reindex(anyP.index, fill_value=False)).sum()),
                 only_verify=int((anyV & ~anyP.reindex(anyV.index, fill_value=False)).sum()),
                 prod_cols=len(P), verify_cols=len(V), diff_count=cnt, detail=detail)
        res.append(r)
        print(f"=====ONESIDE {day}=====" + json.dumps(r, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
