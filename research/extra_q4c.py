"""PR 63 にだけある 3 件のずれの確認（ユーザーの決定 2026-12-08）。読むだけ。
1. その行の days_to_ex（本番の経路）と、データの最後の日（＝その日）から推定の権利落ち日までの平日の休場日。
   古い数え方（平日）なら何日になり、権利取りの緩い条件（3〜50 日）から外れていたか。
2. 3 件のずれの大きさが、main の既知のずれ（同じ列の全セル）のどこに入るか。
  python research/extra_q4c.py MAIN.parquet PR63.parquet
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import parity_q4 as pq  # noqa: E402
from kabuscout import dividends  # noqa: E402

ROWS = [("2019-09-13", "1419"), ("2019-09-13", "4714"), ("2025-12-25", "2664")]
LO, HI = 3, 50  # strategies.py の dividend_runup の緩い条件（lo・hi の4つ目の値）


def main(a: str, b: str) -> dict:
    A, B = pd.read_parquet(a), pd.read_parquet(b)
    out = dict(rows=[], size={})
    for d, code in ROWS:
        r = B[(B["date"] == d) & (B["code"] == code)].set_index("col")
        n = r.at["days_to_ex", "prod"]
        E = pd.Timestamp(d)
        tgt = dividends.jpx_business_days(E + pd.Timedelta(days=1), int(n))[-1] if n == n else None
        wk = pd.bdate_range(E + pd.Timedelta(days=1), tgt) if tgt is not None else []
        closed = [str(x.date()) for x in wk if x not in set(dividends.jpx_business_days(E + pd.Timedelta(days=1), len(wk) + 5))]
        old = len(wk) if tgt is not None else None
        out["rows"].append(dict(date=d, code=code, days_to_ex_prod=float(n), days_to_ex_verify=float(r.at["days_to_ex", "verify"]),
                                target=str(tgt.date()) if tgt is not None else None, closed_weekdays=closed,
                                old_count_prod=old, in_loose_new=bool(LO <= n <= HI), in_loose_old=bool(old is not None and LO <= old <= HI),
                                div_yield=float(r.at["div_yield", "prod"]) if "div_yield" in r.index else None))
    for c in pq.KNOWN:
        m = pq._mismatch(A[A["col"] == c])
        k = (m["prod"] - m["verify"]).abs().to_numpy()
        k = k[np.isfinite(k)]
        new = []
        for d, code in ROWS:
            x = B[(B["date"] == d) & (B["code"] == code) & (B["col"] == c)]
            v = float(abs(x["prod"].iloc[0] - x["verify"].iloc[0]))
            day = m[m["date"] == d]
            dk = (day["prod"] - day["verify"]).abs().to_numpy()
            new.append(dict(date=d, code=code, absdiff=v, pct_rank_all=float((k < v).mean()),
                            same_day_known_min=float(dk.min()) if len(dk) else None, same_day_known_max=float(dk.max()) if len(dk) else None,
                            same_sign_share_day=float((np.sign(day["prod"] - day["verify"]) == np.sign(x["prod"].iloc[0] - x["verify"].iloc[0])).mean()) if len(day) else None))
        out["size"][c] = dict(known_n=len(k), known_mean=float(k.mean()), known_median=float(np.median(k)),
                              known_p99=float(np.quantile(k, 0.99)), known_max=float(k.max()), known_min=float(k.min()), new=new,
                              all_new_within_known_range=all(k.min() <= z["absdiff"] <= k.max() for z in new))
    return out


if __name__ == "__main__":
    res = main(sys.argv[1], sys.argv[2])
    print("=====Q4C_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====Q4C_END=====")
