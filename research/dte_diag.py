"""lab-pall（PR 70、run 48314060443）で出た days_to_ex の本番/検証のずれを並べ、原因の候補（ユーザーの指示 2026-12-10 夜の 1c）と照らす。読むだけ。

候補1（暦の違い）: 本番の経路（その日で終わる窓）は、データの最後の日より先を jpx_business_days（jpholiday の暦）で数える。
  検証の経路（3年ごとの区切り）は、先の日を実際の株価の暦（休場日・株価の欠けた日を外したもの）で数える。
  2つの暦が違う日が (d, 推定権利落ち日] にあれば、その数だけずれる。jpholiday では営業日なのに株価の暦に無い日（例: 2020-10-01）が
  あれば本番が多く、逆なら検証が多い。
候補2（窓の始まり）: 「窓の始まりの400日前より後の権利落ち日」の絞り込みが経路で変わる。検証の区切りの始めの方に固まるはず。

  python research/dte_diag.py DIR   （DIR に pall-shard-* の mism_*.parquet）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main(d: str) -> None:
    from kabuscout import dividends
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    M = pd.concat([pd.read_parquet(p) for p in sorted(Path(d).rglob("mism_*.parquet"))], ignore_index=True)
    M = M[M["col"] == "days_to_ex"].copy()
    M["date"] = pd.to_datetime(M["date"])
    raw = pd.to_datetime(pd.read_parquet(store._path("close"), columns=[]).index)
    closed = set(store.closed_days())
    cal = pd.DatetimeIndex(sorted(x for x in raw if x not in closed))
    calset = set(cal)
    M["diff"] = M["prod"] - M["verify"]
    M["kind"] = np.where(M["prod"].isna(), "prod_nan", np.where(M["verify"].isna(), "verify_nan", "both"))
    rows = []
    for day in sorted(M["date"].unique()):
        day = pd.Timestamp(day)
        jpx = dividends.jpx_business_days(day + pd.Timedelta(days=1), 80)
        act = cal[cal > day][:80]
        end = min(jpx[-1], act[-1]) if len(act) else jpx[-1]
        jset = set(jpx[jpx <= end])
        aset = set(act[act <= end])
        jpx_only = sorted(jset - aset)   # jpholiday では営業日、株価の暦には無い（本番が多く数える）
        act_only = sorted(aset - jset)   # 株価の暦にある、jpholiday では休み（検証が多く数える）
        g = M[M["date"] == day]
        rows.append(dict(date=str(day.date()), n=len(g), codes=int(g["code"].nunique()),
                         diff_values=g["diff"].dropna().value_counts().to_dict(), kinds=g["kind"].value_counts().to_dict(),
                         jpx_only=[str(x.date()) for x in jpx_only][:5], act_only=[str(x.date()) for x in act_only][:5],
                         first_cal_gap=str(min(jpx_only + act_only).date()) if (jpx_only or act_only) else None))
    D = pd.DataFrame(rows)
    explained = D["first_cal_gap"].notna()
    both = M[M["kind"] == "both"]
    # 候補1で説明できるかを1件ずつ: 本番の推定日までの (d, E] に入る暦の違いの数（jpx_only − act_only）と diff が一致するか
    check = []
    for _, r in both.iterrows():
        day = pd.Timestamp(r["date"])
        jpx = dividends.jpx_business_days(day + pd.Timedelta(days=1), 80)
        k = int(r["prod"])
        if k < 1 or k > len(jpx):
            continue
        E = jpx[k - 1]  # 本番が数えた推定権利落ち日
        n_act = int(((cal > day) & (cal <= E)).sum())
        # 推定日そのものが株価の暦から外された日なら、検証は次の日に送るので1日多く数える（ユーザーの決定 2026-12-11: 合っているとみなす）
        want = n_act if E in calset else n_act + 1
        check.append(dict(date=str(day.date()), code=str(r["code"]), prod=k, verify=float(r["verify"]), est=str(E.date()),
                          act_count=n_act, matches_cal=bool(want == r["verify"]), est_in_cal=E in calset))
    C = pd.DataFrame(check)
    year = M.groupby(M["date"].dt.year).size().to_dict()
    # 書き換えた止める線（ユーザーの決定 2026-12-11）: 暦の違う日を含まない日のずれ・暦の違いの数と合わないずれ・検証の側が多い向きのずれ
    no_gap_days = set(D.loc[~explained, "date"])
    stop = dict(rows_on_days_without_gap=int(M["date"].dt.strftime("%Y-%m-%d").isin(no_gap_days).sum()),
                rows_count_mismatch=int((~C["matches_cal"]).sum()) if len(C) else 0,
                rows_verify_larger=int((both["diff"] < 0).sum()) + int((M["kind"] == "verify_nan").sum()))
    stop["stop"] = any(v > 0 for v in stop.values())
    pn = M[M["kind"] == "prod_nan"]
    prod_nan = dict(rows=len(pn), verify_values=pn["verify"].value_counts().sort_index().to_dict(),
                    in_59_60=int(pn["verify"].isin([59, 60]).sum()))
    res = dict(rows=len(M), days=int(M["date"].nunique()), codes=int(M["code"].nunique()),
               kinds=M["kind"].value_counts().to_dict(), diff_values=both["diff"].value_counts().sort_index().to_dict(),
               abs_diff_max=float(both["diff"].abs().max()) if len(both) else None,
               by_year=year, days_with_calendar_gap=int(explained.sum()), days_without_calendar_gap=int((~explained).sum()),
               days_without_gap_list=D.loc[~explained, "date"].tolist()[:50],
               per_day=D.sort_values("date").to_dict("records")[:400],
               stop_lines=stop, prod_nan=prod_nan,
               cand1_rowcheck=dict(rows=len(C), matches=int(C["matches_cal"].sum()) if len(C) else 0,
                                   mismatch_sample=C[~C["matches_cal"]].head(30).to_dict("records") if len(C) else []))
    print("=====DTE_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====DTE_END=====")


if __name__ == "__main__":
    main(sys.argv[1])
