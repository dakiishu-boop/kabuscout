"""ジャーナル §126: 12/6 と 12/7 の数字の食い違いの調査（読むだけ。コードの挙動は変えない）。

  python research/datadiff_126.py diff DIR_A DIR_B    # 2つの data/ の写しの違い（ファイルの指紋・株価・シグナル表）を JSON で出す
  python research/datadiff_126.py seeds               # 今の data/ で、本番の設定の種 42〜48 の口座の成績を JSON で出す（stop-seeds と同じ計算、何も書き込まない）
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _files(d: Path) -> dict:
    return {str(p.relative_to(d)): (p.stat().st_size, _sha(p)) for p in sorted(d.rglob("*")) if p.is_file()}


def _frame(p: Path) -> pd.DataFrame:
    df = pd.read_parquet(p)
    df.index = pd.to_datetime(df.index)
    return df


def _price_diff(a: pd.DataFrame, b: pd.DataFrame, name: str) -> dict:
    out = dict(field=name, codes_a=a.shape[1], codes_b=b.shape[1], dates_a=[str(a.index.min().date()), str(a.index.max().date()), len(a)],
               dates_b=[str(b.index.min().date()), str(b.index.max().date()), len(b)],
               new_dates=[str(x.date()) for x in b.index.difference(a.index)][:20], removed_dates=[str(x.date()) for x in a.index.difference(b.index)][:20],
               new_codes=sorted(map(str, b.columns.difference(a.columns)))[:50], removed_codes=sorted(map(str, a.columns.difference(b.columns)))[:50])
    ix, cols = a.index.intersection(b.index), a.columns.intersection(b.columns)
    A, B = a.loc[ix, cols].astype("float64"), b.loc[ix, cols].astype("float64")
    na, nb = A.isna(), B.isna()
    diff = (na != nb) | (~na & ~nb & ~np.isclose(A.fillna(0).to_numpy(), B.fillna(0).to_numpy(), rtol=1e-9, atol=0))
    out["cells_changed"] = int(diff.to_numpy().sum())
    out["cells_nan_changed"] = int((na != nb).to_numpy().sum())
    per = []
    for c in cols[diff.any().to_numpy()]:
        m = diff[c]
        r = (B.loc[m, c] / A.loc[m, c]).replace([np.inf, -np.inf], np.nan).dropna()
        per.append(dict(code=str(c), n=int(m.sum()), first=str(m[m].index.min().date()), last=str(m[m].index.max().date()),
                        ratio_med=float(r.median()) if len(r) else None, ratio_sd=float(r.std()) if len(r) > 1 else None,
                        nan_changes=int((na[c] != nb[c]).sum())))
    per.sort(key=lambda x: -x["n"])
    out["codes_changed"] = len(per)
    out["by_year"] = {str(k): int(v) for k, v in diff.sum(axis=1).groupby(diff.index.year).sum().items() if v}
    out["top"] = per[:40]
    return out


def diff(da: Path, db: Path) -> dict:
    fa, fb = _files(da), _files(db)
    res = dict(files=dict(only_a=sorted(set(fa) - set(fb))[:100], only_b=sorted(set(fb) - set(fa))[:100],
                          changed=[(k, fa[k], fb[k]) for k in sorted(set(fa) & set(fb)) if fa[k][1] != fb[k][1]][:200]))
    pa, pb = da / "prices", db / "prices"
    res["price_meta"] = dict(a=json.loads((pa / "meta.json").read_text()) if (pa / "meta.json").exists() else None,
                             b=json.loads((pb / "meta.json").read_text()) if (pb / "meta.json").exists() else None)
    res["prices"] = []
    for p in sorted(pa.glob("*.parquet")):
        if (pb / p.name).exists():
            try:
                res["prices"].append(_price_diff(_frame(p), _frame(pb / p.name), p.stem))
            except Exception as e:  # noqa: BLE001
                res["prices"].append(dict(field=p.stem, error=repr(e)))
    for name in ("pool.parquet",):
        a, b = da / name, db / name
        if a.exists() and b.exists():
            A, B = pd.read_parquet(a), pd.read_parquet(b)
            k = ["date", "code"]
            A["date"], B["date"] = pd.to_datetime(A["date"]), pd.to_datetime(B["date"])
            m = A.merge(B, on=k, how="outer", suffixes=("_a", "_b"), indicator=True)
            info = dict(rows_a=len(A), rows_b=len(B), only_a=int((m["_merge"] == "left_only").sum()), only_b=int((m["_merge"] == "right_only").sum()))
            ob = m[m["_merge"] == "right_only"]["date"]
            info["only_b_dates"] = [str(ob.min().date()), str(ob.max().date())] if len(ob) else None
            oa = m[m["_merge"] == "left_only"]["date"]
            info["only_a_dates"] = [str(oa.min().date()), str(oa.max().date())] if len(oa) else None
            both = m[m["_merge"] == "both"]
            cols = {}
            for c in A.columns:
                if c in k or f"{c}_b" not in both:
                    continue
                x, y = both[f"{c}_a"], both[f"{c}_b"]
                try:
                    xf, yf = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
                    if xf.notna().any():
                        d = (xf.isna() != yf.isna()) | (~np.isclose(xf.fillna(0), yf.fillna(0), rtol=1e-9, atol=1e-12))
                    else:
                        d = x.astype(str) != y.astype(str)
                except Exception:  # noqa: BLE001
                    d = x.astype(str) != y.astype(str)
                if d.any():
                    dd = both.loc[d, "date"]
                    cols[c] = dict(n=int(d.sum()), first=str(dd.min().date()), last=str(dd.max().date()),
                                   by_year={str(kk): int(v) for kk, v in dd.dt.year.value_counts().sort_index().items()})
            info["changed_columns"] = cols
            res[name] = info
    for name in ("strategy_params.json", "stop_seeds.json"):
        a, b = da / name, db / name
        res[name] = dict(same=(a.exists() and b.exists() and _sha(a) == _sha(b)), a=a.exists(), b=b.exists())
    return res


def seeds() -> dict:
    import logging
    from diag_125 import simulate_rec
    from kabuscout import backtest, learner, pool
    from kabuscout.config import load_config
    from kabuscout.pipeline import dataset, store_of
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    store = store_of(cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    ds = dataset(cfg, pool.load(cfg))
    out = dict(data_last=str(m.index[-1].date()), rows=len(ds), seeds=[])
    for s in range(42, 49):
        pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=dict(learner.model_params(cfg), random_state=s))
        pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
        cal = m.index[m.index >= pr["date"].min()]
        r = backtest.simulate(pr, cal, cfg, "ai")
        st, si = backtest._stats(r["equity"], r["trades"]), backtest.period_stats(r, backtest.BASE_START)
        eq = r["equity"]
        cut = eq[eq.index <= "2026-12-04"]
        yrs = (cut.index[-1] - cut.index[0]).days / 365.25
        out["seeds"].append(dict(seed=s, cagr=st["cagr"], max_dd=st["max_dd"], since_cagr=si["cagr"], since_max_dd=si["max_dd"], trades=st["trades"],
                                 cagr_1204=float((cut.iloc[-1] / cut.iloc[0]) ** (1 / yrs) - 1), max_dd_1204=float((cut / cut.cummax() - 1).min()),
                                 dd_trough=str((eq / eq.cummax() - 1).idxmin().date()), preds=len(pr),
                                 yearly={str(y): float(g.iloc[-1] / (eq[eq.index.year < y].iloc[-1] if (eq.index.year < y).any() else eq.iloc[0]) - 1)
                                         for y, g in eq.groupby(eq.index.year)}))
        print("SEED", json.dumps(out["seeds"][-1]), flush=True)
    dds = [x["max_dd"] for x in out["seeds"]]
    out["dd_dist"] = dict(min=max(dds), median=float(np.median(dds)), worst=min(dds))
    return out


if __name__ == "__main__":
    r = diff(Path(sys.argv[2]), Path(sys.argv[3])) if sys.argv[1] == "diff" else seeds()
    print("=====RESULT_BEGIN=====")
    print(json.dumps(r, ensure_ascii=False, default=str))
    print("=====RESULT_END=====")
