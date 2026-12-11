"""PR 70（clean_panel を後ろ向き7本に、§129）で増える「消える足」の内訳（JOURNAL §129 追記 2026-12-10 の読み方どおり）。読むだけ。

データは 12/7 のキャッシュ。コードは今の main（§129 の前）。消える足は前後のきまりを両方とも明示的に当てて比べる。

  python research/pr70_drops.py masks OUT          → OUT/drops.parquet（増えた足・減った足と区分）・OUT/masks.json
  python research/pr70_drops.py prep OUT           → OUT/pool.parquet（今の main でシグナル表を作り直す）
  python research/pr70_drops.py run SEED POOL OUT  → OUT/held_SEED.parquet（保有の銘柄・日）・OUT/top2_SEED.parquet（毎日の上位2）
  python research/pr70_drops.py report DIR         → 区分ごとの本数・保有に当たった本数・上位2に当たった本数・読み方の判定
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEEDS = (42, 43, 44, 45, 46, 47, 48)
CATS = ("d_split", "c_start", "b_single", "a_level", "e_other")


def _ctx():
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    return cfg, store, uni


def bad_mask(c: pd.DataFrame, rule: str) -> pd.DataFrame:
    med = c.rolling(7, center=True, min_periods=3).median() if rule == "old" else c.rolling(7, min_periods=3).median().shift(1)
    r = (c / med).abs()
    return (r > 2.5) | (r < 0.4) | (c <= 0)


def classify(c: pd.DataFrame, extra: pd.DataFrame, splits: dict[str, pd.Series]) -> pd.DataFrame:
    """extra（今だけで消える足）を銘柄ごとの続いた足のまとまりにして区分する。値の無い日は飛ばして数える。"""
    pre_med = c.rolling(7, min_periods=3).median().shift(1)
    out = []
    for code in extra.columns[extra.any().to_numpy()]:
        s = c[code].dropna()
        e = extra[code].reindex(s.index).fillna(False).to_numpy()
        pm = pre_med[code].reindex(s.index).to_numpy()
        v = s.to_numpy()
        idx = s.index
        sp = splits.get(code)
        k = 0
        while k < len(e):
            if not e[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(e) and e[j + 1]:
                j += 1
            base = pm[k]
            after = v[j + 1:j + 11]
            if sp is not None and len(sp) and ((sp.index >= idx[k] - pd.Timedelta(days=7)) & (sp.index <= idx[j] + pd.Timedelta(days=7))).any():
                cat = "d_split"
            elif k < 10:
                cat = "c_start"
            elif j == k and j + 1 < len(v) and np.isfinite(base) and 0.4 < v[j + 1] / base < 2.5:
                cat = "b_single"
            elif len(after) == 10 and np.isfinite(base) and (((after / base) >= 2.5) | ((after / base) <= 0.4)).all():
                cat = "a_level"
            else:
                cat = "e_other"
            for t in range(k, j + 1):
                out.append(dict(code=code, date=idx[t], cat=cat, run_start=idx[k], run_len=j - k + 1,
                                ratio=float(v[t] / base) if np.isfinite(base) else float("nan")))
            k = j + 1
    return pd.DataFrame(out)


def masks(out: str) -> None:
    import pyarrow.parquet as pq
    cfg, store, uni = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    proxy = cfg["universe"]["market_proxy"]
    panel = store.load(codes=uni["code"].tolist() + [proxy], clean=False, drop_closed=True)
    c = panel["close"]
    old, new = bad_mask(c, "old"), bad_mask(c, "new")
    extra, fewer = new & ~old, old & ~new
    splits = {}
    if store.has_splits():
        have = set(pq.read_schema(store._path("splits")).names)
        sp = pd.read_parquet(store._path("splits"), columns=[x for x in c.columns if x in have])
        sp.index = pd.to_datetime(sp.index)
        for x in sp.columns:
            ev = sp[x].dropna()
            ev = ev[(ev > 0) & (ev != 1)]
            if len(ev):
                splits[x] = ev
    D = classify(c, extra, splits)
    F = fewer.stack()
    F = F[F].reset_index()
    F.columns = ["date", "code", "x"]
    D.to_parquet(o / "drops.parquet")
    F[["date", "code"]].to_parquet(o / "fewer.parquet")
    res = dict(n_old=int(old.to_numpy().sum()), n_new=int(new.to_numpy().sum()), extra=int(extra.to_numpy().sum()),
               fewer=int(fewer.to_numpy().sum()), by_cat=D.groupby("cat").size().to_dict() if len(D) else {},
               codes_with_splits=len(splits), shape=list(c.shape), first=str(c.index.min().date()), last=str(c.index.max().date()))
    (o / "masks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("=====MASKS===== " + json.dumps(res, ensure_ascii=False), flush=True)


def prep(out: str) -> None:
    from kabuscout import pool, snapshot
    cfg, store, uni = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    pl = pool.build_full(store, cfg, uni)
    pl.to_parquet(o / "pool.parquet", compression="zstd")
    print(f"=====PREP===== pool_version={pool.POOL_VERSION} " + json.dumps(snapshot.fingerprint(pl), default=str), flush=True)


def _simulate_logging_holdings():
    """backtest.simulate と同じ中身で、買った銘柄（約定の日の番号・手仕舞いの日の番号）を記録する版。判定は変えない。"""
    from kabuscout import backtest
    src = inspect.getsource(backtest.simulate)
    line = '            held.add(r["code"])\n'
    assert src.count(line) == 1, "simulate の形が変わった"
    src = src.replace(line, '            _HELD.append((r["code"], i + 1, i + int(r["exit_days"])))\n' + line)
    ns = dict(backtest.__dict__)
    ns["_HELD"] = []
    exec(compile(src, backtest.__file__, "exec"), ns)
    return ns["simulate"], ns["_HELD"]


def run(seed: int, pool_file: str, out: str) -> None:
    from kabuscout import backtest, learner
    from kabuscout.pipeline import dataset
    cfg, store, _ = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    ds = dataset(cfg, pd.read_parquet(pool_file))
    p = dict(learner.model_params(cfg), random_state=seed)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, order="stable")
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    top2 = pd.concat([learner.order_by(g, "prob").head(2)[["date", "code"]] for _, g in pr.groupby("date")], ignore_index=True)
    top2.to_parquet(o / f"top2_{seed}.parquet")
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    sim, held = _simulate_logging_holdings()
    r = sim(pr, cal, cfg, "ai")
    rows = [dict(code=c, date=cal[t]) for c, a, b in held for t in range(a, min(b, len(cal) - 1) + 1)]
    H = pd.DataFrame(rows).drop_duplicates()
    H.to_parquet(o / f"held_{seed}.parquet")
    st = backtest._stats(r["equity"], r["trades"])
    print(f"=====RUN {seed}===== trades={st['trades']} cagr={st['cagr']:.4f} buys={len(held)} held_rows={len(H)} top2_days={top2['date'].nunique()}", flush=True)


def report(d: str) -> None:
    D = Path(d)
    drops = pd.read_parquet(next(D.rglob("drops.parquet")))
    fewer = pd.read_parquet(next(D.rglob("fewer.parquet")))
    held = pd.concat([pd.read_parquet(p).assign(seed=p.stem.split("_")[1]) for p in sorted(D.rglob("held_*.parquet"))], ignore_index=True)
    top2 = pd.concat([pd.read_parquet(p).assign(seed=p.stem.split("_")[1]) for p in sorted(D.rglob("top2_*.parquet"))], ignore_index=True)
    key = lambda df: set(zip(df["code"].astype(str), pd.to_datetime(df["date"])))
    hk, tk = key(held), key(top2)
    drops["k"] = list(zip(drops["code"].astype(str), pd.to_datetime(drops["date"])))
    drops["held"] = drops["k"].isin(hk)
    drops["top2"] = drops["k"].isin(tk)
    tab = {c: dict(bars=int((drops["cat"] == c).sum()), held=int(drops.loc[drops["cat"] == c, "held"].sum()),
                   top2=int(drops.loc[drops["cat"] == c, "top2"].sum()),
                   codes=int(drops.loc[drops["cat"] == c, "code"].nunique())) for c in CATS}
    n = len(drops)
    a = tab["a_level"]
    stop = bool(n and a["bars"] >= 0.5 * n and (a["held"] + a["top2"]) > 0)
    hits = drops[drops["held"] | drops["top2"]].sort_values(["cat", "date", "code"])
    res = dict(extra_bars=n, fewer_bars=len(fewer), table=tab, a_share=a["bars"] / n if n else None,
               verdict="STOP_PR70" if stop else "PROCEED_TO_MERGE_DECISION",
               seeds_held=sorted(held["seed"].unique().tolist()), seeds_top2=sorted(top2["seed"].unique().tolist()),
               hits=hits[["cat", "date", "code", "run_start", "run_len", "ratio", "held", "top2"]].head(300).astype({"date": str, "run_start": str}).to_dict("records"),
               a_sample=drops[drops["cat"] == "a_level"].drop_duplicates(["code", "run_start"]).head(40)[["code", "run_start", "run_len", "ratio"]]
               .astype({"run_start": str}).to_dict("records"))
    print("=====DROPS_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====DROPS_END=====")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "masks":
        masks(sys.argv[2])
    elif c == "prep":
        prep(sys.argv[2])
    elif c == "run":
        run(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif c == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
