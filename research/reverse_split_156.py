"""上場廃止に伴う極端な株式併合（2997・3676）が、学習と研究に入ったかの調べ（JOURNAL §156、読むだけ）。

  python research/reverse_split_156.py count                    # 行数・ret の大きさ・切り詰めの線・ほかの銘柄・口座・autotrade
  python research/reverse_split_156.py at | rebuild1211         # autotrade だけ | 12/11 の学び直しの組み直し
  python research/reverse_split_156.py plans ARM CUTOFF                       # 売買ルールの研究（research.plan_search）をやり直す
  python research/reverse_split_156.py wf ARM FEATS PARAMS SEED # 過去ペーパートレード1本（種7本・特徴量・モデル設定の比較の部品）

ARM: asis = 当時のまま / excl = 2銘柄の行を除く / fix = 行は残し、株価がその比で調整されていない分割の比を使わない。
キャッシュの写し（ワークフローの中の data/）だけで動かし、保存しない。結果は1行の JSON（RS156_…）でログに出す。
"""
from __future__ import annotations

import json
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kabuscout import backtest, learner, ledger, pipeline, research  # noqa: E402
from kabuscout.config import load_config  # noqa: E402
from kabuscout.data import PriceStore  # noqa: E402

BAD = ["2997", "3676"]
_ORIG = PriceStore.split_factor


def out(tag: str, obj) -> None:
    print(f"RS156_{tag} " + json.dumps(obj, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)), flush=True)


def _fixed(self, index, codes):
    """2銘柄だけ、株価が調整されていない併合（比が 1/100 より小さい）を除いた倍率。ほかの分割はそのまま使う。"""
    f = _ORIG(self, index, codes)
    sp = self._raw("splits")
    for c in [c for c in BAD if c in f.columns and c in sp.columns]:
        x = pd.Series(1.0, index=index)
        for d, r in sp[c].dropna().items():
            if r >= 1 / 100 and r != 1:
                x[index < d] *= float(r)
        f[c] = x.to_numpy()
    return f


def set_arm(arm: str) -> None:
    PriceStore.split_factor = _fixed if arm == "fix" else _ORIG


def pool_of(cfg: dict, arm: str) -> pd.DataFrame:
    pl = pd.read_parquet(cfg["data"]["pool_path"])
    return pl[~pl["code"].isin(BAD)].reset_index(drop=True) if arm == "excl" else pl


def q(x) -> list[float]:
    return [float(v) for v in pd.Series(x).quantile([0.01, 0.99])]


# ---------------------------------------------------------------- count
def split_events(store: PriceStore, pl: pd.DataFrame) -> None:
    """分割・併合の記録のうち、保存した株価がその比で調整されていないもの（前後の終値の比が 1/比 に近い）と、極端なもの。"""
    sp, c = store._raw("splits"), store._raw("close")
    n_pool = pl["code"].value_counts()
    n_all, odd = 0, []
    for code in sp.columns:
        ev = sp[code].dropna()
        ev = ev[(ev > 0) & (ev != 1)]
        s = c[code].dropna() if code in c else pd.Series(dtype=float)
        for d, r in ev.items():
            n_all += 1
            r = float(r)
            b, a = s[s.index < d], s[s.index >= d]
            jump = float(a.iloc[0] / b.iloc[-1]) if len(a) and len(b) else None
            # 未調整なら 前後の比 ≈ 1/比。比が 1.5 倍より小さい分割は値動きと見分けにくいので、極端なもの以外は数えない
            unadj = bool(jump and abs(np.log(r)) > np.log(1.5) and abs(np.log(jump * r)) < 0.5 * abs(np.log(r)))
            if unadj or not (1 / 100 <= r <= 100) or (r < 1 and not len(a)):
                odd.append(dict(code=code, date=str(d.date()), ratio=r, before=float(b.iloc[-1]) if len(b) else None,
                                before2=float(b.iloc[-2]) if len(b) > 1 else None, after=float(a.iloc[0]) if len(a) else None,
                                unadjusted=unadj, pool_rows=int(n_pool.get(code, 0)),
                                last_price=str(s.index.max().date()) if len(s) else None))
    small = sorted(((float(v), str(d.date()), k) for k in sp.columns for d, v in sp[k].dropna().items() if 0 < v <= 0.1))[:40]
    out("SPLITS", dict(events=n_all, odd=odd, smallest=small, bad_events={k: {str(d.date()): float(v) for d, v in sp[k].dropna().items()
                                                                       if v not in (0, 1)} for k in BAD if k in sp}))


def slip_share(cfg: dict, store: PriceStore, ds: pd.DataFrame) -> None:
    """全銘柄で、1ティックが約定値の何割になるか（極端なもの）。"""
    from kabuscout.risk import tick_size
    codes = sorted(ds["code"].unique())
    c = store.load(codes=codes)["close"].ffill(limit=5)
    f = store.split_factor(c.index, c.columns)
    ti, ci = c.index.get_indexer(ds["date"]), c.columns.get_indexer(ds["code"])
    e, fac = ds["entry"].to_numpy("float64"), f.to_numpy()[np.minimum(ti + 1, len(c) - 1), ci]
    share = tick_size(np.nan_to_num(e, nan=1000.0) * fac) / fac / e
    x = ds[["code", "date"]].assign(share=share, px=e * fac, fac=fac)
    x = x[np.isfinite(x["share"])]
    out("SLIP", dict(rows=len(x), over={str(t): int((x["share"] > t).sum()) for t in (0.01, 0.02, 0.05, 0.1, 1.0)},
                     px_under100=int((x["px"] < 99.5).sum()),
                     by_code={k: dict(n=len(g), max_share=g["share"].max(), min_px=g["px"].min(), fac=[g["fac"].min(), g["fac"].max()])
                              for k, g in x[(x["share"] > 0.02) | (x["px"] < 90)].groupby("code")}))


def describe(d: pd.DataFrame, col: str) -> dict:
    r = d[col].astype(float)
    lo, hi = d[r < -1], d[r > 1]
    return dict(rows=len(d), nan=int(r.isna().sum()), below_m1=len(lo), min=r.min(), max=r.max(), over_p1=len(hi),
                below_by_code=lo["code"].value_counts().to_dict(), over_by_code=hi["code"].value_counts().head(15).to_dict(),
                q=q(r), mean=r.mean())


def count(key: str) -> None:
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    pl = pool_of(cfg, "asis")
    out("POOL", dict(key=key, rows=len(pl), last=str(pl["date"].max().date()), complete=int(pl["complete"].sum()),
                     ret=describe(pl[pl["complete"]], "ret"),
                     bad={k: dict(rows=len(g), complete=int(g["complete"].sum()), first=str(g["date"].min().date()), last=str(g["date"].max().date()),
                                  ret=[g["ret"].min(), g["ret"].max()], close=[g["close"].min(), g["close"].max()])
                          for k, g in pl[pl["code"].isin(BAD)].groupby("code")}))
    split_events(store, pl)
    ds = pipeline.dataset(cfg, pl)
    out("DS", dict(rows=len(ds), complete=int(ds["complete"].sum()), bad={k: int((ds["code"] == k).sum()) for k in BAD},
                   plans=cfg["labeling"].get("per_strategy"), glob={k: cfg["labeling"][k] for k in ("tp_atr", "sl_atr", "horizon_days")}))
    slip_share(cfg, store, ds[ds["complete"]])
    base = ds[ds["complete"]]
    arms = {}
    for arm in ("asis", "fix"):
        set_arm(arm)
        d = learner.with_plan_outcomes(base, cfg)
        arms[arm] = learner.order_rows(d[d["complete_plan"]])
    set_arm("asis")
    a, f = arms["asis"], arms["fix"]
    arms["excl"] = a[~a["code"].isin(BAD)].reset_index(drop=True)
    if not (a[["date", "code"]].to_numpy() == f[["date", "code"]].to_numpy()).all():
        raise SystemExit("asis と fix で行が違う")
    out("PLAN", {k: describe(v, "ret_plan") for k, v in arms.items()})
    ch = a.assign(fix=f["ret_plan"], lab_fix=f["label_plan"])
    ch = ch[~np.isclose(ch["ret_plan"], ch["fix"], atol=1e-7, equal_nan=True)]
    out("CHANGED", dict(rows=len(ch), codes=ch["code"].value_counts().to_dict(),
                        sample=ch.sort_values("ret_plan")[["date", "code", "strategies", "entry", "ret_plan", "fix", "exit_plan"]].head(12).to_dict("records")))
    for k, g in a[a["code"].isin(BAD)].groupby("code"):
        out("BADROWS", dict(code=k, n=len(g), below_m1=int((g["ret_plan"] < -1).sum()), min=g["ret_plan"].min(), median_bad=g.loc[g["ret_plan"] < -1, "ret_plan"].median(),
                            by_year=g["date"].dt.year.value_counts().sort_index().to_dict(),
                            by_year_bad=g.loc[g["ret_plan"] < -1, "date"].dt.year.value_counts().sort_index().to_dict()))
    # その日の候補内の順位（rank の学習目標）が変わった行
    ra, rf = (x.groupby("date")["ret_plan"].rank(pct=True) for x in (a, f))
    dr = (ra - rf).abs()
    out("RANK", dict(rows_changed=int((dr > 1e-12).sum()), days=int(a.loc[dr > 1e-12, "date"].nunique()), max=dr.max(), mean_changed=dr[dr > 1e-12].mean()))
    # 学び直し（learner.train）と同じ区切りでの線・全体の平均。12/11 は「3676 だけ・12/11 まで」で組み直す（当時のキャッシュは無い）
    H = learner.plan_horizon(cfg)

    def cut(x):
        dates = np.array(sorted(x["date"].unique()))
        split = dates[int(len(dates) * (1 - cfg["learning"]["holdout_fraction"]))]
        tr, ho = x[x["date"] < dates[max(0, np.searchsorted(dates, split) - H)]], x[x["date"] >= split]
        t2 = ho["ret_plan"]
        return dict(split=str(split)[:10], n=len(x), q_final=q(x["ret_plan"]), q_train=q(tr["ret_plan"]), ho_n=len(ho), ho_base=t2.mean(),
                    ho_bad=int(ho["code"].isin(BAD).sum()), ho_below=int((t2 < -1).sum()))
    out("TRAINCUT", {k: cut(v) for k, v in arms.items()})
    only = a.assign(ret_plan=np.where(a["code"] == "2997", f["ret_plan"], a["ret_plan"]))
    out("TRAINCUT_1211", {k: cut(x[x["date"] <= "2026-12-11"]) for k, x in (("asis_3676only", only), ("fix", f))})
    out("WFCUT", {str(y): {k: q(v.loc[v["date"] < np.sort(v.loc[v["date"] < f"{y}-01-01", "date"].unique())[-H], "ret_plan"]) for k, v in arms.items()}
                  for y in range(cfg["backtest"]["start_year"], int(a["date"].dt.year.max()) + 1)})
    # 口座・通知・記録に2銘柄が出てくるか
    con = sqlite3.connect(str(cfg["data"]["db_path"]))
    hit = {}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        if "code" in cols:
            dc = next((c for c in ("date", "signal_date", "updated") if c in cols), cols[0])
            r = con.execute(f"SELECT code, COUNT(*), MIN({dc}), MAX({dc}) FROM {t} WHERE code IN ('2997','3676') GROUP BY code").fetchall()
            if r:
                hit[t] = r
    out("DB", hit)
    for t in hit:
        if "position" in t or t == "signals":
            cur = con.execute(f"SELECT * FROM {t} WHERE code IN ('2997','3676')")
            cols = [x[0] for x in cur.description]
            for r in cur.fetchall()[:20]:
                out("DBROW", dict(table=t, **{k: (v[:60] if isinstance(v, str) else v) for k, v in zip(cols, r)}))
    models = con.execute("SELECT version, data_end, n_train, active, metrics FROM models ORDER BY version DESC LIMIT 8").fetchall()
    out("MODELS", [dict(version=m[0], data_end=m[1], n=m[2], active=m[3], **{k: json.loads(m[4]).get(k) for k in ("auc", "base_ret", "daily_top_ret", "alpha", "verdict")}) for m in models])
    root = cfg["data"]["db_path"].parent
    sc = {}
    for p in sorted((root / "scored").glob("*.parquet")):
        z = pd.read_parquet(p)
        z = z[z["code"].astype(str).isin(BAD)]
        if len(z):
            sc[p.name] = z[["code", "live_rank"]].to_dict("records")
    out("SCORED", sc)
    out("SHADOW", {str(p.relative_to(root)): p.stat().st_size for p in sorted(root.glob("**/*shadow*")) if p.is_file()})
    autotrade_part(cfg, root)


def autotrade_part(cfg: dict, root: Path) -> None:
    from autotrade import data as D
    ad = root / "autotrade"
    out("AT_STATE", {p.name: [k for k in BAD if f'"{k}"' in p.read_text() or f" {k} " in p.read_text()] for p in sorted(ad.glob("*.json"))})
    try:
        import joblib
        b = joblib.load(ad / "model.joblib")
        out("AT_MODEL", dict(trained=b["trained"], data_through=b["data_through"]))
    except Exception as e:
        out("AT_MODEL", dict(error=str(e)))
    res = {}
    for arm in ("asis", "fix"):
        set_arm(arm)
        ds, mk, _ = D.build(cfg, horizons=(5,))
        res[arm] = ds[["date", "code", "elig", "fwd5", "y5", "raw_close"]]
        r = ds["fwd5"].dropna()
        z = ds[ds["code"].isin(BAD)]
        ex = ds.loc[ds["fwd5"].abs() > 1, "code"].value_counts()
        out("AT", dict(arm=arm, rows=len(ds), elig=int(ds["elig"].sum()), fwd=[r.min(), r.max()], below_m1=int((r < -1).sum()), over_p1=ex.head(10).to_dict(),
                       bad={k: dict(rows=len(g), elig=int(g["elig"].sum()), fwd=int(g["fwd5"].notna().sum()), fwd_range=[g["fwd5"].min(), g["fwd5"].max()],
                                    raw=[g["raw_close"].min(), g["raw_close"].max()], last=str(g["date"].max().date())) for k, g in z.groupby("code")}))
        del ds, mk
    set_arm("asis")
    a, f = res["asis"], res["fix"]
    same = len(a) == len(f)
    d = (a["y5"] - f["y5"]).abs() if same else None
    out("AT_DIFF", dict(same_rows=same, y5_changed=int((d > 1e-7).sum()) if same else None, y5_max=d.max() if same else None,
                        lost_rows=int((a["y5"].isna() & f["y5"].notna()).sum()) if same else None))


def upcoming() -> None:
    """これから上場廃止になる銘柄（12/22 時点の alerts と universe）の、シグナル表に残っている古い行の数。同じことが次に起きる大きさの見積もり。"""
    from kabuscout import alerts
    from kabuscout.strategies import plan_for
    cfg = load_config()
    al = alerts.load(cfg, pd.Timestamp("2026-12-22")) or {}
    ds = pipeline.dataset(cfg, pool_of(cfg, "asis"))
    lab = cfg["labeling"]
    glob = (lab["tp_atr"], lab["sl_atr"], lab["horizon_days"])
    res = []
    for c, why in al.items():
        g = ds[(ds["code"] == c) & ds["complete"]]
        own = [tuple(plan_for(k.split(","), lab)[x] for x in ("tp_atr", "sl_atr", "horizon_days")) != glob for k in g["strategies"]]
        res.append(dict(code=c, why=why, ds_rows=len(g), own_plan_rows=int(sum(own))))
    out("NEXT", res)
    # 株式併合で上場廃止になる銘柄を1つずつ、3676 と同じ形（株価は未調整・比だけが入る）と仮定して、学び直しの線がどれだけ動くか
    H, base = learner.plan_horizon(cfg), ds[ds["complete"]]
    store = PriceStore(cfg["data"]["price_dir"])
    c, sp = store._raw("close"), store._raw("splits")

    def run(codes):
        def f(self, index, cs):
            x = _ORIG(self, index, cs)
            for k in codes:
                if k in x.columns:
                    x[k] = x[k] * 3e-7
            return x
        PriceStore.split_factor = f if codes else _ORIG
        d = learner.with_plan_outcomes(base, cfg)
        d = learner.order_rows(d[d["complete_plan"]])
        dates = np.array(sorted(d["date"].unique()))
        split = dates[int(len(dates) * (1 - cfg["learning"]["holdout_fraction"]))]
        tr, ho = d[d["date"] < dates[max(0, np.searchsorted(dates, split) - H)]], d[d["date"] >= split]
        return d, dict(codes=codes, q_final=q(d["ret_plan"]), q_train=q(tr["ret_plan"]), ho_base=ho["ret_plan"].mean(), below_m1=int((d["ret_plan"] < -1).sum()),
                       ho_below=int((ho["ret_plan"] < -1).sum()), min=d["ret_plan"].min())
    d0, r0 = run([])
    out("NEXT_SIM", r0)
    k0 = d0.groupby("date")["ret_plan"].rank(pct=True)
    todo = [x["code"] for x in res if "株式併合" in x["why"]]
    for codes in [[k] for k in todo] + [todo]:
        d1, r1 = run(codes)
        dr = (d1.groupby("date")["ret_plan"].rank(pct=True) - k0).abs() if len(d1) == len(d0) else pd.Series(dtype=float)
        out("NEXT_SIM", dict(r1, rank_rows=int((dr > 1e-12).sum()), total=len(d1), why=[x["why"] for x in res if x["code"] in codes],
                             tail={k: {str(i.date()): float(v) for i, v in c[k].dropna().tail(3).items()} for k in codes if k in c},
                             splits={k: {str(i.date()): float(v) for i, v in sp[k].dropna().items() if v not in (0, 1)} for k in codes if k in sp}))


def rebuild1211() -> None:
    """12/11 の学び直し（v20261211-1706）の組み直し。当時のキャッシュは無いので、当時のコード（557f3a7）と 12/18 の株価を 12/11 までに
    切ったもので、(1) 併合の前に作られた表（12/9 に全部作り直したもの）→ (2) 12/11 の直近200日の作り直し（足切りが効く）→ (3) 結果の計算、の順にたどる。
    当時の記録（models 表の行数 828,286・全体の平均 +0.38017%）と比べる。適時開示・決算などは 12/18 のものなので、行数は少し違ってよい。"""
    from kabuscout import data, pool
    from kabuscout.db import connect
    cfg = load_config()
    end = pd.Timestamp("2026-12-11")
    for p in Path(cfg["data"]["price_dir"]).glob("*.parquet"):
        t = pd.read_parquet(p)
        t.index = pd.to_datetime(t.index)
        t[t.index <= end].to_parquet(p, compression="zstd")
    store = PriceStore(cfg["data"]["price_dir"])
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    set_arm("fix")
    pl = pool.build_full(store, cfg, uni)
    n0 = pl["code"].isin(BAD).sum()
    set_arm("asis")
    _, pl = pool.refresh(store, cfg, uni, end)
    ds = pipeline.dataset(cfg, pl)
    base = ds[ds["complete"]]
    from kabuscout.strategies import plan_for
    lab = cfg["labeling"]
    b = base[base["code"] == "3676"]
    pf = b["strategies"].map(lambda k: str({x: plan_for(k.split(","), lab)[x] for x in ("tp_atr", "sl_atr", "horizon_days")}))
    out("R11_ROWS", dict(pool_bad_before=int(n0), pool_bad=pl.loc[pl["code"].isin(BAD), "code"].value_counts().to_dict(), ds=len(ds), complete=len(base),
                         ds_3676=len(b), first=str(b["date"].min().date()), last=str(b["date"].max().date()), plans=pf.value_counts().to_dict(),
                         recorded=dict(ds=830512, complete=829191, n_train=828286, base_ret=0.0038017308594103234)))
    H = learner.plan_horizon(cfg)
    res = {}
    for arm in ("asis", "fix"):
        set_arm(arm)
        d = learner.with_plan_outcomes(base, cfg)
        z = d[d["code"] == "3676"]
        d = learner.order_rows(d[d["complete_plan"]])
        res[arm] = d
        dates = np.array(sorted(d["date"].unique()))
        split = dates[int(len(dates) * (1 - cfg["learning"]["holdout_fraction"]))]
        tr, ho = d[d["date"] < dates[max(0, np.searchsorted(dates, split) - H)]], d[d["date"] >= split]
        out("R11", dict(arm=arm, n_train=len(d), dropped_3676=int((~z["complete_plan"]).sum()), split=str(split)[:10], ho_n=len(ho),
                        ho_base=ho["ret_plan"].mean(), ho_base_excl=ho.loc[~ho["code"].isin(BAD), "ret_plan"].mean(), ho_3676=int((ho["code"] == "3676").sum()),
                        all=describe(d, "ret_plan"), q_train=q(tr["ret_plan"]), r3676=describe(d[d["code"] == "3676"], "ret_plan"),
                        by_year_bad=d.loc[d["ret_plan"] < -1, "date"].dt.year.value_counts().sort_index().to_dict()))
    set_arm("asis")
    a = res["asis"]
    out("R11_SAMPLE", a[a["ret_plan"] < -1].sort_values("ret_plan")[["date", "code", "strategies", "entry", "atr", "ret_plan", "exit_plan"]].head(8).to_dict("records"))
    ex = a[~a["code"].isin(BAD)]
    out("R11_EXCL", dict(n=len(ex), q=q(ex["ret_plan"])))
    if len(res["fix"]) == len(a):
        x, y = a["ret_plan"].groupby(a["date"]).rank(pct=True), res["fix"]["ret_plan"].groupby(res["fix"]["date"]).rank(pct=True)
        dr = (x - y).abs()
        out("R11_RANK", dict(rows=int((dr > 1e-12).sum()), days=int(a.loc[dr > 1e-12, "date"].nunique()), max=dr.max()))


# ---------------------------------------------------------------- 売買ルールの研究
class _NoRec:
    def __init__(self, *a, **k): pass
    def add(self, *a, **k): pass
    def flush(self): pass


def plans(arm: str, cutoff: str) -> None:
    """12/19 の plan_search と同じ計算。その週の試行の記録（cutoff 以後）を写しの DB から消して、累計の試行回数を当時と同じにする。"""
    set_arm(arm)
    cfg = load_config()
    pl = pool_of(cfg, arm)
    con = sqlite3.connect(str(cfg["data"]["db_path"]))
    n = con.execute("DELETE FROM research_log WHERE run_at >= ?", (cutoff,)).rowcount
    d = pl[pl["complete"]]
    dates = np.array(sorted(d["date"].unique()))
    vault = dates[-cfg["research"]["vault_days"]]
    ledger.Recorder = _NoRec
    research._ledger_plan = lambda *a, **k: None
    from kabuscout.strategies import load_params
    r = research.plan_search(con, cfg, pl, load_params(pipeline.params_path(cfg)), vault, np.random.default_rng(0), 0)
    keep = ("incumbent", "inc_score", "inc_pos", "candidate", "cand_score", "t_stat", "t_needed", "adopted", "reason")
    out("PLANS", dict(arm=arm, deleted=n, vault=str(vault)[:10], rows=[dict(strategy="_plan", **{k: r[k] for k in keep})]
                      + [dict(strategy=x["strategy"], **{k: x[k] for k in keep}) for x in r["per_strategy"]]))


# ---------------------------------------------------------------- 過去ペーパートレード1本
def wf(arm: str, feats: str, params: str, seed: int) -> None:
    """backtest.seed_drawdowns と research._wf_row の1本分。"""
    set_arm(arm)
    from kabuscout.edinet import FIN_FEATURES
    from kabuscout.indicators import CANDIDATE_FEATURES
    from kabuscout.snapshot import log_fp
    cfg = load_config()
    ds = pipeline.dataset(cfg, pool_of(cfg, arm))
    log_fp(ds, "rs156")
    base = learner.model_features(cfg)
    add = {"inc": [], "px": CANDIDATE_FEATURES, "fin": FIN_FEATURES}[feats]
    p0 = learner.model_params(cfg) if params == "inc" else learner.CANDIDATES[int(params)]
    out("PARAMS", dict(params=p0, inc=learner.model_params(cfg), feats=len(base) + len([f for f in add if f not in base])))
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=dict(p0, random_state=42 + seed),
                               features=base + [f for f in add if f not in base] if add else None)
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index
    cal = m[m >= pr["date"].min()]
    r = backtest.simulate(pr, cal, cfg, "ai")
    eq, st, si = r["equity"], backtest._stats(r["equity"], r["trades"]), backtest.period_stats(r, backtest.BASE_START)
    vs = m[-cfg["research"]["vault_days"]]
    s_, vt = eq[eq.index < vs], eq[eq.index >= vs]
    yr = {int(y): float(g.iloc[-1] / (s_[s_.index.year < y].iloc[-1] if (s_.index.year < y).any() else s_.iloc[0]) - 1) for y, g in s_.groupby(s_.index.year)}
    x = backtest._stats(s_)
    t = r["trades"]
    stored = None
    if feats == "inc" and params == "inc":
        try:
            js = json.loads((cfg["data"]["db_path"].parent / "stop_seeds.json").read_text())
            stored = dict(created=js["created"], **next(z for z in js["seeds"] if z["seed"] == 42 + seed))
        except Exception as e:
            stored = str(e)
    out("WF", dict(arm=arm, feats=feats, params=params, seed=42 + seed, cagr=st["cagr"], max_dd=st["max_dd"], trades=st["trades"], since_cagr=si["cagr"],
                   since_max_dd=si["max_dd"], pre_cagr=x["cagr"], pre_dd=x["max_dd"], vault=float(vt.iloc[-1] / vt.iloc[0] - 1), yearly=yr, stored=stored,
                   bad_trades=t[t["code"].isin(BAD)].astype(str).to_dict("records") if "code" in t else None, trade_cols=list(t.columns)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = sys.argv[1:]
    if a[0] == "count":
        count(a[1])
    elif a[0] == "rebuild1211":
        rebuild1211()
    elif a[0] == "upcoming":
        upcoming()
    elif a[0] == "at":
        c0 = load_config()
        autotrade_part(c0, c0["data"]["db_path"].parent)
    elif a[0] == "plans":
        plans(a[1], a[2])
    else:
        wf(a[1], a[2], a[3], int(a[4]))
