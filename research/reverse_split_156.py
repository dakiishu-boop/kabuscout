"""上場廃止に伴う極端な株式併合（2997・3676）が、学習と研究に入ったかの調べ（JOURNAL §156、読むだけ）。

  python research/reverse_split_156.py count                    # 行数・ret の大きさ・切り詰めの線・ほかの銘柄・口座・autotrade
  python research/reverse_split_156.py at | rebuild1211         # autotrade だけ | 12/11 の学び直しの組み直し
  python research/reverse_split_156.py plans ARM CUTOFF                       # 売買ルールの研究（research.plan_search）をやり直す
  python research/reverse_split_156.py checka                   # 直し方の案 (a) で変わる行が、極端な併合の行だけか
  python research/reverse_split_156.py ledgerv ARM              # 試行台帳の 12/19 の行を計算し直し、V と合格の線がどれだけ動くか
  python research/reverse_split_156.py checkprod FILE           # 直す前（この枝）と直した後（FILE の learner.py）の本番のコードを、全部の行 × 全部のルールで比べる
  python research/reverse_split_156.py a2                       # その日の daily で、併合の比が入ったか・壊れた損益が出ていないか
  python research/reverse_split_156.py b1 | b2                  # 掃除されずに読まれる最後の終値: かかる行と口座 | 過去の検証への影響
  python research/reverse_split_156.py hold SEED [hyp] | kuji0  # 12/22 以降の廃止の銘柄の保有と12月の大きな動き | くじ0 の差の原因
  python research/reverse_split_156.py ratio | fclose           # 4722 の比が入ったと仮定して a2 | 試行台帳用の終値が読む行
  python research/reverse_split_156.py athash                   # autotrade の学習データの指紋（直す前と後の枝で同じか）
  python research/reverse_split_156.py wf ARM FEATS PARAMS SEED # 過去ペーパートレード1本（種7本・特徴量・モデル設定の比較の部品）

ARM: asis = 当時のまま / excl = 2銘柄の行を除く / fix = 行は残し、株価がその比で調整されていない分割の比を使わない
/ a = 直し方の案 (a)（1ティックが約定値の 10% を超える行だけ倍率を 1 にする）を、この道具の中だけで当てる。本番の learner.py は変えない。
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
_OUTCOMES = learner.outcomes
SLIP_MAX = 0.10  # 案 (a) の線: 1ティックが約定値のこの割合を超えたら、その行の倍率を使わない（実際の株価で 10円未満に当たる）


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


def tick_share(entry, fac):
    """1ティックが約定値の何割か（learner.outcomes の slip と同じ式）。"""
    from kabuscout.risk import tick_size
    return tick_size(np.nan_to_num(entry, nan=1000.0) * fac) / fac / entry


def _outcomes_a(p, *args, **kw):
    """案 (a) を当てた learner.outcomes。"""
    if p.get("fac") is not None:
        fac = np.nan_to_num(np.asarray(p["fac"], dtype="float64"), nan=1.0)
        p = dict(p, fac=np.where(tick_share(p["entry"], fac) > SLIP_MAX, 1.0, fac))
    return _OUTCOMES(p, *args, **kw)


def set_arm(arm: str) -> None:
    PriceStore.split_factor = _fixed if arm == "fix" else _ORIG
    learner.outcomes = _outcomes_a if arm == "a" else _OUTCOMES


def pool_of(cfg: dict, arm: str) -> pd.DataFrame:
    pl = pd.read_parquet(cfg["data"]["pool_path"])
    if arm in ("cut", "cut3", "cut2"):
        # シグナルの後の最長の保有日数（60本）までに段差がかかる行を除く。cut: 1日で3倍以上・3分の1以下の全部 / cut3: そのうち 2270・8766・2323 だけ /
        # cut2: 1.9倍以上・0.53倍以下で水準が戻らないものまで広げる（本物の値動きも混じる。結果がどれだけ動くかを見るため）
        ev, ec, cl = _errors(PriceStore(cfg["data"]["price_dir"]))
        if arm == "cut3":
            ec = ec[ec["code"].isin(["2270", "8766", "2323"])]
        if arm == "cut2":
            ec = _wide(cl)
        h = _cross(pl, ec, cl.index, np.full(len(pl), float(max(cfg["research"]["plan_grid"]["horizon_days"]))))
        out("CUT", dict(arm=arm, rows=len(pl), dropped=int(h.sum()), steps=len(ec), codes=pl.loc[h, "code"].value_counts().to_dict()))
        return pl[~h].reset_index(drop=True)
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


def _keep_evals(seen: list) -> None:
    """research._search_one に、評価の一覧を seen に残す1行だけを足す（判定は変えない）。"""
    import inspect
    src = inspect.getsource(research._search_one)
    mark = 'inc_e = next(e for e in evals if e["plan"] == inc)'
    if src.count(mark) != 1:
        raise SystemExit("_search_one の形が変わっている")
    research._SEEN = seen
    exec(compile(src.replace(mark, mark + "; _SEEN.append((key, evals, inc_e))"), "search_one_seen", "exec"), vars(research))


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
    # 金庫を開けた回数は research.run と同じ数え方（vault_n > 0 かつ run_at が金庫の始まり以後）。cutoff 以後の記録は上で消してある
    uses = con.execute("SELECT COUNT(*) FROM research_log WHERE vault_n > 0 AND run_at >= ?", (str(vault)[:10],)).fetchone()[0]
    log_ = con.execute("SELECT substr(run_at,1,10), strategy, vault_n, vault_uses FROM research_log WHERE vault_n > 0 AND run_at >= ? ORDER BY run_at", (str(vault)[:10],)).fetchall()
    margin = cfg["research"]["plan_vault_margin"] * uses
    out("PLANS_VAULT", dict(arm=arm, uses=uses, margin=margin, log=log_))
    seen: list = []
    _keep_evals(seen)
    r = research.plan_search(con, cfg, pl, load_params(pipeline.params_path(cfg)), vault, np.random.default_rng(0), uses)
    for key, evals, inc_e in seen:
        ok = [e for e in evals if e["score"]]
        rows = []
        for e in sorted(ok, key=lambda e: -e["score"]["median"])[:12]:
            both = ~np.isnan(e["yearly"]) & ~np.isnan(inc_e["yearly"])
            df = e["yearly"][both] - inc_e["yearly"][both]
            t = float(df.mean() / (df.std(ddof=1) / np.sqrt(len(df)))) if len(df) >= 3 and df.std(ddof=1) > 0 else 0.0
            rows.append(dict(plan=[e["plan"][x] for x in ("tp_atr", "sl_atr", "horizon_days")], median=e["score"]["median"], pos=e["score"]["pos"], t=t, years=int(both.sum()),
                             vault=e["vault"], vault_n=e["vault_n"], crisis=e["crisis"]))
        out("PLANS_TOP", dict(arm=arm, strategy=key, inc=dict(plan=list(inc_e["plan"].values()), median=inc_e["score"] and inc_e["score"]["median"], pos=inc_e["score"] and inc_e["score"]["pos"],
                                                             vault=inc_e["vault"], crisis=inc_e["crisis"]), vault_needed=(inc_e["vault"] or 0.0) + margin, top=rows))
    keep = ("incumbent", "inc_score", "inc_pos", "candidate", "cand_score", "t_stat", "t_needed", "vault_inc", "vault_cand", "vault_n", "adopted", "reason")
    out("PLANS", dict(arm=arm, deleted=n, vault=str(vault)[:10], rows=[dict(strategy="_plan", **{k: r[k] for k in keep})]
                      + [dict(strategy=x["strategy"], **{k: x[k] for k in keep}) for x in r["per_strategy"]]))


# ---------------------------------------------------------------- 直し方の案 (a) の確認
def _scaled(codes):
    """codes だけ、3676 と同じ大きさの比（0.0000003）が入ったと仮定した split_factor。"""
    def f(self, index, cs):
        x = _ORIG(self, index, cs)
        for k in codes:
            if k in x.columns:
                x[k] = x[k] * 3e-7
        return x
    return f


def checka(after=_outcomes_a) -> None:
    """案 (a) の前後で、表の全部の行 × 売買ルールの研究の全部のルールの結果を1行ずつ比べ、変わった行の銘柄と倍率を出す。
    そのあと、これから併合で廃止になる銘柄に極端な比が入ったと仮定し、(a) で併合が無いときの値に戻るかを見る。"""
    from kabuscout import alerts
    cfg = load_config()
    lab, grid = cfg["labeling"], cfg["research"]["plan_grid"]
    pl = pool_of(cfg, "asis")
    rows = pl[["date", "code", "atr"]]
    plans_ = [(t, s, h) for t in grid["tp_atr"] for s in grid["sl_atr"] for h in grid["horizon_days"]]
    for e in [lab] + list((lab.get("per_strategy") or {}).values()):
        k = (e["tp_atr"], e["sl_atr"], e["horizon_days"])
        plans_ += [k] if k not in plans_ else []
    store = PriceStore(cfg["data"]["price_dir"])
    px = store.load(codes=sorted(rows["code"].unique()))
    c = px["close"].ffill(limit=5)
    o, h, l = (px[k].fillna(c) for k in ("open", "high", "low"))
    ti, ci = c.index.get_indexer(rows["date"]), c.columns.get_indexer(rows["code"])
    ok = (ti >= 0) & (ci >= 0)
    rows, ti, ci = rows[ok].reset_index(drop=True), ti[ok], ci[ok]
    p = learner.forward_paths(*(x.to_numpy("float32") for x in (o, h, l, c)), ti, ci, max(x[2] for x in plans_),
                              fac=store.split_factor(c.index, c.columns).to_numpy())
    del px, c, o, h, l
    atr = rows["atr"].to_numpy("float64")
    fac = np.nan_to_num(np.asarray(p["fac"], dtype="float64"), nan=1.0)
    share = tick_share(p["entry"], fac)
    over = share > SLIP_MAX
    fin = np.isfinite(share)
    out("A_SHARE", dict(rows=len(rows), over=int(over.sum()), over_codes=rows.loc[over, "code"].value_counts().to_dict(),
                        over_fac_max=fac[over].max() if over.any() else None, over_share_min=share[over].min() if over.any() else None,
                        max_not_over=share[fin & ~over].max(), above_2pct_not_over=int((share[fin & ~over] > 0.02).sum()),
                        extreme_fac_rows=int((fac < 1 / 100).sum()), extreme_fac_not_over=int(((fac < 1 / 100) & ~over).sum()),
                        extreme_fac_not_over_codes=rows.loc[(fac < 1 / 100) & ~over, "code"].value_counts().to_dict()))
    changed = np.zeros(len(rows), bool)
    per, below = [], [0, 0]
    for (kt, ks, hz) in plans_:
        a = _OUTCOMES(p, atr, kt, ks, hz, stop=lab.get("stop_mode", "intraday"))
        b = after(p, atr, kt, ks, hz, stop=lab.get("stop_mode", "intraday"))
        d = np.zeros(len(rows), bool)
        for k in ("entry", "tp", "sl", "label", "ret", "exit_days", "complete"):
            x, y = np.asarray(a[k], dtype="float64"), np.asarray(b[k], dtype="float64")
            d |= ~((x == y) | (np.isnan(x) & np.isnan(y)))
        changed |= d
        per.append(int(d.sum()))
        below[0] += int((a["ret"][a["complete"]] < -1).sum())
        below[1] += int((b["ret"][b["complete"]] < -1).sum())
    out("A_CHANGED", dict(plans=len(plans_), rows=len(rows), changed=int(changed.sum()), codes=rows.loc[changed, "code"].value_counts().to_dict(),
                          fac_max=fac[changed].max() if changed.any() else None, outside_over=int((changed & ~over).sum()),
                          per_plan=[min(per), max(per)], below_m1_before=below[0], below_m1_after=below[1]))
    if after is not _outcomes_a:  # 本番のコードどうし。変わった行を全部出し、表・学び直しに使う行（ret・ret_plan）も比べる
        z = rows[changed].assign(share=share[changed], fac=fac[changed])
        out("P_ROWS", z.assign(date=z["date"].dt.strftime("%Y-%m-%d")).to_dict("records"))
        base = pipeline.dataset(cfg, pl)
        base = base[base["complete"]]
        d = []
        for f in (_OUTCOMES, after):
            learner.outcomes = f
            d.append(learner.with_plan_outcomes(base, cfg))
        learner.outcomes = _OUTCOMES
        same = {k: bool(d[0][k].equals(d[1][k])) for k in d[0].columns}
        out("P_TRAIN", dict(rows=len(base), columns=len(same), different=[k for k, v in same.items() if not v]))
        return
    # これから廃止になる銘柄に極端な比が入ったと仮定する
    al = alerts.load(cfg, pd.Timestamp("2026-12-22")) or {}
    todo = [k for k, w in al.items() if "株式併合" in w]
    base = pipeline.dataset(cfg, pl)
    base = base[base["complete"]]
    res = {}
    for name, codes, arm in (("今", [], "asis"), ("比が入る", todo, "asis"), ("比が入る+a", todo, "a")):
        set_arm(arm)
        PriceStore.split_factor = _scaled(codes) if codes else _ORIG
        d = learner.with_plan_outcomes(base, cfg)
        res[name] = d = learner.order_rows(d[d["complete_plan"]])
        dates = np.array(sorted(d["date"].unique()))
        ho = d[d["date"] >= dates[int(len(dates) * (1 - cfg["learning"]["holdout_fraction"]))]]
        out("A_SIM", dict(arm=name, codes=codes, rows=len(d), below_m1=int((d["ret_plan"] < -1).sum()), q=q(d["ret_plan"]), ho_base=ho["ret_plan"].mean()))
    set_arm("asis")
    a, b = res["今"], res["比が入る+a"]
    same = len(a) == len(b) and (a[["date", "code"]].to_numpy() == b[["date", "code"]].to_numpy()).all()
    if same:
        e = (a["ret_plan"] - b["ret_plan"]).abs()
        out("A_SIM_DIFF", dict(rows=int((e > 0).sum()), max=e.max(), codes=a.loc[e > 0, "code"].value_counts().to_dict()))
    else:
        out("A_SIM_DIFF", dict(same_rows=False))


def checkprod(path: str) -> None:
    import hashlib
    import importlib.util
    spec = importlib.util.spec_from_file_location("kabuscout.learner_after", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out("P_CODE", dict(before=hashlib.sha256(Path(learner.__file__).read_bytes()).hexdigest()[:16], after=hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16],
                       slip_max=m.SLIP_MAX))
    checka(m.outcomes)


def athash() -> None:
    import hashlib
    from autotrade import data as D
    ds, mk, _ = D.build(load_config(), horizons=(5,))
    h = {k: hashlib.sha256(pd.util.hash_pandas_object(ds[k], index=False).to_numpy().tobytes()).hexdigest()[:16] for k in ds.columns}
    out("AT_HASH", dict(learner=hashlib.sha256(Path(learner.__file__).read_bytes()).hexdigest()[:16], rows=len(ds), cols=len(h),
                        all=hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()[:16]))


def a2() -> None:
    """PR 96 のマージの後、その日の daily のキャッシュで、廃止になる銘柄の併合の比が入ったか・壊れた損益が出ていないかを見る。
    「直しなし」は本番の learner.outcomes の線（SLIP_MAX）を無限大にしたもの。"""
    from kabuscout import alerts
    from kabuscout.db import connect
    cfg = load_config()
    lab, grid = cfg["labeling"], cfg["research"]["plan_grid"]
    store = PriceStore(cfg["data"]["price_dir"])
    c, sp = store._raw("close"), store._raw("splits")
    pl = pool_of(cfg, "asis")
    al = alerts.load(cfg, c.index.max()) or {}
    todo = sorted({"4722", "3276", "4420", "4413", "4320"} | {k for k, w in al.items() if "株式併合" in w})
    out("A2_DATA", dict(last_price=str(c.index.max().date()), pool_last=str(pl["date"].max().date()), pool=len(pl), alerts=len(al), slip_max=learner.SLIP_MAX))
    for k in todo + BAD:
        ev = sp[k].dropna() if k in sp else pd.Series(dtype=float)
        s = c[k].dropna() if k in c else pd.Series(dtype=float)
        out("A2_CODE", dict(code=k, why=al.get(k), splits={str(i.date()): float(v) for i, v in ev.items() if v not in (0, 1)},
                            tail={str(i.date()): float(v) for i, v in s.tail(4).items()}, pool_rows=int((pl["code"] == k).sum())))
    cut = c.index.max() - pd.Timedelta(days=30)
    r = sp[sp.index >= cut].stack()
    r = r[(r > 0) & (r < 1 / 100)]
    out("A2_NEW_EXTREME", {f"{i[1]} {i[0].date()}": float(v) for i, v in r.items()})

    real, line = learner.outcomes, learner.SLIP_MAX

    def off(*a, **k):
        learner.SLIP_MAX = np.inf
        try:
            return real(*a, **k)
        finally:
            learner.SLIP_MAX = line
    base = pipeline.dataset(cfg, pl)
    base = base[base["complete"]]
    res = {}
    for name, f in (("直しなし", off), ("本番", real)):
        learner.outcomes = f
        d = learner.with_plan_outcomes(base, cfg)
        res[name] = d = d[d["complete_plan"]]
        bad = d[d["ret_plan"] < -1]
        out("A2_TRAIN", dict(arm=name, rows=len(d), below_m1=len(bad), codes=bad["code"].value_counts().to_dict(), min=d["ret_plan"].min(), mean=d["ret_plan"].mean(), max=d["ret_plan"].max(), max_ret=d["ret"].max(),
                             top=d.nlargest(5, "ret_plan")[["date", "code", "strategies", "ret_plan"]].astype(str).to_dict("records"),
                             ret_below_m1=int((d["ret"] < -1).sum())))
    learner.outcomes = real
    # 売買ルールの研究と同じ、表の全部の行 × 全部のルール
    rows = pl[["date", "code", "atr"]]
    px = store.load(codes=sorted(rows["code"].unique()))
    x = px["close"].ffill(limit=5)
    o, h, l = (px[k].fillna(x) for k in ("open", "high", "low"))
    ti, ci = x.index.get_indexer(rows["date"]), x.columns.get_indexer(rows["code"])
    ok = (ti >= 0) & (ci >= 0)
    rows, ti, ci = rows[ok].reset_index(drop=True), ti[ok], ci[ok]
    plans_ = [(t, sl, hz) for t in grid["tp_atr"] for sl in grid["sl_atr"] for hz in grid["horizon_days"]]
    for e in [lab] + list((lab.get("per_strategy") or {}).values()):
        k = (e["tp_atr"], e["sl_atr"], e["horizon_days"])
        plans_ += [k] if k not in plans_ else []
    p = learner.forward_paths(*(z.to_numpy("float32") for z in (o, h, l, x)), ti, ci, max(z[2] for z in plans_), fac=store.split_factor(x.index, x.columns).to_numpy())
    atr = rows["atr"].to_numpy("float64")
    n, codes = {"直しなし": 0, "本番": 0}, {"直しなし": set(), "本番": set()}
    best = {"直しなし": (-9.0, None), "本番": (-9.0, None)}
    worst = {"直しなし": (9.0, None), "本番": (9.0, None)}
    changed = np.zeros(len(rows), bool)
    for (kt, ks, hz) in plans_:
        rr = {}
        for name, f in (("直しなし", off), ("本番", real)):
            z = f(p, atr, kt, ks, hz, stop=lab.get("stop_mode", "intraday"))
            b = z["complete"] & (z["ret"] < -1)
            n[name] += int(b.sum())
            codes[name] |= set(rows.loc[b, "code"])
            v = np.where(z["complete"] & np.isfinite(z["ret"]), z["ret"], -9.0)
            j = int(v.argmax())
            if v[j] > best[name][0]:
                best[name] = (float(v[j]), dict(code=rows.at[j, "code"], date=str(rows.at[j, "date"].date()), plan=[kt, ks, hz]))
            u = np.where(v == -9.0, 9.0, v)
            j = int(u.argmin())
            if u[j] < worst[name][0]:
                worst[name] = (float(u[j]), dict(code=rows.at[j, "code"], date=str(rows.at[j, "date"].date()), plan=[kt, ks, hz]))
            rr[name] = z["ret"]
        changed |= ~((rr["直しなし"] == rr["本番"]) | (np.isnan(rr["直しなし"]) & np.isnan(rr["本番"])))
    out("A2_PLANS", dict(rows=len(rows), plans=len(plans_), below_m1=n, max=best, min=worst, codes={k: sorted(v) for k, v in codes.items()},
                         changed=rows.loc[changed, "code"].value_counts().to_dict()))
    m = connect(cfg["data"]["db_path"]).execute("SELECT version, data_end, n_train, active, metrics FROM models ORDER BY version DESC LIMIT 3").fetchall()
    out("A2_MODELS", [dict(version=v[0], data_end=v[1], n=v[2], active=v[3], **{k: json.loads(v[4]).get(k) for k in ("auc", "base_ret", "daily_top_ret", "alpha")}) for v in m])


# ---------------------------------------------------------------- 掃除されずに読まれる最後の終値の影響（A-2 の追加）
DELIST = {"4722": "2026-12-23", "3276": "2026-12-29", "4420": "2027-01-04", "4413": "2027-01-06", "4320": "2027-01-13"}
HOLIDAYS = ["2026-12-31", "2027-01-01", "2027-01-11"]


def _spans(cfg: dict, codes: list[str], since: str = "2026-06-01") -> pd.DataFrame:
    """codes のシグナル（since 以後）の、共通のルールと実際に使うルールでの約定日・決済日。確定していない行は、この先の値段を
    「廃止の日の前まで最後の終値のまま、その後は無い」と仮定して、何日に確定するかも出す（仮定なので推測）。"""
    from kabuscout.strategies import plan_for
    lab = cfg["labeling"]
    pl = pool_of(cfg, "asis")
    ds = pipeline.dataset(cfg, pl)
    use = set(zip(ds["date"], ds["code"]))
    proxy = cfg["universe"]["market_proxy"]
    px = PriceStore(cfg["data"]["price_dir"]).load(codes=sorted(set(codes) | {proxy}))
    base = px["close"].index
    ext = pd.bdate_range(base[-1] + pd.Timedelta(days=1), "2027-04-30").difference(pd.DatetimeIndex(HOLIDAYS))
    full = base.append(ext)

    def arrays(future: bool):
        out_ = {}
        for f in ("open", "high", "low", "close"):
            x = px[f].reindex(full if future else base)[codes].copy()
            if future:
                for k in codes:
                    last = px["close"][k].dropna()
                    d = ext[ext < pd.Timestamp(DELIST[k])] if k in DELIST else ext[:0]
                    x.loc[d, k] = float(last.iloc[-1])
            out_[f] = x
        c = out_["close"].ffill(limit=5)
        return [out_[f].fillna(c).to_numpy("float32") for f in ("open", "high", "low")] + [c.to_numpy("float32")]
    now, fut = arrays(False), arrays(True)
    rows = []
    src = ds[ds["code"].isin(codes) & (ds["date"] >= since)]
    names = dict(zip(zip(src["date"], src["code"]), src["strategies"]))
    for _, r in pl[pl["code"].isin(codes) & (pl["date"] >= since)].iterrows():
        k, ti = r["code"], full.get_loc(r["date"])
        st = names.get((r["date"], k), "")
        rule = {"共通": {x: lab[x] for x in ("tp_atr", "sl_atr", "horizon_days")}, "実際": plan_for(st.split(","), lab)}
        e = dict(date=str(r["date"].date()), code=k, in_ds=(r["date"], k) in use, strategies=st, pool_complete=bool(r["complete"]),
                 entry=str(full[ti + 1].date()))
        for name, pn in rule.items():
            hz = int(pn["horizon_days"])
            for tag, arr in (("", now), ("_先", fut)):
                q_ = learner.forward_paths(*arr, np.array([ti]), np.array([codes.index(k)]), hz)
                z = learner.outcomes(q_, np.array([float(r["atr"])]), pn["tp_atr"], pn["sl_atr"], hz, stop=lab.get("stop_mode", "intraday"))
                ok = bool(z["complete"][0])
                xd = int(z["exit_days"][0]) if ok else None
                e[name + tag] = dict(h=hz, complete=ok, exit=str(full[ti + xd].date()) if ok else None, ret=round(float(z["ret"][0]), 4) if ok else None)
        rows.append(e)
    return pd.DataFrame(rows)


def _crosses(t: pd.DataFrame, day: str) -> pd.Series:
    """保有期間が day 以降にかかる行（今の値段で確定していない行は、保有中として数える）。"""
    return t["実際"].map(lambda x: x["exit"] is None or x["exit"] >= day) | t["共通"].map(lambda x: x["exit"] is None or x["exit"] >= day)


def b1() -> None:
    cfg = load_config()
    t = _spans(cfg, list(DELIST))
    for k in DELIST:
        g = t[t["code"] == k]
        day = "2026-12-22" if k == "4722" else DELIST[k]
        # 廃止の日をまたぐ: 4722 は 12/22 以降、ほかは「先の値段の仮定」で決済の日が廃止の日の直前の営業日以降か、確定しない行
        m = _crosses(g, day) if k == "4722" else g["実際_先"].map(lambda x: x["exit"] is None or x["exit"] >= day) | g["共通_先"].map(lambda x: x["exit"] is None or x["exit"] >= day)
        out("B1_COUNT", dict(code=k, rows_since_june=len(g), in_ds=int(g["in_ds"].sum()), last_signal=g["date"].max() if len(g) else None,
                             incomplete=int((~g["pool_complete"]).sum()), crossing=int(m.sum()), crossing_in_ds=int((m & g["in_ds"]).sum())))
        for r in g[m | ~g["pool_complete"]].to_dict("records"):
            out("B1_ROW", r)
    con = sqlite3.connect(str(cfg["data"]["db_path"]))
    allc = list(DELIST) + BAD
    for (n,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%positions'").fetchall():
        x = pd.read_sql(f"SELECT * FROM {n}", con)
        hit = x[x["code"].astype(str).isin(allc)]
        out("B1_PAPER", dict(table=n, rows=len(x), status=x["status"].value_counts().to_dict() if "status" in x else None,
                             live=sorted(x.loc[x["status"].isin(["open", "pending", "selling"]), "code"].astype(str)) if "status" in x else None,
                             hit=hit[[c for c in ("code", "status", "signal_date", "entry_date", "exit_date") if c in hit]].to_dict("records")))
    ad = cfg["data"]["db_path"].parent / "autotrade"
    for p in sorted(ad.glob("state*.json")):
        s_ = p.read_text()
        js = json.loads(s_)
        out("B1_AUTO", dict(file=p.name, keys=list(js), hit=[k for k in allc if f'"{k}"' in s_]))
    # load(fields=...) の終値と、掃除した終値の違い（7銘柄）
    st = PriceStore(cfg["data"]["price_dir"])
    a, b = st.load(fields=["close"], codes=allc)["close"], st.load(codes=allc)["close"]
    d = a.notna() & ~((a - b).abs() < 1e-6)
    out("B1_RAW", {k: {str(i.date()): float(a.at[i, k]) for i in a.index[d[k]]} for k in a.columns})


def _logged():
    """backtest.simulate の写しに、約定した保有の記録だけを足したもの。(記録の一覧, 名前空間) を返す。"""
    import inspect
    held: list = []
    src = inspect.getsource(backtest.simulate)
    mark = "open_pos.append(dict(o, shares=n))"
    if src.count(mark) != 1:
        raise SystemExit("simulate の形が変わっている")
    ns = dict(vars(backtest), _HELD=held)
    exec(compile(src.replace(mark, mark + "; _HELD.append((d, o['code'], n, o['entry'], o['exit_i'], o['exit_px']))"), "simulate_logged", "exec"), ns)
    return held, ns


def _targets(cfg: dict, store: PriceStore) -> tuple[list[str], dict]:
    """併合で廃止になる銘柄: 決めてあるもの・上場廃止の一覧で理由に「株式併合」とあるもの・直近400日に 1/100 より小さい比が入ったもの・
    直近400日に終値が1日で100倍以上になったもの。(銘柄, {銘柄: 壊れた終値の日と値})"""
    from kabuscout import alerts
    c, sp = store._raw("close"), store._raw("splits")
    since = c.index.max() - pd.Timedelta(days=400)
    al = alerts.load(cfg, c.index.max()) or {}
    t = set(DELIST) | set(BAD) | {k for k, w in al.items() if "株式併合" in w}
    z = sp[sp.index >= since]
    z = z.loc[:, ((z > 0) & (z < 1 / 100)).any()]
    broken: dict = {}
    for k in _stocks(store):
        x = c[k].dropna()
        x = x[x > 0]
        v = x.to_numpy()
        for j in np.flatnonzero(v[1:] / v[:-1] >= 100):
            if x.index[j + 1] >= since:
                broken.setdefault(k, {})[str(x.index[j + 1].date())] = float(v[j + 1])
    return sorted(t | set(z.columns) | set(broken)), broken


def watch() -> None:
    """17 が入るまで、週末の研究の後に毎回見るもの（検証の口座は hold 42〜48、損益の件数と最大は a2）。
    併合で廃止になる銘柄の壊れた終値が、試行台帳の終値の範囲・ペーパー口座・autotrade に当たっていないか。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    codes, broken = _targets(cfg, store)
    last = store._raw("close").index.max()
    sp = store._raw("splits")
    out("W_CODES", dict(last_price=str(last.date()), codes=codes, new=[k for k in codes if k not in DELIST and k not in BAD], broken=broken,
                        small_ratio={k: {str(i.date()): float(v) for i, v in sp[k].dropna().items() if 0 < v < 1 / 100} for k in codes if k in sp and ((sp[k] > 0) & (sp[k] < 1 / 100)).any()}))
    pl = pool_of(cfg, "asis")
    H = int(cfg["labeling"]["horizon_days"])
    d = pl[pl["complete"]]
    dates = np.array(sorted(d["date"].unique()))
    end = dates[-cfg["research"]["vault_days"] - H]
    S = d[(d["date"] < end) & d["code"].isin(broken)]
    idx = store.load(fields=["close"], codes=[cfg["universe"]["market_proxy"]])["close"].index
    ev = pd.DataFrame([dict(code=k, date=pd.Timestamp(x)) for k, g in broken.items() for x in g], columns=["code", "date"])
    hit = _cross(S, ev, idx, S["exit_days"].fillna(H).to_numpy("float64")) if len(S) else np.zeros(0, bool)
    rows = ledger.read(cfg)
    sh = np.array([r["sharpe_daily"] for r in rows if r.get("sharpe_daily") is not None and r["timestamp"] >= str((last - pd.Timedelta(days=6)).date())])
    out("W_LEDGER", dict(search_end=str(end)[:10], rows_of_codes=len(S), hit=int(hit.sum()), new_rows=len(sh), sharpe=[float(sh.min()), float(sh.max())] if len(sh) else None))
    con = sqlite3.connect(str(cfg["data"]["db_path"]))
    for (n,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%positions'").fetchall():
        x = pd.read_sql(f"SELECT * FROM {n}", con)
        h = x[x["code"].astype(str).isin(codes)]
        out("W_PAPER", dict(table=n, rows=len(x), hit=h[[c for c in ("code", "status", "signal_date", "entry_date", "exit_date") if c in h]].to_dict("records")))
    ad = cfg["data"]["db_path"].parent / "autotrade"
    out("W_AUTO", {p.name: [k for k in codes if f'"{k}"' in p.read_text()] for p in sorted(ad.glob("state*.json"))})


def ratio() -> None:
    """4722 の比（12/22 の終値から逆算した 1/10,000,000）が 12/23 の行に入ったと仮定し、写しの上で直近を計算し直して（pool.refresh）、
    4722 の行が残るか、−1 より小さい損益と損益の最大を見る。"""
    from kabuscout import pool
    from kabuscout.db import connect
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    sp = store._raw("splits")
    day = pd.Timestamp("2026-12-23")
    if day not in sp.index:
        raise SystemExit("12/23 の行が無い")
    sp.loc[day, "4722"] = 1e-7
    sp.sort_index().to_parquet(store._path("splits"), compression="zstd")
    old = pool_of(cfg, "asis")
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    _, new = pool.refresh(PriceStore(cfg["data"]["price_dir"]), cfg, uni, day)
    a, b = old[old["code"] == "4722"], new[new["code"] == "4722"]
    out("RATIO", dict(in_universe=bool((uni["code"] == "4722").any()), before=len(a), after=len(b), last_before=str(a["date"].max().date()),
                      last_after=str(b["date"].max().date()), after_since_dec=int((b["date"] >= "2026-12-01").sum())))
    a2()


def fclose() -> None:
    """試行台帳用の終値（research._forward_closes）が読む行（S）のうち、保有が 12/22 以降にかかるもの。"""
    from kabuscout.data import PriceStore as P
    cfg = load_config()
    pl = pool_of(cfg, "asis")
    H = int(cfg["labeling"]["horizon_days"])
    d = pl[pl["complete"]]
    dates = np.array(sorted(d["date"].unique()))
    end = dates[-cfg["research"]["vault_days"] - H]
    S = d[d["date"] < end].reset_index(drop=True)
    raw = P(cfg["data"]["price_dir"]).load(fields=["close"], codes=sorted(S["code"].unique()))["close"]
    cl = P(cfg["data"]["price_dir"]).load(codes=sorted(S["code"].unique()))["close"].reindex(columns=raw.columns)
    ti, ci = raw.index.get_indexer(S["date"]), raw.columns.get_indexer(S["code"])
    bad = (raw.notna() & cl.isna()).to_numpy()
    exd = S["exit_days"].to_numpy("float64")
    hit = np.zeros(len(S), bool)
    for k in range(1, H + 1):
        i = np.minimum(ti + k, len(raw) - 1)
        hit |= bad[i, ci] & (k < exd)
    last = raw.index[np.minimum(ti + H, len(raw) - 1)]
    out("FCLOSE", dict(search_end=str(end)[:10], rows=len(S), last_window=str(last.max().date()), window_after_1222=int((last >= pd.Timestamp("2026-12-22")).sum()),
                       rows_4722=int((S["code"] == "4722").sum()), last_4722=str(S.loc[S["code"] == "4722", "date"].max()),
                       rows_holding_a_cleaned_close=int(hit.sum()), codes=S.loc[hit, "code"].value_counts().head(15).to_dict()))


def hold(seed: int, hyp: bool) -> None:
    """本番と同じ形の過去の検証（種 seed の AI。種42 はくじ引き5本も）で、12/22 以降に廃止の銘柄を持ったか、12月に1日で ±20% を超えて動いたか。
    hyp: 4722 の 12/11 の行が 12/25 に決済済みになったと仮定する（損益は今の終値で横ばい、12/25 の株価は無しで前の終値が続く）。"""
    cfg = load_config()
    ds = pipeline.dataset(cfg, pool_of(cfg, "asis"))
    k = (ds["code"] == "4722") & (ds["date"] >= "2026-12-01")
    out("HOLD_ROWS", ds.loc[k, ["date", "strategies", "complete", "ret", "exit_days"]].astype(str).to_dict("records"))
    row = (ds["code"] == "4722") & (ds["date"] == "2026-12-11")
    if hyp:
        if not row.any():
            out("HOLD_SKIP", "12/11 の行は表から消えている")
            return
        ds = ds.assign(complete=ds["complete"] | row, ret=ds["ret"].where(~row, 0.0004), exit_days=ds["exit_days"].where(~row, 10), label=ds["label"].where(~row, 0))
        orig = learner.with_plan_outcomes

        def patched(d, *a, **kw):
            z = orig(d, *a, **kw)
            m_ = (z["code"] == "4722") & (z["date"] == "2026-12-11")
            return z.assign(complete_plan=z["complete_plan"] | m_, ret_plan=z["ret_plan"].where(~m_, 0.0004), exit_plan=z["exit_plan"].where(~m_, 10.0),
                            label_plan=z["label_plan"].where(~m_, 0.0))
        learner.with_plan_outcomes = patched
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=dict(learner.model_params(cfg), random_state=seed))
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index
    if hyp:
        m = m.union(pd.DatetimeIndex(["2026-12-24", "2026-12-25"]))
    cal = m[m >= pr["date"].min()]
    held, ns = _logged()
    watch, _ = _targets(cfg, PriceStore(cfg["data"]["price_dir"]))
    for who, kw in [("AI", dict(pick="ai"))] + ([(f"くじ{i}", dict(pick="random", seed=i)) for i in range(5)] if seed == 42 else []):
        held.clear()
        r = ns["simulate"](pr, cal, cfg, **kw)
        eq = r["equity"]
        mv = eq.pct_change()
        big = mv[(mv.index >= "2026-12-01") & (mv.abs() > 0.2)]
        late = [dict(code=x[1], entry=str(x[0].date()), exit=str(cal[x[4]].date()) if x[4] < len(cal) else "未決済", shares=x[2])
                for x in held if x[1] in watch and (x[4] >= len(cal) or cal[x[4]] >= pd.Timestamp("2026-12-10"))]
        st = backtest._stats(eq, r["trades"])
        out("HOLD", dict(seed=seed, hyp=hyp, who=who, end=str(cal[-1].date()), cagr=st["cagr"], max_dd=st["max_dd"], final=float(eq.iloc[-1]),
                         held_late=late, moves_over_20pct_dec={str(i.date()): float(v) for i, v in big.items()}, max_dec_move=float(mv[mv.index >= "2026-12-01"].abs().max())))
    root = cfg["data"]["db_path"].parent
    for f in ("stop_seeds.json", "backtest.json"):
        try:
            js = json.loads((root / f).read_text())
            out("HOLD_STORED", dict(file=f, created=js.get("created"), end=js["end"], got=next((z for z in js["seeds"] if z["seed"] == seed), None) if "seeds" in js
                                    else {k_: {x: js["stats"][k_][x] for x in ("cagr", "max_dd")} for k_ in ("ai", "random")}))
        except Exception as e:
            out("HOLD_STORED", dict(file=f, error=str(e)))


def kuji0() -> None:
    """くじ0 が「今のコード」と「掃除した終値」で分かれる最初の日と、その日に持っていた銘柄のうち終値が違うもの。
    くじ引きは AI の点を使わないので、学習は飛ばして同じ行・同じ並びを作る（最終資産が b2 と同じことを確かめる）。"""
    cfg = load_config()
    ds = pipeline.dataset(cfg, pool_of(cfg, "asis"))
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    d = learner.order_rows(d[d["complete_plan"]], None)
    y0 = cfg["backtest"]["start_year"]
    pr = pd.concat([d[d["date"].dt.year == y] for y in range(y0, d["date"].dt.year.max() + 1)
                    if d.loc[d["date"] < f"{y}-01-01", "date"].nunique() >= 500], ignore_index=True)
    pr = pr.assign(ret=pr["ret_plan"], label=pr["label_plan"], exit_days=pr["exit_plan"], complete=pr["complete_plan"], _relabeled=1)
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    store = PriceStore(cfg["data"]["price_dir"])
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    codes = sorted(pr["code"].unique())
    raw = store.load(fields=["close"], codes=codes)["close"]
    full = store.load(codes=codes)
    clean = full["close"].reindex(columns=raw.columns)
    held, ns = _logged()
    res = {}
    for name, c in (("raw", raw), ("clean", clean)):
        cl = c.ffill(limit=5)
        ns["_closes"] = lambda *_a, _c=cl, **_k: _c
        held.clear()
        r = ns["simulate"](pr, cal, cfg, "random", seed=0)
        res[name] = (r["equity"], list(held))
    a, b = res["raw"][0], res["clean"][0]
    diff = a.index[(a - b).abs() > 0.5]
    out("K0", dict(final_raw=float(a.iloc[-1]), final_clean=float(b.iloc[-1]), first_diff=str(diff[0].date()) if len(diff) else None, days_diff=len(diff)))
    if not len(diff):
        return
    d0 = diff[0]
    i0 = cal.get_loc(d0)
    out("K0_EQ", {str(i.date()): [float(a[i]), float(b[i])] for i in cal[max(0, i0 - 3):i0 + 6]})
    sp = store._raw("splits")
    allf = store.load(codes=codes, clean=False)
    for x in res["raw"][1]:
        if x[0] <= d0 and x[4] > i0:
            k = x[1]
            w = cal[max(0, i0 - 10):i0 + 8]
            cut = [i for i in raw.index if np.isfinite(raw.at[i, k]) and not np.isfinite(clean.at[i, k])]
            out("K0_POS", dict(code=k, entry=str(x[0].date()), entry_px=x[3], shares=x[2], exit=str(cal[x[4]].date()), exit_px=x[5],
                               cleaned_days=[str(i.date()) for i in cut][:40], n_cleaned=len(cut),
                               splits={str(i.date()): float(v) for i, v in sp[k].dropna().items() if v not in (0, 1)} if k in sp else None,
                               bars={str(i.date()): [float(allf[f].at[i, k]) for f in ("open", "high", "low", "close", "volume")] + [float(clean.at[i, k])] for i in w}))
    # 掃除で消える値の全体: 銘柄ごとの数と、直前の7本の中央値との比
    med = raw.rolling(7, min_periods=3).median().shift(1)
    z = (raw / med).where(raw.notna() & clean.isna()).stack()
    out("K0_CLEANED", dict(cells=len(z), codes=int(z.index.get_level_values(1).nunique()), up=int((z > 2.5).sum()), down=int((z < 0.4).sum()),
                           top={k: int(v) for k, v in z.index.get_level_values(1).value_counts().head(15).items()}))


MEG = pd.to_datetime(["2009-09-25", "2009-09-28"])  # 2270 の大きすぎる利益の行のシグナル日


def m2270(seed: int) -> None:
    """2270 の 2009-09-25・09-28 の行を、AI（種 seed。種42 はくじ引き5本も）が買ったか。買っていれば、その行を除いたときの年率と最大下落も出す。
    除き方は2つ。drop: 行ごと候補から外す（くじ引きは、その日から先の引き方も変わる）。nofill: 選ばれても約定しなかったことにする（引き方は変わらない）。
    予測は学習し直さない（学習に入った 2270 の行の影響は、ここでは見ない）。"""
    cfg = load_config()
    ds = pipeline.dataset(cfg, pool_of(cfg, "asis"))
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=dict(learner.model_params(cfg), random_state=seed))
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    near = (pr["code"] == "2270") & pr["date"].between("2009-08-15", "2009-11-15")
    bad = (pr["code"] == "2270") & pr["date"].isin(MEG)
    rank = pr[pr["date"].isin(MEG)].groupby("date")["prob"].rank(ascending=False, method="min")
    out("M_ROWS", dict(seed=seed, n_bad=int(bad.sum()), rows=pr.loc[near, ["date", "strategies", "prob", "close", "entry", "ret", "exit_days"]].assign(
        prob_rank=rank.reindex(pr.index[near])).astype(str).to_dict("records"), candidates={str(d.date()): int((pr["date"] == d).sum()) for d in MEG}))
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index
    cal = m[m >= pr["date"].min()]
    held, ns = _logged()
    cost = cfg["research"]["cost"]
    arms = {"そのまま": pr, "drop": pr[~bad], "nofill": pr.assign(_nofill=bad)}
    for who, kw in [("AI", dict(pick="ai"))] + ([(f"くじ{i}", dict(pick="random", seed=i)) for i in range(5)] if seed == 42 else []):
        for arm, x in arms.items():
            held.clear()
            r = ns["simulate"](x, cal, cfg, **kw)
            eq, st = r["equity"], backtest._stats(r["equity"], r["trades"])
            got = []
            for d, code, n, entry, exit_i, exit_px in held:
                if code == "2270" and pd.Timestamp("2009-08-15") <= d <= pd.Timestamp("2009-11-30"):
                    sig = cal[cal.get_loc(d) - 1]
                    e0 = float(eq[sig])
                    pnl = n * (exit_px * (1 - cost / 2) - entry * (1 + cost / 2))
                    got.append(dict(signal=str(sig.date()), bad=bool(sig in MEG), entry=str(d.date()), exit=str(cal[exit_i].date()), shares=n, entry_px=entry, exit_px=exit_px,
                                    pnl=pnl, equity_before=e0))
            out("M", dict(seed=seed, who=who, arm=arm, bought=sum(g["bad"] for g in got), held=got, cagr=st["cagr"], max_dd=st["max_dd"], trades=st["trades"], final=float(eq.iloc[-1]),
                          max_day=[str(eq.pct_change().abs().idxmax().date()), float(eq.pct_change().abs().max())]))


def px2270() -> None:
    """2270 の 2009-09-15〜10-15 の生の株価・出来高と、分割の記録、その間のシグナルの行。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    fs = ("open", "high", "low", "close", "volume")
    raw = {f: store._raw(f) for f in fs}
    if "2270" not in raw["close"]:
        raise SystemExit("2270 の列が無い")
    z = pd.DataFrame({f: raw[f]["2270"] for f in fs})
    cl = store.load(codes=["2270"])["close"]["2270"]
    w = z.loc["2009-09-15":"2009-10-15"]
    print(w.assign(cleaned_close=cl.reindex(w.index)).to_string(), flush=True)
    out("PX_BARS", {str(i.date()): [None if pd.isna(v) else float(v) for v in r] + [None if pd.isna(cl.get(i, np.nan)) else float(cl[i])] for i, r in zip(w.index, w.to_numpy())})
    sp = store._raw("splits")
    ev = sp["2270"].dropna() if "2270" in sp else pd.Series(dtype=float)
    dv = store._raw("dividends")
    c = z["close"].dropna()
    r_ = c / c.shift(1)
    out("PX_META", dict(first=str(c.index[0].date()), last=str(c.index[-1].date()), bars=len(c), splits={str(i.date()): float(v) for i, v in ev.items() if v not in (0, 1)},
                        dividends_2009={str(i.date()): float(v) for i, v in dv["2270"].dropna().loc["2009":"2010"].items() if v} if "2270" in dv else None,
                        big_moves={str(i.date()): float(v) for i, v in r_[(r_ > 1.5) | (r_ < 0.67)].items()},
                        gaps={str(a.date()): str(b.date()) for a, b in zip(c.index[:-1], c.index[1:]) if (b - a).days > 10}))
    pl = pool_of(cfg, "asis")
    k = pl[(pl["code"] == "2270") & pl["date"].between("2009-08-15", "2009-11-15")]
    out("PX_ROWS", k[[x for x in ("date", "strategies", "close", "entry", "ret", "exit_days", "px_actual", "complete") if x in k]].astype(str).to_dict("records"))


JUMP = 3.0  # 1日（値のある前の足との比）でこの倍以上、またはこの逆数以下


def _steps(c: pd.DataFrame) -> pd.DataFrame:
    """銘柄ごとに、値のある前の足との比が JUMP 倍以上・1/JUMP 以下の足。前の足の日付も付ける。"""
    rows = []
    for k in c.columns:
        x = c[k].dropna()
        x = x[x > 0]
        if len(x) < 2:
            continue
        r = x.to_numpy()[1:] / x.to_numpy()[:-1]
        for j in np.flatnonzero((r >= JUMP) | (r <= 1 / JUMP)):
            rows.append(dict(code=k, date=x.index[j + 1], prev_date=x.index[j], prev=float(x.iloc[j]), close=float(x.iloc[j + 1]), ratio=float(r[j])))
    return pd.DataFrame(rows, columns=["code", "date", "prev_date", "prev", "close", "ratio"])


def _stocks(store: PriceStore) -> list[str]:
    import pyarrow.parquet as pq
    return [c for c in pq.read_schema(store._path("close")).names if not c.startswith(("^", "__")) and c.lower() not in ("date", "index")]


def _cross(rows: pd.DataFrame, ev: pd.DataFrame, idx: pd.DatetimeIndex, last: np.ndarray) -> np.ndarray:
    """各行の約定の足（シグナルの次の足）の後から last 本目までの間に段差がかかるか。約定の足そのものの段差は、約定値が段差の後なので数えない。"""
    ti = idx.get_indexer(rows["date"])
    hit = np.zeros(len(rows), bool)
    code = rows["code"].to_numpy()
    for k, g in ev.groupby("code"):
        m = np.flatnonzero(code == k)
        for j in idx.get_indexer(g["date"]):
            hit[m] |= (ti[m] >= 0) & (j > ti[m] + 1) & (j <= ti[m] + last[m])
    return hit


def jumps() -> None:
    """1日で3倍以上・3分の1以下に動いた足を、保存した終値の全部の銘柄で数え、前後の値・出来高・分割の記録を並べる。
    どれが誤りかは、ここでは決めない（材料だけ）。続けて、その段差をまたぐ行が、学び直しの行・売買ルールの研究の表に何行あるかを数える。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    codes = _stocks(store)
    raw = store.load(codes=codes, clean=False, drop_closed=True)
    cl = store.load(codes=codes)
    ev, evc = _steps(raw["close"]), _steps(cl["close"])
    sp = store._raw("splits")
    fac = store.split_factor(raw["close"].index, codes)
    n_valid = raw["close"].notna().sum()
    out("J_COUNT", dict(codes=int((n_valid > 0).sum()), bars=int(n_valid.sum()), raw=len(ev), raw_codes=int(ev["code"].nunique()), clean=len(evc), clean_codes=int(evc["code"].nunique()),
                        by_year={str(k): int(v) for k, v in ev["date"].dt.year.value_counts().sort_index().items()},
                        by_year_clean={str(k): int(v) for k, v in evc["date"].dt.year.value_counts().sort_index().items()}))
    keyc = set(zip(evc["code"], evc["date"]))
    for r in ev.sort_values(["code", "date"]).itertuples():
        x = raw["close"][r.code].dropna()
        j = x.index.get_loc(r.date)
        bf, af = x.iloc[max(0, j - 20):j], x.iloc[j:j + 20]
        s_ = sp[r.code].dropna() if r.code in sp else pd.Series(dtype=float)
        s_ = s_[(s_ != 0) & (s_ != 1)]
        near = s_[(s_.index >= r.prev_date - pd.Timedelta(days=15)) & (s_.index <= r.date + pd.Timedelta(days=15))]
        f = float(fac.at[r.prev_date, r.code])
        out("J", dict(code=r.code, prev_date=str(r.prev_date.date()), date=str(r.date.date()), gap=int((r.date - r.prev_date).days), prev=r.prev, close=r.close, ratio=round(r.ratio, 5),
                      actual_prev=r.prev * f, open=float(raw["open"].at[r.date, r.code]), high=float(raw["high"].at[r.date, r.code]), low=float(raw["low"].at[r.date, r.code]),
                      vol_prev=float(raw["volume"].at[r.prev_date, r.code]), vol=float(raw["volume"].at[r.date, r.code]),
                      level=round(float(af.median() / bf.median()), 5), n_before=j, n_after=len(x) - j, splits={str(i.date()): float(v) for i, v in near.items()}, in_clean=(r.code, r.date) in keyc))
    for r in evc.itertuples():
        out("J_CLEAN", dict(code=r.code, prev_date=str(r.prev_date.date()), date=str(r.date.date()), prev=r.prev, close=r.close, ratio=round(r.ratio, 5)))
    # 段差をまたぐ行の数（掃除した後の終値の段差。ラベルはこちらで計算されるため）
    pl = pool_of(cfg, "asis")
    idx = cl["close"].index
    pc = pl[pl["complete"]].reset_index(drop=True)
    h = _cross(pc, evc, idx, pc["exit_days"].fillna(cfg["labeling"]["horizon_days"]).to_numpy("float64"))
    h30 = _cross(pl, evc, idx, np.full(len(pl), float(max(cfg["research"]["plan_grid"]["horizon_days"]))))
    ds = pipeline.dataset(cfg, pl)
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    d = d[d["complete_plan"]].reset_index(drop=True)
    t = _cross(d, evc, idx, d["exit_plan"].to_numpy("float64"))
    out("J_ROWS", dict(pool=len(pl), pool_cross_own=int(h.sum()), pool_cross_max=int(h30.sum()), train=len(d), train_cross=int(t.sum()), train_mean=float(d["ret_plan"].mean()), train_mean_wo=float(d.loc[~t, "ret_plan"].mean()),
                       years={str(k): int(v) for k, v in d.loc[t, "date"].dt.year.value_counts().sort_index().items()}))
    for r in d[t].sort_values("ret_plan", ascending=False).itertuples():
        out("J_TRAIN", dict(code=r.code, date=str(r.date.date()), strategies=r.strategies, ret=round(float(r.ret_plan), 4), exit=int(r.exit_plan)))
    big = d[(d["ret_plan"] > 1) & ~t]
    out("J_BIG_OTHER", dict(n=len(big), rows=big[["date", "code", "ret_plan"]].astype(str).to_dict("records")[:40]))


def _wide(cl: pd.DataFrame) -> pd.DataFrame:
    """掃除した終値の、1.9倍以上・0.53倍以下で、前後20本の中央値も 1.8倍以上・0.56倍以下に変わる段差。"""
    rows = []
    for k in cl.columns:
        x = cl[k].dropna()
        x = x[x > 0]
        v = x.to_numpy()
        q_ = v[1:] / v[:-1]
        for j in np.flatnonzero((q_ >= 1.9) | (q_ <= 0.53)):
            lv = np.median(v[j + 1:j + 21]) / np.median(v[max(0, j - 19):j + 1])
            if lv >= 1.8 or lv <= 0.56:
                rows.append(dict(code=k, date=x.index[j + 1], prev_date=x.index[j], ratio=float(q_[j])))
    return pd.DataFrame(rows, columns=["code", "date", "prev_date", "ratio"])


# 1日で3倍以上・3分の1以下の段差のうち、会社の事情で本当に起きたとみて除かないもの（日本航空と、スカイマークの破綻の後。推測）
GENUINE = {("9201", "2010-01-13"), ("9204", "2015-02-02")}


def _errors(store: PriceStore) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(生の終値の段差, 掃除した終値の段差のうち生の段差に当たるもの, 掃除した終値)。GENUINE は入れない。"""
    codes = _stocks(store)
    raw = store.load(fields=["close"], codes=codes)["close"]
    cl = store.load(codes=codes)["close"]
    ev = _steps(raw)
    ev = ev[[(c, str(d.date())) not in GENUINE for c, d in zip(ev["code"], ev["date"])]].reset_index(drop=True)
    ec = _steps(cl)
    have = set(zip(ev["code"], ev["prev_date"])) | set(zip(ev["code"], ev["date"]))
    ec = ec[[(c, d) in have for c, d in zip(ec["code"], ec["prev_date"])]].reset_index(drop=True)
    return ev, ec, cl


def _before(rows: pd.DataFrame, ev: pd.DataFrame, idx: pd.DatetimeIndex, n: int) -> np.ndarray:
    """シグナルの日までの n 本の中に段差がある行（特徴量にかかる）。"""
    ti = idx.get_indexer(rows["date"])
    code = rows["code"].to_numpy()
    hit = np.zeros(len(rows), bool)
    for k, g in ev.groupby("code"):
        m = np.flatnonzero(code == k)
        for j in idx.get_indexer(g["date"]):
            hit[m] |= (ti[m] >= 0) & (ti[m] >= j) & (ti[m] < j + n)
    return hit


def px(code: str, a: str, b: str) -> None:
    """1銘柄の生の値動きと分割の記録、線のすぐ手前（2.3〜3倍・3分の1〜0.43倍）の段差の数。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    fs = ("open", "high", "low", "close", "volume")
    z = pd.DataFrame({f: store._raw(f)[code] for f in fs})
    print(z.loc[a:b].to_string(), flush=True)
    sp = store._raw("splits")
    ev = sp[code].dropna() if code in sp else pd.Series(dtype=float)
    c = z["close"].dropna()
    r_ = c / c.shift(1)
    out("PX_META", dict(code=code, first=str(c.index[0].date()), last=str(c.index[-1].date()), last_close=float(c.iloc[-1]), splits={str(i.date()): float(v) for i, v in ev.items() if v not in (0, 1)},
                        big_moves={str(i.date()): float(v) for i, v in r_[(r_ > 1.45) | (r_ < 0.69)].items()}, yearly_last={str(k): float(v) for k, v in c.groupby(c.index.year).last().items()}))


def near() -> None:
    """線の手前の段差（1日で 2〜3倍、3分の1〜2分の1）。出来高 0 の日が続いた後のものと、分割の記録の有無を付ける。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    codes = _stocks(store)
    p = store.load(codes=codes, clean=False, drop_closed=True)
    c, v = p["close"], p["volume"]
    sp = store._raw("splits")
    for k in c.columns:
        x = c[k].dropna()
        x = x[x > 0]
        r = x.to_numpy()[1:] / x.to_numpy()[:-1]
        for j in np.flatnonzero(((r >= 1.9) & (r < JUMP)) | ((r > 1 / JUMP) & (r <= 0.53))):
            d, d0 = x.index[j + 1], x.index[j]
            z = v[k].reindex(x.index[max(0, j - 2):j + 1])
            s_ = sp[k].dropna() if k in sp else pd.Series(dtype=float)
            s_ = s_[(s_ != 0) & (s_ != 1) & (s_.index >= d0 - pd.Timedelta(days=10)) & (s_.index <= d + pd.Timedelta(days=10))]
            af, bf = x.iloc[j + 1:j + 21].median(), x.iloc[max(0, j - 19):j + 1].median()
            out("NEAR", dict(code=k, date=str(d.date()), prev=float(x.iloc[j]), close=float(x.iloc[j + 1]), ratio=round(float(r[j]), 3), level=round(float(af / bf), 3), halted=bool((z.fillna(0) == 0).all()),
                             splits={str(i.date()): float(w) for i, w in s_.items()}))


def jb(seed: int, arm: str) -> None:
    """段差をまたぐ行を除いた学習と検証。arm: asis（今のまま）/ cut（約定から決済までに段差がかかる行を、学習と候補の両方から除く）/
    cutf（それに加えて、シグナルの前の 200 本に段差がある行も除く）。asis では、持った銘柄のうち生の終値の段差を持ちこしたものも並べる。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    ev, ec, cl = _errors(store)
    ds = pipeline.dataset(cfg, pool_of(cfg, "asis"))
    z = learner.with_plan_outcomes(ds, cfg)
    H = float(learner.plan_horizon(cfg))
    cross = _cross(ds, ec, cl.index, np.maximum(z["exit_plan"].fillna(H).to_numpy("float64"), ds["exit_days"].fillna(0).to_numpy("float64")))
    prev = _before(ds, ec, cl.index, 200)
    out("JB_N", dict(seed=seed, arm=arm, events=len(ec), rows=len(ds), cross=int(cross.sum()), before=int((prev & ~cross).sum())))
    # cutr: 段差と関係のない行を、cut と同じ数だけ同じ年からくじで除く（行を少し除くだけで結果がどれだけ動くかを見る比べ）
    rnd = np.zeros(len(ds), bool)
    g_, yr = np.random.default_rng(156), ds["date"].dt.year.to_numpy()
    for y in yr[cross]:
        rnd[g_.choice(np.flatnonzero((yr == y) & ~cross & ~prev & ~rnd & ds["complete"].to_numpy()))] = True
    drop = {"asis": np.zeros(len(ds), bool), "cut": cross, "cutf": cross | prev, "cutr": rnd}[arm]
    ds = ds[~drop].reset_index(drop=True)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=dict(learner.model_params(cfg), random_state=seed))
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index
    cal = m[m >= pr["date"].min()]
    held, ns = _logged()
    by = {k: g for k, g in ev.groupby("code")}
    # 生の終値の段差がある銘柄だけ、掃除した終値で時価を測る（7527 のような本物の急騰の銘柄は触らない）
    raw = store.load(fields=["close"], codes=sorted(pr["code"].unique()))["close"]
    fixed = raw.copy()
    for k in by:
        if k in fixed:
            fixed[k] = cl[k].reindex(fixed.index)
    fixed = fixed.ffill(limit=5)
    normal = ns["_closes"]
    cost = cfg["research"]["cost"]
    for who, kw in [("AI", dict(pick="ai"))] + ([(f"くじ{i}", dict(pick="random", seed=i)) for i in range(5)] if seed == 42 else []):
        for closes in ("今の終値", "段差の銘柄だけ掃除"):
            ns["_closes"] = normal if closes == "今の終値" else (lambda *_a, **_k: fixed)
            held.clear()
            r = ns["simulate"](pr, cal, cfg, **kw)
            eq, st = r["equity"], backtest._stats(r["equity"], r["trades"])
            hit = []
            for d, code, n, entry, exit_i, exit_px in held:
                last = cal[min(exit_i, len(cal) - 1)]
                g = by.get(code)
                g = g[(g["date"] >= d) & (g["date"] <= last)] if g is not None else []
                if len(g):
                    pnl = n * (exit_px * (1 - cost / 2) - entry * (1 + cost / 2))
                    hit.append(dict(code=code, entry=str(d.date()), exit=str(last.date()), shares=n, entry_px=entry, exit_px=exit_px, pnl=round(pnl), equity=round(float(eq[d])), steps=[str(x.date()) for x in g["date"]]))
            mv = eq.pct_change()
            out("JB", dict(seed=seed, arm=arm, who=who, closes=closes, cagr=st["cagr"], max_dd=st["max_dd"], trades=st["trades"], final=float(eq.iloc[-1]), hits=hit,
                           max_up=[str(mv.idxmax().date()), float(mv.max())], max_down=[str(mv.idxmin().date()), float(mv.min())]))


def rowlist() -> None:
    """段差にかかる行の一覧（学習の行・売買ルールの研究の行・シグナルの前の200本に段差がある行）と、本物の4件が今の見分け方でどう扱われるか。
    成績は出さない。"""
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    ev, ec, cl = _errors(store)
    codes = _stocks(store)
    rs, cs = _steps(store.load(fields=["close"], codes=codes)["close"]), _steps(cl)
    for k in ("8105", "6072", "9201", "9204", "8227", "8714"):
        f = lambda t: [[str(a.date()), str(b.date()), round(float(q_), 4)] for a, b, q_ in t.loc[t["code"] == k, ["prev_date", "date", "ratio"]].itertuples(index=False)]  # noqa: E731
        out("RL_KEEP", dict(code=k, raw=f(rs), clean=f(cs), used=f(ec)))
    pl = pool_of(cfg, "asis")
    ds = pipeline.dataset(cfg, pl)
    z = learner.with_plan_outcomes(ds, cfg)
    H = float(learner.plan_horizon(cfg))
    cross = _cross(ds, ec, cl.index, np.maximum(z["exit_plan"].fillna(H).to_numpy("float64"), ds["exit_days"].fillna(0).to_numpy("float64")))
    prev = _before(ds, ec, cl.index, 200) & ~cross
    m60 = _cross(pl, ec, cl.index, np.full(len(pl), float(max(cfg["research"]["plan_grid"]["horizon_days"]))))
    out("RL_N", dict(events=len(ec), cross=int(cross.sum()), before=int(prev.sum()), pool60=int(m60.sum())))
    for name, t in (("cross", ds[cross]), ("before", ds[prev]), ("pool60", pl[m60])):
        for k, g in t.groupby("code"):
            out("RL_ROWS", dict(kind=name, code=k, dates=[str(x.date()) for x in g["date"]]))
    for r in ec.itertuples():
        out("RL_EV", dict(code=r.code, prev_date=str(r.prev_date.date()), date=str(r.date.date()), prev=r.prev, close=r.close, ratio=round(r.ratio, 6)))


def jledger() -> None:
    """12/19 の研究が台帳に書いた「戦略の条件」の試行を、今の表と終値のまま／段差をまたぐ行を除いて計算し直し、台帳の Sharpe と V を比べる。台帳には書かない。"""
    from kabuscout.strategies import STRATEGIES
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    ev, ec, cl = _errors(store)
    rows = ledger.read(cfg)
    week = [r for r in rows if r["timestamp"] >= "2026-12-19" and r.get("source") == "research:params"]
    st = {s.key: s for s in STRATEGIES}
    tried = [(st[r["strategy_name"]], r["params"]) for r in week if r["strategy_name"] in st]
    pl = pool_of(cfg, "asis")
    H = int(cfg["labeling"]["horizon_days"])
    d = pl[pl["complete"]]
    dates = np.array(sorted(d["date"].unique()))
    S = d[d["date"] < dates[-cfg["research"]["vault_days"] - H]].reset_index(drop=True)
    x = S["exit_days"].fillna(H).to_numpy("float64")
    raw_idx = store.load(fields=["close"], codes=[cfg["universe"]["market_proxy"]])["close"].index
    cr, cc = _cross(S, ev, raw_idx, x), _cross(S, ec, cl.index, x)
    out("JL_N", dict(S=len(S), cross_raw=int(cr.sum()), cross_clean=int(cc.sum()), either=int((cr | cc).sum()), tried=len(tried), last=max(r["timestamp"] for r in rows)))
    got: list[dict] = []

    class Keep(ledger.Recorder):
        def flush(self):
            got.extend(self.rows)
            return 0
    ledger.Recorder = Keep
    research.LEDGER_MINUTES = 40
    res = {}
    for name, t in (("今のまま", S), ("除く", S[~(cr | cc)].reset_index(drop=True))):
        got.clear()
        research._ledger_params(cfg, t, tried, cfg["research"]["cost"])
        res[name] = [r["sharpe_daily"] for r in got]
    rec = [r["sharpe_daily"] for r in week if r["strategy_name"] in st]
    f = lambda v: np.array([np.nan if q_ is None else q_ for q_ in v], dtype="float64")  # noqa: E731
    a, b, c = f(rec), f(res["今のまま"]), f(res["除く"])
    out("JL", dict(n=len(a), same_as_ledger=float(np.nanmax(np.abs(a - b))), max_change=float(np.nanmax(np.abs(b - c))), mean=[float(np.nanmean(b)), float(np.nanmean(c))], var=[float(np.nanvar(b, ddof=1)), float(np.nanvar(c, ddof=1))]))
    for k in sorted({s.key for s, _ in tried}):
        m = np.array([s.key == k for s, _ in tried])
        out("JL_S", dict(strategy=k, n=int(m.sum()), rec=float(np.nanmean(a[m])), asis=float(np.nanmean(b[m])), cut=float(np.nanmean(c[m])), max_change=float(np.nanmax(np.abs(b[m] - c[m])))))


def b2() -> None:
    """本番と同じ設定の過去の検証（AI と、くじ引き5本）を、同じ予測のまま、終値の読み方だけ変えて回す。"""
    cfg = load_config()
    t = _spans(cfg, ["4722"])
    n = int(_crosses(t, "2026-12-22").sum()) if len(t) else 0
    out("B2_COND", dict(rows_4722=n))
    if not n:
        return
    held, ns = _logged()
    sim = ns["simulate"]
    ds = pipeline.dataset(cfg, pool_of(cfg, "asis"))
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"])
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    store = PriceStore(cfg["data"]["price_dir"])
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    codes = sorted(pr["code"].unique())
    raw = store.load(fields=["close"], codes=codes)["close"]
    clean = store.load(codes=codes)["close"].reindex(columns=raw.columns)
    three = raw.copy()
    for k in ["4722"] + BAD:
        if k in three:
            three[k] = clean[k]
    out("B2_DIFF", dict(preds=len(pr), pred_4722=int((pr["code"] == "4722").sum()), cells_cleaned=int((raw.notna() & clean.isna()).sum().sum()), last=str(cal[-1].date())))
    eqs = {}
    for name, c in (("今のコード", raw), ("clean_panel を通す", clean), ("4722・2997・3676 だけ掃除", three)):
        cl = c.ffill(limit=5)
        ns["_closes"] = lambda *_a, _c=cl, **_k: _c
        for who, kw in [("AI", dict(pick="ai"))] + [(f"くじ{i}", dict(pick="random", seed=i)) for i in range(5)]:
            held.clear()
            r = sim(pr, cal, cfg, **kw)
            eq = eqs[(name, who)] = r["equity"]
            s_ = backtest._stats(eq, r["trades"])
            hold = [dict(code=x[1], entry=str(x[0].date()), exit=str(cal[x[4]].date()) if x[4] < len(cal) else "未決済", shares=x[2], entry_px=x[3], exit_px=x[5])
                    for x in held if x[1] in ["4722"] + BAD]
            z = eq[eq.index >= pd.Timestamp("2026-12-01")]
            out("B2", dict(arm=name, who=who, cagr=s_["cagr"], max_dd=s_["max_dd"], final=float(eq.iloc[-1]), trades=s_["trades"], held=hold,
                           max_day_move=float(eq.pct_change().abs().max()), max_day=str(eq.pct_change().abs().idxmax().date()), dec_max=float(z.max())))
    ns["_closes"] = backtest._closes
    r = backtest.simulate(pr, cal, cfg, "ai")["equity"]
    out("B2_CHECK", dict(same_as_production=bool(np.array_equal(r.to_numpy(), eqs[("今のコード", "AI")].to_numpy()))))
    try:
        bt = json.loads((cfg["data"]["db_path"].parent / "backtest.json").read_text())
        out("B2_STORED", dict(end=bt["end"], ai=bt["stats"]["ai"], random=bt["stats"]["random"]))
    except Exception as e:
        out("B2_STORED", str(e))


# ---------------------------------------------------------------- 試行台帳の V
def ledgerv(arm: str) -> None:
    """12/19 の売買ルールの研究が台帳に書いた行を ARM で計算し直し、台帳の値と比べる。そのうえで、壊れた行を
    そのまま・除く・直した値に替える、のそれぞれで V と G7 の線を出す。台帳には書かない。"""
    from research import gates
    set_arm(arm)
    cfg = load_config()
    rows = ledger.read(cfg)
    got: list[dict] = []

    class Keep(ledger.Recorder):
        def flush(self):
            got.extend(self.rows)
            return 0
    ledger.Recorder = Keep
    con = sqlite3.connect(str(cfg["data"]["db_path"]))
    n = ledger.n_trials(cfg, rows=rows, con=con)
    pl = pool_of(cfg, arm)
    dates = np.array(sorted(pl.loc[pl["complete"], "date"].unique()))
    from kabuscout.strategies import load_params
    research.plan_search(con, cfg, pl, load_params(pipeline.params_path(cfg)), dates[-cfg["research"]["vault_days"]], np.random.default_rng(0), 0)
    con.rollback()

    def key(r):
        return r["strategy_name"], json.dumps(r["params"], sort_keys=True)
    week = [r for r in rows if r["timestamp"] >= "2026-12-19" and r.get("source") == "research:plan"]
    new = {key(r): r["sharpe_daily"] for r in got}
    out("LV_ROWS", dict(arm=arm, ledger=len(rows), counted=sum(ledger.counted(r) for r in rows), week=len(week), recomputed=len(got),
                        last=max(r["timestamp"] for r in rows), kinds=pd.Series([r.get("kind", "") for r in rows]).value_counts().to_dict()))
    for s in sorted({r["strategy_name"] for r in week}):
        z = [r for r in week if r["strategy_name"] == s and r["sharpe_daily"] is not None and new.get(key(r)) is not None]
        x, y = np.array([r["sharpe_daily"] for r in z]), np.array([new[key(r)] for r in z])
        out("LV_STRAT", dict(arm=arm, strategy=s, n=len(z), rec_mean=x.mean(), new_mean=y.mean(), rec_var=x.var(ddof=1), new_var=y.var(ddof=1), max_diff=np.abs(x - y).max()))
    bad = {"_plan", "_plan:pullback_25"}
    isbad = [r["timestamp"] >= "2026-12-19" and r.get("source") == "research:plan" and r["strategy_name"] in bad for r in rows]
    sets = {"そのまま": rows, "壊れた行を除く": [r for r, b in zip(rows, isbad) if not b],
            "壊れた行を計算し直しに替える": [dict(r, sharpe_daily=new.get(key(r), r["sharpe_daily"])) if b else r for r, b in zip(rows, isbad)],
            "12/19 より前だけ": [r for r in rows if r["timestamp"] < "2026-12-19"]}
    th = gates.thresholds()["G7_min_dsr"]
    for name, rs in sets.items():
        for scope, pick in (("全体", rs), ("_plan の系統だけ（参考）", [r for r in rs if r["strategy_name"].startswith("_plan")])):
            V, nv = ledger.sharpe_variance(pick)
            sr0 = gates.expected_max_sharpe(n["N"], V)
            # DSR がちょうど線になる日次 Sharpe（歪度 0・尖度 3、2019 年からの約 1,900 日と 2008 年からの約 4,600 日）
            need = {}
            for T in (1900, 4600):
                lo, hi = sr0, sr0 + 1
                for _ in range(80):
                    m = (lo + hi) / 2
                    lo, hi = (m, hi) if gates.deflated_sharpe(m, T, 0.0, 3.0, sr0) < th else (lo, m)
                need[T] = hi * np.sqrt(252)
            out("LV", dict(arm=arm, rows=name, scope=scope, V=V, n=nv, N=n["N"], bad=int(sum(isbad)), sr0_daily=sr0, sr0_annual=sr0 * np.sqrt(252), need_annual=need, dsr=th))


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
    elif a[0] == "checka":
        checka()
    elif a[0] == "b1":
        b1()
    elif a[0] == "ratio":
        ratio()
    elif a[0] == "fclose":
        fclose()
    elif a[0] == "hold":
        hold(int(a[1]), len(a) > 2 and a[2] == "hyp")
    elif a[0] == "m2270":
        m2270(int(a[1]))
    elif a[0] == "px2270":
        px2270()
    elif a[0] == "jumps":
        jumps()
    elif a[0] == "rowlist":
        rowlist()
    elif a[0] == "watch":
        watch()
    elif a[0] == "px":
        px(*a[1:4])
    elif a[0] == "near":
        near()
    elif a[0] == "jb":
        jb(int(a[1]), a[2])
    elif a[0] == "jledger":
        jledger()
    elif a[0] == "kuji0":
        kuji0()
    elif a[0] == "b2":
        b2()
    elif a[0] == "a2":
        a2()
    elif a[0] == "checkprod":
        checkprod(a[1])
    elif a[0] == "athash":
        athash()
    elif a[0] == "ledgerv":
        ledgerv(a[1])
    elif a[0] == "plans":
        plans(a[1], a[2])
    else:
        wf(a[1], a[2], a[3], int(a[4]))
