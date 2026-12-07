"""ジャーナル §125: 指数（S&P500）との差はどこから来ているか（差の分解の、生の系列づくり）。

  python research/diag_125.py collect OUT_DIR   # GitHub Actions（lab.yml）で動かす。生の系列を OUT_DIR に書く（約2時間）
  python research/diag_125.py analyze OUT_DIR   # 生の系列から分解の表を作る（手元で動く。株価は要らない）

本番には触らない: data/ の本番のファイルには書き込まず、作ったものは OUT_DIR にだけ置く。
判定の分け方・読み方は JOURNAL §125（結果を見る前に commit 済み）。
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("diag125")
SEEDS = range(42, 49)
MAIN_START, REF_START = "2019-01-04", "2008-01-04"
CHECK_END = "2026-12-04"  # §117 の stop_seeds.json のデータの最後の日
BUCKETS = ((1, 100, "top100"), (101, 500, "r101_500"), (501, 10**9, "r501_"))


# ---------------------------------------------------------------- collect（Actions）
def simulate_rec(preds, cal, cfg):
    """backtest.simulate（pick="ai"、既定の引数）の写し。違いは保有の記録（銘柄・約定日・決済日・1回の損益）を残すことだけ。"""
    from kabuscout import learner
    from kabuscout.backtest import _closes, gate_active, with_sectors, with_stops
    from kabuscout.core import ai_capital
    from kabuscout.risk import order_shares, size_mult, sized
    pc, rc = cfg["paper_trading"], cfg["research"]
    acc = {**pc}
    acc["capital_jpy"] = ai_capital(cfg)
    cap, half_cost = acc["capital_jpy"], rc["cost"] / 2
    maxp, per_day, scan = pc["max_positions"], pc["picks_per_day"], cfg["screening"]["top_n"]
    gate = pc.get("gate")
    preds = with_sectors(with_stops(preds, cfg), cfg)
    cal = cal[cal >= preds["date"].min()]
    close = _closes(cfg, preds["code"].unique(), None).reindex(cal).ffill(limit=5)
    cix = {k: j for j, k in enumerate(close.columns)}
    C = close.to_numpy("float64")
    by_date = {d: g for d, g in preds.groupby("date")}
    cash, open_pos, pending = float(cap), [], []
    curve, expo, rec = [], [], []
    for i, d in enumerate(cal):
        for o in pending:
            if o.get("nofill"):
                continue
            px = o["entry"] * (1 + half_cost)
            n = min(o["shares"], int(cash / px // acc["lot_size"]) * acc["lot_size"])
            if n <= 0:
                continue
            cash -= n * px
            open_pos.append(dict(o, shares=n, in_i=i))
        pending = []
        still = []
        for p in open_pos:
            if p["exit_i"] <= i:
                proceeds = p["shares"] * p["exit_px"] * (1 - half_cost)
                cost_in = p["shares"] * p["entry"] * (1 + half_cost)
                cash += proceeds
                rec.append((p["code"], cal[p["sig_i"]], cal[p["in_i"]], d, proceeds / cost_in - 1, cost_in))
            else:
                still.append(p)
        open_pos = still
        value = 0.0
        for p in open_pos:
            c = C[i, p["ci"]]
            value += p["shares"] * (c if np.isfinite(c) else p["entry"])
        eq = cash + value
        curve.append((d, eq))
        expo.append(value / eq if eq > 0 else 0.0)
        g = by_date.get(d)
        if g is None or i + 1 >= len(cal):
            continue
        n_new = min(maxp - len(open_pos), per_day)
        if g["crisis"].iloc[0] == 1:
            n_new = min(n_new, 1)
        if gate_active(gate, g["mkt_dev75"].iloc[0], g["mkt_ret20"].iloc[0], g["crisis"].iloc[0] == 1):
            n_new = min(n_new, gate["max_new"])
        if n_new <= 0:
            continue
        g = learner.order_by(g, "prob").head(scan)
        if acc.get("consensus") and "agreement" in g:
            g = g[g["agreement"] >= acc["consensus"]]
        elif acc.get("weak_consensus") and "agreement" in g and g["mkt_dev75"].iloc[0] < 0:
            g = g[g["agreement"] >= acc["weak_consensus"]]
        held = {p["code"] for p in open_pos}
        cap_sec = acc.get("max_per_sector") if "sector" in g else None
        secs = [p.get("sector") for p in open_pos]
        avail = cash
        for _, r in g.iterrows():
            if n_new <= 0:
                break
            if r["code"] in held or r["code"] not in cix:
                continue
            if cap_sec and secs.count(r["sector"]) >= cap_sec:
                continue
            sz = float(r["_size"]) if "_size" in r and np.isfinite(r["_size"]) else size_mult(acc.get("size_by_agreement"), r.get("agreement"))
            n = order_shares(sized(acc, sz), eq, avail, float(r["close"]) * (1 + half_cost), float(r["_stop"]), eq / maxp * sz)
            if n <= 0:
                continue
            entry = float(r["entry"])
            if cap_sec:
                secs.append(r["sector"])
            pending.append(dict(code=r["code"], ci=cix[r["code"]], shares=n, entry=entry, stop=float(r["_stop"]), sector=r.get("sector"),
                                exit_i=i + int(r["exit_days"]), exit_px=entry * (1 + float(r["ret"])), sig_i=i,
                                nofill=bool(r["_nofill"]) if "_nofill" in r else False))
            held.add(r["code"])
            avail -= n * float(r["close"]) * (1 + half_cost)
            n_new -= 1
    eq = pd.Series(dict(curve))
    tr = pd.DataFrame(rec, columns=["code", "signal", "entry_date", "exit_date", "net", "cost_in"])
    return eq, pd.Series(expo, index=eq.index), tr


def _weekly_universe(store, cfg):
    """週ごとの等金額（配当なし・配当込み、全体と大きさの3区分）と、日ごとの売買代金の順位（AI の保有の区分に使う）。"""
    px = store.load(start="2007-06-01", fields=["close", "volume"])
    close, vol = px["close"], px["volume"]
    close = close.loc[:, [c for c in close.columns if not str(c).startswith("^")]]
    vol = vol.reindex(columns=close.columns)
    tv20 = (close * vol).rolling(20, min_periods=10).mean()
    u = cfg["universe"]
    elig = (tv20 >= u["min_turnover_jpy"]) & (close >= u["min_price"])
    rank = tv20.where(elig).rank(axis=1, ascending=False).astype("float32")
    div = store.load_dividends(start="2007-06-01")
    div = div.reindex(index=close.index, columns=close.columns).fillna(0.0) if len(div) else close * 0.0
    fri = close.resample("W-FRI").last().index
    pos = close.index.searchsorted(fri, side="right") - 1  # 各金曜以前の最後の取引日
    days = close.index[np.unique(pos[pos >= 0])]
    cw = close.loc[days]
    dsum = div.cumsum().loc[days]
    r_px = cw.pct_change()
    r_tr = (cw + dsum.diff()) / cw.shift(1) - 1
    el0, rk0 = elig.loc[days].shift(1), rank.loc[days].shift(1)  # 週の初め（前の金曜）の条件
    clipped = int(((r_px.abs() > 0.5) & (el0 == True)).sum().sum())  # noqa: E712
    r_px, r_tr = r_px.clip(-0.5, 0.5), r_tr.clip(-0.5, 0.5)
    out = {}
    for nm, m in [("all", el0 == True)] + [(b, (rk0 >= lo) & (rk0 <= hi)) for lo, hi, b in BUCKETS]:  # noqa: E712
        out[f"ew_{nm}_px"] = r_px.where(m).mean(axis=1)
        out[f"ew_{nm}_tr"] = r_tr.where(m).mean(axis=1)
        out[f"n_{nm}"] = m.sum(axis=1)
    w = pd.DataFrame(out).iloc[1:]
    w.index = w.index.to_period("W-FRI").to_timestamp(how="end").normalize()  # 金曜の日付にそろえる（金曜が休みの週も）
    return w, rank, clipped


def _indices(cfg, cal):
    import yfinance as yf
    from kabuscout import core
    ix = core.load_indices(cfg)
    jpy = core.index_returns_jpy(ix, cal)["S&P500"]
    usd_ix = ix.assign(usdjpy=1.0)
    usd = core.index_returns_jpy(usd_ix, cal)["S&P500"]
    raw = yf.download(["1306.T", "^N225"], start="2007-06-01", auto_adjust=True, progress=False, group_by="ticker")
    tp = raw["1306.T"]["Close"].copy()
    nk = raw["^N225"]["Close"].copy()
    for s in (tp, nk):
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    tp, nk = tp.reindex(cal).ffill(), nk.reindex(cal).ffill()
    rt, rn = tp.pct_change(), nk.pct_change()
    ok = (rt.index.to_period("M").astype(str).isin(["2008-10", "2011-03"]))
    bad = (rt.abs() > 0.12) & ~ok
    rt[bad] = rn[bad]
    return pd.DataFrame({"spx_jpy": jpy, "spx_usd": usd, "topix_tr": rt.fillna(0), "n225": rn.fillna(0)}), \
        [str(d.date()) for d in rt.index[bad]]


def collect(out: Path) -> None:
    from kabuscout import backtest, learner, pool
    from kabuscout.config import load_config
    from kabuscout.pipeline import dataset, store_of
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    store = store_of(cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    meta = dict(data_last=str(m.index[-1].date()))
    idx, replaced = _indices(cfg, m.index[m.index >= "2007-06-01"])
    idx.to_parquet(out / "indices_daily.parquet")
    meta["topix_replaced_days"] = replaced
    log.info("指数: 済み（1306 の置き換え %d 日）", len(replaced))
    w, rank, clipped = _weekly_universe(store, cfg)
    w.to_parquet(out / "universe_weekly.parquet")
    meta["clipped_weekly_returns"] = clipped
    log.info("等金額: 済み（±50%% で切った件数 %d）", clipped)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    rk = rank.stack()
    rk.index.names = ["signal", "code"]
    rk = rk.rename("tv_rank").reset_index()
    del rank
    pl = pool.load(cfg)
    ds = dataset(cfg, pl)
    del pl
    bc = cfg["backtest"]
    for s in SEEDS:
        p = dict(learner.model_params(cfg), random_state=s)
        pr = backtest.walk_forward(cfg, ds, bc["start_year"], params=p)
        pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
        cal = m.index[m.index >= pr["date"].min()]
        eq, ex, tr = simulate_rec(pr, cal, cfg)
        ref = backtest.simulate(pr, cal, cfg, "ai")["equity"]
        same = bool(np.allclose(ref.to_numpy(), eq.to_numpy(), rtol=1e-9, atol=1e-6))
        tr = tr.merge(rk, on=["signal", "code"], how="left")
        pd.DataFrame({"equity": eq, "exposure": ex}).to_parquet(out / f"seed{s}_daily.parquet")
        tr.to_parquet(out / f"seed{s}_trades.parquet")
        meta.setdefault("seeds", {})[str(s)] = dict(matches_simulate=same, trades=len(tr))
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        log.info("種 %d: 写しと元の一致=%s、取引 %d", s, same, len(tr))


# ---------------------------------------------------------------- analyze（手元）
def _lr(eq: pd.Series) -> float:
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return float(np.log(eq.iloc[-1] / eq.iloc[0]) / yrs)


def analyze(out: Path) -> dict:
    from kabuscout.backtest import after_tax
    meta = json.loads((out / "meta.json").read_text())
    idx = pd.read_parquet(out / "indices_daily.parquet")
    uw = pd.read_parquet(out / "universe_weekly.parquet")
    seeds = {s: pd.read_parquet(out / f"seed{s}_daily.parquet") for s in SEEDS if (out / f"seed{s}_daily.parquet").exists()}
    trades = {s: pd.read_parquet(out / f"seed{s}_trades.parquet") for s in seeds}
    ilv = (1 + idx).cumprod()
    fri = lambda s: s.resample("W-FRI").last().dropna()  # noqa: E731
    W = pd.DataFrame({k: fri(ilv[k]) for k in ilv})
    E = pd.DataFrame({s: fri(d["equity"]) for s, d in seeds.items()})
    X = pd.DataFrame({s: fri(d["exposure"]) for s, d in seeds.items()}).mean(axis=1)  # 週の終わりの投資比率（翌週の初めに使う）
    end = min(W.dropna().index[-1], E.dropna().index[-1], uw.dropna(how="all").index[-1])
    res = dict(meta=meta, periods={})
    for start in (MAIN_START, REF_START):
        t0 = pd.Timestamp(start)
        w = W[(W.index >= t0) & (W.index <= end)]
        e = E[(E.index >= t0) & (E.index <= end)]
        u = uw[(uw.index > w.index[0]) & (uw.index <= end)]
        lv = lambda r: pd.concat([pd.Series([1.0], index=[w.index[0]]), (1 + r.fillna(0)).cumprod()])  # noqa: E731
        ew_px, ew_tr = lv(u["ew_all_px"]), lv(u["ew_all_tr"])
        xm = X.shift(1).reindex(u.index).fillna(0)
        ew_x = lv(xm * u["ew_all_px"])
        ai_pre = float(np.mean([_lr(e[s]) for s in e]))
        ai_post = float(np.mean([np.log(1 + after_tax(e[s])) for s in e]))
        L = dict(spx_jpy=_lr(w["spx_jpy"]), spx_usd=_lr(w["spx_usd"]), topix=_lr(w["topix_tr"]),
                 ew_tr=_lr(ew_tr), ew_px=_lr(ew_px), ew_x=_lr(ew_x), ai_pre=ai_pre, ai_post=ai_post,
                 **{f"ew_{b}_tr": _lr(lv(u[f"ew_{b}_tr"])) for _, _, b in BUCKETS})
        comp = {"為替": L["spx_jpy"] - L["spx_usd"], "米国と日本": L["spx_usd"] - L["topix"], "大きさ": L["topix"] - L["ew_tr"],
                "配当": L["ew_tr"] - L["ew_px"], "現金": L["ew_px"] - L["ew_x"], "銘柄選び": L["ew_x"] - L["ai_pre"],
                "税": L["ai_pre"] - L["ai_post"]}
        hold = {}
        for s, tr in trades.items():
            t = tr[(tr["entry_date"] >= t0) & (tr["entry_date"] <= end)].copy()
            t["days"] = (t["exit_date"] - t["entry_date"]).dt.days.clip(lower=1)
            t["b"] = pd.cut(t["tv_rank"], [0, 100, 500, 1e9], labels=[b for _, _, b in BUCKETS])
            wgt = (t["days"] * t["cost_in"]).groupby(t["b"], observed=False).sum()
            hold[s] = dict(share=(wgt / wgt.sum()).round(4).to_dict(), avg_net=t.groupby("b", observed=False)["net"].mean().round(5).to_dict(),
                           n=t.groupby("b", observed=False).size().to_dict(), unranked=int(t["tv_rank"].isna().sum()))
        res["periods"][start] = dict(end=str(end.date()), log=L, simple={k: float(np.expm1(v)) for k, v in L.items()},
                                     components=comp, total=sum(comp.values()), check=L["spx_jpy"] - L["ai_post"],
                                     exposure_mean=float(xm.mean()), holdings=hold,
                                     per_seed={str(s): dict(pre=_lr(e[s]), post=float(np.log(1 + after_tax(e[s])))) for s in e})
    chk = {}
    for s, d in seeds.items():
        eq = d["equity"][d["equity"].index <= CHECK_END]
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        chk[str(s)] = dict(cagr=float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1), max_dd=float((eq / eq.cummax() - 1).min()))
    res["check_vs_stop_seeds"] = chk
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return res


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "collect":
        collect(out)
    else:
        print(json.dumps(analyze(out), ensure_ascii=False, indent=1, default=str))
