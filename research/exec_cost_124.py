"""ジャーナル §124: お金を使わずに約定のずれを見積もる（利確の「触れただけ」・損切の場中の滑り）。

  python research/exec_cost_124.py prep   # §121 の基準と同じシグナル表と種0〜2の予測を作る（約1時間。済んだものは飛ばす）
  python research/exec_cost_124.py run    # A（触れただけ）・B（5分足の損切の滑り）・コスト0% の口座を計算して判定

本番には触らない。§121 の写し（data/research_cache/date_sens/snap）を読み、作ったものは data/research_cache/exec_124/ にだけ置く。
判定の基準は JOURNAL §124（結果を見る前に commit 済み）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import date_sens as DS  # noqa: E402

OUT = DS.HOME / "data/research_cache/exec_124"
SEEDS = (0, 1, 2)
B_FROM, B_TO = pd.Timestamp("2026-08-01"), pd.Timestamp("2026-11-10")
TOP = 15


def _cfg():
    import kabuscout.config as C
    C.ROOT = DS.SNAP
    return C.load_config(DS.SNAP / "config.yaml")


def prep() -> None:
    import _lab
    from kabuscout import data
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = _cfg()
    with DS.patch_closed_days(pd.DatetimeIndex([])):
        store = data.PriceStore(cfg["data"]["price_dir"])
        pl = _lab.build_pool(cfg, store, _lab.universe(cfg), "exec124")
        ds = _lab.dataset(cfg, pl)
        del pl
        for s in SEEDS:
            p = OUT / f"parts_s{s}.parquet"
            if not p.exists():
                DS._write_parquet(DS.seed_parts(cfg, ds, s), p)
                _lab.log.info("種%d 済み", s)


# ---------------------------------------------------------------- 売買の結果の計算し直し
def outcomes2(p: dict, atr, k_tp, k_sl, H, touch="fill", stop_extra=0.0, rng=None):
    """learner.outcomes（stop="intraday"）と同じ。touch: 触れただけの利確を fill（今）/none（約定しない）/half（半分の確率）。
    stop_extra: 場中の損切（寄付の窓開けでないもの）に、損切の値段の何割を追加で不利にするか。"""
    from kabuscout.risk import tick_size
    entry = p["entry"]
    n = len(entry)
    tp, sl = entry + k_tp * atr, entry - k_sl * atr
    fac = p.get("fac")
    fac = np.ones(n) if fac is None else np.nan_to_num(np.asarray(fac, dtype="float64"), nan=1.0)
    slip = tick_size(np.nan_to_num(entry, nan=1000.0) * fac) / fac
    done = np.zeros(n, bool)
    lab = np.zeros(n, dtype="int8")
    exit_px = np.full(n, np.nan)
    exit_k = np.full(n, np.nan)
    touch_only_exit = np.zeros(n, bool)
    for k in range(1, H + 1):
        hi, lo, op = p["h"][k - 1], p["l"][k - 1], p["o"][k - 1]
        ok = ~np.isnan(hi)
        hit_sl = ok & ~done & (lo <= sl)
        raw_tp = ok & ~done & (hi >= tp) & ~hit_sl
        gap_tp = (op >= tp) if k > 1 else np.zeros(n, bool)
        only = raw_tp & ~gap_tp & (hi < tp + slip)
        if touch == "none":
            hit_tp = raw_tp & ~only
        elif touch == "half":
            hit_tp = raw_tp & ~(only & (rng.random(n) < 0.5))
        else:
            hit_tp = raw_tp
        touch_only_exit |= hit_tp & only
        gap_sl = (op <= sl) if k > 1 else np.zeros(n, bool)
        px_sl = (np.minimum(op, sl) if k > 1 else sl) - slip - np.where(gap_sl, 0.0, sl * stop_extra)
        exit_px = np.where(hit_sl, px_sl, exit_px)
        exit_px = np.where(hit_tp, np.maximum(op, tp) if k > 1 else tp, exit_px)
        lab = np.where(hit_tp, 1, lab)
        exit_k = np.where(hit_sl | hit_tp, k, exit_k)
        done |= hit_sl | hit_tp
    last = p["c"][H - 1]
    timeout = ~done & ~np.isnan(last)
    exit_px = np.where(timeout, last, exit_px)
    exit_k = np.where(timeout, H, exit_k)
    complete = (done | timeout) & np.isfinite(entry) & np.isfinite(atr)
    return dict(label=lab, ret=exit_px / entry - 1, exit_days=exit_k, complete=complete, touch_only=touch_only_exit)


class Paths:
    """全行の売買ルールごとの値動きの表（一度だけ作って使い回す）。"""

    def __init__(self, preds, cfg, store):
        from kabuscout import learner
        from kabuscout.strategies import plan_for
        lab = cfg["labeling"]
        plans = [plan_for(k.split(","), lab) for k in preds["strategies"]]
        self.key = pd.Series([(p["tp_atr"], p["sl_atr"], p["horizon_days"]) for p in plans], index=preds.index)
        px = store.load(codes=sorted(preds["code"].unique()))
        c = px["close"].ffill(limit=5)
        fac = store.split_factor(c.index, c.columns).to_numpy()
        o, h, l = (px[k].fillna(c) for k in ("open", "high", "low"))
        tix = {d: i for i, d in enumerate(c.index)}
        cix = {k: i for i, k in enumerate(c.columns)}
        arrs = [x.to_numpy("float32") for x in (o, h, l, c)]
        self.groups = []
        for plan, g in preds.groupby(self.key):
            pth = learner.forward_paths(*arrs, g["date"].map(tix).to_numpy(int), g["code"].map(cix).to_numpy(int), int(plan[2]), fac=fac)
            self.groups.append((plan, g.index, pth, g["atr"].to_numpy(float)))

    def relabel(self, preds, **kw):
        out = preds.copy().astype({"ret": "float64", "exit_days": "float64", "label": "float64", "complete": "bool"})
        out["touch_only"] = False
        rng = np.random.default_rng(124)
        for (kt, ks, hz), idx, pth, atr in self.groups:
            r = outcomes2(pth, atr, kt, ks, int(hz), rng=rng, **kw)
            for col in ("ret", "label", "exit_days", "complete", "touch_only"):
                out.loc[idx, col] = np.asarray(r[col])
        return out.assign(_relabeled=1)


def account(cfg, preds, cal, cost=None) -> dict:
    from kabuscout import backtest
    p = preds[preds["date"] >= pd.Timestamp("2019-01-01")]
    backtest._CLOSE.clear()
    sim = backtest.simulate(p, cal, cfg, "ai", cost=cost)
    st = backtest._stats(sim["equity"], sim["trades"], sim["exposure"])
    return dict(after_tax=st["after_tax"], cagr=st["cagr"], max_dd=st["max_dd"], trades=st.get("trades"),
                start=str(sim["equity"].index[0].date()), end=str(sim["equity"].index[-1].date()))


# ---------------------------------------------------------------- B: 5分足の損切
def stop_slippage(preds, cfg, store) -> pd.DataFrame:
    from kabuscout.risk import tick_size
    from kabuscout.strategies import plan_for
    lab = cfg["labeling"]
    d = preds[(preds["date"] >= B_FROM) & (preds["date"] <= B_TO)]
    d = d.sort_values(["date", "prob"], ascending=[True, False]).groupby("date").head(TOP)
    px = store.load(codes=sorted(d["code"].unique()), fields=["open"])["open"]
    days = px.index
    bars = pd.concat([pd.read_parquet(f) for f in sorted((DS.HOME / "data/intraday/5m").glob("2026-*.parquet"))])
    bars = bars[(bars["volume"] > 0) & bars["code"].isin(d["code"].unique())]
    bars["day"] = bars["datetime"].dt.normalize()
    bars = bars.sort_values(["code", "datetime"])
    by_code = {k: g for k, g in bars.groupby("code")}
    rows = []
    for r in d.itertuples():
        plan = plan_for(r.strategies.split(","), lab)
        i = days.searchsorted(r.date, side="right")
        if i >= len(days) or r.code not in by_code:
            continue
        eday = days[i]
        entry = px.at[eday, r.code]
        if not np.isfinite(entry):
            continue
        tp, sl = entry + plan["tp_atr"] * r.atr, entry - plan["sl_atr"] * r.atr
        span = days[i:i + int(plan["horizon_days"])]
        g = by_code[r.code]
        g = g[g["day"].isin(span)]
        if g.empty or g["day"].iloc[0] != eday or abs(g["open"].iloc[0] / entry - 1) > 0.03:  # 5分足が無い・分割などでずれている
            continue
        tick = float(tick_size(np.array([sl]))[0])
        first = ~g["day"].duplicated()
        for b, is_first in zip(g.itertuples(), first):
            if b.low <= sl:
                kind = "gap" if (is_first and b.open <= sl and b.day != eday) else "intraday"
                low_x = max(0.0, sl - b.open) if kind == "intraday" else np.nan
                up_x = max(0.0, (sl - tick) - b.close) if kind == "intraday" else np.nan
                rows.append(dict(date=r.date, code=r.code, kind=kind, sl=sl, tick=tick,
                                 low_pct=low_x / sl, up_pct=up_x / sl, low_ticks=low_x / tick, up_ticks=up_x / tick))
                break
            if b.high >= tp:
                break
    return pd.DataFrame(rows)


def run() -> dict:
    import _lab
    from kabuscout import data
    cfg = _cfg()
    ix = pd.read_parquet(DS.SNAP / "data/core_indices.parquet")
    ix.index = pd.to_datetime(ix.index)
    res = {}
    with DS.patch_closed_days(pd.DatetimeIndex([])):
        store = data.PriceStore(cfg["data"]["price_dir"])
        cal = _lab.calendar(cfg, store)
        cal = cal[cal <= DS.index_end(ix, cal)]
        preds = DS.ensemble([pd.read_parquet(OUT / f"parts_s{s}.parquet") for s in SEEDS])
        base = account(cfg, preds, cal)
        ref = json.loads((DS.OUT / "r_base_g0.json").read_text())
        res["check_base"] = dict(base=base, ref_after_tax=ref["after_tax"], ref_trades=ref["trades"],
                                 match=abs(base["after_tax"] - ref["after_tax"]) < 1e-6 and base["trades"] == ref["trades"])
        print("確かめ（§121 の基準と一致）:", res["check_base"])
        paths = Paths(preds, cfg, store)
        same = paths.relabel(preds)
        diff = (same["ret"] - preds["ret"].astype(float)).abs()
        res["check_relabel"] = dict(max_abs_diff=float(diff.max()), n_diff=int((diff > 1e-6).sum()), n=len(diff))
        print("確かめ（計算し直しが元と同じ）:", res["check_relabel"])
        tpx = same[same["label"] == 1]
        res["A_share_touch_only"] = float(tpx["touch_only"].mean())
        res["A_share_touch_only_2019"] = float(tpx.loc[tpx["date"] >= "2019-01-01", "touch_only"].mean())
        print(f"A 利確のうち触れただけ: 全期間 {res['A_share_touch_only']:.1%}・2019年〜 {res['A_share_touch_only_2019']:.1%}")
        res["cost0"] = account(cfg, preds, cal, cost=0.0)
        res["A1"] = account(cfg, paths.relabel(preds, touch="none"), cal)
        res["A_half"] = account(cfg, paths.relabel(preds, touch="half"), cal)
        sl = stop_slippage(preds, cfg, store)
        sl.to_csv(OUT / "stops_5m.csv", index=False)
        intr = sl[sl["kind"] == "intraday"]
        res["B"] = dict(n=len(sl), n_gap=int((sl["kind"] == "gap").sum()), n_intraday=len(intr),
                        **{f"{c}_{s}": float(getattr(intr[c], s)()) for c in ("low_pct", "up_pct", "low_ticks", "up_ticks") for s in ("mean", "median")},
                        low_pct_p90=float(intr["low_pct"].quantile(0.9)), up_pct_p90=float(intr["up_pct"].quantile(0.9)),
                        share_low_pos=float((intr["low_pct"] > 0).mean()))
        print("B 損切（5分足）:", res["B"])
        res["B_low"] = account(cfg, paths.relabel(preds, stop_extra=res["B"]["low_pct_mean"]), cal)
        res["B_up"] = account(cfg, paths.relabel(preds, stop_extra=res["B"]["up_pct_mean"]), cal)
        res["real"] = account(cfg, paths.relabel(preds, touch="half", stop_extra=res["B"]["low_pct_mean"]), cal)
        res["harsh"] = account(cfg, paths.relabel(preds, touch="none", stop_extra=res["B"]["up_pct_mean"]), cal)
    b = res["check_base"]["base"]["after_tax"]
    ruler = res["cost0"]["after_tax"] - b
    for k in ("cost0", "A1", "A_half", "B_low", "B_up", "real", "harsh"):
        res[k]["diff_after_tax"] = res[k]["after_tax"] - b
        print(f"{k}: 税引き後 {res[k]['after_tax']:+.2%}（基準との差 {res[k]['diff_after_tax']*100:+.2f}pt）・最大下落 {res[k]['max_dd']:.1%}・取引 {res[k]['trades']}")
    res["ruler_0p2"] = ruler
    res["verdict"] = "0.2% は覆っている" if -res["real"]["diff_after_tax"] < ruler else "0.2% では足りない"
    a = -res["A1"]["diff_after_tax"] * 100
    res["A_size"] = "小さい" if a < 0.5 else ("中くらい" if a <= 2 else "大きい")
    print(f"物差し（0.2% の上乗せ分）: {ruler*100:.2f}pt → 判定: {res['verdict']}・A の大きさ: {res['A_size']}")
    DS.write_json(OUT / "result.json", res)
    return res


if __name__ == "__main__":
    import _lab
    _lab.setup_logging()
    {"prep": prep, "run": run}[sys.argv[1]]()
