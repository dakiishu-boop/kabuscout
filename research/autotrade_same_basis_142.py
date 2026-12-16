"""autotrade を §121・§139 と同じ基準で測る（ジャーナル §142、spec §9 の残り）。本番には触らない。

§121・§139 と同じ写し（data/research_cache/date_sens/snap、株価は 11/17 まで・終わりは指数のある 11/10）で、
autotrade の本番の設定（autotrade/config.yaml の strategy、税 tax_ai・配当あり）の口座を、
2019年の各月の最初の営業日に100万円で始め、同じ期間の S&P500（円・配当込み・税引き後、§121 と同じ式）と比べる。
AI の点数は本番と同じ作り方（5営業日の順位・3日おきの間引き方 0/1/2 の3つの平均）。種の組 0 と 1 の2通り。
予測は 2019年からのウォークフォワード（年ごとに、その年より前のデータだけで学び直す）。

  python research/autotrade_same_basis_142.py prep 0   # 種0 の予測（間引き方3つ）を作って保存
  python research/autotrade_same_basis_142.py prep 1
  python research/autotrade_same_basis_142.py run      # 口座を回して判定を書く
  python research/autotrade_same_basis_142.py costs    # §143: コストと売買できない日の分解
  python research/autotrade_same_basis_142.py costs --seeds 0,1,2,3,4,5,6 --out result_144.json  # §144: 種の組を増やす
結果は data/research_cache/autotrade_142/ にだけ置く。
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import date_sens as DS  # noqa: E402

MAIN = Path("/Users/enomotodaiki/claude株学習")
DS.HOME = MAIN
DS.OUT = MAIN / "data/research_cache/date_sens"
DS.SNAP = DS.OUT / "snap"
OUT = MAIN / "data/research_cache/autotrade_142"
SEED_SETS = (0, 1)
LINE = 0.58           # autotrade の本番の2段目（autotrade/config.yaml risk.kill_drawdown）
WF_START = 2019
COSTS = {"cost0.2": dict(pk={}, rk={}),
         "cost0.5+fills": dict(pk={"cost": 0.005}, rk={"realistic_fills": True})}


def _cfg():
    import kabuscout.config as C
    C.ROOT = DS.SNAP
    return C.load_config(DS.SNAP / "config.yaml")


def _build(cfg):
    from autotrade import data as D
    t = time.time()
    ds, market, masks = D.build(cfg, horizons=(5,))
    print(f"BUILD {time.time()-t:.0f}s rows={len(ds)} days={len(market.cal)} last={market.cal[-1].date()}", flush=True)
    return ds, market, masks


def prep(seed: int) -> None:
    from autotrade import data as D, features as F, model as M, live
    s = live.load_settings()
    cfg = _cfg()
    ds, market, masks = _build(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    for off in range(3):
        f = OUT / f"score_s{seed}_o{off}.npy"
        if f.exists():
            print("skip", f.name, flush=True)
            continue
        t = time.time()
        ds["_tmp"] = M.walk_forward(ds, F.FEATURES, "y5", 5, WF_START, params=s["model"].get("params"), seeds=(seed,),
                                    sample_every=3, offset=off)
        np.save(f, D.to_wide(ds, "_tmp", masks).astype("float32"))
        print(f"WF seed={seed} off={off} {time.time()-t:.0f}s", flush=True)


def _elig(ds, masks):
    elig = np.zeros(masks["shape"], dtype=bool)
    elig[masks["ii"], masks["jj"]] = ds["elig"].to_numpy()
    return elig


def _account(market, S, elig, p, start, end, pk, rk) -> dict:
    from autotrade import sim
    r = sim.run(market, S, elig, replace(p, **pk), capital=1_000_000, start=str(start.date()), end=str(end.date()),
                dividends=True, **rk)
    eq = r["equity"]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return dict(start=str(eq.index[0].date()), end=str(eq.index[-1].date()),
                after_tax=float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1),
                max_dd=float((eq / eq.cummax() - 1).min()), trades=int(len(r["trades"])))


def judge(rows: list[dict]) -> dict:
    b = [r["beats"] for r in rows]
    w = [r["within"] for r in rows]
    g = pd.Series([r["gap"] for r in rows])
    d = pd.Series([r["max_dd"] for r in rows])
    out = dict(n=len(rows), beats=sum(b), within=sum(w),
               verdict="揺れない" if len(set(b)) == 1 and len(set(w)) == 1 else "揺れる",
               gap_min=float(g.min()), gap_max=float(g.max()), gap_mean=float(g.mean()),
               dd_worst=float(d.min()), dd_best=float(d.max()), dd_mean=float(d.mean()))
    if all("gap_nisa" in r for r in rows):
        out["gap_nisa_mean"] = float(np.mean([r["gap_nisa"] for r in rows]))
    return out


def run() -> dict:
    from autotrade import live
    from autotrade.strategy import Params
    s = live.load_settings()
    p = Params(**s["strategy"])  # 本番のまま（tax_ai 0.20315）
    cfg = _cfg()
    ds, market, masks = _build(cfg)
    elig = _elig(ds, masks)
    ix = pd.read_parquet(DS.SNAP / "data/core_indices.parquet")
    ix.index = pd.to_datetime(ix.index)
    cal = market.cal
    end = DS.index_end(ix, cal)
    starts = [cal[(cal.year == 2019) & (cal.month == m)][0] for m in range(1, 13)]
    idx = {st: (DS.index_cagr(ix, cal, st, end, DS.TAX), DS.index_cagr(ix, cal, st, end, None)) for st in starts}
    res = dict(line=LINE, end=str(end.date()), params=p.to_dict(), groups={}, sanity={})
    for seed in SEED_SETS:
        S = np.nanmean(np.stack([np.load(OUT / f"score_s{seed}_o{o}.npy") for o in range(3)]), axis=0)
        # 確かめ（判定に使わない）: 2019-01 開始・税引き前・コスト0.2% を §102 の「4銘柄 +19.6%・−31.6%」と並べる
        res["sanity"][f"s{seed}"] = _account(market, S, elig, replace(p, tax_ai=0.0), starts[0], end, {}, {})
        for name, c in COSTS.items():
            rows = []
            for st in starts:
                a = _account(market, S, elig, p, st, end, c["pk"], c["rk"])
                it, inisa = idx[st]
                a.update(idx_taxed=it, idx_nisa=inisa, gap=a["after_tax"] - it, gap_nisa=a["after_tax"] - inisa,
                         beats=bool(a["after_tax"] > it), within=bool(-a["max_dd"] < LINE))
                rows.append(a)
                print(f"s{seed} {name} {a['start']}: 税引き後 {a['after_tax']:+.1%}・S&P500 {it:+.1%}・差 {a['gap']*100:+.1f}pt・"
                      f"最大下落 {a['max_dd']:.1%}・取引 {a['trades']}", flush=True)
            res["groups"][f"s{seed}_{name}"] = dict(rows=rows, judge=judge(rows))
            print(f"判定 s{seed} {name}:", res["groups"][f"s{seed}_{name}"]["judge"], flush=True)
    print("確かめ（税引き前・2019-01・コスト0.2%）:", res["sanity"], flush=True)
    DS.write_json(OUT / "result.json", res)
    return res


# §143: コストと「売買できない日」の分解（§142 と同じ予測・同じ12の開始月）
COSTS_143 = {f"cost{c:.1f}+fills": dict(pk={"cost": c / 100}, rk={"realistic_fills": True}) for c in (0.0, 0.1, 0.2, 0.3, 0.5)}
COSTS_143["cost0.5"] = dict(pk={"cost": 0.005}, rk={})


def _breakeven(xs, ys):
    """(x, y) の折れ線が 0 を横切る x。横切らなければ None。"""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 >= 0 >= y1 or y0 <= 0 <= y1:
            return float(x0 + (x1 - x0) * (0 - y0) / (y1 - y0)) if y1 != y0 else float(x0)
    return None


def costs_143(seeds=SEED_SETS, out_name: str = "result_143.json") -> dict:
    from autotrade import live
    from autotrade.strategy import Params
    s = live.load_settings()
    p = Params(**s["strategy"])
    cfg = _cfg()
    ds, market, masks = _build(cfg)
    elig = _elig(ds, masks)
    ix = pd.read_parquet(DS.SNAP / "data/core_indices.parquet")
    ix.index = pd.to_datetime(ix.index)
    cal = market.cal
    end = DS.index_end(ix, cal)
    starts = [cal[(cal.year == 2019) & (cal.month == m)][0] for m in range(1, 13)]
    idx = {st: DS.index_cagr(ix, cal, st, end, DS.TAX) for st in starts}
    idx_nisa = {st: DS.index_cagr(ix, cal, st, end, None) for st in starts}
    out = dict(end=str(end.date()), seeds=list(seeds), groups={})
    for seed in seeds:
        S = np.nanmean(np.stack([np.load(OUT / f"score_s{seed}_o{o}.npy") for o in range(3)]), axis=0)
        for name, c in COSTS_143.items():
            rows = []
            for st in starts:
                a = _account(market, S, elig, p, st, end, c["pk"], c["rk"])
                a.update(idx_taxed=idx[st], gap=a["after_tax"] - idx[st], beats=bool(a["after_tax"] > idx[st]),
                         within=bool(-a["max_dd"] < LINE), idx_nisa=idx_nisa[st], gap_nisa=a["after_tax"] - idx_nisa[st])
                rows.append(a)
            out["groups"][f"s{seed}_{name}"] = dict(rows=rows, judge=judge(rows))
            j = out["groups"][f"s{seed}_{name}"]["judge"]
            print(f"s{seed} {name}: 勝ち {j['beats']}/12 差の平均 {j['gap_mean']*100:+.1f}pt（{j['gap_min']*100:+.1f}〜{j['gap_max']*100:+.1f}）"
                  f" 最大下落 平均 {j['dd_mean']:.1%}・最悪 {j['dd_worst']:.1%}", flush=True)
    # 損益分岐のコスト: 売買できない日ありの 0.0〜0.3% の4点で、24通りの差の平均を直線で結び 0 になるところ
    xs = [0.0, 0.1, 0.2, 0.3]
    ys = [float(np.mean([out["groups"][f"s{sd}_cost{c:.1f}+fills"]["judge"]["gap_mean"] for sd in seeds])) for c in xs]
    out["breakeven"] = dict(costs=xs, gap_mean=ys, breakeven_cost_pct=_breakeven(xs, ys))
    print("損益分岐:", out["breakeven"], flush=True)
    # §144: 種の組ごとの損益分岐（同じ4点・同じ直線）。横切らなければ None と below/above
    out["breakeven_by_seed"] = {}
    for sd in seeds:
        ysd = [out["groups"][f"s{sd}_cost{c:.1f}+fills"]["judge"]["gap_mean"] for c in xs]
        be = _breakeven(xs, ysd)
        side = None if be is not None else ("below0.0" if ysd[0] < 0 else "above0.3")
        out["breakeven_by_seed"][f"s{sd}"] = dict(gap_mean=ysd, breakeven_cost_pct=be, outside=side)
        print(f"損益分岐 s{sd}:", be, side, flush=True)
    DS.write_json(OUT / out_name, out)
    return out


if __name__ == "__main__":
    import _lab
    _lab.setup_logging()
    if sys.argv[1] == "prep":
        prep(int(sys.argv[2]))
    elif sys.argv[1] == "costs":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--seeds", default=",".join(map(str, SEED_SETS)))
        ap.add_argument("--out", default="result_143.json")
        a = ap.parse_args(sys.argv[2:])
        costs_143(tuple(int(x) for x in a.seeds.split(",")), a.out)
    else:
        run()
