"""§135: 週次レポートの 🔴（104週の「AI − ランダム」）が、ほかの種・並びでも出るのかを、edge_report と同じ物差しで確かめる。
読み方は §135（計算の前に commit）。結果を見た後で読み方と計算を変えない。

  python research/seedrnd_m127.py random POOL OUT     # 土台（9f6709f＋fix127.patch）の中で、種42・stable の preds からランダムを1回作る
  python research/seedrnd_m127.py judge RUNS OUT      # equity_*.csv（37本）と OUT/random_equity.csv から判定

random は本番のデータ（12/7 のキャッシュ）と m127-after-prep の pool.parquet を読むだけ。台帳には書かない
（robust_p5.run は呼ばない。KABUSCOUT_TRIALS は捨てる場所に向ける）。
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 土台（9f6709f＋fix127.patch）の research/ に写して動かす
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEEDS30 = [(str(s), str(o)) for s in range(42, 48) for o in range(1, 6)]
SEEDS7 = [(str(s), "stable") for s in range(42, 49)]
MAIN_END = pd.Timestamp("2026-12-04")   # 主: 週次レポートの 🔴 の窓の終わり（12/6 の backtest.json の最後の週）
SUB_CUT = pd.Timestamp("2025-11-30")    # 副: この日以前の最後の週に終わる52週の窓（§134 と同じ時期）
DAYS = ("2008-01-04", "2026-12-07")


def weekly(s: pd.Series) -> list:
    """backtest.run の weekly と同じ（W-FRI の最後の値、整数に丸める）"""
    return [[d.strftime("%Y-%m-%d"), round(float(v))] for d, v in s.resample("W-FRI").last().dropna().items()]


def make_random(pool_file: str, out: str) -> None:
    os.environ.setdefault("KABUSCOUT_TRIALS", "/tmp/seedrnd_trials_discard.jsonl")  # 台帳の行は作らない
    from kabuscout import backtest, learner
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.pipeline import dataset
    cfg = load_config()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    pl = pd.read_parquet(pool_file)
    ds = dataset(cfg, pl)
    p = dict(learner.model_params(cfg), random_state=42)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, order="stable")
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    ai = backtest.simulate(pr, cal, cfg, "ai")["equity"]
    rnd = [backtest.simulate(pr, cal, cfg, "random", seed=s)["equity"] for s in range(5)]
    rnd_eq = pd.concat(rnd, axis=1).mean(axis=1)
    ai.rename("equity").to_csv(o / "ai_s42_ostable_here.csv")
    rnd_eq.rename("equity").to_csv(o / "random_equity.csv")
    for s, r in enumerate(rnd):
        r.rename("equity").to_csv(o / f"random_{s}.csv")
    print("SEEDRND_RANDOM " + json.dumps(dict(rows=int(len(pr)), start=str(cal[0].date()), end=str(cal[-1].date()), days=int(len(cal))),
                                         ensure_ascii=False))


def _window(ai: pd.Series, rnd: pd.Series, w: int, end: pd.Timestamp) -> dict:
    """kabuscout.upkeep.edge_report をそのまま呼ぶ。週の曲線を end 以前で切り、最後の週に終わる w 週の窓の行を返す"""
    from kabuscout.upkeep import edge_report
    a = [x for x in weekly(ai) if pd.Timestamp(x[0]) <= end]
    r = [x for x in weekly(rnd) if pd.Timestamp(x[0]) <= end]
    rep = edge_report(dict(curve=dict(ai=a, random=r), start=a[0][0], end=a[-1][0]))
    row = next(x for x in rep["windows"] if x["weeks"] == w)
    return dict(row, week_end=a[-1][0])


def _year_ret(s: pd.Series, y: int) -> float:
    prev = s[s.index.year < y]
    return float(s[s.index.year == y].iloc[-1] / prev.iloc[-1] - 1)


def judge(runs: str, out: str) -> dict:
    o = Path(out)
    rnd = pd.read_csv(o / "random_equity.csv", index_col=0, parse_dates=True)["equity"].astype("float64")
    files = {}
    for f in sorted(Path(runs).rglob("equity_*.csv")):
        m = re.search(r"equity_s(\d+)_o(\w+)\.csv$", f.name)
        if m:
            files[(m.group(1), m.group(2))] = f
    missing = [f"s{s}_o{od}" for s, od in SEEDS30 + SEEDS7 if (s, od) not in files]
    problems = []
    rows = []
    for (s, od), f in sorted(files.items(), key=lambda kv: (kv[0][1] == "stable", int(kv[0][0]), kv[0][1])):
        ai = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0].astype("float64")
        if not ai.index.equals(rnd.index):
            problems.append(f"s{s}_o{od}: 日付がランダムと一致しない（{ai.index[0].date()}〜{ai.index[-1].date()}・{len(ai)}日 と "
                            f"{rnd.index[0].date()}〜{rnd.index[-1].date()}・{len(rnd)}日）")
            continue
        mn = _window(ai, rnd, 104, MAIN_END)
        sb = _window(ai, rnd, 52, SUB_CUT)
        rows.append(dict(seed=s, order=od,
                         main=dict(week_end=mn["week_end"], diff=mn.get("latest"), pct=mn.get("percentile"), n_past=mn.get("n_past"),
                                   status=mn["status"], median=mn.get("median")),
                         sub=dict(week_end=sb["week_end"], diff=sb.get("latest"), pct=sb.get("percentile"), n_past=sb.get("n_past"),
                                  status=sb["status"], median=sb.get("median")),
                         ai_2025=_year_ret(ai, 2025), diff_2025=_year_ret(ai, 2025) - _year_ret(rnd, 2025)))
    # 種42・stable の再現の確かめ（判定は止めない）
    repro = None
    here = o / "ai_s42_ostable_here.csv"
    if here.exists() and ("42", "stable") in files:
        a = pd.read_csv(here, index_col=0, parse_dates=True)["equity"].astype("float64")
        b = pd.read_csv(files[("42", "stable")], index_col=0, parse_dates=True).iloc[:, 0].astype("float64")
        j = a.index.intersection(b.index)
        rel = (a.reindex(j) / b.reindex(j) - 1).abs()
        repro = dict(same_dates=bool(a.index.equals(b.index)), max_rel_diff=float(rel.max()), last_here=float(a.iloc[-1]),
                     last_m127=float(b.iloc[-1]))
    r_main = rnd[rnd.index <= MAIN_END]
    rw = pd.Series({pd.Timestamp(d): v for d, v in weekly(r_main)})
    rnd_info = dict(ret_2025=_year_ret(rnd, 2025), ret_104w=float(rw.iloc[-1] / rw.iloc[-105] - 1), week_end=str(rw.index[-1].date()),
                    ret_2025_backtest_20261206=0.22790207832161213)
    main30 = [r for r in rows if r["order"] != "stable"]
    st7 = [r for r in rows if r["order"] == "stable"]
    complete = not missing and not problems and len(main30) == 30 and len(st7) == 7

    def verdict(k):
        if not complete:
            return "欠けあり（判定しない）"
        return "その時期全体の弱さ（種42だけではない）" if k >= 20 else "主に種42の道筋の運" if k <= 10 else "区別できない"

    res = dict(files=len(files), missing=missing, problems=problems, n=len(main30), n_stable=len(st7), random=rnd_info, repro=repro)
    for key in ("main", "sub"):
        k = sum(1 for r in main30 if r[key]["pct"] is not None and r[key]["pct"] < 0.10)
        k25 = sum(1 for r in main30 if r[key]["pct"] is not None and r[key]["pct"] < 0.025)
        res[key] = dict(k=k, k_alert=k25, verdict=verdict(k),
                        median_diff=float(np.median([r[key]["diff"] for r in main30])) if main30 else None,
                        median_pct=float(np.median([r[key]["pct"] for r in main30])) if main30 else None,
                        stable_k=sum(1 for r in st7 if r[key]["pct"] is not None and r[key]["pct"] < 0.10))
    res["median_diff_2025"] = float(np.median([r["diff_2025"] for r in main30])) if main30 else None
    res["rows"] = rows
    (o / "seedrnd.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for r in rows:
        print("SEEDRND " + json.dumps(r, ensure_ascii=False))
    summ = {k: v for k, v in res.items() if k != "rows"}
    summ["pct_main"] = {f"s{r['seed']}_o{r['order']}": round(r["main"]["pct"], 3) for r in rows}
    summ["pct_sub"] = {f"s{r['seed']}_o{r['order']}": round(r["sub"]["pct"], 3) for r in rows}
    print("SEEDRND_SUMMARY " + json.dumps(summ, ensure_ascii=False))
    short = dict(files=len(files), main=[res["main"]["k"], res["main"]["verdict"]], sub=[res["sub"]["k"], res["sub"]["verdict"]],
                 repro=None if repro is None else round(repro["max_rel_diff"], 6), problems=len(problems), missing=len(missing))
    (o / "notice.txt").write_text(json.dumps(short, ensure_ascii=False, separators=(",", ":")))
    print(f"読めたファイル {len(files)}（欠け {len(missing)}・日付の不一致 {len(problems)}）")
    for key, name in (("main", "主 104週"), ("sub", "副 52週")):
        x = res[key]
        print(f"{name}: 30回のうち下位10% {x['k']}回（下位2.5% {x['k_alert']}回）→ {x['verdict']}。"
              f"中央値 AI−ランダム {math.expm1(x['median_diff']) if x['median_diff'] is not None else float('nan'):+.1%}・下から {x['median_pct'] or 0:.0%}")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "random":
        make_random(sys.argv[2], sys.argv[3])
    else:
        judge(sys.argv[2], sys.argv[3])
