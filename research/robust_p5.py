"""夜間の自律実行 フェーズ5（頑健性）とフェーズ6（本番 AI のゲート判定を頑健性の中央値で）。新しい戦略・パラメータは試さない。

データ: 12/7 のキャッシュ（B = kabuscout-data-47774660130、最終日 2026-12-07）で固定。シグナル表は今のコード（PR 63）で1回だけ作り直し、
       全実行で同じ表（成果物）を使う。指紋（最終日・行数・SHA256）を prep で記録し、各実行で同じことを確かめる。
組: 種 42〜47（6つ）× 並び 1〜5（learner.order_rows の整数＝同じ日付の中の並びを乱数で入れ替え）＝ 30回。
    本番と同じ口座の過去ペーパートレード（walk_forward → with_stops → with_sectors → simulate、種だけ変える）。
台帳: 各実行を kind="robustness_run" で書く（N に数えない）。成果物の trials_robustness.jsonl。

  python research/robust_p5.py prep OUT                 # シグナル表を作り直して保存・指紋・G1 の打ち切りテスト
  python research/robust_p5.py run SEED ORDER POOL OUT  # 1回分
  python research/robust_p5.py aggregate DIR OUT        # 分布・止める線・ゲート（フェーズ6）
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LAST_DAY = pd.Timestamp("2026-12-07")
STOP_LINE_1 = 0.289  # 本番の1段目（§117、種7つの最悪）。aggregate でキャッシュの stop_seeds.json の値と照らす（読むだけ）
SEEDS, ORDERS = (42, 43, 44, 45, 46, 47), (1, 2, 3, 4, 5)
DPY = 252
HOLDOUT = 0.30


def series_stats(equity: pd.Series) -> dict:
    """口座の毎日の資産から: 最大下落・年率 Sharpe・t（日次 Sharpe×√T）・最後の30%の年率 Sharpe。
    ゲート（gates.evaluate）と同じく、最初と最後の動きの無い日は除く。"""
    d = equity.pct_change().fillna(0.0).to_numpy("float64")
    nz = np.flatnonzero(d != 0)
    d = d[nz[0]:nz[-1] + 1] if len(nz) else d[:0]
    T = len(d)
    sd = d.std(ddof=1) if T > 1 else 0.0
    sr = d.mean() / sd if sd > 0 else float("nan")
    k = int(math.floor(T * (1 - HOLDOUT)))
    h = d[k:]
    sh = h.mean() / h.std(ddof=1) if len(h) > 1 and h.std(ddof=1) > 0 else float("nan")
    eq = equity.to_numpy("float64")
    dd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return dict(max_dd=dd, sharpe_annual=float(sr * math.sqrt(DPY)), t_stat=float(sr * math.sqrt(T)),
                last30_sharpe_annual=float(sh * math.sqrt(DPY)), T=T)


def dist(x) -> dict:
    a = np.sort(np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype="float64"))
    if not len(a):
        return {}
    q = lambda p: float(np.quantile(a, p))
    return dict(n=int(len(a)), min=float(a[0]), p05=q(0.05), median=q(0.5), p95=q(0.95), max=float(a[-1]))


def depth_rank(depths, line: float) -> float:
    """最大下落の深さ（正の値）の分布で、line が何%点か（line より浅い実行の割合。同じ値は半分に数える）。"""
    a = np.asarray(depths, dtype="float64")
    return float(((a < line).sum() + 0.5 * (a == line).sum()) / len(a))


def _cfg():
    from kabuscout.config import load_config
    return load_config()


def prep(out: str) -> None:
    import gates_existing as ge
    from kabuscout import pool, snapshot
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    from kabuscout.pipeline import dataset, params_path
    from kabuscout.strategies import load_params
    cfg = _cfg()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    store = PriceStore(cfg["data"]["price_dir"])
    con = connect(cfg["data"]["db_path"])
    uni = pd.read_sql("SELECT * FROM universe", con)
    pl = pool.build_full(store, cfg, uni)
    if pl["date"].max() > LAST_DAY:
        raise SystemExit(f"{LAST_DAY.date()} より後の行がある: {pl['date'].max()}")
    pl.to_parquet(o / "pool.parquet", compression="zstd")
    ds = dataset(cfg, pl)
    cal = store.load(fields=["close"])["close"].index
    trunc = ge.truncation(store, cfg, pd.read_sql("SELECT code, sector33 FROM universe", con), load_params(params_path(cfg)), cal)
    res = dict(pool=snapshot.fingerprint(pl), dataset=snapshot.fingerprint(ds), price_last_day=str(cal[-1].date()),
               truncation=trunc, truncation_ok=all(v["ok"] for v in trunc.values()))
    (o / "prep.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print("=====PREP_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====PREP_END=====")


def run(seed: int, order, pool_file: str, out: str) -> None:
    from kabuscout import backtest, ledger, learner, snapshot
    from kabuscout.data import PriceStore
    from kabuscout.pipeline import dataset
    cfg = _cfg()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    pl = pd.read_parquet(pool_file)
    ds = dataset(cfg, pl)
    fp = dict(pool=snapshot.fingerprint(pl), dataset=snapshot.fingerprint(ds))
    p = dict(learner.model_params(cfg), random_state=seed)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, order=order)
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    r = backtest.simulate(pr, cal, cfg, "ai")
    st = backtest._stats(r["equity"], r["trades"])
    ss = series_stats(r["equity"])
    tag = f"s{seed}_o{order}"
    r["equity"].rename("equity").to_csv(o / f"equity_{tag}.csv")
    r["trades"].to_csv(o / f"trades_{tag}.csv", index=False)
    res = dict(seed=seed, order=order, cagr=st["cagr"], trades=st["trades"], max_dd_stats=st["max_dd"], **ss, data=fp,
               end=str(cal[-1].date()))
    ledger.set_data_fp(fp["dataset"])
    row = ledger.trial_row("production_ai", dict(model=learner.model_params(cfg), seed=seed, row_order=order),
                           [str(cal[0].date()), str(cal[-1].date())], st["trades"],
                           dict(sharpe_daily=ss["sharpe_annual"] / math.sqrt(DPY), sharpe_annual=ss["sharpe_annual"],
                                t_stat=ss["t_stat"], n_days=ss["T"]),
                           verdict=os.environ.get("P5_KIND", "robustness_run"), source=os.environ.get("P5_SOURCE", "overnight:p5"),
                           kind=os.environ.get("P5_KIND", "robustness_run"), original_id=os.environ.get("P5_ORIGINAL_ID") or None)
    ledger.append([row], cfg)
    res["ledger_id"] = row["id"]
    res["ledger_row"] = row
    (o / f"stats_{tag}.json").write_text(json.dumps(res, default=float))
    print("=====P5_BEGIN=====")
    print(json.dumps(res, default=float))
    print("=====P5_END=====")


def aggregate(d: str, out: str) -> None:
    """フェーズ5の分布とフェーズ6のゲート判定。N・V は KABUSCOUT_TRIALS の台帳（ワークフローではフェーズ3の後の写し
    research/ledger_snapshots/trials_393c2c5.jsonl）＋キャッシュ B の DB の研究ループの口座の試行から。N は今のまま（+1 しない）。
    参考にキャッシュ B の data/trials.jsonl での N・V も出す。"""
    import gates
    from kabuscout import ledger
    from kabuscout.db import connect
    cfg = _cfg()
    th = gates.thresholds()
    D = Path(d)
    runs = [json.loads(p.read_text()) for p in sorted(D.rglob("stats_s*_o*.json"))]
    prep_res = json.loads(next(D.rglob("prep.json")).read_text())
    fps = {(r["data"]["dataset"]["sha256"], r["data"]["dataset"]["rows"]) for r in runs}
    have = [(r["seed"], r["order"]) for r in runs]
    missing = [(s, o) for s in SEEDS for o in ORDERS if (s, o) not in have]
    same = fps == {(prep_res["dataset"]["sha256"], prep_res["dataset"]["rows"])}
    res = dict(runs=len(runs), missing=missing, duplicated=len(have) != len(set(have)), data_fingerprint=prep_res["dataset"],
               all_runs_same_data=same, incomplete=bool(missing) or len(have) != len(set(have)) or not same)
    depth = [-r["max_dd"] for r in runs]
    res["dist"] = dict(max_dd_depth=dist(depth), sharpe_annual=dist([r["sharpe_annual"] for r in runs]),
                       t_stat=dist([r["t_stat"] for r in runs]), last30_sharpe_annual=dist([r["last30_sharpe_annual"] for r in runs]),
                       cagr=dist([r["cagr"] for r in runs]))
    sf = Path(cfg["data"]["db_path"]).parent / "stop_seeds.json"
    cache_worst = json.loads(sf.read_text()).get("worst_dd") if sf.exists() else None
    res["stop_line_1"] = dict(line=STOP_LINE_1, cache_stop_seeds_worst_dd=cache_worst,
                              conditions_differ="28.9% は 12/6 のデータ・古いコードの表・本番の既定の並びの種7つの最悪。"
                                                "ここの30回は 12/7 のデータ・PR 63 で作り直した表・並び1〜5", percentile=depth_rank(depth, STOP_LINE_1),
                              candidates={f"p{int(q * 100)}": float(np.quantile(depth, q)) for q in (0.90, 0.95, 0.99)},
                              note="提案のみ。本番の線は変えない。99%点は30回では一番深い値の近くの補間になる")

    # フェーズ6: 各実行をゲートに通す（台帳・verdicts には書かない）
    rows = ledger.read(cfg)
    V, nv = ledger.sharpe_variance(rows)
    n = ledger.n_trials(cfg, rows=rows, con=connect(cfg["data"]["db_path"]))
    N = n["N"]
    other = {}
    bpath = Path(cfg["data"]["db_path"]).parent / "trials.jsonl"
    if bpath.exists():
        os.environ["KABUSCOUT_TRIALS"], keep = str(bpath), os.environ.get("KABUSCOUT_TRIALS")
        rb = ledger.read(cfg)
        other = dict(path="キャッシュ B の data/trials.jsonl", V=ledger.sharpe_variance(rb)[0], V_rows=ledger.sharpe_variance(rb)[1],
                     N=ledger.n_trials(cfg, rows=rb, con=connect(cfg["data"]["db_path"]))["N"])
        if keep is not None:
            os.environ["KABUSCOUT_TRIALS"] = keep
    look = dict(ok=prep_res["truncation_ok"], by_strategy={k: v["ok"] for k, v in prep_res["truncation"].items()})
    per = []
    for r in runs:
        tag = f"s{r['seed']}_o{r['order']}"
        eq = pd.read_csv(next(D.rglob(f"equity_{tag}.csv")), index_col=0, parse_dates=True)["equity"]
        tr = pd.read_csv(next(D.rglob(f"trades_{tag}.csv")))
        t_ai = pd.DataFrame(dict(ret=tr["net"].to_numpy("float64") + cfg["research"]["cost"]))
        c = gates.Candidate("production_ai", {}, t_ai, np.zeros((1, len(t_ai))), eq.index, lookahead=look, note="",
                            daily=eq.pct_change().fillna(0.0), entry_next_day=True)
        e = gates.evaluate(c, N, V, th)
        per.append(dict(seed=r["seed"], order=r["order"], **{k: dict(result=e["gates"][k]["result"],
                    value=e["gates"][k]["value"] if k != "G1" else None) for k in gates.ORDER}))
    pass_rate = {k: float(np.mean([p[k]["result"] == "PASS" for p in per])) for k in gates.ORDER}
    # 計算できなかった実行（value が None・非有限）は「一番悪い値」として中央値に入れる（良い側に寄せない）
    med = {k: (float(np.median([p[k]["value"] if p[k]["value"] is not None and np.isfinite(p[k]["value"]) else -np.inf for p in per]))
               if k != "G1" and per else None) for k in gates.ORDER}
    need = dict(G2=lambda v: v >= th["G2_min_trades"], G3=lambda v: v > 0, G4=lambda v: v >= th["G4_min_sharpe_annual"],
                G5=lambda v: v >= th["G5_min_positive"], G6=lambda v: v > th["G6_min_t"], G7=lambda v: v >= th["G7_min_dsr"])
    median_verdict = {"G1": "PASS" if look["ok"] else "FAIL"}
    for k, f in need.items():
        median_verdict[k] = "PASS" if med[k] is not None and np.isfinite(med[k]) and f(med[k]) else "FAIL"
    failed = [k for k in gates.ORDER if median_verdict[k] != "PASS"]
    res["gates"] = dict(N=N, N_detail=n, V=V, V_rows=nv, reference_ledger=other, median_value=med, median_verdict=median_verdict,
                        verdict="approved" if not failed else "rejected", failed_gates=failed, pass_rate=pass_rate,
                        per_run=per, note="中央値の判定: ゲートごとに30回の値の中央値を合格条件と比べる（G1 は全実行で同じ打ち切りテスト）。"
                                          "G5 は 6窓中のプラスの窓の数の中央値")
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=gates._jsonable))
    print("=====P56_BEGIN=====")
    print(json.dumps({k: v for k, v in res.items() if k != "gates"} | dict(gates={k: v for k, v in res["gates"].items() if k != "per_run"}),
                     ensure_ascii=False, default=gates._jsonable))
    print("=====P56_END=====")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2])
    elif cmd == "run":
        os.environ.setdefault("KABUSCOUT_TRIALS", str(Path(sys.argv[5]) / "trials_robustness.jsonl"))
        o = sys.argv[3]
        run(int(sys.argv[2]), int(o) if o.lstrip("-").isdigit() else o, sys.argv[4], sys.argv[5])
    else:
        aggregate(sys.argv[2], sys.argv[3])
