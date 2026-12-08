"""ユーザーの決定（2026-12-08）の 1・2: 固定した並び（(日付, 銘柄) 順＝learner の既定 "stable"）の本番 AI が、
夜間フェーズ5の30回（種42〜47×並び1〜5、12/7 のデータ・PR 63 の表）の分布の何%点にあるかと、止める線の候補。
本番の線は変えない（提案のみ）。

  python research/lines_q2.py DIR OUT
DIR には lab-p56 の p5-run-*（30回）と、このブランチで回した p5-run-*-stable（種42〜48、並び stable）の成果物を置く。
- 全期間の最大下落、ローリング1年（252営業日）・2年（504営業日）の最大下落の分布（30回のすべての窓を合わせる）
- 線の候補: 1段目＝90%点、最終段＝99%点（それぞれの分布で）
- 固定した並びの各種の%点（最大下落・年率 Sharpe・t。30回のうちそれより小さい回の割合。最大下落は深さで数える）
- ゲート: 固定した並びの各種の判定（N・V は robust_p5 の aggregate と同じ出どころ）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QS = (0.0, 0.05, 0.5, 0.9, 0.95, 0.99, 1.0)


def rolling_max_dd(eq: np.ndarray, w: int) -> np.ndarray:
    """長さ w の窓ごとの最大下落の深さ（正の値）。窓の中の高値から、その後の安値まで。窓は1日ずつずらす。"""
    eq = np.asarray(eq, dtype="float64")
    n = len(eq)
    if n < w:
        return np.array([])
    out = np.empty(n - w + 1)
    for i in range(n - w + 1):
        x = eq[i:i + w]
        out[i] = -float((x / np.maximum.accumulate(x) - 1).min())
    return out


def full_dd(eq: np.ndarray) -> float:
    eq = np.asarray(eq, dtype="float64")
    return -float((eq / np.maximum.accumulate(eq) - 1).min())


def quantiles(x) -> dict:
    a = np.asarray(x, dtype="float64")
    return {f"p{int(q * 100)}" if 0 < q < 1 else ("min" if q == 0 else "max"): float(np.quantile(a, q)) for q in QS} | dict(n=int(len(a)))


def pct_rank(values, v: float) -> float:
    """v が分布の何%点か＝30回のうち v より小さい回の割合（同じ値は半分に数える）。
    最大下落は深さ（正の値）で渡すので「v より浅い回の割合」（robust_p5.depth_rank と同じ。28.9% は77%点の向き）。"""
    a = np.asarray(values, dtype="float64")
    return float(((a < v).sum() + 0.5 * (a == v).sum()) / len(a))


def _load(D: Path, pattern: str):
    out = []
    for p in sorted(D.rglob(pattern)):
        r = json.loads(p.read_text())
        tag = f"s{r['seed']}_o{r['order']}"
        eq = pd.read_csv(next(p.parent.glob(f"equity_{tag}.csv")), index_col=0, parse_dates=True)["equity"]
        out.append((r, eq))
    return out


def main(d: str, out: str) -> None:
    D = Path(d)
    allr = _load(D, "stats_s*_o*.json")
    base = [(r, e) for r, e in allr if isinstance(r["order"], int)]
    fixed = [(r, e) for r, e in allr if r["order"] == "stable"]
    if len(base) != 30:
        print(f"警告: 30回のはずが {len(base)} 回", flush=True)
    res = dict(runs_30=len(base), runs_30_complete=len(base) == 30, runs_fixed=len(fixed),
               data_30={r["data"]["dataset"]["sha256"] for r, _ in base} == {r["data"]["dataset"]["sha256"] for r, _ in fixed})
    res["data_30"] = bool(res["data_30"])
    dd = {"全期間": [full_dd(e.to_numpy()) for _, e in base]}
    for name, w in (("ローリング1年", 252), ("ローリング2年", 504)):
        dd[name] = np.concatenate([rolling_max_dd(e.to_numpy(), w) for _, e in base]).tolist()
    res["max_dd_dist"] = {k: quantiles(v) for k, v in dd.items()}
    res["line_candidates"] = {k: dict(stage1_p90=float(np.quantile(v, 0.90)), final_p99=float(np.quantile(v, 0.99))) for k, v in dd.items()}
    res["line_note"] = "提案のみ。本番の線（1段目28.9%・2段目38.9%）は変えない。全期間は30点しかないので99%点は最大値の近くの補間"
    sh = [r["sharpe_annual"] for r, _ in base]
    tt = [r["t_stat"] for r, _ in base]
    full = dd["全期間"]
    res["fixed_order"] = []
    for r, e in sorted(fixed, key=lambda x: x[0]["seed"]):
        fd = full_dd(e.to_numpy())
        row = dict(seed=r["seed"], cagr=r["cagr"], max_dd=fd, sharpe_annual=r["sharpe_annual"], t_stat=r["t_stat"],
                   last30_sharpe_annual=r["last30_sharpe_annual"], trades=r["trades"],
                   pct_dd=pct_rank(full, fd), pct_sharpe=pct_rank(sh, r["sharpe_annual"]), pct_t=pct_rank(tt, r["t_stat"]),
                   rolling_1y_worst=float(rolling_max_dd(e.to_numpy(), 252).max()),
                   rolling_2y_worst=float(rolling_max_dd(e.to_numpy(), 504).max()))
        res["fixed_order"].append(row)
    # ゲート（固定した並びの各種。台帳・verdicts には書かない）。N・V・G1 は robust_p5.aggregate と同じ出どころ
    try:
        import gates
        from kabuscout import ledger
        from kabuscout.config import load_config
        from kabuscout.db import connect
        cfg = load_config()
        th = gates.thresholds()
        rows = ledger.read(cfg)
        V = ledger.sharpe_variance(rows)[0]
        N = ledger.n_trials(cfg, rows=rows, con=connect(cfg["data"]["db_path"]))["N"]
        prep = json.loads(next(D.rglob("prep.json")).read_text())
        look = dict(ok=prep["truncation_ok"])
        g = []
        for r, e in sorted(fixed, key=lambda x: x[0]["seed"]):
            tag = f"s{r['seed']}_o{r['order']}"
            tr = pd.read_csv(next(D.rglob(f"trades_{tag}.csv")))
            t_ai = pd.DataFrame(dict(ret=tr["net"].to_numpy("float64") + cfg["research"]["cost"]))
            c = gates.Candidate("production_ai", {}, t_ai, np.zeros((1, len(t_ai))), e.index, lookahead=look, note="",
                                daily=e.pct_change().fillna(0.0), entry_next_day=True)
            ev = gates.evaluate(c, N, V, th)
            g.append(dict(seed=r["seed"], verdict=ev["verdict"], failed=ev["failed_gates"],
                          values={k: ev["gates"][k]["value"] for k in gates.ORDER if k != "G1"}))
        res["fixed_order_gates"] = dict(N=N, V=V, rows=g,
                                        pass_rate={k: float(np.mean([k not in x["failed"] for x in g])) for k in gates.ORDER},
                                        dsr_median=float(np.median([x["values"]["G7"] if x["values"]["G7"] is not None and np.isfinite(x["values"]["G7"]) else -np.inf for x in g])))
    except Exception as ex:  # ゲートの計算に失敗しても分布と線は出す
        res["fixed_order_gates"] = dict(error=repr(ex))
    res["pct_note"] = ("pct_* は分布の何%点か（30回のうちそれより小さい回の割合）。最大下落は深さで数えるので、pct_dd 0.8 は"
                       "「30回の80%はそれより浅い」、pct_sharpe 0.8 は「30回の80%は Sharpe がそれより低い」")
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("=====Q2_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False))
    print("=====Q2_END=====")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
