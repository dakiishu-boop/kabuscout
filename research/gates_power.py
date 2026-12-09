"""物差しの較正（ジャーナル §131、ユーザーの指示 B、2026-12-09）。測るだけ。台帳には書かない。

1. 検出力: 強さの分かっている実力（年率 Sharpe 0・0.3・0.5・1.0・1.5）を入れた作り物の取引を research/gates.py の evaluate に
   そのまま通し、ゲートごとの合格率を出す。長さは本番の AI（種47・並び固定）にそろえる。
2. N の数え方ごとに、G7（DSR ≥ 0.95）に要る年率 Sharpe を式から解く。

使い方: python research/gates_power.py [--reps 1000] [--out research/power_131/result.json]
（作り物のデータだけ。ネット・キャッシュ・本番のファイルは使わない）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gates  # noqa: E402

# §131 で事前に決めた値
T_DAYS = 4618          # 本番の AI（種47・並び固定）の日数（research/decision_20261208/q3_runs.jsonl の T）
N_TRADES = 2143        # 同じく取引数
HOLD = (1, 10)
SD = 0.02
STRENGTHS = (0.0, 0.3, 0.5, 1.0, 1.5)
N_NOW = 92_600
V_NOW = 0.00139        # research/ledger_snapshots/trials_393c2c5.jsonl の 2,578 行の日次 Sharpe の分散
N_OPTIONS = {"a_now": 92_600, "b_without_journal_manual": 91_600, "c_ledger_only": 2_614,
             "d_100": 100, "d_10": 10, "d_1": 1}
CAL = pd.bdate_range("2008-01-04", periods=T_DAYS)
OK_LOOK = dict(ok=True, cuts=["synthetic"], mismatches=[])
CALIB_SEED0 = 900_000_000
CALIB_REPS = 200


def trades(drift: float, seed: int, n: int = N_TRADES, cal=CAL, sd: float = SD, H: int = HOLD[1]):
    """tests/test_gates.py の _trades と同じ作り（約定値 1000、1日の騰落 平均 drift・標準偏差 sd、1〜10日持って引けで決済）。"""
    rng = np.random.default_rng(seed)
    si = np.sort(rng.integers(0, len(cal) - 20, n))
    x = rng.integers(HOLD[0], HOLD[1] + 1, n)
    closes = 1000 * np.cumprod(1 + rng.normal(drift, sd, (H, n)), axis=0)
    ret = closes[x - 1, np.arange(n)] / 1000 - 1
    t = pd.DataFrame(dict(signal_date=cal[si], entry_date=cal[si + 1], entry=1000.0, exit_days=x, ret=ret))
    return t, closes


def candidate(drift: float, seed: int) -> gates.Candidate:
    t, cl = trades(drift, seed)
    return gates.Candidate(f"power_{seed}", {}, t, cl, CAL, lookahead=OK_LOOK)


def annual_sharpe(c: gates.Candidate, cost: float) -> float:
    x = gates._daily(c, cost).to_numpy("float64")
    sr = gates._sr(x)
    return float("nan") if sr is None else sr * math.sqrt(252)


def calibrate(target: float, cost: float, lo: float = -0.002, hi: float = 0.01, iters: int = 22) -> tuple[float, float]:
    """年率 Sharpe の平均（別の乱数 200 本）が target になる drift を二分探索で。同じ乱数を使うので drift について単調。"""
    seeds = range(CALIB_SEED0, CALIB_SEED0 + CALIB_REPS)

    def mean_sr(d):
        return float(np.mean([annual_sharpe(candidate(d, s), cost) for s in seeds]))
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mean_sr(mid) < target:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    return d, mean_sr(d)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def g7_at(g7: dict, N: int, V: float, need: float) -> bool:
    if g7.get("sr_daily") is None:
        return False
    d = gates.deflated_sharpe(g7["sr_daily"], g7["T"], g7["skew"], g7["kurtosis"], gates.expected_max_sharpe(N, V))
    return bool(np.isfinite(d) and d >= need)


def summarize(results: list[dict], gate_names, th: dict) -> dict:
    n = len(results)
    out = {}
    for g in gate_names:
        k = sum(r["gates"][g]["result"] == "PASS" for r in results)
        out[g] = dict(pass_rate=k / n, ci95=wilson(k, n), k=k)
    allk = sum(all(r["gates"][g]["result"] == "PASS" for g in gate_names) for r in results)
    out["all"] = dict(pass_rate=allk / n, ci95=wilson(allk, n), k=allk)
    # N の数え方ごとの G7 と全ゲート
    others = [g for g in gate_names if g != "G7"]
    byN = {}
    for name, N in N_OPTIONS.items():
        g7 = [g7_at(r["gates"]["G7"], N, V_NOW, th["G7_min_dsr"]) for r in results]
        al = [ok and all(r["gates"][g]["result"] == "PASS" for g in others) for ok, r in zip(g7, results)]
        byN[name] = dict(N=N, G7_pass_rate=sum(g7) / n, all_pass_rate=sum(al) / n, all_ci95=wilson(sum(al), n))
    out["by_N"] = byN
    sas = np.array([r["sharpe_annual"] for r in results if r["sharpe_annual"] is not None])
    out["realized_sharpe_annual"] = dict(mean=float(sas.mean()), p5=float(np.percentile(sas, 5)), p95=float(np.percentile(sas, 95)))
    return out


def run_trades_mode(reps: int, th: dict) -> dict:
    res = {}
    for k, s in enumerate(STRENGTHS):
        t0 = time.time()
        drift, got = calibrate(s, th["base_cost_roundtrip"])
        rs = [gates.evaluate(candidate(drift, 1_000_000 * (k + 1) + i), N=N_NOW, V=V_NOW, th=th) for i in range(reps)]
        res[str(s)] = dict(target_sharpe_annual=s, drift_daily=drift, calibrated_mean_sharpe=got,
                           **summarize(rs, gates.ORDER, th), seconds=round(time.time() - t0, 1))
        print(f"[trades] 強さ {s}: 全ゲート {res[str(s)]['all']['pass_rate']:.3f} "
              + " ".join(f"{g} {res[str(s)][g]['pass_rate']:.2f}" for g in gates.ORDER), flush=True)
    return res


def run_fat_tail_mode(reps: int, th: dict, df: int = 4) -> dict:
    """口座の日次系列の形（Candidate.daily）。日次損益は t 分布（自由度 df）を分散 1 にそろえ、平均/標準偏差 = s/√252。
    G1〜G3 は取引の記録から作るので見ない（G4〜G7 だけ）。"""
    res = {}
    sig = 0.01
    gnames = ("G4", "G5", "G6", "G7")
    for k, s in enumerate(STRENGTHS):
        rs = []
        for i in range(reps):
            seed = 50_000_000 + 1_000_000 * (k + 1) + i
            rng = np.random.default_rng(seed)
            z = rng.standard_t(df, T_DAYS) / math.sqrt(df / (df - 2))
            d = pd.Series(sig * (s / math.sqrt(252) + z), index=CAL)
            t, cl = trades(0.0, seed)
            rs.append(gates.evaluate(gates.Candidate(f"tail_{seed}", {}, t, cl, CAL, lookahead=OK_LOOK, daily=d),
                                     N=N_NOW, V=V_NOW, th=th))
        res[str(s)] = dict(target_sharpe_annual=s, df=df, **summarize(rs, gnames, th))
        print(f"[t{df}] 強さ {s}: G4〜G7 全部 {res[str(s)]['all']['pass_rate']:.3f} "
              + " ".join(f"{g} {res[str(s)][g]['pass_rate']:.2f}" for g in gnames), flush=True)
    return res


def required_sharpe(N: int, V: float, T: int, skew: float = 0.0, kurt: float = 3.0, need: float = 0.95) -> float:
    """DSR(SR) = need になる年率 Sharpe（日次で解いて √252 倍）。DSR は SR について単調に増える範囲で二分探索。"""
    sr0 = gates.expected_max_sharpe(N, V)
    lo, hi = sr0, sr0 + 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        d = gates.deflated_sharpe(mid, T, skew, kurt, sr0)
        if not np.isfinite(d) or d >= need:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2 * math.sqrt(252)


def required_table(th: dict) -> dict:
    out = {}
    for name, N in N_OPTIONS.items():
        out[name] = dict(N=N, sr0_annual=gates.expected_max_sharpe(N, V_NOW) * math.sqrt(252),
                         **{f"need_kurt{k}": required_sharpe(N, V_NOW, T_DAYS, 0.0, k, th["G7_min_dsr"]) for k in (3, 6, 10)})
    # G6（t > 3）だけなら: 年率 Sharpe > 3 / √年数
    out["_G6_only"] = dict(need=th["G6_min_t"] / math.sqrt(T_DAYS / 252))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "research" / "power_131" / "result.json"))
    ap.add_argument("--skip-tail", action="store_true")
    a = ap.parse_args()
    th = gates.thresholds()
    res = dict(journal="§131", T=T_DAYS, n_trades=N_TRADES, hold=HOLD, sd=SD, N_now=N_NOW, V_now=V_NOW, reps=a.reps,
               thresholds=th, required_sharpe=required_table(th))
    print(json.dumps(res["required_sharpe"], ensure_ascii=False, indent=1), flush=True)
    res["trades_mode"] = run_trades_mode(a.reps, th)
    if not a.skip_tail:
        res["fat_tail_daily_mode"] = run_fat_tail_mode(a.reps, th)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=gates._jsonable), encoding="utf-8")
    print("書いた:", p)


if __name__ == "__main__":
    main()
