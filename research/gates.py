"""戦略検証ゲート（ユーザーの依頼、2026-12-07）。戦略1つにつき7つのゲートを判定し、全部 PASS で初めて "approved"。

参考: Bailey & López de Prado (2014) の Deflated Sharpe Ratio、Harvey, Liu & Zhu (2016) の t>3。
合格条件は research/gate_thresholds.json（結果を見る前に commit。変えたら新しい試みとして数える）。

| ゲート | 内容 | 合格条件 |
| G1 先読みなし | 約定がシグナルの翌営業日か ＋ 打ち切りテスト（下） | 両方通過 |
| G2 サンプル数 | 往復トレード数 | 100以上 |
| G3 コスト2倍 | 往復コスト0.4%（損切の1ティック不利は ret に入ったまま） | 1取引の平均損益がプラス |
| G4 疑似ホールドアウト | 期間の最後の30%の年率 Sharpe | 0.5以上 |
| G5 ウォークフォワード | 期間を6つの連続した窓に分ける | 6窓中5窓以上でプラス |
| G6 有意性 | t = 日次 Sharpe × √T（≈ 年率 Sharpe × √年数） | 3.0超 |
| G7 選択バイアス | Deflated Sharpe Ratio（N・V は試行台帳から） | 0.95以上 |

G1 の「シグナルを1日ずらすテスト」は、打ち切りテストとして実装する: ある日 c までの株価だけでシグナルを計算し直し、
全期間の株価で計算したシグナルの c までの部分と一致するか（未来の株価を使っていれば、c の直前で食い違う）。
これを複数の c で行う。加えて、取引の記録で約定日がシグナル日の翌営業日であることを確かめる。

G4 は本当の未使用データではない（2002〜2026年は研究ですでに見ている）。結果には pseudo=true と書き、
本当の判定はゲートを commit した日より後のデータで後日行う（forward.start に記録。ユーザーの選択、2026-12-07）。

日次の系列は試行台帳と同じ「資金の制約を外した簡易版」（kabuscout/ledger.trade_steps・daily_from_steps。毎日の終値で時価を測る）。V（他の試行の日次 Sharpe の分散）と
同じ作り方でないと DSR の比較が成り立たないため。最後に残った候補だけ、本番の口座（backtest.simulate）で確かめ直す。
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kabuscout import ledger  # noqa: E402

GAMMA = 0.5772156649015329  # オイラー＝マスケローニ定数
THRESHOLDS = Path(__file__).resolve().parent / "gate_thresholds.json"
VERDICT_DIR = Path(__file__).resolve().parent / "verdicts"
ORDER = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
_N = NormalDist()


def thresholds(path: Path | None = None) -> dict:
    return json.loads((path or THRESHOLDS).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- DSR
def expected_max_sharpe(N: int, V: float) -> float:
    """SR0 = √V × [(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))]。N 回の独立な試行の Sharpe の最大値の期待値（真の Sharpe は 0）。"""
    if N < 2:
        return 0.0
    return math.sqrt(V) * ((1 - GAMMA) * _N.inv_cdf(1 - 1 / N) + GAMMA * _N.inv_cdf(1 - 1 / (N * math.e)))


def moments(x: np.ndarray) -> tuple[float, float]:
    """歪度 γ3 と尖度 γ4（超過尖度ではない通常の尖度。正規分布で 3）。"""
    x = np.asarray(x, dtype="float64")
    d = x - x.mean()
    m2 = float((d ** 2).mean())
    if m2 <= 0:
        return 0.0, 3.0
    return float((d ** 3).mean() / m2 ** 1.5), float((d ** 4).mean() / m2 ** 2)


def deflated_sharpe(sr: float, T: int, skew: float, kurt: float, sr0: float) -> float:
    """DSR = Φ( (SR̂−SR0)·√(T−1) / √(1 − γ3·SR̂ + (γ4−1)/4·SR̂²) )。SR̂・SR0 は日次（年率化しない）。"""
    den = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if T < 2 or den <= 0:
        return float("nan")
    return _N.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(den))


# ---------------------------------------------------------------- G1 の打ち切りテスト
def truncation_test(signal_fn: Callable[[dict], pd.DataFrame], panel: dict, cuts: int = 5, seed: int = 0) -> dict:
    """signal_fn(panel) → 日付×銘柄の真偽の表。cut 日までの株価だけで計算した結果と、全期間で計算した結果の cut 日までが
    すべて一致すれば ok。panel は {"close": 表, ...}（どの表も同じ日付の並び）。"""
    full = signal_fn(panel).fillna(False).astype(bool)
    idx = full.index
    rng = np.random.default_rng(seed)
    lo = max(1, len(idx) // 3)
    picks = sorted(set(rng.integers(lo, len(idx) - 1, size=cuts).tolist())) if len(idx) > lo + 1 else []
    bad = []
    for k in picks:
        c = idx[k]
        part = signal_fn({f: v.loc[:c] for f, v in panel.items()}).fillna(False).astype(bool)
        a = full.loc[:c, part.columns]
        if not a.equals(part.reindex(a.index)):
            diff = (a != part.reindex(a.index)).to_numpy()
            bad.append(dict(cut=str(c.date()), first_diff=str(a.index[np.argmax(diff.any(axis=1))].date()), cells=int(diff.sum())))
    return dict(ok=bool(picks) and not bad, cuts=[str(idx[k].date()) for k in picks], mismatches=bad)


# ---------------------------------------------------------------- 候補
@dataclass
class Candidate:
    """trades: 1行=1往復。signal_date（判定日）・entry_date（約定日）・entry（約定値）・exit_days（何日目に決済したか、
    1 = 約定した日）・ret（コスト前の損益。損切の1ティック不利は入れたまま）。closes: 約定日から H 日分の終値（H×取引数）。
    calendar: 営業日の並び。"""
    name: str
    params: dict
    trades: pd.DataFrame
    closes: np.ndarray
    calendar: pd.DatetimeIndex
    lookahead: dict | None = None  # truncation_test の結果（無ければ G1 は FAIL）
    note: str = ""
    extra: dict = field(default_factory=dict)
    daily: pd.Series | None = None  # 口座の日次損益（本番の AI など）。渡すと G4〜G7 はこれで判定する（closes は使わない）
    entry_next_day: bool | None = None  # 取引の記録に判定日が無いとき、作りで翌営業日の寄付に決まっているなら True
    family: str | list | None = None  # 系統（§132）。渡すと run は G7 を系統の中の N・V で判定する（省くと今までの全体の N・V）


def _daily(c: Candidate, cost: float) -> pd.Series:
    if c.daily is not None:
        d = c.daily.astype("float64")
        nz = np.flatnonzero(d.to_numpy() != 0)
        return d.iloc[nz[0]:nz[-1] + 1] if len(nz) else d.iloc[:0]
    cal = pd.DatetimeIndex(c.calendar)
    t = c.trades
    e = cal.get_indexer(pd.DatetimeIndex(t["entry_date"]))
    steps = ledger.trade_steps(t["entry"].to_numpy("float64"), c.closes, t["exit_days"].to_numpy("float64"),
                               t["ret"].to_numpy("float64"), cost)
    d = ledger.daily_from_steps(e, steps, len(cal))
    s = pd.Series(d, index=cal)
    nz = np.flatnonzero(d != 0)
    return s.iloc[nz[0]:nz[-1] + 1] if len(nz) else s.iloc[:0]


def _sr(x: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else None


def _gate(ok: bool, value, need: str, **kw) -> dict:
    return dict(result="PASS" if ok else "FAIL", value=value, need=need, **kw)


def evaluate(c: Candidate, N: int, V: float | None, th: dict | None = None, now: datetime | None = None,
             reference: dict | None = None) -> dict:
    """7つのゲートを判定する（ファイルには書かない）。N・V は試行台帳から（ledger.n_trials・ledger.sharpe_variance）。
    reference=dict(N=…, V=…) を渡すと、その N・V での DSR も G7 の記録に参考として書く（合否には使わない。§132）。"""
    th = th or thresholds()
    now = now or datetime.now(timezone.utc)
    dpy = th["days_per_year"]
    t = c.trades
    g = {}

    # G1 先読みなし
    if c.entry_next_day is not None:
        timing_ok = bool(c.entry_next_day)
    else:
        cal = pd.DatetimeIndex(c.calendar)
        si = cal.get_indexer(pd.DatetimeIndex(t["signal_date"]))
        ei = cal.get_indexer(pd.DatetimeIndex(t["entry_date"]))
        timing_ok = bool(len(t)) and bool(((si >= 0) & (ei == si + 1)).all())
    trunc_ok = bool(c.lookahead and c.lookahead.get("ok"))
    g["G1"] = _gate(timing_ok and trunc_ok, dict(entry_next_day=timing_ok, truncation=trunc_ok),
                    "約定がすべてシグナルの翌営業日・打ち切りテストで一致", truncation_detail=c.lookahead)

    # G2 サンプル数
    n = int(len(t))
    g["G2"] = _gate(n >= th["G2_min_trades"], n, f"往復 {th['G2_min_trades']}回以上")

    # G3 コスト2倍
    m2 = float((t["ret"] - th["G3_cost_roundtrip"]).mean()) if n else float("nan")
    g["G3"] = _gate(bool(n) and m2 > 0, m2, f"往復コスト{th['G3_cost_roundtrip']:.1%}で1取引の平均損益 > 0")

    # 以下は往復コスト（基準）を引いた簡易版の日次系列で
    s = _daily(c, th["base_cost_roundtrip"])
    x = s.to_numpy("float64")
    T = len(x)
    sr = _sr(x)

    # G4 疑似ホールドアウト（最後の30%）
    k = int(math.floor(T * (1 - th["G4_holdout_share"])))
    h = x[k:]
    sr_h = _sr(h)
    sa_h = sr_h * math.sqrt(dpy) if sr_h is not None else None
    g["G4"] = _gate(sa_h is not None and sa_h >= th["G4_min_sharpe_annual"], sa_h,
                    f"最後の{th['G4_holdout_share']:.0%}の年率 Sharpe ≥ {th['G4_min_sharpe_annual']}",
                    pseudo=True, window=[str(s.index[k].date()), str(s.index[-1].date())] if T and k < T else None,
                    forward=dict(start=now.date().isoformat(), status="pending",
                                 note="本当の未使用データ（この日より後）での判定は、データがたまってから行う"))

    # G5 ウォークフォワード（6つの連続した窓）
    W = th["G5_windows"]
    wins = []
    if T >= W:
        for part in np.array_split(np.arange(T), W):
            r = float(np.prod(1 + x[part]) - 1)
            wins.append(dict(start=str(s.index[part[0]].date()), end=str(s.index[part[-1]].date()), ret=r))
    pos = sum(w["ret"] > 0 for w in wins)
    g["G5"] = _gate(len(wins) == W and pos >= th["G5_min_positive"], pos,
                    f"{W}窓中{th['G5_min_positive']}窓以上でプラス", windows=wins)

    # G6 有意性
    tt = sr * math.sqrt(T) if sr is not None else None
    g["G6"] = _gate(tt is not None and tt > th["G6_min_t"], tt, f"t > {th['G6_min_t']}",
                    sharpe_annual=sr * math.sqrt(dpy) if sr is not None else None, years=T / dpy)

    # G7 選択バイアス（DSR）
    if sr is None or V is None or N < 2:
        g["G7"] = _gate(False, None, f"DSR ≥ {th['G7_min_dsr']}", reason="日次 Sharpe・V・N のどれかが計算できない", N=N, V=V)
    else:
        sk, ku = moments(x)
        sr0 = expected_max_sharpe(N, V)
        d = deflated_sharpe(sr, T, sk, ku, sr0)
        g["G7"] = _gate(np.isfinite(d) and d >= th["G7_min_dsr"], d, f"DSR ≥ {th['G7_min_dsr']}",
                        N=N, V=V, sr0_daily=sr0, sr_daily=sr, skew=sk, kurtosis=ku, T=T)
        if reference and reference.get("V") is not None and reference.get("N", 0) >= 2:
            r0 = expected_max_sharpe(reference["N"], reference["V"])
            g["G7"]["reference"] = dict(N=reference["N"], V=reference["V"], sr0_daily=r0,
                                        DSR=deflated_sharpe(sr, T, sk, ku, r0), note="参考（今までの全体の N・V）。合否には使わない")

    failed = [k for k in ORDER if g[k]["result"] != "PASS"]
    return dict(strategy_name=c.name, params=c.params, note=c.note, evaluated_at=now.isoformat(timespec="seconds"),
                verdict="approved" if not failed else "rejected", failed_gate=failed[0] if failed else None,
                failed_gates=failed, n_trades=n, sharpe_daily=sr, sharpe_annual=sr * math.sqrt(dpy) if sr is not None else None,
                t_stat=tt, T=T, data_range=[str(s.index[0].date()), str(s.index[-1].date())] if T else None,
                gates=g, thresholds=th, extra=c.extra)


def run(c: Candidate, cfg: dict | None = None, out_dir: Path | None = None, con=None, th: dict | None = None,
        kind: str = "trial", original_id: str | None = None) -> dict:
    """台帳から N・V を読み、判定し、試行台帳に1行足して、verdicts/<id>.json に書く。
    ゲートにかけること自体も1回の試行として N に数える（保守的）。"""
    rows = ledger.read(cfg)
    V, nv = ledger.sharpe_variance(rows)
    n = ledger.n_trials(cfg, rows=rows, con=con)
    rerun = kind in ledger.NOT_COUNTED
    this = 0 if rerun else 1  # この判定の分（バグ修正のやり直しは新しい試行ではないので数えない）
    N = n["N"] + this
    if c.family:  # §132: 合否は系統の中の N・V、今までの全体の N・V は参考
        nf = ledger.n_trials(cfg, rows=rows, con=con, family=c.family)
        Vf, nvf, vsrc = ledger.sharpe_variance(rows, family=c.family)
        Nf = nf["N"] + this
        res = evaluate(c, Nf, Vf, th, reference=dict(N=N, V=V))
        res["N_detail"] = dict(nf, this_trial=this, V_rows=nvf, v_source=vsrc, global_detail=dict(n, V_rows=nv))
        res["family_gate"] = dict(family=nf["family"], N_f=Nf, V_f=Vf, V_rows=nvf, v_source=vsrc,
                                  reference_N=N, reference_V=V, reference_DSR=res["gates"]["G7"].get("reference", {}).get("DSR"))
    else:
        res = evaluate(c, N, V, th)
        res["N_detail"] = dict(n, this_trial=this, V_rows=nv)
    res.update(kind=kind, original_id=original_id)
    st = dict(sharpe_daily=res["sharpe_daily"], sharpe_annual=res["sharpe_annual"], t_stat=res["t_stat"], n_days=res["T"])
    row = ledger.trial_row(c.name, c.params, res["data_range"], res["n_trades"], st, verdict=res["verdict"],
                           failed_gate=res["failed_gate"], source="gates", kind=kind, original_id=original_id,
                           family=c.family if isinstance(c.family, str) else (list(c.family) if c.family else None))
    ledger.append([row], cfg)
    res["id"], res["git_commit"] = row["id"], row["git_commit"]
    d = out_dir or VERDICT_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{row['id']}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")
    return res


def _jsonable(x):
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, (pd.Timestamp,)):
        return x.isoformat()
    return str(x)
