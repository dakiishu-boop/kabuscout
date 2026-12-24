"""§168: 短期の AI × S株を強くする「版2」の試し（研究だけ。本番のファイル・設定・データには書き込まない）。

決まりと読み方は docs/JOURNAL.md §168（成績を見る前に commit）。元の形は §167 で凍結した形（short_167_audit の HOLD）。
slow_167・short_167 の既定は変えない。口座の計算は、何も変えない設定なら slow_167.simulate と1円も違わない（tests/test_short_168.py）。
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import short_167 as B  # noqa: E402
from research import slow_167 as S  # noqa: E402

log = logging.getLogger("short_168")
H, SETS, OFFS = B.H, B.SETS, B.OFFS
SMALL = 1e8                                       # 20日平均の売買代金がこれ未満なら「小さい銘柄」（コストを上乗せする）
DESIGN_END = "2018-12-31"


@dataclass
class Rule(S.Rule):
    each: bool = False       # True: 銘柄ごとに、買ってから every 営業日たつごとに見直す（入れ替えが毎晩に散らばる）。False: 全部を同じ晩に見直す
    refill: bool = False     # True: 空いた枠があれば、どの晩でも買いの注文を出す（False は見直しの晩か、その次の晩だけ）
    small: float = 0.0       # 小さい銘柄の、往復コストの上乗せ


def rule(r: S.Rule, **kw) -> Rule:
    return Rule(**{**r.to_dict(), **kw})


OLD = rule(B.FORMS[B.MAIN], reserve=True)                                  # 元の形（凍結した形）: 5銘柄・5営業日ごと・30位以内・25位まで・往復0.1%
WIDE = replace(OLD, n=25, keep=75, depth=60, capital=3_000_000)            # 物差し B: 運のぶれを減らした25銘柄の口座


# ---------------------------------------------------------------- 口座
def simulate(m: S.Mkt, score: np.ndarray, elig: np.ndarray, r: Rule, start: str, end: str) -> dict:
    """1日ずつ進める口座（1株単位・夜に注文・売りは翌朝の寄付、買いは売れた日の晩に決めて次の朝の寄付）。
    each・refill・small を使わなければ slow_167.simulate(buy="next_open", even_cash=True) と同じ計算。"""
    assert r.buy == "next_open" and r.even_cash and not r.sector_cap and not r.min_hold
    i0, i1 = int(m.cal.searchsorted(pd.Timestamp(start))), int(m.cal.searchsorted(pd.Timestamp(end), side="right"))
    cash, pos = float(r.capital), {}              # 列 → [分割調整後の株数, 取得価格（コスト込み）, 買った日]
    sells: set[int] = set()
    buys: list[tuple[int, float]] = []
    want, again = -1, 0
    eq, inv, trades, turn, missing = np.empty(i1 - i0), np.empty(i1 - i0), [], {}, {}
    nights, orders, per_reb = 0, 0, []
    big = m.turn20 >= SMALL

    def half(i, j):                               # 片道のコスト（注文した晩 i の売買代金で決める）
        return (r.cost + (r.small if r.small and not big[i, j] else 0.0)) / 2

    def value(i):
        return sum(p[0] * m.c[i, j] for j, p in pos.items())

    def sell(i, j, p, why):
        nonlocal cash
        u, e, d0 = pos.pop(j)
        fp = p * (1 - half(max(i - 1, 0), j))
        cash += u * fp
        trades.append((j, d0, i, e, fp, u, why))

    def decide_buys(i, limit) -> bool:
        slots = min(r.n - len(pos), limit)
        if slots <= 0:
            return False
        s = score[i]
        ok = elig[i] & np.isfinite(s)
        cand = np.nonzero(ok)[0]
        cand = cand[np.argsort(-s[cand], kind="stable")]
        hv = np.array([j for j in pos if np.isfinite(s[j]) and not ok[j]], dtype=int)      # 深さは、持っている銘柄も数えた順位で切る
        if len(hv):
            allc = np.concatenate([cand, hv])
            allc = allc[np.argsort(-s[allc], kind="stable")][:r.depth]
            cand = allc[ok[allc]]
        else:
            cand = cand[:r.depth]
        equity, avail = cash + value(i), cash
        cap = min(equity / r.n, avail / slots)
        for j in cand:
            if slots <= 0:
                break
            if j in pos or not m.seen[i, j]:
                continue
            raw, hf = m.c[i, j] * m.fac[i, j], half(i, j)
            n = np.floor(min(cap, avail) / (raw * (1 + hf)) / r.lot + 1e-9) * r.lot
            need = raw * (1 + hf)
            if r.reserve:                         # 買いの注文は、値幅の上限の値段で余力を押さえられる
                need = raw + float(S.limit_width(raw))
                if n * need > avail:
                    if buys:
                        return True
                    n = np.floor(avail / need / r.lot + 1e-9) * r.lot
            if n <= 0:
                continue
            buys.append((int(j), n * m.fac[i, j]))
            avail -= n * need
            slots -= 1
        return False

    for i in range(i0, i1):
        if r.dividends and pos:
            cash += sum(p[0] * m.div[i, j] for j, p in pos.items() if m.div[i, j] > 0)
        for j in list(sells):
            if m.can[i, j]:
                sell(i, j, m.o[i, j], "順位")
                sells.discard(j)
        for j, u in buys:
            p = m.o[i, j]
            if not (m.can[i, j] and p > 0) or j in pos:
                continue                          # 寄らなかった買いは取り消し
            fp, lot_u = p * (1 + half(max(i - 1, 0), j)), r.lot * m.fac[i, j]
            u = min(u, np.floor(cash / fp / lot_u + 1e-9) * lot_u)
            if u <= 0:
                continue
            cash -= u * fp
            pos[j] = [u, fp, i]
            y = m.cal[i].year
            turn[y] = turn.get(y, 0.0) + u * fp
        buys.clear()
        for j in list(pos):                       # 値段が6営業日以上途切れた銘柄は、最後の終値で現金にする
            missing[j] = 0 if m.seen[i, j] else missing.get(j, 0) + 1
            if missing[j] >= 6:
                sell(i, j, m.c[i, j], "途切れ")
                sells.discard(j)
        v = value(i)
        eq[i - i0], inv[i - i0] = cash + v, v / (cash + v)
        if i + 1 >= i1:
            break
        k, before = i - i0 - r.offset, len(sells)
        live = k >= 0 and np.isfinite(score[i]).any()
        if live and (r.each or k % r.every == 0):
            s = score[i]
            pool = np.nonzero(np.isfinite(s) & elig[i])[0]
            held = np.array(list(pos), dtype=int)
            extra = held[np.isfinite(s[held]) & ~elig[i, held]] if len(held) else held
            allc = np.concatenate([pool, extra]).astype(int)
            rk = {int(j): q for q, j in enumerate(allc[np.argsort(-s[allc], kind="stable")])}
            for j, p in pos.items():
                if (not r.each or (i + 1 - p[2]) % r.every == 0) and rk.get(j, 10 ** 9) >= r.keep:
                    sells.add(j)
            if not r.each:
                per_reb.append(len(sells))
            want, again = (i + 1 if sells else i), 3
        if live and r.refill:
            decide_buys(i, -(-r.n // r.every) if r.each and k < r.every else r.n)      # 始めの1周は、枠を晩ごとに分けて買う
        elif want == i:
            more = decide_buys(i, r.n)
            want = i + 1 if more and again > 0 else -1
            again -= 1
        new = len(sells) - before + len(buys)
        orders += new
        nights += new > 0
    out = pd.Series(eq, index=m.cal[i0:i1])
    tr = pd.DataFrame(trades, columns=["j", "i0", "i1", "e", "x", "u", "why"])
    weeks = max((i1 - i0) / 5, 1)
    return dict(eq=out, inv=pd.Series(inv, index=out.index), trades=tr, bought=turn, sells_per_reb=per_reb or [0], open={j: p for j, p in pos.items()},
                nights=nights / weeks, orders=orders / weeks)


# ---------------------------------------------------------------- 点数
def walk(d: dict, m: S.Mkt, y: np.ndarray, horizon: int, y0: int, y1: int, seed: int, make, cols=None, every: int = B.EVERY, min_days: int = 500) -> np.ndarray:
    """slow_167.walk_forward と同じ学び方で、モデルだけを make(seed) に変えたもの。欠けた値は真ん中の順位（0.5）にする。"""
    names, ii, years = d["names"], d["ii"], m.cal.year.to_numpy()
    k = [names.index(c) for c in (cols or names)]
    out = np.full(len(ii), np.nan, dtype="float32")
    for yr in range(y0, y1 + 1):
        first = int(np.searchsorted(m.cal, pd.Timestamp(f"{yr}-01-01")))
        if first >= len(m.cal) or first < min_days:
            continue
        tr = (ii < first - (horizon + 2)) & d["elig"] & np.isfinite(y) & (ii % every == seed % every)
        te = years[ii] == yr
        if te.any():
            out[te] = make(seed).fit(np.nan_to_num(d["X"][tr][:, k], nan=0.5), y[tr]).predict(np.nan_to_num(d["X"][te][:, k], nan=0.5))
    return out


def forest(seed: int):
    """ランダムな木の集まり（100本。1本は学習の行の 15% を見る）。"""
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=100, max_features=1 / 3, min_samples_leaf=100, max_samples=0.15, n_jobs=-1, random_state=seed)


def line(seed: int):
    """直線の式（特徴量の順位の足し算）。"""
    from sklearn.linear_model import Ridge
    return Ridge(alpha=10.0)


# ---------------------------------------------------------------- 物差し
def top_daily(d: dict, m: S.Mkt, sc: np.ndarray, elig: np.ndarray, start: str, end: str, N: int = 25) -> pd.Series:
    """物差し A: その晩の点数の上位 N 銘柄（新しく買ってよい銘柄だけ）の、翌朝の寄付から5営業日後の寄付までの騰落の平均。
    選ぶときは先の値段を見ない（騰落の無い銘柄は、選んだ後で平均から外す）。"""
    r = S.to_wide(d, d[f"r{H}"], m)
    a, b = int(m.cal.searchsorted(pd.Timestamp(start))), int(m.cal.searchsorted(pd.Timestamp(end), side="right"))
    out = np.full(b - a, np.nan)
    for i in range(a, b):
        s = np.where(elig[i], sc[i], np.nan)
        k = np.nonzero(np.isfinite(s))[0]
        if len(k) > 5 * N:
            q = r[i, k[np.argsort(-s[k], kind="stable")[:N]]]
            if np.isfinite(q).any():
                out[i - a] = np.nanmean(q)
    return pd.Series(out, index=m.cal[a:b])


_G: dict = {}


def _one(job):
    q, off = job
    m, scs, elig, r, start, end, ew = (_G[k] for k in ("m", "scs", "elig", "r", "start", "end", "ew"))
    res = simulate(m, scs[q], elig, replace(r, offset=off), start, end)
    s = S.summary(res, ew, r.capital)
    return dict(k=q, offset=off, **s, nights=res["nights"], orders=res["orders"], month=S.monthly(res["eq"]))


def accounts(m: S.Mkt, scs: list[np.ndarray], elig: np.ndarray, r: Rule, start: str, end: str, ew: pd.Series, workers: int = 4) -> pd.DataFrame:
    """点数の組 × ずらし5通りの口座（行ごとに、税引後の年率・最大下落・月ごとの騰落など）。"""
    _G.update(m=m, scs=scs, elig=elig, r=r, start=start, end=end, ew=ew)
    jobs = [(q, off) for q in range(len(scs)) for off in OFFS]
    if workers <= 1:
        return pd.DataFrame([_one(j) for j in jobs])
    with mp.get_context("fork").Pool(workers) as p:
        return pd.DataFrame(p.map(_one, jobs, chunksize=1))


def month_mean(t: pd.DataFrame) -> pd.Series:
    return pd.concat(list(t["month"]), axis=1).mean(axis=1)


def luck(by_set, n: int | None = None) -> float:
    """何も変えなくても、7組の平均どうしの差がどれだけ動くか（標準偏差）= 組ごとのばらつき × √(2/組の数)。"""
    x = np.asarray(by_set, dtype=float)
    return float(x.std(ddof=1) * np.sqrt(2 / (n or len(x))))


def compare(a: dict, b: dict, split: int = 2014, lag: int = 10, line: float = 1.5) -> dict:
    """b（変えた形）− a（元の形）。a・b: dict(top=物差し A の系列の並び, wide=25銘柄の口座の表, five=5銘柄の口座の表)。"""
    q = (pd.concat(b["top"], axis=1).mean(axis=1) - pd.concat(a["top"], axis=1).mean(axis=1)).dropna()
    mo = (month_mean(b["wide"]) - month_mean(a["wide"])).dropna().iloc[1:]
    f = lambda k, c="after_tax": float(b[k][c].mean() - a[k][c].mean())  # noqa: E731
    out = dict(top=float(q.mean()), t=S.nw_t(q, lag), first=float(q[q.index.year < split].mean()), second=float(q[q.index.year >= split].mean()),
               wide=f("wide"), wide_t=S.nw_t(mo), wide_first=float(mo[mo.index.year < split].mean() * 12), wide_second=float(mo[mo.index.year >= split].mean() * 12),
               five=f("five"), five_dd=f("five", "dd"), wide_dd=f("wide", "dd"))
    out["ok"] = bool(out["t"] >= line and min(out["first"], out["second"]) >= 0 and out["wide"] >= 0)
    out["ok_turn"] = bool(out["wide_t"] >= line and min(out["wide_first"], out["wide_second"]) >= 0 and out["wide"] >= 0)
    return out
