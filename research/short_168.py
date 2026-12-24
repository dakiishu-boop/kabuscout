"""§168: 短期の AI × S株を強くする「版2」の試し（研究だけ。本番のファイル・設定・データには書き込まない）。

決まりと読み方は docs/JOURNAL.md §168（成績を見る前に commit）。元の形は §167 で凍結した形（short_167_audit の HOLD）。
slow_167・short_167 の既定は変えない。口座の計算は、何も変えない設定なら slow_167.simulate と1円も違わない（tests/test_short_168.py）。
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass, field, replace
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
    swap: int = 0            # 1晩に売りに出す銘柄の数の上限（順位の悪い順。前の晩に売れ残った銘柄も数える）。0 = 上限なし（§169 の案B）
    late: bool = False       # 監査: 売れた代金を使えるのが、売れた日の晩ではなく次の晩から（空いた枠も次の晩まで買わない）


def rule(r: S.Rule, **kw) -> Rule:
    return Rule(**{**r.to_dict(), **kw})


OLD = rule(B.FORMS[B.MAIN], reserve=True)                                  # 元の形（凍結した形）: 5銘柄・5営業日ごと・30位以内・25位まで・往復0.1%
WIDE = replace(OLD, n=25, keep=75, depth=60, capital=3_000_000)            # 物差し B: 運のぶれを減らした25銘柄の口座
TEN = replace(OLD, n=10, keep=60, depth=50, each=True, refill=True)         # 案6: 10銘柄を、銘柄ごとに買ってから5営業日ごとに見直す
NIGHT = replace(OLD, every=1, keep=50, refill=True)                         # 案7: 毎晩見直し、50位以内なら持つ
NIGHT_WIDE = replace(WIDE, every=1, keep=125, refill=True)
CALM, CALM_WIDE = replace(NIGHT, swap=1), replace(NIGHT_WIDE, swap=5)       # §169 の案B: 毎晩見直すが、1晩に売るのは1銘柄まで（25銘柄の口座は5銘柄まで）
SLOW = rule(S.FINAL.rule)                                                   # ゆっくり持つ AI（§167 の最終版）の口座
SLOW_N1 = replace(SLOW, depth=60)                                           # N1: 上位60の中から、短期の点数の高い順に買う（order に短期の点数を渡す）
LOW, LOW_WIDE = replace(OLD, small=0.002), replace(WIDE, small=0.002)       # 案5 の口座: 売買代金1億円未満の銘柄は、往復のコストを 0.2% 上乗せする
DROP = ("earn_surprise",)                                                   # 凍結した形で抜いた特徴量（晩には正しく見えない）


# ---------------------------------------------------------------- 口座
def simulate(m: S.Mkt, score: np.ndarray, elig: np.ndarray, r: Rule, start: str, end: str, order: np.ndarray | None = None) -> dict:
    """1日ずつ進める口座（1株単位・夜に注文・売りは翌朝の寄付、買いは売れた日の晩に決めて次の朝の寄付）。
    each・refill・small・order を使わなければ slow_167.simulate(buy="next_open", even_cash=True) と同じ計算。
    order（T×N）: 買う順番だけを決める別の点数。score の順位で深さ depth までの銘柄を、order の高い順に買う（N1）。"""
    assert r.buy == "next_open" and r.even_cash and not r.sector_cap and not r.min_hold
    i0, i1 = int(m.cal.searchsorted(pd.Timestamp(start))), int(m.cal.searchsorted(pd.Timestamp(end), side="right"))
    cash, pos = float(r.capital), {}              # 列 → [分割調整後の株数, 取得価格（コスト込み）, 買った日]
    sells: set[int] = set()
    buys: list[tuple[int, float]] = []
    want, again = -1, 0
    eq, inv, trades, turn, missing = np.empty(i1 - i0), np.empty(i1 - i0), [], {}, {}
    nights, orders, per_reb = 0, 0, []
    big = m.turn20 >= SMALL
    got, gone = 0.0, 0                            # その日に売れた代金と銘柄の数（late の監査で使う）

    def half(i, j):                               # 片道のコスト（注文した晩 i の売買代金で決める）
        return (r.cost + (r.small if r.small and not big[i, j] else 0.0)) / 2

    def value(i):
        return sum(p[0] * m.c[i, j] for j, p in pos.items())

    def sell(i, j, p, why):
        nonlocal cash, got, gone
        u, e, d0 = pos.pop(j)
        fp = p * (1 - half(max(i - 1, 0), j))
        cash += u * fp
        got, gone = got + u * fp, gone + 1
        trades.append((j, d0, i, e, fp, u, why))

    def decide_buys(i, limit) -> bool:
        slots = min(r.n - len(pos) - (gone if r.late else 0), limit)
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
        if order is not None:
            cand = cand[np.argsort(-order[i, cand], kind="stable")]
        equity, avail = cash + value(i), cash - (got if r.late else 0.0)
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
        got, gone = 0.0, 0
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
            drop = [j for j, p in pos.items() if (not r.each or (i + 1 - p[2]) % r.every == 0) and rk.get(j, 10 ** 9) >= r.keep]
            if r.swap:
                drop = sorted((j for j in drop if j not in sells), key=lambda j: -rk.get(j, 10 ** 9))[:max(r.swap - len(sells), 0)]
            for j in drop:
                sells.add(j)
            if not r.each:
                per_reb.append(len(sells))
            want, again = (i + 1 if sells else i), 3
        if live and r.refill:
            decide_buys(i, -(-r.n // r.every) if r.each and k < r.every else r.n)      # 始めの1周は、枠を晩ごとに分けて買う
        elif want == i:
            more = decide_buys(i, r.n) or (r.late and gone > 0)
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


# ---------------------------------------------------------------- 足す特徴量（案8）
RESID = ["res_ret1", "res_ret5", "res_ret20", "sector_ret5"]


def residual_features(d: dict, m: S.Mkt) -> np.ndarray:
    """行 × 4本（その日の中での順位）: 過去1日・5日・20日の騰落から、業種・値動きの大きさ・ベータ・売買代金で説明できる分を引いた残りと、業種の過去5日の騰落の平均。
    引き方は、答えの「残り」（slow_167.label の res）と同じ。使うのは、その日の引けまでの株価だけ。"""
    ii, jj, n = d["ii"], d["jj"], len(d["ii"])
    lc = np.log(np.where(m.seen, m.c, np.nan))
    out, whole = np.full((n, 4), np.nan, dtype="float32"), {**d, "elig": np.ones(n, bool)}
    past = {}
    for q, k in enumerate((1, 5, 20)):
        r = np.full(lc.shape, np.nan)
        r[k:] = lc[k:] - lc[:-k]
        past[k] = r[ii, jj]
        out[:, q] = S.label({**whole, "rpast": past[k]}, "res", "past", m.sector) + np.float32(0.5)
    x = pd.DataFrame({"i": ii, "s": pd.factorize(m.sector)[0][jj], "r": past[5]})
    out[:, 3] = x.groupby(["i", "s"])["r"].transform("mean").groupby(x["i"]).rank(pct=True).to_numpy("float32")
    return out


def add_features(d: dict, names: list[str], X: np.ndarray) -> dict:
    return {**d, "X": np.column_stack([d["X"], X]), "names": list(d["names"]) + list(names)}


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


def edge_daily(d: dict, m: S.Mkt, sc: np.ndarray, elig: np.ndarray, start: str, end: str) -> pd.Series:
    """選ぶ力: 物差し A から、その晩の対象の銘柄全部の同じ騰落の平均を引いたもの。口座の成績より、力があるかどうかが早く分かる。"""
    top = top_daily(d, m, sc, elig, start, end)
    a = int(m.cal.searchsorted(pd.Timestamp(start)))
    r = np.where(elig[a:a + len(top)], S.to_wide(d, d[f"r{H}"], m)[a:a + len(top)], np.nan)
    n = np.isfinite(r).sum(axis=1)
    return top - pd.Series(np.nansum(r, axis=1) / np.maximum(n, 1), index=top.index).where(n > 0)


_G: dict = {}


def _one(job):
    q, off = job
    m, scs, elig, r, start, end, ew, orders = (_G[k] for k in ("m", "scs", "elig", "r", "start", "end", "ew", "orders"))
    res = simulate(m, scs[q], elig, replace(r, offset=off), start, end, orders[q] if orders else None)
    s = S.summary(res, ew, r.capital)
    return dict(k=q, offset=off, **s, nights=res["nights"], orders=res["orders"], month=S.monthly(res["eq"]))


def accounts(m: S.Mkt, scs: list[np.ndarray], elig: np.ndarray, r: Rule, start: str, end: str, ew: pd.Series, workers: int = 4,
             offs=OFFS, orders: list[np.ndarray] | None = None) -> pd.DataFrame:
    """点数の組 × 始める日のずらしの口座（行ごとに、税引後の年率・最大下落・月ごとの騰落など）。"""
    _G.update(m=m, scs=scs, elig=elig, r=r, start=start, end=end, ew=ew, orders=orders)
    jobs = [(q, off) for q in range(len(scs)) for off in offs]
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


# ---------------------------------------------------------------- 種の組1つの計算（クラウド）と、まとめ
NAMES = {"base": "元の形（凍結した形）", "c1": "案1 答えを「残り」の順位に", "c3": "案3 種類の違うモデルの平均", "c4": "案4 5日先と20日先の平均",
         "c8": "案8 短い期間の「残りの騰落」を足す", "c6": "案6 10銘柄を毎晩少しずつ", "c7": "案7 毎晩見直す"}
MAIN_B = ("c4", "c7")                             # 回転が変わるので、口座（物差し B）の月ごとの差で見る案


def scores(d: dict, m: S.Mkt, k: int, y0: int, y1: int, want=("base", "c1", "c3", "c4", "c8"), cols: list[str] | None = None) -> dict[str, np.ndarray]:
    """種の組 k の点数（案の名前 → T×N）。どれも、学習日の間引き方が違う3つのモデルの平均が基本。"""
    cols = cols or list(d["names"])
    three = lambda q, y, hz, c: np.mean([S.walk_forward(q, m, y, hz, y0, y1, 3 * k + z, B.EVERY, c) for z in range(3)], axis=0)  # noqa: E731
    out, t = {}, time.time()

    def add(name, v):
        out[name] = v
        log.info("組%d %s の点数: %.0f秒", k, name, time.time() - t)
    base = three(d, "y5", H, cols)
    add("base", S.to_wide(d, base, m))
    if "c1" in want:
        add("c1", S.to_wide(d, three(d, S.label(d, "res", H, m.sector), H, cols), m))
    if "c3" in want:
        y = d["y5"] - np.float32(0.5)
        add("c3", S.rank_mean([out["base"]] + [S.to_wide(d, walk(d, m, y, H, y0, y1, k, f, cols), m) for f in (forest, line)]))
    if "c4" in want:
        add("c4", S.rank_mean([out["base"], S.to_wide(d, three(d, "y20", 20, cols), m)]))
    if "c8" in want:
        e = add_features(d, RESID, residual_features(d, m))
        add("c8", S.to_wide(e, three(e, "y5", H, cols + RESID), m))
    return out


@dataclass(frozen=True)
class Form:
    """通った案を組んだ形。既定は元の形（凍結した形）。"""
    label: str = "rank"             # 学ぶ答え: rank（元）か res（案1）か front（§169 の案A）
    pool: bool = False              # 案2: その組を除いた全部の組のモデルの平均にする
    kinds: tuple = ("boost",)       # 案3: ("boost", "forest", "line") の、日ごとの順位の平均
    horizons: tuple = (H,)          # 案4: (5, 20) の、日ごとの順位の平均
    low: bool = False               # 案5: 対象を売買代金 3,000万円以上に広げる
    extra: bool = False             # 案8: 残りの騰落を特徴量に足す
    days: int = B.EVERY             # 案9: 今の木のモデルが学ぶ日の間隔。1組のモデルの数も同じ（3日おき×3つ = 元の形、毎日×1つ = 案9。学習の行の合計は同じ）
    five: Rule = field(default_factory=lambda: OLD)         # 5銘柄の口座（案6 は TEN、案7 は NIGHT）
    wide: Rule = field(default_factory=lambda: WIDE)        # 25銘柄の口座（案7 は NIGHT_WIDE）


def widen(d: dict, m: S.Mkt, horizons=(H,), floor: float = 100.0) -> dict:
    """案5: 買ってよい印と、答え（対象の中での順位）と、その先の騰落だけを、売買代金 3,000万円以上に広げる。
    特徴量の順位は、元から 3,000万円以上の銘柄の中で付けている（autotrade.data.Universe.score_turnover）ので、表の行も値も変わらない。"""
    ii, jj = d["ii"], d["jj"]
    el = np.nan_to_num((m.c * m.fac)[ii, jj], nan=0.0) >= floor
    if not (el | ~d["elig"]).all():
        raise RuntimeError("元の対象の銘柄が、広げた対象に入っていません")
    fr = lambda x: pd.DataFrame(x, m.cal, m.codes)  # noqa: E731
    out = {**d, "elig": el}
    for hz in horizons:
        f = S.forward_total_return(fr(m.o), fr(np.where(m.seen, m.c, np.nan)), fr(m.div), hz).to_numpy("float64")[ii, jj]
        r = np.where(el, f, np.nan)
        out[f"r{hz}"], out[f"y{hz}"] = r.astype("float32"), pd.Series(r).groupby(ii).rank(pct=True).to_numpy("float32")
    return out


def target(d: dict, m: S.Mkt, kind: str, hz: int = H) -> np.ndarray:
    """学ぶ答え。front（§169 の案A）: 1〜hz 営業日後の騰落の平均（1日目が hz 回、最後の日が1回数えられる）の「残り」。作り方は res と同じ。"""
    if kind != "front":
        return S.label(d, kind, hz, m.sector)
    fr = lambda x: pd.DataFrame(x, m.cal, m.codes)  # noqa: E731
    o, c, v = fr(m.o), fr(np.where(m.seen, m.c, np.nan)), fr(m.div)
    r = sum(S.forward_total_return(o, c, v, h).to_numpy("float64")[d["ii"], d["jj"]] for h in range(1, hz + 1)) / hz
    return S.label({**d, "rfront": np.where(d["elig"], r, np.nan).astype("float32")}, "res", "front", m.sector)


def form_scores(d: dict, m: S.Mkt, f: Form, ks, y0: int, y1: int, cols: list[str] | None = None, groups=range(7)) -> list[np.ndarray]:
    """形 f の点数（種の組 ks の順に T×N）。案を1つだけ入れた形は、scores() の同じ案と同じ値になる（tests で確かめる）。
    案2 では、groups の全部の組のモデルを作り、その組を除いた残りの平均を使う。"""
    cols = list(cols or d["names"])
    if f.extra:
        d, cols = add_features(d, RESID, residual_features(d, m)), cols + RESID
    raw, t = {}, time.time()

    def pred(kind, hz, seed):
        if (kind, hz, seed) not in raw:
            y = ys[hz]
            raw[kind, hz, seed] = S.walk_forward(d, m, y, hz, y0, y1, seed, f.days, cols) if kind == "boost" else walk(d, m, y, hz, y0, y1, seed, {"forest": forest, "line": line}[kind], cols)
            log.info("%s %d日先 種%d: %.0f秒", kind, hz, seed, time.time() - t)
        return raw[kind, hz, seed]
    ys = {hz: target(d, m, f.label, hz) for hz in f.horizons}

    def part(kind, hz, k):
        use = [g for g in groups if g != k] if f.pool else [k]
        seeds = [f.days * g + z for g in use for z in range(f.days)] if kind == "boost" else use
        return S.to_wide(d, np.mean([pred(kind, hz, x) for x in seeds], axis=0), m)
    out = []
    for k in ks:
        by_h = [S.rank_mean(q) if len(q) > 1 else q[0] for q in ([part(kind, hz, k) for kind in f.kinds] for hz in f.horizons)]
        out.append(S.rank_mean(by_h) if len(by_h) > 1 else by_h[0])
    return out


def forms(name: str) -> tuple[Rule, Rule]:
    """案の口座（5銘柄か10銘柄の口座, 25銘柄の口座）。"""
    return {"c6": (TEN, WIDE), "c7": (NIGHT, NIGHT_WIDE)}.get(name, (OLD, WIDE))


def one_set(cfg: dict, k: int, start: str, end: str, events: bool = True, workers: int = 4) -> dict:
    d, m = S.build(cfg, horizons=(H, 20), end=end, events=events, fund=False)
    if pd.Timestamp(end) <= pd.Timestamp(DESIGN_END) and m.cal[-1] > pd.Timestamp(DESIGN_END):
        raise RuntimeError("設計の期間の計算に、2019年以降の株価が入っています")
    elig, cols = S.elig_wide(d, m), [c for c in d["names"] if c not in DROP]
    ew = S.ew_monthly(m, elig, start, end)
    sc = scores(d, m, k, pd.Timestamp(start).year, pd.Timestamp(end).year, cols=cols)
    out = dict(k=k, start=start, end=end, last=str(m.cal[-1].date()), cols=len(cols), rows={}, ew=S._ser(ew))
    for name in NAMES:
        v = sc.get(name, sc["base"])
        five, wide = (accounts(m, [v], elig, r, start, end, ew, workers) for r in forms(name))
        keep = [c for c in five.columns if c not in ("k", "month")]
        out["rows"][name] = dict(top=[None if x != x else round(float(x), 6) for x in top_daily(d, m, v, elig, start, end)],
                                 **{n: dict(rows=t[keep].astype(float).round(5).to_dict("records"), month=S._ser(month_mean(t))) for n, t in (("five", five), ("wide", wide))})
        log.info("組%d %s: 5銘柄 税引後 %.1f%%、25銘柄 %.1f%%", k, name, 100 * five["after_tax"].mean(), 100 * wide["after_tax"].mean())
    out["days"] = [str(x.date()) for x in m.cal[(m.cal >= start) & (m.cal <= end)]]
    return out


def gather(sets: list[dict], name: str) -> dict:
    """組ごとの結果を、compare に渡す形にまとめる。"""
    ser = lambda q: pd.Series({pd.Period(k[:7], "M"): v for k, v in q})  # noqa: E731
    tab = lambda n: pd.concat([pd.DataFrame(s["rows"][name][n]["rows"]).assign(k=s["k"], month=[ser(s["rows"][name][n]["month"])] * len(OFFS)) for s in sets], ignore_index=True)  # noqa: E731
    return dict(top=[pd.Series(s["rows"][name]["top"], index=pd.DatetimeIndex(s["days"]), dtype=float) for s in sets], five=tab("five"), wide=tab("wide"))


def table(sets: list[dict], split: int = 2014) -> str:
    sets = sorted(sets, key=lambda s: s["k"])
    if len({(s["start"], s["end"], s["last"], s["cols"]) for s in sets}) != 1:
        raise ValueError("組によって、期間か特徴量の数が違います")
    R = {n: gather(sets, n) for n in sets[0]["rows"]}
    P, base = lambda x: f"{x:+.1%}", R["base"]  # noqa: E731
    by = lambda t: t.groupby("k")["after_tax"].mean()  # noqa: E731
    L = [f"期間 {sets[0]['start']}〜{sets[0]['last']}、特徴量 {sets[0]['cols']}本、種の組 {len(sets)} × ずらし {len(OFFS)}、特定口座・税引後・往復0.1%", "",
         "| 形 | 上位25の5日の騰落（A） | 25銘柄の口座（B） | 5銘柄（案6は10銘柄）の口座 | 最大下落 平均・最悪 | 1年の買い付け | 注文する晩・件数（1週間） |", "|---|---|---|---|---|---|---|"]
    for n, q in R.items():
        f = q["five"]
        L.append(f"| {NAMES[n]} | {np.nanmean([x.mean() for x in q['top']]):+.3%} | {P(q['wide']['after_tax'].mean())} | {P(f['after_tax'].mean())}（組ごと {P(by(f).min())}〜{P(by(f).max())}） | "
                 f"{f['dd'].mean():.0%}・{f['dd'].min():.0%} | {f['turnover'].mean():.0f}倍 | {f['nights'].mean():.1f}晩・{f['orders'].mean():.1f}件 |")
    L += ["", f"何も変えない比べ（7組の平均どうしの差の標準偏差）: 5銘柄 {100 * luck(by(base['five'])):.2f}pt、25銘柄 {100 * luck(by(base['wide'])):.2f}pt", "",
          f"| 元の形との差 | A（t） | A 前半（〜{split - 1}）・後半 | B 税引後 | B 月ごとの差の t | B 前半・後半（年） | 5銘柄の口座 | 最大下落 |", "|---|---|---|---|---|---|---|---|"]
    for n in R:
        if n != "base":
            c = compare(base, R[n], split)
            L.append(f"| {NAMES[n]} | {c['top']:+.3%}（{c['t']:+.2f}） | {c['first']:+.3%}・{c['second']:+.3%} | {100 * c['wide']:+.1f}pt | {c['wide_t']:+.2f} | {100 * c['wide_first']:+.1f}・{100 * c['wide_second']:+.1f}pt | "
                     f"{100 * c['five']:+.1f}pt | {100 * c['five_dd']:+.1f}pt |")
    return "\n".join(L)


# ---------------------------------------------------------------- 参考の計算（2019年以降。版2 を固定して commit した後に1回だけ）
V2 = Form(label="res", low=True, five=replace(NIGHT, small=0.002), wide=replace(NIGHT_WIDE, small=0.002))      # 案1＋案5＋案7 を組んだ形。2026-12-25 に固定した（JOURNAL §168「版2 の凍結」）。変えない
REF_START = B.START
ALSO = {"c5": ("案5 だけ", Form(low=True, five=LOW, wide=LOW_WIDE))}                    # 段2 でだけ並べる形（2019年以降は計算しない）
MISS = "5晩に1晩は注文しない"                      # 手で注文する人が、見られない晩。その晩は売りも買いも出さず、次に見る晩まで待つ
WARN = "起こりえない動きを除き、張り付いた寄付では売買しない"
LATE = "売れた代金を使えるのが次の晩から"
TINY = "売買代金1億円未満の銘柄は往復 1.0%"           # 案5 の得は小さい銘柄のコストしだい（段1 では往復 約0.9% で元の形に並ぶ）
BIG = "売買代金1億円以上の銘柄だけを買う（同じ点数）"  # 広げた分（案5）を除いて、残りの直しだけの差を見る
AUDITS = ("1営業日遅れ", "往復コスト 0%", "往復コスト 0.2%", "往復コスト 0.3%", "往復コスト 0.5%", TINY, BIG, MISS, LATE, WARN, "売買代金の上位500だけ", "元手30万円", "元手300万円")


def missed(score: np.ndarray, k: int, share: float = 0.2) -> np.ndarray:
    """でたらめに選んだ share の晩の点数を、全部の銘柄で無しにする（simulate は、点数の無い晩には注文を出さない）。選ぶ晩は種の組 k だけで決まる。"""
    return np.where(np.random.default_rng(1680 + k).random(len(score))[:, None] < share, np.nan, score)


def ref_set(cfg: dict, ks, start: str, end: str, events: bool = True, f: Form | None = None, workers: int = 4, also=()) -> dict:
    """元の形と版2 を、同じデータ・同じ種の組で並べて計算する。監査（遅れ・コスト・株価の誤り・元手）は両方に同じように当てる。
    also（段2 だけ）: 並べて見る形の名前（ALSO）。そのままの口座と25銘柄の口座だけを計算する。"""
    if also and pd.Timestamp(end) > pd.Timestamp(DESIGN_END):
        raise RuntimeError("2019年以降は、元の形と版2 だけを計算する")
    from research import short_167_audit as A
    f = f or V2
    d, m = S.build(cfg, horizons=sorted({H, *f.horizons}), end=end, events=events, fund=False)
    cols, y0, y1 = [c for c in d["names"] if c not in DROP], pd.Timestamp(start).year, pd.Timestamp(end).year
    use = {"元の形": Form(five=OLD, wide=WIDE), "版2": f, **dict(ALSO[n] for n in also)}
    d2 = widen(d, m, f.horizons) if any(g.low for g in use.values()) else d
    side = {n: (q, S.elig_wide(q, m), form_scores(q, m, g, ks, y0, y1, cols), g.five, g.wide) for n, g in use.items() for q in [d2 if g.low else d]}
    op, cl = A.moves(m)
    with np.errstate(invalid="ignore"):
        odd, stuck = (np.abs(op) > A.OVER) | (np.abs(cl) > A.OVER), np.abs(op) >= A.STUCK
    calm, free = ~A.soon(odd), replace(m, can=m.can & ~stuck)
    ew = S.ew_monthly(m, side["元の形"][1], start, end)
    keep = lambda t: t[[c for c in t.columns if c not in ("k", "month")]].astype(float).round(5).to_dict("records")  # noqa: E731
    out = dict(ks=list(ks), start=start, end=end, last=str(m.cal[-1].date()), cols=len(cols), form=repr(f), rows=[], edge=[], ew=S._ser(ew))
    for name, (q, el, scs, five, wide) in side.items():
        top5 = S.top_by_turnover(m, el, 500)
        for k, sc in zip(ks, scs):
            out["edge"].append(dict(side=name, k=int(k), day=[[str(t.date()), round(float(x), 6)] for t, x in edge_daily(q, m, sc, el, start, end).dropna().items()]))
            late = np.vstack([np.full((1, sc.shape[1]), np.nan, sc.dtype), sc[:-1]])
            ways = {"そのまま": (m, sc, el, five), "25銘柄": (m, sc, el, wide), "1営業日遅れ": (m, late, el, five), TINY: (m, sc, el, replace(five, small=0.01 - five.cost)), BIG: (m, sc, el & (m.turn20 >= SMALL), five), MISS: (m, missed(sc, int(k)), el, five), LATE: (m, sc, el, replace(five, late=True)), WARN: (free, sc, el & calm, five),
                    **{f"往復コスト {c:.1%}".replace("0.0%", "0%"): (m, sc, el, replace(five, cost=c)) for c in (0.0, 0.002, 0.003, 0.005)},
                    "売買代金の上位500だけ": (m, np.where(top5 | ~el, sc, np.nan), top5, five), "元手30万円": (m, sc, el, replace(five, capital=300_000)), "元手300万円": (m, sc, el, replace(five, capital=3_000_000))}
            if name not in ("元の形", "版2"):
                ways = {w: ways[w] for w in ("そのまま", "25銘柄")}
            for way, (mk, sq, eq, r) in ways.items():
                t = accounts(mk, [sq], eq, r, start, end, ew, workers)
                out["rows"].append(dict(side=name, way=way, k=int(k), rows=keep(t), month=S._ser(month_mean(t))))
            log.info("組%d %s: 税引後 %.1f%%", k, name, 100 * np.mean([x["after_tax"] for x in out["rows"][-len(ways)]["rows"]]))
    if 0 in ks:
        ix = S.indices(cfg, m.cal[(m.cal >= start) & (m.cal <= end)])
        out["index"] = {n: dict(cagr=S.cagr(v), taxed=B.taxed_once(v), dd=float((v / v.cummax() - 1).min()), month=S._ser(S.monthly(v))) for n, v in ix.items()}
    return out


def ref_table(parts: list[dict], line: float) -> str:
    """line: 「過去の計算では版2 の方が強い」と書く、税引後の年率の差（JOURNAL §168 の L）。"""
    if len({(p["start"], p["end"], p["last"], p["cols"], p["form"]) for p in parts}) != 1:
        raise ValueError("組によって、期間か形が違います")
    R = [r for p in parts for r in p["rows"]]
    ser = lambda q: pd.Series({pd.Period(k[:7], "M"): v for k, v in q})  # noqa: E731
    T = {(a, b): pd.concat([pd.DataFrame(r["rows"]).assign(k=r["k"]) for r in R if (r["side"], r["way"]) == (a, b)]) for a, b in {(r["side"], r["way"]) for r in R}}
    M = {q: pd.concat([ser(r["month"]) for r in R if (r["side"], r["way"]) == q], axis=1).mean(axis=1) for q in T}
    ix = next(p["index"] for p in parts if "index" in p)
    sp = next(v for n, v in ix.items() if n.startswith("S&P500"))
    P, n = lambda x: f"{x:+.1%}", T["版2", "そのまま"]["k"].nunique()  # noqa: E731
    L = [f"期間 {parts[0]['start']}〜{parts[0]['end']}、特徴量 {parts[0]['cols']}本、種の組 {n} × ずらし {len(OFFS)}、元手100万円、往復0.1%", f"版2 の形: {parts[0]['form']}", "",
         "| 比べるもの | NISA | 特定口座・税引後 | 最大下落 平均・最悪 | 1年の買い付け | 注文（1週間） |", "|---|---|---|---|---|---|"]
    L += [f"| {n_} | {P(v['cagr'])} | {P(v['taxed'])} | {v['dd']:.0%} | — | — |" for n_, v in ix.items()]
    more = [a for a in dict.fromkeys(r["side"] for r in R) if a not in ("元の形", "版2")]      # 段2 でだけ並べる形
    for a, b in ((a, b) for b in ("そのまま", "25銘柄") for a in ("元の形", "版2", *more)):
        t = T[a, b]
        by = t.groupby("k")["after_tax"].mean()
        L.append(f"| {a}{'（25銘柄の口座）' if b == '25銘柄' else ''} | — | {P(t['after_tax'].mean())}（組ごと {P(by.min())}〜{P(by.max())}） | {t['dd'].mean():.0%}・{t['dd'].min():.0%} | {t['turnover'].mean():.0f}倍 | {t['nights'].mean():.1f}晩・{t['orders'].mean():.1f}件 |")
    q = (M["版2", "そのまま"] - M["元の形", "そのまま"]).dropna().iloc[1:]
    x, y = T["版2", "そのまま"], T["元の形", "そのまま"]
    gap, t_, deep = float(x["after_tax"].mean() - y["after_tax"].mean()), S.nw_t(q), float(x["dd"].mean() - y["dd"].mean())
    big = float(T["版2", BIG]["after_tax"].mean() - T["元の形", BIG]["after_tax"].mean())
    say = ("マイナスなので、使わない" if gap < 0 else "強くなったとは言えない" if gap < line or t_ < 1.0 or deep < -0.03
           else "過去の計算では版2 の方が強い（本当の判定は前向き）" if big >= 0 else "強いのは、対象を広げた小さい銘柄の分だけ（案5 は 2019年以降の数字を見て出た案なので、割り引く）")
    L += ["", f"→ 読み方: 版2 − 元の形 = 税引後 {100 * gap:+.1f}pt（線 L = {100 * line:.1f}pt）、月ごとの差の t = {t_:+.2f}（線 1.0）、最大下落の平均の差 {100 * deep:+.1f}pt（線 −3pt）。**{say}**",
          *(f"→ 25銘柄の口座（物差し B）: {a} − 元の形 = 税引後 {100 * (T[a, '25銘柄']['after_tax'].mean() - T['元の形', '25銘柄']['after_tax'].mean()):+.1f}pt、"
            f"月ごとの差の t = {S.nw_t((M[a, '25銘柄'] - M['元の形', '25銘柄']).dropna().iloc[1:]):+.2f}" for a in ("版2", *more)),
          f"→ 版2 と S&P500: 税引後 {P(x['after_tax'].mean())} 対 特定口座 {P(sp['taxed'])}・NISA {P(sp['cagr'])}",
          f"→ 最悪の年（{n}組 × {len(OFFS)}通りの中で一番悪いもの、税の前）: 元の形 {P(y['worst'].min())}・版2 {P(x['worst'].min())}"]
    day = lambda q: pd.Series([v for _, v in q], index=pd.DatetimeIndex([t for t, _ in q]), dtype=float)  # noqa: E731
    E = {a: pd.concat([day(e["day"]) for p in parts for e in p["edge"] if e["side"] == a], axis=1).mean(axis=1) for a in ("元の形", "版2")}
    gap5 = (E["版2"] - E["元の形"]).dropna()
    L.append(f"→ 選ぶ力（毎晩の上位25の5日の騰落 − 対象の平均、{n}組の平均、費用の前）: 元の形 {E['元の形'].mean():+.3%}（t={S.nw_t(E['元の形'], 10):.2f}）・版2 {E['版2'].mean():+.3%}（t={S.nw_t(E['版2'], 10):.2f}）、"
             f"差 {gap5.mean():+.3%}（t={S.nw_t(gap5, 10) if gap5.std() > 0 else 0.0:.2f}）")
    ew, sp12 = ser(next(p["ew"] for p in parts)), ser(sp["month"])
    for a in ("元の形", "版2"):                   # 前向きの見直しの線は、§167 の凍結と同じ決め方（上乗せを年 +5% と低く見て、そこから、ぶれの2倍を引く）
        g = (M[a, "そのまま"] - ew).dropna().iloc[1:]
        yr12 = pd.concat([M[a, "そのまま"], sp12], axis=1, keys=["a", "s"]).dropna().iloc[1:].add(1).rolling(12).apply(np.prod, raw=True).dropna()
        swing = float(g.std() * np.sqrt(12))
        L.append(f"→ {a}と等金額の差（月ごと、税の前）: 年 {P(12 * g.mean())}、t={S.nw_t(g):.2f}、ぶれ 年 {swing:.1%} → 前向きの見直しの線（年 +5% − ぶれの2倍）= 12か月で {100 * (0.05 - 2 * swing):+.0f}pt。"
                 f"12か月ごとに見て S&P500 を上回った割合 {(yr12['a'] > yr12['s']).mean():.0%}（{len(yr12)}通り）")
    L += ["",
          "| 監査 | 元の形 | 版2 | 差 | 版2 の最大下落 平均・最悪 |", "|---|---|---|---|---|"]
    for w in AUDITS:
        a, b = T["元の形", w], T["版2", w]
        L.append(f"| {w} | {P(a['after_tax'].mean())} | {P(b['after_tax'].mean())} | {100 * (b['after_tax'].mean() - a['after_tax'].mean()):+.1f}pt | {b['dd'].mean():.0%}・{b['dd'].min():.0%} |")
    yr = lambda s: (1 + s).groupby(s.index.year).prod() - 1  # noqa: E731
    Y = pd.DataFrame({"元の形": yr(M["元の形", "そのまま"]), "版2": yr(M["版2", "そのまま"]), "S&P500": yr(ser(sp["month"]))})
    Q = pd.DataFrame({a: E[a].groupby(E[a].index.year).mean() for a in E}).reindex(Y.index)
    L += ["", "| 年（税の前） | " + " | ".join(Y.columns) + " | 選ぶ力（5日）元の形・版2 |", "|---" * (len(Y.columns) + 2) + "|"]
    L += [f"| {a} | " + " | ".join(P(v) for v in row) + f" | {Q.loc[a, '元の形']:+.2%}・{Q.loc[a, '版2']:+.2%} |" for a, row in zip(Y.index, Y.to_numpy())]
    return "\n".join(L)


def main(argv=None) -> int:
    import argparse

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["seed", "table", "ref", "ref_table"])
    p.add_argument("--set", type=int, nargs="*", default=[0], dest="k")
    p.add_argument("--line", type=float, default=0.02, help="参考の計算の線 L（JOURNAL §168）")
    p.add_argument("--out", default="out")
    p.add_argument("--start", default="2012-01-04")
    p.add_argument("--end", default=DESIGN_END)
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    p.add_argument("--no-events", action="store_true")
    p.add_argument("--also", nargs="*", default=[], choices=list(ALSO), help="段2 でだけ並べる形")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "table":
        print("=====168=====\n" + table([json.loads(f.read_text()) for f in sorted(out.rglob("v2_*.json"))]) + "\n=====168=====")
        return 0
    if a.cmd == "ref_table":
        print("=====168REF=====\n" + ref_table([json.loads(f.read_text()) for f in sorted(out.rglob("ref_*.json"))], a.line) + "\n=====168REF=====")
        return 0
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    if a.cmd == "ref":
        if V2 == Form():
            raise SystemExit("版2 の形（V2）が、まだ元の形のままです")
        (out / f"ref_{'_'.join(map(str, a.k))}.json").write_text(json.dumps(ref_set(cfg, a.k, a.start, a.end, not a.no_events, also=a.also), ensure_ascii=False))
        return 0
    a.k = a.k[0]
    (out / f"v2_{a.k}.json").write_text(json.dumps(one_set(cfg, a.k, a.start, a.end, not a.no_events), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
