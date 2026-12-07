"""ジャーナル §122 の続き: 7つの種それぞれの週の資産（stop_seeds.json の curve）で (1)(2) を計算し、平均と最悪を出す。
使い方: python research/index_match_122_seeds.py <stop_seeds.json> <core_indices.parquet>
"""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq

seeds = json.load(open(sys.argv[1]))["seeds"]
ix = pd.read_parquet(sys.argv[2]).ffill()
v = (ix.spx_tr * ix.usdjpy).dropna()
cal = pd.bdate_range("2007-12-01", "2026-11-09")
d = pd.Series(v.to_numpy()[v.index.searchsorted(cal, side="left") - 1], index=cal)  # 米国の終値は日本の翌営業日
spd = (1 + d.pct_change().fillna(0) - 0.001 / 250).cumprod()
spw = spd.resample("W-FRI").last()
below = spw < spw.rolling(40).mean()
END = pd.Timestamp("2026-11-06"); P = {"全期間": "2008-01-04", "2019〜": "2019-01-04"}; TAX = 0.20315


def tax_years(gains_by_year):  # 年ごとの課税対象の損益（金額）→ 年ごとの税額（損失は3年繰越）
    carry, out = [], {}
    for y, g in gains_by_year:
        carry = [(yy, a) for yy, a in carry if y - yy <= 3]
        if g < 0:
            carry.append((y, -g)); out[y] = 0.0; continue
        for k, (yy, a) in enumerate(carry):
            u = min(g, a); g -= u; carry[k] = (yy, a - u)
        carry = [(yy, a) for yy, a in carry if a > 0]; out[y] = g * TAX
    return out


def st(eq, at=None):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1; dd = (eq / eq.cummax() - 1).min()
    ends = eq.groupby(eq.index.year).last(); yr = ends / np.r_[eq.iloc[0], ends.to_numpy()[:-1]] - 1
    r = eq.pct_change().dropna()
    return dict(cagr=cagr, at=cagr if at is None else at, dd=dd, worst=yr.min(), sharpe=r.mean() / r.std() * np.sqrt(52), calmar=cagr / abs(dd))


def win(r, s):
    x = r[r.index >= pd.Timestamp(s)].copy(); x.iloc[0] = 0; return x


def sleeves(rI, rA, wI_fn):
    """毎年初めに指数 wI・AI 1−wI に分け直す（wI_fn(y)）。週ごとの切り替えは wI を週ごとの 0/1 の Series で渡す。
    指数は NISA、AI の利益は課税。税引前と税引後の資産の推移を返す。"""
    pre, post, Vp, Vt, gains = [], [], 1.0, 1.0, []
    carry = []
    for y, idx in rI.groupby(rI.index.year).groups.items():
        gi, ga = rI.loc[idx], rA.loc[idx]
        w = wI_fn(y, idx)
        if np.isscalar(w):
            I = np.cumprod(1 + gi) * w; A = np.cumprod(1 + ga) * (1 - w)
            ai_gain_frac = A.iloc[-1] - (1 - w)
            tot = I + A
        else:  # 週ごとに全額を指数か AI に置く
            r = np.where(w, gi, ga); tot = pd.Series(np.cumprod(1 + r), index=idx)
            prev = np.r_[1.0, tot.to_numpy()[:-1]]
            ai_gain_frac = float(((~w) * prev * ga).sum())
        pre.append(tot * Vp); Vp = pre[-1].iloc[-1]
        g = ai_gain_frac * Vt
        carry = [(yy, a) for yy, a in carry if y - yy <= 3]
        if g < 0:
            carry.append((y, -g)); tax = 0.0
        else:
            for k, (yy, a) in enumerate(carry):
                u = min(g, a); g -= u; carry[k] = (yy, a - u)
            carry = [(yy, a) for yy, a in carry if a > 0]; tax = g * TAX
        Vt = Vt * tot.iloc[-1] - tax
    eq = pd.concat(pre); yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return eq, Vt ** (1 / yrs) - 1


def ai_tax(r):
    return sleeves(r, r, lambda y, i: 0.0)


def run_seed(ai):
    ai = ai[ai.index <= END]; sp = spw.reindex(ai.index); assert sp.notna().all()
    ra, rs = ai.pct_change().fillna(0), sp.pct_change().fillna(0)
    sig = below.reindex(ai.index).shift(1).astype("boolean").fillna(False).astype(bool)
    eqf = lambda r: (1 + r).cumprod()
    lev = lambda r, L, c: L * r - (max(L, 1) - 1) * c / 52
    ddsp, ddai = st(eqf(rs))["dd"], st(eqf(ra))["dd"]
    out = {}
    def rep(n, fn):
        out[n] = {p: st(*fn(s)) for p, s in P.items()}
    rep("S&P500（NISA）", lambda s: (eqf(win(rs, s)), None))
    rep("AI（課税）", lambda s: ai_tax(win(ra, s)))
    for c in (0.0, 0.028):
        L = brentq(lambda L: st(eqf(lev(ra, L, c)))["dd"] - ddsp, 1, 8)
        rep(f"1a AI 下落をそろえる（金利{c*100:.1f}%）", lambda s, L=L, c=c: ai_tax(win(lev(ra, L, c), s)))
        out[f"1a AI 下落をそろえる（金利{c*100:.1f}%）"]["L"] = L
    w = brentq(lambda w: st(eqf(w * rs))["dd"] - ddai, 0.02, 1)
    rep("1b S&P500＋現金（AI と同じ下落）", lambda s: (eqf(win(w * rs, s)), None))
    out["1b S&P500＋現金（AI と同じ下落）"]["w"] = w
    for sh in (0.3, 0.5, 0.7):
        rep(f"2a S&P500 {int(sh*100)}%＋AI {int(100-sh*100)}%", lambda s, sh=sh: sleeves(win(rs, s), win(ra, s), lambda y, i: sh))
    rep("2b 下げ相場だけ AI", lambda s: sleeves(win(rs, s), win(ra, s), lambda y, i: ~sig.loc[i].to_numpy()))
    rep("2b 下げ相場だけ現金", lambda s: (eqf(win(pd.Series(np.where(sig, 0.0, rs), index=rs.index), s)), None))
    return out


if __name__ == "__main__":
    res = {}
    for x in seeds:
        c = pd.Series({pd.Timestamp(a): b for a, b in x["curve"]}).sort_index()
        res[x["seed"]] = run_seed(c)
    names = list(next(iter(res.values())).keys())
    rows = []
    for n in names:
        for p in P:
            ms = [res[s][n][p] for s in res]
            for agg, f in (("平均", np.mean), ("最悪の種", None)):
                if agg == "平均":
                    m = {k: f([x[k] for x in ms]) for k in ms[0]}
                else:
                    m = min(ms, key=lambda x: x["at"])
                rows.append([n, p, agg] + [round(m[k] * 100, 1) for k in ("cagr", "at", "dd", "worst")] + [round(m["sharpe"], 2), round(m["calmar"], 2)])
    df = pd.DataFrame(rows, columns=["案", "期間", "集計", "年率", "税引後", "最大下落", "最悪の年", "シャープ", "カルマー"])
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    print(df.to_string(index=False))
    for n in names:
        if "L" in res[42][n]: print(n, "L", [round(res[s][n]["L"], 2) for s in res])
        if "w" in res[42][n]: print(n, "w", [round(res[s][n]["w"], 2) for s in res])
    print("種ごとの税引後（全期間 / 2019〜）")
    for n in names:
        print(n, [(round(res[s][n]["全期間"]["at"] * 100, 1), round(res[s][n]["2019〜"]["at"] * 100, 1)) for s in res])
