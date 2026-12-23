"""§167 の続き B の確かめ（監査）: 短期の AI × S株の数字が、株価の誤りや買えない値段で膨らんでいないかを調べる。決まりと読み方は docs/JOURNAL.md §167 の続き B。

  python research/short_167_audit.py seed --set 0 --out out     # 種の組1つ（クラウドで約17分）
  python research/short_167_audit.py table --out out            # 7組をまとめて表にする
  python research/short_167_audit.py peek --cut 2024-06-28      # 先の情報の点検（途中までのデータで作った特徴量と、全期間のデータで作った特徴量の比べ）
  python research/short_167_audit.py dates                      # 決算の日付の点検（Yahoo の日付が、TDnet の本当の発表より早くないか）

点数の作り方と口座は short_167.py と同じ（同じデータ・同じ種なら「そのまま」の行は続き B と同じ数字になる）。
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import short_167 as B  # noqa: E402
from research import slow_167 as S  # noqa: E402

log = logging.getLogger("short_167_audit")
RULE = B.FORMS[B.MAIN]
OVER, AHEAD, STUCK = 1.05, 30, 0.999          # 起こりえない動き（制限値幅の何倍か）・その何営業日前から買わないか・張り付きとみなす割合
AS_IS, NO_ODD, NO_STUCK, BOTH = "そのまま", "起こりえない動きのある取引を除く", "寄付が制限値幅いっぱいの日は売買できない", "上の2つの両方"
HOLD, REAL = "買いの余力を値幅の上限で押さえられる", "余力の押さえ＋上の2つの両方（実際に注文できる形）"
LATE, BIG, C30, C300, TEN = "1営業日遅れ", "売買代金の上位500だけ", "元手30万円", "元手300万円", "10銘柄（余力の押さえあり）"
ORDER = (AS_IS, NO_ODD, NO_STUCK, BOTH, HOLD, REAL, LATE, BIG, C30, C300, TEN)
EARLY = 0.01                                  # 発表の前に使っている決算の割合がこれを超えたら、日付を TDnet に合わせて測り直す
PEEK = 0.001                                  # 先の情報の点検で、食い違いの割合がこれを超えたら調べる
FROZEN, LINE = "2026-12-24", -0.17            # 形を凍結した日と、12か月で等金額との差の線（JOURNAL §167「凍結」）。この日より後の株価だけで読む


def moves(m: S.Mkt) -> tuple[np.ndarray, np.ndarray]:
    """前の営業日の終値からの動き ÷ 制限値幅（寄付・終値、T×N）。前の終値は、その日の株数の基準（分割の後）に直して比べる。"""
    base = np.full(m.c.shape, np.nan)
    base[1:] = m.c[:-1] * m.fac[1:]
    w = np.where(np.isfinite(base), S.limit_width(np.nan_to_num(base)), np.nan)
    with np.errstate(invalid="ignore"):
        return (m.o * m.fac - base) / w, (np.where(m.seen, m.c, np.nan) * m.fac - base) / w


def soon(flag: np.ndarray, ahead: int = AHEAD) -> np.ndarray:
    """その晩に買いを決めると、次の営業日から ahead 営業日以内に flag の日が来るか（T×N）。"""
    n = np.cumsum(np.vstack([np.zeros((1, flag.shape[1]), int), flag.astype(int)]), axis=0)     # n[t] = t 日より前の数
    T = len(flag)
    t = np.arange(T)
    return n[np.minimum(t + 1 + ahead, T)] - n[np.minimum(t + 1, T)] > 0


def trade_rows(m: S.Mkt, res: dict, op: np.ndarray, cl: np.ndarray, fixed: dict[int, list[int]]) -> pd.DataFrame:
    """取引ごとの、資産に対する儲け・起こりえない動きの有無・直しの入った株価を使っているか。"""
    t = res["trades"].copy()
    i0 = int(m.cal.searchsorted(res["eq"].index[0]))
    t["ret"] = t["x"] / t["e"] - 1
    t["part"] = t["u"] * (t["x"] - t["e"]) / res["eq"].to_numpy()[t["i0"].to_numpy(int) - i0]
    big = lambda a: bool((np.abs(a[np.isfinite(a)]) > OVER).any())  # noqa: E731
    t["odd"] = [big(op[a:b + 1, j]) or big(cl[a:b, j]) for j, a, b in zip(t["j"], t["i0"], t["i1"])]
    t["fixed"] = [any(a - 250 <= x <= b for x in fixed.get(int(j), [])) for j, a, b in zip(t["j"], t["i0"], t["i1"])]
    t["buy_raw"] = [m.o[a, j] * m.fac[a, j] for j, a in zip(t["j"], t["i0"])]
    t["code"], t["d0"], t["d1"] = m.codes[t["j"].to_numpy(int)], [str(m.cal[a].date()) for a in t["i0"]], [str(m.cal[b].date()) for b in t["i1"]]
    return t


def unseen(d: dict, raw: dict[str, pd.DataFrame], name: str = "earn_surprise") -> np.ndarray:
    """name の値が、使い始めの晩（earn_age = 0）だけ見えなかったときの列（行ごと）。その日の順位も付け直す。
    何も隠さなければ表の列と同じになることを、毎回確かめる。"""
    a, age = raw[name].to_numpy("float64"), raw["earn_age"].to_numpy("float64")
    on = np.zeros(a.shape, bool)
    on[d["ii"], d["jj"]] = True
    rk = lambda x: pd.DataFrame(np.where(on, x, np.nan)).rank(axis=1, pct=True).to_numpy("float32")[d["ii"], d["jj"]]  # noqa: E731
    if not np.array_equal(rk(a), d["X"][:, d["names"].index(name)], equal_nan=True):
        raise RuntimeError(f"{name} の列を作り直せませんでした")
    return rk(np.where(age == 0, np.nan, a))


def one_set(cfg: dict, k: int, start: str = B.START, end: str | None = None, events: bool = True, drop=(), blind=()) -> dict:
    from unittest.mock import patch

    from autotrade import features as F
    raw, make = {}, F.event_features

    def keep(*a, **kw):                           # 表を作る途中の、順位に直す前の値を控える（表の中身は変えない）
        x = make(*a, **kw)
        raw.update({n: x[n].copy() for n in ("earn_age", *blind)})
        return x
    with patch.object(F, "event_features", keep if blind else make):
        d, m = S.build(cfg, horizons=(B.H,), end=end, events=events, fund=False)
    end = end or str(m.cal[-1].date())
    elig = S.elig_wide(d, m)
    ew = S.ew_monthly(m, elig, start, end)
    swap, used = {n: unseen(d, raw, n) for n in blind}, dict(cols=sum(c not in drop for c in d["names"]), drop=sorted(drop), blind=sorted(blind))
    for n, v in swap.items():
        log.info("使い始めの晩を隠した行 %s: %d / 値のある行 %d", n, int((np.isnan(v) & ~np.isnan(d["X"][:, d["names"].index(n)])).sum()), int((~np.isnan(d["X"][:, d["names"].index(n)])).sum()))
    sc = B.model_score(d, m, k, pd.Timestamp(start).year, pd.Timestamp(end).year, drop, swap)
    op, cl = moves(m)
    with np.errstate(invalid="ignore"):
        odd, stuck = (np.abs(op) > OVER) | (np.abs(cl) > OVER), np.abs(op) >= STUCK
    calm, free = elig & ~soon(odd), replace(m, can=m.can & ~stuck)
    late = np.vstack([np.full((1, sc.shape[1]), np.nan, sc.dtype), sc[:-1]])
    top = S.top_by_turnover(m, elig, 500)
    held = replace(RULE, reserve=True)
    forms = {AS_IS: (m, sc, elig, RULE), NO_ODD: (m, sc, calm, RULE), NO_STUCK: (free, sc, elig, RULE), BOTH: (free, sc, calm, RULE), HOLD: (m, sc, elig, held), REAL: (free, sc, calm, held),
             LATE: (m, late, elig, held), BIG: (m, np.where(top | ~elig, sc, np.nan), top, held), C30: (m, sc, elig, replace(held, capital=300_000)), C300: (m, sc, elig, replace(held, capital=3_000_000)),
             TEN: (m, sc, elig, replace(held, n=10, keep=60, depth=50))}
    col = {c: j for j, c in enumerate(m.codes)}
    fixed: dict[int, list[int]] = {}
    for c, _, t1, *_ in d["fixes"]:
        if c in col:
            fixed.setdefault(col[c], []).append(int(m.cal.searchsorted(pd.Timestamp(t1))))
    rows, trades, months = [], [], {HOLD: [], REAL: []}
    for name, (mk, s, e, r) in forms.items():
        for off in B.OFFS:
            res = S.simulate(mk, s, e, replace(r, offset=off), start, end)
            rows.append(dict(form=name, k=k, offset=off, **S.summary(res, ew, r.capital)))
            if name == AS_IS:
                trades.append(trade_rows(m, res, op, cl, fixed).assign(offset=off))
            if name in months:
                months[name].append(S._ser(S.monthly(res["eq"])))
        log.info("組%d %s: 税引後 %.1f%%", k, name, 100 * np.mean([x["after_tax"] for x in rows[-len(B.OFFS):]]))
    t = pd.concat(trades, ignore_index=True)
    share = lambda q: dict(n=int(len(q)), ret=float(q["ret"].mean()) if len(q) else 0.0, part=float(q["part"].sum() / len(B.OFFS)))  # noqa: E731
    out = dict(k=k, start=start, end=end, rows=rows, all=share(t), odd=share(t[t["odd"]]), fixed=share(t[t["fixed"]]),
               stuck_buy=int(sum(stuck[a, j] for j, a in zip(t["j"], t["i0"]))), stuck_sell=int(sum(stuck[b, j] for j, b in zip(t["j"], t["i1"]))),
               top=t.sort_values("part", ascending=False).head(60)[["code", "d0", "d1", "buy_raw", "ret", "part", "odd", "fixed"]].round(4).values.tolist(), months=[], by_month=months, ew=S._ser(ew), used=used)
    sp = next(v for n, v in S.indices(cfg, m.cal[(m.cal >= start) & (m.cal <= end)]).items() if n.startswith("S&P500")) if k == 0 else None
    for mon in range(1, 13):                      # §142 と同じ: 始める年の各月の最初の営業日から始める
        a = max(str(m.cal[m.cal >= f"{start[:4]}-{mon:02d}-01"][0].date()), start)
        if a in [x["start"] for x in out["months"]]:      # 年の途中から始めるとき（前向きの読み）に、同じ日を何度も数えない
            continue
        row = dict(month=mon, start=a, after_tax=S.summary(S.simulate(m, sc, elig, held, a, end), ew)["after_tax"])
        if sp is not None:
            row.update(nisa=S.cagr(sp.loc[a:]), taxed=B.taxed_once(sp.loc[a:]))
        out["months"].append(row)
    return out


def forward(sets: list[dict]) -> str:
    """凍結した形（JOURNAL §167「凍結」）の前向きの読み: 対象の等金額との差（税の前）。まるごと終わった月だけで、最初の12か月を足す
    （始めた月は途中からなので入れない。終わりの日は、月の最後の営業日にする）。読むのは HOLD。REAL は先の30営業日を見て「起こりえない動き」を除く形なので、
    本当の急落まで除くおそれがある。2つの差が大きいときに、株価の誤りを1件ずつ見るために並べる。"""
    ser = lambda q: pd.Series({k: v for k, v in q}, dtype=float)  # noqa: E731
    ew = ser(sets[0]["ew"])
    gap = {f: pd.DataFrame([(ser(x).iloc[1:] - ew).dropna().iloc[:12] for s in sets for x in s["by_month"][f]]) for f in (HOLD, REAL)}
    q, n = gap[HOLD], gap[HOLD].shape[1]
    if not n:
        return "→ 凍結した形の読み方: まるごと終わった月がまだない"
    x, y = (float(gap[f].sum(axis=1).mean()) for f in (HOLD, REAL))
    out = "12か月そろうまでは決めない" if n < 12 else "線より悪いので、手動の候補から外す" if x < LINE else "線より悪くない（これだけで S&P500 に勝つとは言わない）"
    return (f"→ 凍結した形の読み方: 等金額との差 {100 * x:+.1f}pt（{q.columns[0]}〜{q.columns[-1]} の{n}か月、{len(q)}口座の平均、税の前。線は12か月で {100 * LINE:.0f}pt）。{out}。"
            f"起こりえない動きを除くと {100 * y:+.1f}pt" + ("（1pt より離れているので、株価の誤りかどうかを1件ずつ見る）" if abs(x - y) > 0.01 else ""))


def table(sets: list[dict]) -> str:
    sets = sorted(sets, key=lambda s: s["k"])
    R = pd.DataFrame([r for s in sets for r in s["rows"]])
    used = sets[0].get("used")                    # 何を使って計算したかを、表に残す（設定が黙って効いていないと困る）
    if any(s.get("used") != used for s in sets):
        raise ValueError("組によって、使った特徴量が違います")
    what = f"特徴量 {used['cols']}本（抜いたもの: {'、'.join(used['drop']) or 'なし'}。使い始めの晩だけ隠したもの: {'、'.join(used['blind']) or 'なし'}）" if used else "使った特徴量の記録なし"
    L = [f"期間 {sets[0]['start']}〜{sets[0]['end']}、{B.MAIN}、種の組 {len(sets)} × ずらし {len(B.OFFS)}、{what}", "",
         "| 条件 | 年率（税の前） | 年率（特定口座・税引後） | そのままとの差 | 最大下落 平均・最悪 |", "|---|---|---|---|---|"]
    base = R[R["form"] == AS_IS]["after_tax"].mean()
    for name in ORDER:
        q = R[R["form"] == name]
        by = q.groupby("k")["after_tax"].mean()
        L.append(f"| {name} | {q['cagr'].mean():+.1%} | {q['after_tax'].mean():+.1%}（組ごと {by.min():+.1%}〜{by.max():+.1%}） | {100 * (q['after_tax'].mean() - base):+.1f}pt | {q['dd'].mean():.0%}・{q['dd'].min():.0%} |")
    f = lambda key: tuple(np.mean([s[key][z] for s in sets]) for z in ("n", "ret", "part"))  # noqa: E731
    a, o, x = f("all"), f("odd"), f("fixed")
    L += ["", f"1口座あたりの取引 {a[0] / len(B.OFFS):.0f}回（平均 {a[1]:+.2%}）。起こりえない動きのある取引 {o[0] / len(B.OFFS):.1f}回（平均 {o[1]:+.1%}、儲けの合計に占める割合 {o[2] / a[2]:.1%}）、"
          f"直しの入った株価（前250営業日）を使った取引 {x[0] / len(B.OFFS):.1f}回（平均 {x[1]:+.1%}、割合 {x[2] / a[2]:.1%}）。",
          f"張り付きの寄付での買い {np.mean([s['stuck_buy'] for s in sets]) / len(B.OFFS):.1f}回・売り {np.mean([s['stuck_sell'] for s in sets]) / len(B.OFFS):.1f}回（1口座あたり）。", "",
          "儲けの大きい取引（35口座で同じ取引をまとめた。儲け = 資産に対する割合）", "", "| 銘柄 | 買った日 | 売った日 | 買値（実際の株価） | 騰落 | 儲け | 口座の数 | 起こりえない動き | 直した株価 |", "|---|---|---|---|---|---|---|---|---|"]
    t = pd.DataFrame([r for s in sets for r in s["top"]], columns=["code", "d0", "d1", "buy", "ret", "part", "odd", "fixed"])
    g = t.groupby(["code", "d0", "d1"]).agg(buy=("buy", "first"), ret=("ret", "mean"), part=("part", "mean"), n=("part", "size"), odd=("odd", "max"), fixed=("fixed", "max")).reset_index()
    for r in g.assign(w=g["part"] * g["n"]).sort_values("w", ascending=False).head(20).itertuples():
        L.append(f"| {r.code} | {r.d0} | {r.d1} | {r.buy:,.0f}円 | {r.ret:+.0%} | {r.part:+.1%} | {r.n} | {'あり' if r.odd else '—'} | {'あり' if r.fixed else '—'} |")
    M = pd.DataFrame([dict(k=s["k"], **x) for s in sets for x in s["months"]])
    ref = M[M["k"] == M["k"].min()].set_index("month")
    M["win_nisa"], M["win_taxed"] = M["after_tax"] > M["month"].map(ref["nisa"]), M["after_tax"] > M["month"].map(ref["taxed"])
    L += ["", f"始める月ごと（{sets[0]['start'][:4]}年、ずらしなし、余力の押さえあり）", "", "| 始める日 | 短期の AI 税引後（7組の平均・範囲） | S&P500 特定口座 | S&P500 NISA | NISA に勝った組 |", "|---|---|---|---|---|"]
    for mon, q in M.groupby("month"):
        L.append(f"| {ref.at[mon, 'start']} | {q['after_tax'].mean():+.1%}（{q['after_tax'].min():+.1%}〜{q['after_tax'].max():+.1%}） | {ref.at[mon, 'taxed']:+.1%} | {ref.at[mon, 'nisa']:+.1%} | {int(q['win_nisa'].sum())}/{len(q)} |")
    fall = 100 * (R[R["form"] == BOTH]["after_tax"].mean() - base)
    late, real, taxed, nisa = R[R["form"] == LATE]["after_tax"].mean(), R[R["form"] == REAL]["after_tax"].mean(), float(ref.at[1, "taxed"]), float(ref.at[1, "nisa"])
    L += ["", f"NISA の S&P500 に勝ったのは {int(M['win_nisa'].sum())}/{len(M)}、特定口座の S&P500 に勝ったのは {int(M['win_taxed'].sum())}/{len(M)}。",
          f"→ 読み方1・2: 両方を直すと {fall:+.1f}pt。" + ("1.0pt 以上下がった" if fall <= -1.0 else "1.0pt 以上は下がらない"),
          f"→ 読み方（実際に注文できる形）: 税引後 {real:+.1%} 対 S&P500 の NISA {nisa:+.1%}・特定口座 {taxed:+.1%}。"
          + ("NISA の S&P500 も上回る" if real >= nisa else "特定口座の S&P500 は上回るが、NISA の S&P500 には届かない" if real >= taxed else "S株で回しても、特定口座の S&P500 に届かない"),
          *([forward(sets)] if sets[0]["start"] >= FROZEN else []),
          f"→ 読み方（1営業日遅れ）: {late:+.1%} 対 特定口座の S&P500 {taxed:+.1%}。" + ("決めた朝に必ず注文できる人だけの候補" if late < taxed else "1日遅れても、特定口座の S&P500 は下回らない")]
    return "\n".join(L)


def compare(a: dict, ma: S.Mkt, b: dict, mb: S.Mkt, days: int = 250) -> pd.DataFrame:
    """a（途中までのデータで作った表）と b（全期間のデータで作った表）を、a の最後の days 営業日で、同じ日・同じ銘柄どうし比べる。値はその日の順位（0〜1）。"""
    if a["names"] != b["names"] or not (ma.cal == mb.cal[:len(ma.cal)]).all():
        raise ValueError("特徴量の並びか、暦が違います")
    to = pd.Index(mb.codes).get_indexer(ma.codes)
    hi, lo = len(ma.cal), max(len(ma.cal) - days, 0)
    ka, kb = np.nonzero(a["ii"] >= lo)[0], np.nonzero((b["ii"] >= lo) & (b["ii"] < hi))[0]
    key = lambda i, j: i.astype("int64") * 100_000 + j  # noqa: E731
    A, C = pd.Series(ka, index=key(a["ii"][ka], to[a["jj"][ka]])), pd.Series(kb, index=key(b["ii"][kb], b["jj"][kb]))
    both = A.index.intersection(C.index)
    x, y = a["X"][A[both].to_numpy()], b["X"][C[both].to_numpy()]
    miss, d = np.isnan(x) != np.isnan(y), np.nan_to_num(np.abs(x - y))
    code = np.asarray(mb.codes)[both.to_numpy() % 100_000]
    t = pd.DataFrame({"feature": a["names"], "filled": 1 - np.isnan(y).mean(axis=0), "diff": (d > 1e-3).mean(axis=0), "miss": miss.mean(axis=0), "max": d.max(axis=0),
                      "codes": [len(set(code[(d[:, k] > 1e-3) | miss[:, k]])) for k in range(d.shape[1])]})
    t.attrs = dict(rows=len(both), only_a=len(A) - len(both), only_b=len(C) - len(both), first=str(ma.cal[lo].date()), last=str(ma.cal[-1].date()))
    return t


def peek(cfg: dict, cut: str, days: int = 250) -> str:
    """先の情報の点検の表と、特徴量ごとの、値のある割合（年ごと）。"""
    a, ma = S.build(cfg, horizons=(B.H,), end=cut, events=True, fund=False)
    b, mb = S.build(cfg, horizons=(B.H,), events=True, fund=False)
    t = compare(a, ma, b, mb, days)
    q = t.attrs
    L = [f"{cut} までのデータだけで作った表と、全期間のデータで作った表。{q['first']}〜{q['last']}、両方にある行 {q['rows']:,}（片方だけ {q['only_a']}・{q['only_b']}）", "",
         "| 特徴量 | 値のある割合 | 違う割合 | 欠けの食い違い | 最大の差 | 違う銘柄 |", "|---|---|---|---|---|---|"]
    L += [f"| {r.feature} | {r.filled:.1%} | {r.diff:.4%} | {r.miss:.4%} | {r.max:.4f} | {r.codes} |" for r in t.itertuples()]
    over = t[(t["diff"] > PEEK) | (t["miss"] > PEEK)]["feature"].tolist()
    L += ["", f"→ 読み方1: 違う割合か欠けの食い違いが {PEEK:.1%} を超えた特徴量: " + ("・".join(over) if over else "なし"), "", "値のある割合（年ごと、全期間の表）", ""]
    ev = [k for k, n in enumerate(b["names"]) if n.startswith(("earn_", "ev_"))]
    yr = mb.cal.year.to_numpy()[b["ii"]]
    c = pd.DataFrame({b["names"][k]: pd.Series(~np.isnan(b["X"][:, k])).groupby(yr).mean() for k in ev})
    L += ["| 年 | " + " | ".join(c.columns) + " |", "|---" * (len(ev) + 1) + "|"] + [f"| {y} | " + " | ".join(f"{v:.0%}" for v in row) + " |" for y, row in zip(c.index, c.to_numpy())]
    return "\n".join(L)


def lead(yahoo: pd.DataFrame, short: pd.DataFrame, cal: pd.DatetimeIndex, near: int = 10) -> pd.DataFrame:
    """Yahoo の決算の日付を、いちばん近い TDnet の決算短信（near 日以内）と合わせる。
    use = コードがその決算を使い始める営業日（Yahoo の日付の翌営業日の引け）、true = 本当に使える最初の営業日（発表が15時より前ならその日の引け、以降は翌営業日の引け）。
    early = true − use。1以上なら、発表の前に使っている。TDnet に無い決算は NaN。short: code・pubdate（決算短信だけ）。"""
    from kabuscout.events import known_dates
    y = yahoo[["code", "date", "surprise"]].copy()
    y["date"] = y["date"].astype("datetime64[ns]")
    y = y.sort_values("date").reset_index(drop=True)
    t = short[["code", "pubdate"]].copy()
    t["pubdate"] = t["pubdate"].astype("datetime64[ns]")
    t["day"] = t["pubdate"].dt.normalize()
    t = t.sort_values(["day", "pubdate"]).drop_duplicates(["code", "day"])          # 同じ日に何回か出ていれば、最初の時刻
    q = pd.merge_asof(y, t, left_on="date", right_on="day", by="code", direction="nearest", tolerance=pd.Timedelta(days=near))
    hit = q["day"].notna()
    q["gap"] = (q["date"] - q["day"]).dt.days
    q["use"] = cal.searchsorted(q["date"].to_numpy()) + 1
    q["true"] = np.nan
    q.loc[hit, "true"] = known_dates(q.loc[hit, "pubdate"], cal)
    q["early"] = q["true"] - q["use"]
    return q


def dates(cfg: dict) -> str:
    from kabuscout import earnings, tdnet
    from kabuscout.data import PriceStore
    proxy = cfg["universe"]["market_proxy"]
    cal = PriceStore(cfg["data"]["price_dir"]).load(codes=[proxy], fields=["close"])["close"][proxy].dropna().index
    td, y = tdnet.load(cfg), earnings.load(cfg)
    y = y[y["date"] <= cal[-1]]
    q = lead(y, td[td["events"].str.contains("earnings")], cal)
    q["year"], q["has"] = q["date"].dt.year, q["surprise"].notna()
    L = [f"Yahoo の決算 {len(q):,}件（予想との差があるもの {int(q['has'].sum()):,}件）、TDnet の決算短信 {int(td['events'].str.contains('earnings').sum()):,}件（{td['pubdate'].min().date()}〜）", "",
         "| 年 | Yahoo の決算 | TDnet と合う（10日以内） | 同じ日 | 発表の前に使っている | うち予想との差があるもの | 早すぎる日数の平均 |", "|---|---|---|---|---|---|---|"]
    for name, g in [*q[q["year"] >= 2010].groupby("year"), ("2010年〜", q[q["year"] >= 2010]), ("2019年〜", q[q["year"] >= 2019])]:
        h = g[g["day"].notna()]
        bad = h[h["early"] >= 1]
        s_ = h[h["has"]]
        L.append(f"| {name} | {len(g):,} | {len(h) / max(len(g), 1):.1%} | {(h['gap'] == 0).mean():.1%} | {len(bad):,}（{len(bad) / max(len(h), 1):.2%}） | {int((s_['early'] >= 1).sum()):,}（{(s_['early'] >= 1).mean():.2%}） | {bad['early'].mean():.1f} |")
    h = q[(q["year"] >= 2010) & q["day"].notna()]
    L += ["", "Yahoo の日付 − TDnet の日付（暦日、2010年〜）: " + "、".join(f"{int(k):+d}日 {v:.2%}" for k, v in h["gap"].value_counts(normalize=True).sort_index().items()),
          "早すぎる営業日数（1以上が漏れ）: " + "、".join(f"{int(k)}日 {v:,}件" for k, v in h["early"].value_counts().sort_index().items()),
          "決算短信の時刻: " + "、".join(f"{k}時 {v:.1%}" for k, v in h["pubdate"].dt.hour.value_counts(normalize=True).sort_index().items())]
    r = float((h["early"] >= 1).mean())
    L += ["", f"→ 読み方: 発表の前に使っている決算 {r:.2%}（線は {EARLY:.0%}）。" + ("線を超えた。日付を TDnet に合わせて測り直す" if r > EARLY else "線より少ない")]
    return "\n".join(L)


def main(argv=None) -> int:
    import argparse

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["seed", "table", "peek", "dates"])
    p.add_argument("--cut", default="2024-06-28")
    p.add_argument("--set", type=int, default=0, dest="k")
    p.add_argument("--out", default="out")
    p.add_argument("--start", default=B.START)
    p.add_argument("--end", default=None)
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    p.add_argument("--no-events", action="store_true")
    p.add_argument("--drop", nargs="*", default=[], help="使わない特徴量（確かめ7: earn_surprise）")
    p.add_argument("--blind", nargs="*", default=[], help="点を付けるとき、使い始めの晩（earn_age = 0）だけ見えなかったことにする特徴量（確かめ10: earn_surprise）")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "table":
        print("=====167BA=====\n" + table([json.loads(f.read_text()) for f in sorted(out.rglob("audit*.json"))]) + "\n=====167BA=====")
        return 0
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    if a.cmd == "dates":
        print("=====167DATES=====\n" + dates(cfg) + "\n=====167DATES=====")
        return 0
    if a.cmd == "peek":
        print("=====167PEEK=====\n" + peek(cfg, a.cut) + "\n=====167PEEK=====")
        return 0
    end = a.end or json.loads((cfg["data"]["db_path"].parent / "stop_seeds.json").read_text())["end"]
    (out / f"audit{a.k}.json").write_text(json.dumps(one_set(cfg, a.k, a.start, end, not a.no_events, a.drop, a.blind), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
