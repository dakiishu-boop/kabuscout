"""§167 の続き B の確かめ（監査）: 短期の AI × S株の数字が、株価の誤りや買えない値段で膨らんでいないかを調べる。決まりと読み方は docs/JOURNAL.md §167 の続き B。

  python research/short_167_audit.py seed --set 0 --out out     # 種の組1つ（クラウドで約17分）
  python research/short_167_audit.py table --out out            # 7組をまとめて表にする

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


def one_set(cfg: dict, k: int, start: str = B.START, end: str | None = None, events: bool = True) -> dict:
    d, m = S.build(cfg, horizons=(B.H,), end=end, events=events, fund=False)
    end = end or str(m.cal[-1].date())
    elig = S.elig_wide(d, m)
    ew = S.ew_monthly(m, elig, start, end)
    sc = B.model_score(d, m, k, pd.Timestamp(start).year, pd.Timestamp(end).year)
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
    rows, trades = [], []
    for name, (mk, s, e, r) in forms.items():
        for off in B.OFFS:
            res = S.simulate(mk, s, e, replace(r, offset=off), start, end)
            rows.append(dict(form=name, k=k, offset=off, **S.summary(res, ew, r.capital)))
            if name == AS_IS:
                trades.append(trade_rows(m, res, op, cl, fixed).assign(offset=off))
        log.info("組%d %s: 税引後 %.1f%%", k, name, 100 * np.mean([x["after_tax"] for x in rows[-len(B.OFFS):]]))
    t = pd.concat(trades, ignore_index=True)
    share = lambda q: dict(n=int(len(q)), ret=float(q["ret"].mean()) if len(q) else 0.0, part=float(q["part"].sum() / len(B.OFFS)))  # noqa: E731
    out = dict(k=k, start=start, end=end, rows=rows, all=share(t), odd=share(t[t["odd"]]), fixed=share(t[t["fixed"]]),
               stuck_buy=int(sum(stuck[a, j] for j, a in zip(t["j"], t["i0"]))), stuck_sell=int(sum(stuck[b, j] for j, b in zip(t["j"], t["i1"]))),
               top=t.sort_values("part", ascending=False).head(60)[["code", "d0", "d1", "buy_raw", "ret", "part", "odd", "fixed"]].round(4).values.tolist(), months=[])
    sp = next(v for n, v in S.indices(cfg, m.cal[(m.cal >= start) & (m.cal <= end)]).items() if n.startswith("S&P500")) if k == 0 else None
    for mon in range(1, 13):                      # §142 と同じ: 始める年の各月の最初の営業日から始める
        a = max(str(m.cal[m.cal >= f"{start[:4]}-{mon:02d}-01"][0].date()), start)
        row = dict(month=mon, start=a, after_tax=S.summary(S.simulate(m, sc, elig, held, a, end), ew)["after_tax"])
        if sp is not None:
            row.update(nisa=S.cagr(sp.loc[a:]), taxed=B.taxed_once(sp.loc[a:]))
        out["months"].append(row)
    return out


def table(sets: list[dict]) -> str:
    sets = sorted(sets, key=lambda s: s["k"])
    R = pd.DataFrame([r for s in sets for r in s["rows"]])
    L = [f"期間 {sets[0]['start']}〜{sets[0]['end']}、{B.MAIN}、種の組 {len(sets)} × ずらし {len(B.OFFS)}", "",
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
          f"→ 読み方（1営業日遅れ）: {late:+.1%} 対 特定口座の S&P500 {taxed:+.1%}。" + ("決めた朝に必ず注文できる人だけの候補" if late < taxed else "1日遅れても、特定口座の S&P500 は下回らない")]
    return "\n".join(L)


def main(argv=None) -> int:
    import argparse

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["seed", "table"])
    p.add_argument("--set", type=int, default=0, dest="k")
    p.add_argument("--out", default="out")
    p.add_argument("--start", default=B.START)
    p.add_argument("--end", default=None)
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    p.add_argument("--no-events", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "table":
        print("=====167BA=====\n" + table([json.loads(f.read_text()) for f in sorted(out.rglob("audit*.json"))]) + "\n=====167BA=====")
        return 0
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    end = a.end or json.loads((cfg["data"]["db_path"].parent / "stop_seeds.json").read_text())["end"]
    (out / f"audit{a.k}.json").write_text(json.dumps(one_set(cfg, a.k, a.start, end, not a.no_events), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
