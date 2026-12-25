"""§172 の読みの道具: 版2 の「順位の相関」の見張りと、版3 の候補との差（参考だけ）。

  python research/watch_172.py set --set 0 --start 2012-01-04 --end 2018-12-31 --out out     # 基準（設計の期間。版2 だけ）
  python research/watch_172.py set --set 0 --start 2026-12-25 --end 2027-06-30 --out out     # 前向き（版2 と版3 の候補）
  python research/watch_172.py table --out out                                               # 基準と前向きをまとめて読む

前向きを読むのは、2027年6月末と12月末の後だけ（JOURNAL §172）。日本の 2019年〜2026-12-24 は、どの形でも計算しない（道具が止める）。
"""
from __future__ import annotations

import json
import logging
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import fast_book as F  # noqa: E402
from research import short_168 as V  # noqa: E402
from research import slow_167 as S  # noqa: E402

log = logging.getLogger("watch_172")
FREEZE = pd.Timestamp("2026-12-25")               # 版3 の候補を固定した日。版2 の最初の寄付もこの日
FIRST = pd.Period("2027-01", "M")                 # 読む月の始まり（2026年12月は4日しか無いので入れない）
LINES = {6: 0.25, 12: 0.50}                       # 6か月の平均が基準の25%以下／12か月の平均が基準の50%以下 → 力が消えた疑い
LEVELS = (1, 0.8, 0.45, 0)                        # 今の水準（基準を1とする）。0.8 = 海外の 2019〜26年くらい、0.45 = 日本の選ぶ力の直近2年の落ち方、0 = 力が消えた
LEAST = 125                                       # 相関を出す、その晩の銘柄の数の下限（world_170 と同じ）


def sides(start: str, end: str) -> dict[str, V.Form]:
    """その期間に計算してよい形。"""
    if pd.Timestamp(end) <= pd.Timestamp(V.DESIGN_END):
        return {"版2": V.V2}
    if pd.Timestamp(start) >= FREEZE:
        return {"版2": V.V2, "版3 の候補": F.V3}
    raise SystemExit("日本の 2019年〜2026-12-24 は計算しない（JOURNAL §172）")


def rank_ic(d: dict, m: S.Mkt, sc: np.ndarray, elig: np.ndarray, start: str, end: str) -> pd.Series:
    """その晩の点数の順位と、翌朝の寄付から5営業日後の寄付までの騰落の順位の相関（対象の全銘柄）。world_170.rank_ic と同じ決め方。"""
    a, b = int(m.cal.searchsorted(pd.Timestamp(start))), int(m.cal.searchsorted(pd.Timestamp(end), side="right"))
    r = pd.DataFrame(np.where(elig, S.to_wide(d, d[f"r{V.H}"], m), np.nan)[a:b])
    s = pd.DataFrame(np.where(elig, sc, np.nan)[a:b]).where(r.notna())
    r, s = r.where(s.notna()).rank(axis=1), s.rank(axis=1)
    return pd.Series(r.corrwith(s, axis=1).to_numpy(), index=m.cal[a:b]).where(r.notna().sum(axis=1).to_numpy() > LEAST)


def one_set(cfg: dict, k: int, start: str, end: str, workers: int = 4) -> dict:
    use = sides(start, end)
    d, m = S.build(cfg, horizons=(V.H,), end=end, events=True, fund=False)
    if len(use) == 1 and m.cal[-1] > pd.Timestamp(V.DESIGN_END):
        raise RuntimeError("設計の期間の計算に、2019年以降の株価が入っています")
    q, cols = V.widen(d, m), [c for c in d["names"] if c not in V.DROP]
    el = S.elig_wide(q, m)
    out = dict(k=k, start=start, end=end, last=str(m.cal[-1].date()), cols=len(cols), forms={n: repr(f) for n, f in use.items()}, day={}, month={})
    ew = S.ew_monthly(m, el, start, end) if len(use) > 1 else None
    for name, f in use.items():
        sc = V.form_scores(q, m, f, [k], pd.Timestamp(start).year, pd.Timestamp(end).year, cols)[0]
        out["day"][name] = {key: S._ser(x.dropna()) for key, x in (("ic", rank_ic(q, m, sc, el, start, end)), ("edge", V.edge_daily(q, m, sc, el, start, end)))}
        if ew is not None:                                                    # 口座は前向きだけ（参考）
            t = V.accounts(m, [sc], el, f.wide, start, end, ew, workers)
            out["month"][name] = dict(wide=S._ser(V.month_mean(t)), orders=float(t["orders"].mean()))
        log.info("組%d %s", k, name)
    return out


def _day(q) -> pd.Series:
    return pd.Series([v for _, v in q], index=pd.DatetimeIndex([str(t)[:10] for t, _ in q]), dtype=float)


def monthly(parts: list[dict], name: str, key: str) -> pd.Series:
    """組ごとの日の値の平均 → 月の平均。"""
    x = pd.concat([_day(p["day"][name][key]) for p in parts], axis=1).mean(axis=1)
    return x.groupby(x.index.to_period("M")).mean()


def chance(ratio: float, n: int, share: float, level: float) -> float:
    """基準の月ごとの 平均÷ばらつき が ratio で、今の水準が基準の level 倍のとき、n か月の平均が「基準 × share」以下になる確率（ばらつきは基準と同じと置く）。"""
    return 0.5 * (1 + erf((share - level) * ratio * sqrt(n) / sqrt(2)))


def table(parts: list[dict]) -> str:
    base, ahead = ([p for p in parts if (pd.Timestamp(p["end"]) <= pd.Timestamp(V.DESIGN_END)) is w] for w in (True, False))
    for g in (base, ahead):
        if len({(p["start"], p["end"], p["last"], p["cols"], json.dumps(p["forms"], sort_keys=True)) for p in g}) > 1 or len({p["k"] for p in g}) != len(g):
            raise ValueError("組によって、期間か形が違うか、同じ組が2つあります")
    if not base:
        raise SystemExit("基準（設計の期間）の計算がありません")
    b = monthly(base, "版2", "ic")
    r = float(b.mean() / b.std())
    L = [f"### 基準（版2、{base[0]['start']}〜{base[0]['end']}、{len(base)}組、{len(b)}か月）",
         f"順位の相関の平均 {b.mean():+.4f}、月ごとのばらつき {b.std():.4f}、平均÷ばらつき {r:.2f}、前の月との相関 {b.autocorr():+.2f}、プラスの月 {(b > 0).mean():.0%}", "",
         "| 線（参考） | 値 | " + " | ".join(f"今の水準が基準の{x}倍なら当たる" for x in LEVELS) + " |", "|---|---|" + "---|" * len(LEVELS)]
    for n, share in LINES.items():
        L.append(f"| {n}か月の平均が基準の{share:.0%}以下 | {share * b.mean():+.4f} | " + " | ".join(f"{chance(r, n, share, x):.0%}" for x in LEVELS) + " |")
    if not ahead:
        return "\n".join(L)
    v = monthly(ahead, "版2", "ic")
    v = v[v.index >= FIRST]
    n = 12 if len(v) >= 12 else 6
    L += ["", f"### 前向き（{ahead[0]['start']}〜{ahead[0]['end']}、{len(ahead)}組）", "月ごとの順位の相関: " + "、".join(f"{t} {x:+.3f}" for t, x in v.items())]
    if len(v) < 6:
        return "\n".join(L + [f"→ まだ {len(v)}か月。6か月に満たないので読まない。"])
    now, line = float(v.iloc[:n].mean()), LINES[n] * float(b.mean())
    L.append(f"→ {n}か月の平均 {now:+.4f}、線 {line:+.4f} → **{'力が消えたか、大きく弱った疑い（参考。やめる線ではない）' if now <= line else '線には当たらない'}**（選ぶ力の12か月平均の線は、§168 のとおり別に読む）")
    e = monthly(ahead, "版3 の候補", "edge") - monthly(ahead, "版2", "edge")
    w = [pd.concat([pd.Series({k[:7]: x for k, x in p["month"][q]["wide"]}) for p in ahead], axis=1).mean(axis=1) for q in ("版2", "版3 の候補")]
    o = [np.mean([p["month"][q]["orders"] for p in ahead]) for q in ("版2", "版3 の候補")]
    return "\n".join(L + ["", f"参考（どちらを使うかは、これで決めない）: 版3 の候補 − 版2 = 選ぶ力 {e.mean():+.3%}、25銘柄の口座 月 {(w[1] - w[0]).mean():+.2%}、1週間の注文 {o[0]:.1f} → {o[1]:.1f}件"])


def main(argv=None) -> int:
    import argparse

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["set", "table"])
    p.add_argument("--set", type=int, default=0, dest="k")
    p.add_argument("--start", default="2012-01-04")
    p.add_argument("--end", default=V.DESIGN_END)
    p.add_argument("--out", default="out")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "table":
        print("=====172=====\n" + table([json.loads(f.read_text()) for f in sorted(out.rglob("watch_*.json"))]) + "\n=====172=====")
        return 0
    (out / f"watch_{a.start}_{a.k}.json").write_text(json.dumps(one_set(load_config(), a.k, a.start, a.end), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
