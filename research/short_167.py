"""§167 の続き: 短期の AI（autotrade の本番のモデルの形）を、S株（1株単位・手数料0・売った次の朝に買う）で手動で回したときの成績を測る。

  python research/short_167.py seed --set 0 --out out     # 種の組1つ（クラウドで約15分）
  python research/short_167.py table --out out            # 7組をまとめて表にする

新しい仕組みを選ぶ試しではなく、決まっている形の測り直し（決まりと読み方は docs/JOURNAL.md §167 の続き）。
モデルは autotrade の本番と同じ: 株価30本＋決算・適時開示9本、5営業日先の順位、学習日は3日おき、間引き方 0・1・2 の3つの平均、1年ずつ学び直し。
口座は slow_167 の simulate（autotrade.sim.run と同じ計算。tests/test_slow_167.py で一致を確かめてある）。弱い相場で4銘柄に減らす決まりは入れない。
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

from research import slow_167 as S  # noqa: E402

log = logging.getLogger("short_167")
H, EVERY, SETS, OFFS = 5, 3, tuple(range(7)), (0, 1, 2, 3, 4)
START = S.JUDGE_START
BASE = S.Rule(n=5, every=5, keep=30, depth=25, lot=1, buy="next_open")       # autotrade/config.yaml の 5銘柄・5営業日・30位・25位
MAIN = "S株・往復0.1%"
FORMS = {
    "S株・往復0%": replace(BASE, cost=0.0),
    MAIN: replace(BASE, cost=0.001),
    "S株・往復0.2%": replace(BASE, cost=0.002),
    "参考: S株・10銘柄・往復0.1%": replace(BASE, n=10, keep=60, depth=50, cost=0.001),
    "参考: 今の autotrade の形（100株単位・売りと同じ寄付で買う・往復0.2%）": replace(BASE, lot=100, buy="same_open", cost=0.002, even_cash=False),
}


def model_score(d: dict, m: S.Mkt, k: int, y0: int, y1: int, drop=(), swap: dict | None = None) -> np.ndarray:
    """種の組 k の点数（T×N）: 学習日の間引き方が違う3つのモデルの出力の平均（autotrade.live.train・model.predict と同じ）。drop: 使わない特徴量。
    swap: 点を付けるときだけ差し替える列（名前 → 行ごとの値）。学習は元の値のまま（本番の「学習は直った後の値、晩は直る前の値」と同じ食い違い）。"""
    if set(drop) - set(d.get("names", [])):
        raise ValueError(f"表に無い特徴量は抜けません: {sorted(set(drop) - set(d.get('names', [])))}")
    kw = dict(cols=[c for c in d["names"] if c not in drop]) if drop else {}
    if not swap:
        return S.to_wide(d, np.mean([S.walk_forward(d, m, f"y{H}", H, y0, y1, 3 * k + q, EVERY, **kw) for q in range(3)], axis=0), m)
    out, year = np.full(len(d["ii"]), np.nan, "float32"), m.cal.year.to_numpy()[d["ii"]]
    for yr in range(y0, y1 + 1):                  # その年の行（点を付ける側）だけ差し替える。その年の学習に使う行は、前の年までなので元の値のまま
        te = year == yr
        at = {d["names"].index(n): v for n, v in swap.items()}
        old = {j: d["X"][te, j].copy() for j in at}
        try:
            for j, v in at.items():
                d["X"][te, j] = v[te]
            out[te] = np.mean([S.walk_forward(d, m, f"y{H}", H, yr, yr, 3 * k + q, EVERY, **kw)[te] for q in range(3)], axis=0)
        finally:
            for j, v in old.items():
                d["X"][te, j] = v
    return S.to_wide(d, out, m)


def one_set(cfg: dict, k: int, start: str = START, end: str | None = None, events: bool = True) -> dict:
    d, m = S.build(cfg, horizons=(H,), end=end, events=events, fund=False)
    end = end or str(m.cal[-1].date())
    elig, ew = S.elig_wide(d, m), None
    ew = S.ew_monthly(m, elig, start, end)
    sc = model_score(d, m, k, pd.Timestamp(start).year, pd.Timestamp(end).year)
    rows = []
    for name, r in FORMS.items():
        for off in OFFS:
            res = S.simulate(m, sc, elig, replace(r, offset=off), start, end)
            tr = res["trades"]
            rows.append(dict(form=name, k=k, offset=off, **S.summary(res, ew, r.capital), month=S._ser(S.monthly(res["eq"])),
                             per_reb=float(np.mean(res["sells_per_reb"])), r_mean=float((tr["x"] / tr["e"] - 1).mean()), r_sd=float((tr["x"] / tr["e"] - 1).std())))
        log.info("組%d %s: 年率 %.1f%%", k, name, 100 * np.mean([x["cagr"] for x in rows[-len(OFFS):]]))
    out = dict(k=k, start=start, end=end, rows=rows, ew=S._ser(ew), names=d["names"])
    if k == 0:
        cal = m.cal[(m.cal >= start) & (m.cal <= end)]
        ix = S.indices(cfg, cal)
        out["index"] = {n: dict(cagr=S.cagr(v), taxed=taxed_once(v), dd=float((v / v.cummax() - 1).min()), month=S._ser(S.monthly(v))) for n, v in ix.items()}
    return out


def taxed_once(v: pd.Series, rate: float = S.TAX) -> float:
    """指数を特定口座で持ち続けて、最後の日に売って税を1回払ったときの年率（§121・§142 と同じ式）。"""
    g = float(v.iloc[-1] / v.iloc[0])
    y = max((v.index[-1] - v.index[0]).days, 1) / 365.25
    return (1 + max(g - 1, 0) * (1 - rate) + min(g - 1, 0)) ** (1 / y) - 1


def table(sets: list[dict]) -> str:
    ix = next(s["index"] for s in sets if "index" in s)
    R = [r for s in sets for r in s["rows"]]
    sp, tp = (next(v for k, v in ix.items() if k.startswith(p)) for p in ("S&P500", "TOPIX"))
    ew = pd.Series(dict(sets[0]["ew"]))
    L = [f"期間 {sets[0]['start']}〜{sets[0]['end']}、口座は種の組 {len(sets)} × 始める日のずらし {len(OFFS)} の平均、元手100万円、特徴量 {len(sets[0]['names'])}本", "",
         "| 比べるもの | 年率（税の前） | 年率（特定口座・税引後） | 最大下落 平均・最悪 | 等金額との差（t） | 1年の買い付け | 1回の入れ替えの売り |", "|---|---|---|---|---|---|---|",
         f"| S&P500（円建て・配当込み） | {sp['cagr']:+.1%}（NISA ならこのまま） | {sp['taxed']:+.1%} | {sp['dd']:.0%} | — | — | — |",
         f"| TOPIX（1306、配当込み） | {tp['cagr']:+.1%} | {tp['taxed']:+.1%} | {tp['dd']:.0%} | — | — | — |"]
    out = {}
    for name in FORMS:
        q = [r for r in R if r["form"] == name]
        mo = pd.concat([pd.Series(dict(r["month"])) for r in q], axis=1).mean(axis=1)
        ex = (mo - ew.reindex(mo.index)).dropna().iloc[1:]
        f = lambda k: float(np.mean([r[k] for r in q]))  # noqa: E731
        ks = [np.mean([r["after_tax"] for r in q if r["k"] == s["k"]]) for s in sets]
        out[name] = dict(cagr=f("cagr"), tax=f("after_tax"), dd=min(r["dd"] for r in q), t=S.nw_t(ex), sets=[round(float(x), 4) for x in ks], month={a: round(float(b), 5) for a, b in mo.items()})
        L.append(f"| {'**' + name + '**' if name == MAIN else name} | {f('cagr'):+.1%} | {f('after_tax'):+.1%}（組ごと {min(ks):+.1%}〜{max(ks):+.1%}） | {f('dd'):.0%}・{min(r['dd'] for r in q):.0%} | "
                 f"{ex.mean() * 12:+.1%}（{S.nw_t(ex):+.1f}） | {f('turnover'):.0f}倍 | {f('per_reb'):.1f}件 |")
    a, b, c = out[MAIN]["tax"], sp["taxed"], sp["cagr"]
    L += ["", f"**{MAIN}・税引後 {a:+.1%}** と、S&P500 の特定口座 {b:+.1%}・NISA {c:+.1%}",
          "→ 読み方: " + ("NISA の S&P500 も上回る" if a >= c else "特定口座の S&P500 は上回るが、NISA の S&P500 には届かない" if a >= b else "S株で回しても、特定口座の S&P500 に届かない")]
    return "\n".join(L) + "\n" + "SHORTSERIES " + json.dumps({**{k: {"cagr": round(v["cagr"], 4), "tax": round(v["tax"], 4), "sets": v["sets"], "month": v["month"]} for k, v in out.items()},
                                                             "等金額": {k: round(v, 5) for k, v in ew.items()}, "S&P500": {k: round(v, 5) for k, v in sp["month"]}}, ensure_ascii=False)


def main(argv=None) -> int:
    import argparse

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["seed", "table"])
    p.add_argument("--set", type=int, default=0, dest="k")
    p.add_argument("--out", default="out")
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=None, help="既定は本番の stop_seeds.json の最後の日（§167 の判定と同じ期間）")
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    p.add_argument("--no-events", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "table":
        txt = table([json.loads(f.read_text()) for f in sorted(out.rglob("short*.json"))])
        (out / "short.md").write_text(txt, encoding="utf-8")
        print("=====167B=====\n" + txt + "\n=====167B=====")
        return 0
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    end = a.end or json.loads((cfg["data"]["db_path"].parent / "stop_seeds.json").read_text())["end"]
    r = one_set(cfg, a.k, a.start, end, not a.no_events)
    (out / f"short{a.k}.json").write_text(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
