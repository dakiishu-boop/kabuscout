"""§171 の追加2: 海外の株で、版2 と「学ぶ答えだけを変えた形」（§169 の案A、front）を、1回だけくらべる（日本の株は使わない）。

何を試すか・合格の線は docs/JOURNAL.md の §171 の追加2 に、計算の前に書いた。データと版2 の点数は world_170.py が作ったもの（同じ手順・同じ種）。
株価や銘柄ごとの点数はリポジトリに置かない。使う種は組0（0〜2）だけ。6か国に満たなければ、数字を1つも出さずに止まる。

使い方: python research/world_ideas.py train --cc uk --dir D --job front:0 ／ read --cc uk --dir D --out O ／ judge --out O"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import short_168 as V  # noqa: E402
from research import slow_167 as S  # noqa: E402
from research import world_170 as W  # noqa: E402
from research import world_views as X  # noqa: E402

SEEDS = (0, 1, 2)                                            # 組0 だけ（後から組を増やして読み直さない）
LINE, SHARE, LEAST = 2.5, 5 / 7, 6                           # まとめの t・プラスの国の割合・国の数（6か国のときも、5か国以上でプラスが要る）
HALVES = {"2010〜18": ("2010-01", "2018-12"), "2019〜26": ("2019-01", "2026-12")}


def train(cc: str, d: Path, form: str, seed: int, until: str | None = None) -> None:
    """点数を作る。版2 と、特徴量・モデル・種・学び直す日は同じで、答えだけを変える（front = 1〜5営業日後の騰落の平均の残り）。"""
    f = d / f"{cc}_{form}_{seed}.npy"
    if f.exists() or W.past(until):
        return
    t0 = time.time()
    _, w, m, _, _ = W.load(cc, d)
    p = S.walk_forward(w, m, V.target(w, m, form), W.H, W.Y0, W.Y1, seed, V.B.EVERY)
    np.save(d / f"tmp_{cc}_{form}_{seed}.npy", p)
    (d / f"tmp_{cc}_{form}_{seed}.npy").rename(f)
    print(f"{datetime.now(ZoneInfo('Asia/Tokyo')):%H:%M:%S} {cc} {form} {seed}: {time.time() - t0:.0f}秒", flush=True)


def score(cc: str, d: Path, form: str) -> np.ndarray:
    return np.mean([np.load(d / f"{cc}_{form}_{s}.npy") for s in SEEDS], axis=0)


def pair(cc: str, d: Path, workers: int = 4) -> dict:
    """版2（a）と案（b）を、同じ口座・同じ日でくらべる。数字は書き出すだけで、印刷しない。"""
    c = W.CC[cc]
    _, w, m, _, _ = W.load(cc, d)
    V.SMALL = W.narrow(c)
    el = S.elig_wide(w, m)
    ew = S.ew_monthly(m, el, W.F0, W.F1)
    out = dict(cc=cc, name=c.name, month={}, sums={})
    for tag, form in (("a", "v2"), ("b", "front")):
        sc = S.to_wide(w, score(cc, d, form), m)
        e = V.edge_daily(w, m, sc, el, W.F0, W.F1)
        out["month"][f"{tag}_edge"] = W.ser(e.groupby(e.index.to_period("M")).mean())
        for name, r in zip(("25", "5"), W.rules("v2", c)):
            t = V.accounts(m, [sc], el, r, W.F0, W.F1, ew, workers=workers)
            mo = V.month_mean(t)
            mo.index = pd.PeriodIndex(mo.index, freq="M")
            out["month"][f"{tag}_acc{name}"] = W.ser(mo)
            out["sums"][f"{tag}_{name}"] = {k: round(float(t[k].mean()), 5) for k in ("after_tax", "dd", "turnover")}
    return out


def diff(r: dict, key: str) -> pd.Series:
    """案 − 版2 の月ごとの差（口座の差は、始める日のずらしがそろう前の、最初の月を外す）。"""
    x = (W.col(r, f"b_{key}") - W.col(r, f"a_{key}")).dropna()
    return x.iloc[1:] if key.startswith("acc") else x


def judge(rs: list[dict], key: str = "acc25") -> dict:
    """国の月ごとの差の単純な平均で読む（口座の差は1年あたり）。もう見た期間（米国の 2010〜18年）は、平均からも、プラスの国の数からも外す。"""
    k = 12 if key.startswith("acc") else 1
    q = W.pool(rs, lambda r: diff(r, key))
    h = {n: q[(q.index >= pd.Period(a, "M")) & (q.index <= pd.Period(b, "M"))] for n, (a, b) in HALVES.items()}
    each = {r["cc"]: k * float(X.unseen(r["cc"], diff(r, key)).mean()) for r in rs}
    pos, t, y = [c for c, v in each.items() if v > 0], float(S.nw_t(q, 2)), q.groupby(q.index.year).mean()
    ok = len(rs) >= LEAST and t >= LINE and len(pos) >= SHARE * len(rs) - 1e-9 and all(len(x) and x.mean() >= 0 for x in h.values())
    return dict(mean=k * float(q.mean()), t=t, t_year=float(y.mean() / y.std() * np.sqrt(len(y))), t_new=float(S.nw_t(h["2019〜26"], 2)), pos=pos, each=each, n=len(rs),
                halves={n: k * float(x.mean()) for n, x in h.items()}, ok=bool(ok))


def text(rs: list[dict]) -> str:
    if len(rs) < LEAST:
        raise SystemExit(f"{len(rs)}か国しかそろっていない（{LEAST}か国以上で1回だけ読む）。数字は出さない")
    p = lambda v, n=2: f"{100 * v:+.{n}f}%"  # noqa: E731
    js = {k: judge(rs, k) for k in ("acc25", "edge", "acc5")}
    L = [f"### 案A（front）と版2（{len(rs)}か国、種の組は1つ。米国は 2019年以降だけ）", "| 国 | 選ぶ力の差 | 25銘柄の口座の差（年） | 5銘柄の口座の差（年） | 5銘柄 税引後・全期間 版2 → 案 | 最大下落 | 回転（年） |", "|---|---|---|---|---|---|---|"]
    for r in rs:
        c, u, v = r["cc"], r["sums"]["a_5"], r["sums"]["b_5"]
        L.append(f"| {r['name']} | {p(js['edge']['each'][c])} | {100 * js['acc25']['each'][c]:+.1f}pt | {100 * js['acc5']['each'][c]:+.1f}pt | {p(u['after_tax'], 1)} → {p(v['after_tax'], 1)} | {u['dd']:.0%} → {v['dd']:.0%} | "
                 f"{u['turnover']:.0f} → {v['turnover']:.0f}倍 |")
    for key, n in (("acc25", "25銘柄の口座（合否）"), ("edge", "選ぶ力（参考）"), ("acc5", "5銘柄の口座（参考）")):
        j, z = js[key], "pt/年" if key != "edge" else "%"
        L.append(f"- {n}: 差 {100 * j['mean']:+.2f}{z}（t={j['t']:.2f}。参考: 年ごとの差の t={j['t_year']:.2f}、2019〜26年だけの t={j['t_new']:.2f}）、プラスの国 {len(j['pos'])}/{j['n']}、"
                 + "・".join(f"{a} {100 * b:+.2f}{z}" for a, b in j["halves"].items()) + (f" → **{'合格（版3 の候補）' if j['ok'] else '不採用'}**" if key == "acc25" else ""))
    turn = np.mean([r["sums"]["b_25"]["turnover"] - r["sums"]["a_25"]["turnover"] for r in rs])
    L.append(f"- 参考: 25銘柄の口座の回転の差は年 {turn:+.1f}倍。往復の費用が 0.2% 多ければ、差は約 {-0.2 * turn:+.1f}pt 変わる")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "read", "judge"])
    ap.add_argument("--cc")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--job", help="形:種（例 front:0）")
    ap.add_argument("--until")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.what == "train":
        form, seed = a.job.split(":")
        train(a.cc, a.dir, form, int(seed), a.until)
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "read":
        (a.out / f"{a.cc}.json").write_text(json.dumps(pair(a.cc, a.dir, a.workers), ensure_ascii=False))
        print(f"{a.cc}: 書いた（成績は、そろってから judge で1回だけ見る）")
        return 0
    done = a.out / "result.md"
    if not done.exists():                                    # 読むのは1回だけ。2回目からは、最初に読んだ結果をそのまま出す
        rs = {q["cc"]: q for q in (json.loads(f.read_text()) for f in a.out.glob("*.json"))}
        done.write_text(text([rs[c] for c in W.CC if c in rs]) + f"\n\n読んだ時刻: {datetime.now(ZoneInfo('Asia/Tokyo')):%Y-%m-%d %H:%M} JST\n")
    print(done.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
