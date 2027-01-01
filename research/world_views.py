"""§171 の追加1: 参考の見方4つ（合否には使わない）。world_170.py が印刷する「国ごと・月ごとの値」だけから計算する。

使い方: python research/world_views.py --out O（国ごとの json の置き場）／ --log 実行のログ（「DATA 国 {…}」の行。値は1万倍）"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import slow_167 as S  # noqa: E402
from research import world_170 as W  # noqa: E402

OLD, NEW = "2019〜24", "2025〜26"


def two(rs: list[dict], key) -> dict:
    """国の平均の月ごとの値の、2025〜26年 − 2019〜24年（t は world_170.gap と同じ作り）。"""
    a, b = W.pool(rs, key, OLD), W.pool(rs, key, NEW)
    se = lambda x: x.mean() / S.nw_t(x, 2)  # noqa: E731
    return dict(old=float(a.mean()), new=float(b.mean()), t=float((b.mean() - a.mean()) / np.hypot(se(a), se(b))))


def unseen(cc: str, x: pd.Series) -> pd.Series:
    """国1つの月ごとの値から、もう見たことのある期間（米国の 2010〜18年）を外す。国の平均（W.pool）だけでなく、「プラスの国の数」もこれで数える。"""
    for c, q in W.SEEN:
        x = x.drop(W.cut(x, q).index) if c == cc else x
    return x


def second(rs: list[dict]) -> str:
    """読み2 の数え直し: 線は同じで、「プラスの国の数」からも、見たことのある期間と最初の月を外す（world_170.verdict は、国の平均からだけ外していた）。"""
    d = lambda r: W.col(r, "v2_acc25") - W.col(r, "base_acc25")  # noqa: E731
    t, pos = float(S.nw_t(W.pool(rs, d).iloc[1:], 2)), [r["name"] for r in rs if unseen(r["cc"], d(r).iloc[1:]).mean() > 0]
    ok = t >= 2 and len(pos) >= 0.75 * len(rs)
    return f"- 読み2 の数え直し（t={t:.2f}、プラスの国 {len(pos)}/{len(rs)}: {'・'.join(pos)}）→ **{'版2 の直しは、海外でも効く' if ok else '版2 の直しは、海外では効いたとは言えない'}**"


def added(r: dict) -> pd.Series:
    """版2 で足した分 = 版2 の選ぶ力 − 元の形の選ぶ力。"""
    return W.col(r, "v2_edge") - W.col(r, "base_edge")


def power(rs: list[dict]) -> pd.DataFrame:
    """参考2: 1か月あたりの、平均÷ばらつき（2019〜26年）。大きいほど、力が消えたことに早く気づける。"""
    q = lambda r, k: (lambda x: x.mean() / x.std())(pd.concat([W.cut(W.col(r, k), p) for p in (OLD, NEW)]))  # noqa: E731
    d = pd.DataFrame({r["cc"]: {"edge": q(r, "v2_edge"), "ic": q(r, "v2_ic")} for r in rs}).T
    d["ratio"] = d["ic"] / d["edge"]
    return d


def fresh(rs: list[dict]) -> dict:
    """参考3: 学び直した直後（1〜3月）と、年の終わり（10〜12月）の、版2 の選ぶ力の差。国の平均を年ごとに引き算して、年で t を出す。"""
    x = W.pool(rs, "v2_edge")
    y = x.groupby([x.index.year, (x.index.month - 1) // 3]).mean().unstack()
    d = (y[0] - y[3]).dropna()
    return dict(first=float(y[0].mean()), last=float(y[3].mean()), diff=float(d.mean()), t=float(d.mean() / d.std() * np.sqrt(len(d))), years=len(d))


def runs(rs: list[dict]) -> pd.DataFrame:
    """参考4: 月ごとの選ぶ力のばらつきと、前の月との相関（2010〜26年。水準の動きを抜くため、年の平均を引く）。"""
    out = {}
    for r in rs:
        x = W.col(r, "v2_edge")
        z = x - x.groupby(x.index.year).transform("mean")
        out[r["cc"]] = dict(sd=float(x.std()), auto=float(x.autocorr(1)), auto_in_year=float(z.autocorr(1)))
    return pd.DataFrame(out).T


def yearly(rs: list[dict]) -> pd.DataFrame:
    """国の平均の、年ごとの 元の形・版2・足した分（％）。"""
    d = pd.DataFrame({n: W.pool(rs, k) for n, k in (("元の形", "base_edge"), ("版2", "v2_edge"), ("足した分", added))})
    return 100 * d.groupby(d.index.year).mean()


def text(rs: list[dict]) -> str:
    p = lambda v: f"{100 * v:+.2f}%"  # noqa: E731
    L = [second(rs), "", "### 参考1: 弱くなったのは、元の選ぶ力か、足した分か（国の平均、2019〜24年 → 2025〜26年）"]
    for n, k in (("元の形", "base_edge"), ("版2", "v2_edge"), ("足した分", added)):
        g = two(rs, k)
        L.append(f"- {n}: {p(g['old'])} → {p(g['new'])}（差の t={g['t']:.1f}）")
    t = two(rs, added)["t"]
    L.append(f"  → {'足した分は、世界中で薄れた見込み' if t <= -1.5 else '日本だけ・たまたまの見込みが残る'}")
    y = yearly(rs)
    L += ["", "| 年 | " + " | ".join(str(k) for k in y.index) + " |", "|---|" + "---|" * len(y)] + [f"| {c} | " + " | ".join(f"{v:+.2f}" for v in y[c]) + " |" for c in y]
    d = power(rs)
    L += ["", "### 参考2: 見張りの物差し（1か月あたりの 平均÷ばらつき、2019〜26年）",
          "- " + "、".join(f"{W.CC[c].name} 上位25 {d.loc[c, 'edge']:.2f}・順位の相関 {d.loc[c, 'ic']:.2f}" for c in d.index),
          f"- 真ん中: 上位25 {d['edge'].median():.2f}、順位の相関 {d['ic'].median():.2f}（{d['ic'].median() / d['edge'].median():.1f}倍）→ {'見張りの参考の列に足す' if d['ic'].median() >= 1.3 * d['edge'].median() else '足さない'}"]
    f = fresh(rs)
    L += ["", f"### 参考3: 学び直した直後（1〜3月）{p(f['first'])}、年の終わり（10〜12月）{p(f['last'])}、差 {p(f['diff'])}（t={f['t']:.1f}、{f['years']}年）→ {'学び直しを年4回にする案を、試す順番の表に入れる' if f['t'] >= 2 else '入れない'}"]
    a = runs(rs)
    L += ["", "### 参考4: 良い月・悪い月は続くか（前の月との相関。かっこは、年の平均を引いた後）",
          "- " + "、".join(f"{W.CC[c].name} ばらつき {100 * a.loc[c, 'sd']:.2f}%・相関 {a.loc[c, 'auto']:+.2f}（{a.loc[c, 'auto_in_year']:+.2f}）" for c in a.index),
          f"- 真ん中の相関 {a['auto'].median():+.2f} → {'線の見分ける力の計算をやり直す' if a['auto'].median() > 0.2 else '毎月ばらばらと見てよい'}"]
    return "\n".join(L)


def from_log(log: str) -> list[dict]:
    """実行のログの「DATA 国 {列: {月: 値×1e4}}」を読む。"""
    out = []
    for m in re.finditer(r"DATA (\w+) (\{.*\})", log):
        q = json.loads(m[2])
        out.append(dict(cc=m[1], name=W.CC[m[1]].name, month={k: {t: v / 1e4 for t, v in x.items()} for k, x in q.items()}))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--log", type=Path)
    a = ap.parse_args(argv)
    rs = from_log(a.log.read_text()) if a.log else [json.loads(f.read_text()) for f in sorted(a.out.glob("*.json"))]
    print(text(rs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
