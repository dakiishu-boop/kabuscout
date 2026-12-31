"""§178: フクロウの「比べる相手」。決算の反応だけで買う、AI を使わない決まり（JOURNAL §178。2026-12-31 に固定。変えない）。

  python research/simple_178.py check --end 2027-01-29                        # 候補の数だけ（成績は出さない。いつでも動かしてよい）
  python research/simple_178.py read --book book --end 2027-12-30             # 読む日だけ。2027-06-30 より前の株価では止まる

決まり: 決算短信の発表の前の日の引け → 次の日の引けの騰落から、同じ間の日経平均の騰落を引いた値が +5% 以上なら、次の寄付で買い、20営業日後の寄付で売る。
多すぎる晩は大きい順。対象・除外・口座の計算・コストの上乗せは、フクロウと同じものを使う。日本の 2026年までの成績は計算しない（道具が止める）。
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import fast_book as F  # noqa: E402
from research import short_168 as V  # noqa: E402
from research import slow_167 as S  # noqa: E402

log = logging.getLogger("simple_178")
REACT, HOLD = 0.05, 20                             # 反応の下限、持つ営業日
MAIN, COSTS = 0.002, (0.001, 0.002, 0.003)         # 往復のコスト。判定は 0.2%。どれにも、売買代金1億円未満は +0.2%（フクロウと同じ）
BEGIN = pd.Timestamp("2027-01-04")                 # 物差し1で数える、最初の晩
ACCOUNT, MONTH = "2026-12-24", pd.Period("2027-02", "M")   # 物差し2の口座を始める晩（フクロウの最初の一覧）と、数える最初の月（それまでは枠を埋める間）
READS = [pd.Timestamp(x) for x in ("2027-06-30", "2027-12-30", "2028-12-29")]      # 読む区切り。1つ目は参考、2つ目・3つ目が判定。いつ動かしても、一番新しい区切りまでで計算する
FIRST_READ = READS[0]
LINE1, LINE2 = 2.0, 2.5                            # 物差し1・物差し2 の t の線
EVER = 10 ** 9


def signals(react: np.ndarray, el: np.ndarray, skip: np.ndarray) -> np.ndarray:
    """react: 反応が分かった晩にだけ値がある表。→ その晩に買ってよい候補。"""
    return el & ~skip & (np.nan_to_num(react, nan=-9.0) >= REACT)


def scores(react: np.ndarray, q: np.ndarray) -> np.ndarray:
    """買った銘柄を20営業日持たせるための点数: 候補になった晩から20晩だけ値がある（21晩目に売りを出し、買った寄付から20営業日後の寄付で売れる）。
    持っている間にもう一度候補になったら、そこから数え直す。"""
    sc = np.full(react.shape, np.nan)
    for i, j in zip(*np.nonzero(q)):
        sc[i:i + HOLD, j] = react[i, j]
    none = np.nonzero(~q.any(axis=0))[0]
    if not len(none):
        raise RuntimeError("候補にならない銘柄が1つもありません")
    sc[~np.isfinite(sc).any(axis=1), none[0]] = -1.0               # 点数が1つも無い晩は、口座が売りも出さない。買われない銘柄に印を置いて、期限どおりに売らせる
    return sc


def rules(cost: float, wide: bool, capital: float | None = None) -> tuple[V.Rule, V.Rule]:
    """(フクロウ, 決まり) の口座。違うのは、持ち続ける順位と、見る深さだけ。"""
    r = replace(V.V2.wide if wide else V.V2.five, cost=cost)
    r = replace(r, capital=capital) if capital else r
    return r, replace(r, keep=EVER, depth=EVER)


def power(m: S.Mkt, react: np.ndarray, el: np.ndarray, q: np.ndarray, cost: float, begin=BEGIN) -> pd.DataFrame:
    """物差し1: 候補の全部（枠の数に関係なく）の、次の寄付から20営業日後の寄付までの配当込みの騰落 − 同じ晩の対象の平均 − コスト。1行 = 1候補。"""
    fr = lambda x: pd.DataFrame(x, m.cal, m.codes)  # noqa: E731
    # 売る日に値段が無い銘柄は、次に付いた寄付、上場廃止ならば最後の終値で売ったものとする（落とすと、残った会社だけの成績になる）
    o = fr(np.where(m.can, m.o, np.nan)).bfill().fillna(fr(m.c))
    f = S.forward_total_return(o, fr(np.where(m.seen, m.c, np.nan)), fr(m.div), HOLD).to_numpy("float64")
    buy = np.vstack([m.can[1:], np.zeros((1, m.can.shape[1]), bool)])              # 次の寄付で値段が付かなければ、買えなかったものとする（口座と同じ）
    i, j = np.nonzero(q & buy & np.isfinite(f) & (np.asarray(m.cal) >= np.datetime64(begin))[:, None])
    base = {k: np.nanmean(f[k][el[k]]) for k in np.unique(i)}
    x = f[i, j] - np.array([base[k] for k in i]) - cost - np.where(m.turn20[i, j] >= V.SMALL, 0.0, V.V2.five.small)
    return pd.DataFrame(dict(day=m.cal[i], code=m.codes[j], x=x))


def by_month(p: pd.DataFrame) -> tuple[float, float, int, int]:
    """1候補の平均と t。同じ月の候補は一緒に動くので、月をひとかたまりとして誤差を出す。返す: 平均、t、候補の数、月の数。"""
    if p.empty:
        return np.nan, np.nan, 0, 0
    mean = p["x"].mean()
    g = (p["x"] - mean).groupby(p["day"].dt.to_period("M")).sum()
    k = len(g)
    se = sqrt((g ** 2).sum() * k / (k - 1)) / len(p) if k > 1 else np.nan
    return float(mean), float(mean / se) if se else np.nan, len(p), k


def over(res: dict, ew: pd.Series) -> pd.Series:
    """口座の月の騰落 − 株を持っていた割合 × 対象の等金額の月の騰落。決まりの口座は枠が空きやすいので、そのまま引き算すると、相場が上がったか下がったかで勝ち負けが決まってしまう。"""
    mo, inv = S.monthly(res["eq"]), res["inv"].groupby(res["inv"].index.to_period("M")).mean()
    return mo - inv * ew.reindex(mo.index)


def t_of(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1) * sqrt(len(x))) if len(x) > 1 else np.nan


def look(last: pd.Timestamp) -> int:
    """何回目の判定か: 0 = 参考だけ、1 = 2027年12月末の後、2 = 2028年12月末の後。"""
    return sum(last >= x for x in READS) - 1


def cut(m: S.Mkt, last: pd.Timestamp, *tables) -> tuple:
    """last までの表にする（読む日が何日か遅れても、同じ数字になるように）。"""
    k = int(m.cal.searchsorted(last, side="right"))
    part = {f: getattr(m, f)[:k] for f in ("cal", "o", "c", "seen", "fac", "div", "can", "turn20")}
    return (replace(m, **part), *(x[:k] for x in tables))


def verdict1(mean: float, t: float, n: int) -> str:
    if n == 0:
        return "参考（まだ判定しない）"
    if mean > 0 and t >= LINE1:
        return "決まりの力は、いまもある"
    return "決まりの力は、確かめられなかった → 比べる相手から外す" if n >= 2 or mean <= 0 else "まだ分からない（次の年末まで続ける）"


def verdict2(d: dict[float, pd.Series], n: int) -> str:
    """d: コスト → 月ごとの、上乗せの差（フクロウ − 決まり）。3つのコストで向きがそろわなければ、見分けられないと読む。"""
    if n == 0:
        return "参考（まだ判定しない）"
    t, sign = t_of(d[MAIN]), {np.sign(x.mean()) for x in d.values()}
    if len(sign) == 1 and abs(t) >= LINE2:
        return "フクロウの方が上" if t > 0 else "決まりの方が上 → AI の手間が要るかを、ユーザーと相談する"
    return "見分けられない（どちらも変えない）"


def tables(cfg: dict, lists: dict, end: str | None):
    """フクロウと同じ対象・除外と、反応の表。"""
    from kabuscout import earnings, events, tdnet
    d, m = S.build(cfg, horizons=(V.H,), start="2024-06-01", end=end, events=False, fund=False)
    el, mkt = S.elig_wide(V.widen(d, m), m), S.load_prices(cfg, "2024-06-01", end)[1]
    close = pd.DataFrame(np.where(m.seen, m.c, np.nan), m.cal, m.codes)
    f = earnings.wide_features(events.earnings_dates(tdnet.load(cfg)), close, close * 0 + 1.0, mkt.reindex(m.cal))     # 日付は TDnet だけ（Yahoo の日付は後から変わるため使わない）
    react = np.where(f["earn_age"].to_numpy() == 0, f["earn_react"].to_numpy("float64"), np.nan)
    skip, at, bad = np.zeros(el.shape, bool), pd.Index(m.codes), {}
    for i, day in enumerate(m.cal):                                    # 買収の発表・監理・整理銘柄は、フクロウのその晩の一覧と同じものを外す（一覧の無い晩は前の晩のもの）
        bad = lists[day][1].get("skipped", {}) if day in lists else bad
        j = at.get_indexer(list(bad))
        skip[i, j[j >= 0]] = True
    return m, el, react, signals(react, el, skip)


def check(m: S.Mkt, q: np.ndarray, begin=BEGIN) -> str:
    n = pd.Series(q.sum(axis=1), m.cal).loc[begin:]
    return f"{begin.date()}〜{m.cal[-1].date()}: 候補 {int(n.sum())}件、候補0の晩 {int((n == 0).sum())}/{len(n)}（成績は計算していない）"


def read(m: S.Mkt, el, react, q, lists: dict) -> str:
    last, start = m.cal[-1], ACCOUNT
    if last < FIRST_READ:
        raise SystemExit(f"株価が {last.date()} まで。{FIRST_READ.date()} より前は読まない（JOURNAL §178）")
    n = look(last)
    m, el, react, q = cut(m, READS[n], el, react, q)
    last, sc, lists = m.cal[-1], scores(react, q), {d: x for d, x in lists.items() if d <= READS[n]}
    osc, ook, tv = F.matrices(m, lists, F.AVG)
    lost = sorted({c for t, _ in lists.values() for c in t["code"]} - set(m.codes))
    L = [f"## §178 フクロウと、決算の決まりの比べ　株価 {last.date()} まで（{'判定 ' + str(n) + '回目' if n else '参考'}）", check(m, q),
         f"一覧にあって株価の表に無い会社: {len(lost)}社 {lost[:20]}", "",
         "| 往復のコスト | 物差し1: 決まりの1候補の平均 | t | 候補 | 月 |", "|---|---|---|---|---|"]
    P = {c: by_month(power(m, react, el, q, c)) for c in COSTS}
    L += [f"| {c:.1%} | {x[0]:+.2%} | {x[1]:+.2f} | {x[2]} | {x[3]} |" for c, x in P.items()]
    ew = S.ew_monthly(m, el, start, str(last.date()))
    L += [f"→ **{verdict1(P[MAIN][0], P[MAIN][1], n)}**（往復 {MAIN:.1%}、線 t={LINE1}）", "",
          "| 口座 | 往復のコスト | フクロウ 月 | 決まり 月 | フクロウの上乗せ | 決まりの上乗せ | 上乗せの差 | 差の t | 株の割合 |", "|---|---|---|---|---|---|---|---|---|"]
    D = {}
    for name, wide, cap in (("25銘柄（物差し2）", True, None), ("5銘柄・100万円（参考）", False, None), ("5銘柄・10万円（参考）", False, 100_000.0)):
        for c in COSTS:
            ro, rs = rules(c, wide, cap)
            x = V.simulate(replace(m, turn20=tv), osc, ook, ro, start, str(last.date()))
            y = V.simulate(m, sc, q, rs, start, str(last.date()))
            mo = pd.DataFrame({"o": S.monthly(x["eq"]), "s": S.monthly(y["eq"]), "eo": over(x, ew), "es": over(y, ew)}).loc[MONTH:]
            d = mo["eo"] - mo["es"]
            if wide:
                D[c] = d
            share = "・".join(f"{r['inv'].loc[str(MONTH.start_time.date()):].mean():.0%}" for r in (x, y))
            L.append(f"| {name} | {c:.1%} | " + " | ".join(f"{mo[k].mean():+.2%}" for k in ("o", "s", "eo", "es")) + f" | {d.mean():+.2%} | {t_of(d):+.2f} | {share} |")
    return "\n".join(L + [f"→ **{verdict2(D, n)}**（25銘柄、往復 {MAIN:.1%}、線 t=±{LINE2}、{len(D[MAIN])}か月）"])


def main(argv=None) -> int:
    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "read"])
    p.add_argument("--book", default="book")
    p.add_argument("--end", default=None)
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    a = p.parse_args(argv)
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    if a.cmd == "read" and a.end and pd.Timestamp(a.end) < FIRST_READ:
        raise SystemExit(f"{FIRST_READ.date()} より前は読まない（JOURNAL §178）")
    lists = F.read_form(Path(a.book), V.V2)
    m, el, react, q = tables(cfg, lists, a.end)
    print(check(m, q) if a.cmd == "check" else read(m, el, react, q, lists))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
