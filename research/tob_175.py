"""§175: 買収の発表があった会社は、新しく買わない方がよいか。発表の後の晩ごとに「翌朝の寄付で買い、5営業日後の寄付で売る」騰落（配当込み）を測る。
何を測り、どう読むかは docs/JOURNAL.md §175（結果の前に書いた）。

  python research/tob_175.py count --data DIR              # 数だけ（騰落は計算しない）
  python research/tob_175.py blind --data DIR              # 道具の確かめ（本物の騰落の代わりに乱数を入れる）
  python research/tob_175.py run --data DIR --out FILE     # 1回だけ
  python research/tob_175.py titles --start 日付 --end 日付   # 買収に関わる言葉のある題名を集める（クラウドだけ。株価は使わない）

- DIR には prices/・kabuscout.db・jquants/ がある。買収の発表は research/delist_result/tob.csv（公開の開示の日付とコード）。
- 会社は、上場が続いた会社（不成立・一部だけの買付も）と、上場をやめた会社（J-Quants の無料の2年分）の両方。
- J-Quants の元データは再配布できない。会社ごとの騰落は出さない。平均は5社以上のときだけ出す。
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import delist_174 as D  # noqa: E402
from research import slow_167 as S  # noqa: E402

log = logging.getLogger("tob_175")
START, SPLIT, END = "2024-08-28", "2025-07-01", "2026-07-29"      # 判定に使うのは START〜SPLIT の前の日まで。後の期間は §174 で見た期間なので参考
H, YEAR = 5, 50                                   # 5営業日の騰落、× 50 で1年あたり
MARKET, EDGE, COST = 0.07 / YEAR, 0.0015, 0.0004  # ふつうの年の市場（年 +7%）、代わりに買う株を選ぶ力（5営業日で +0.15%）、その入れ替えの費用（往復 0.1% × 週2回 ÷ 5銘柄）
LINE = MARKET + EDGE - COST                       # 0.25%。代わりに買う株の見込み
LINE0 = MARKET - COST                             # 0.10%。選ぶ力が0のとき
TURN, PRICE, LOCK, BIG = 3e7, 100.0, 0.03, 0.50   # 候補の条件（フクロウと同じ）、値幅の無いまま動いた日、外れ値を数える線
LEAST, ENOUGH, DRAWS = 5, 30, 5000                # 平均を出す最少の社数、判定に要る社数、引き直しの回数
CELLS = {"a": "発表あり・値段が止まった", "b": "発表あり・それ以外", "c": "発表の印なし・値段が止まった", "z": "ほかの候補"}


# ---------------------------------------------------------------- 表と4つの組
def table(cfg: dict, folder: Path, start: str = "2023-06-01", end: str = D.DATA_END):
    """値段の表（上場している会社＋消えた会社）。学習の表は作らない。buy: その日の寄付で買えたか。"""
    with D.injected(folder) as box:
        px, _, fac, div, _ = S.load_prices(cfg, start, end)
    return market(px, fac, div), box["gone"]


def market(px: dict, fac: pd.DataFrame, div: pd.DataFrame | None):
    o, h, l, c, v = (px[k].astype("float64") for k in ("open", "high", "low", "close", "volume"))
    m = S.Mkt(cal=c.index, codes=np.array(c.columns), o=o.to_numpy(), c=c.ffill().to_numpy(), seen=c.notna().to_numpy(), fac=fac.to_numpy("float64"),
              div=div.fillna(0).to_numpy("float64") if div is not None else np.zeros(c.shape), can=((v > 0) & (h > l) & o.notna()).to_numpy(),
              turn20=(c * v).rolling(20, min_periods=16).mean().to_numpy(), sector=np.array(["?"] * c.shape[1]))
    with np.errstate(invalid="ignore"):
        locked = ((h == l) & ((c / c.shift(1).ffill() - 1).abs() >= LOCK)).to_numpy()          # 値幅の無いまま 3% 以上動いた日（ストップ高・安の張り付き）
        m.buy = ((v > 0) & o.notna()).to_numpy() & ~locked
        m.el = m.seen & (v > 0).to_numpy() & (m.turn20 >= TURN) & (m.c * m.fac >= PRICE)
    return m


def cells(m, td: pd.DataFrame, i0: int, i1: int) -> dict:
    """その晩に分かっていることだけで4つに分ける。どれも「候補の条件を満たし、翌朝に買えた」晩だけ。
    a（止まった）は §174 の控えの決まり pinned のまま（+10% 以上跳ねて5〜119営業日たち、その後の値幅が 3% 未満）。
    b は残り全部（跳ねてすぐ・動いている・跳ねが小さい・跳ねから120営業日より後）。"""
    ok = m.el & np.vstack([m.buy[1:], np.zeros((1, m.buy.shape[1]), bool)])
    ok[:i0], ok[i1:] = False, False
    tag, pin = D.banned(td, m, i0, i1), D.pinned(m, i0, i1)
    return {"a": ok & tag & pin, "b": ok & tag & ~pin, "c": ok & pin & ~tag, "z": ok & ~tag & ~pin}


# ---------------------------------------------------------------- 平均と幅
def nightly(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """晩ごとの平均（その組に会社が無い晩は NaN）。"""
    n = x.sum(axis=1)
    return np.divide(np.where(x, r, 0.0).sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0)


def spread(x: np.ndarray, r: np.ndarray, months: np.ndarray, seed: int = 175) -> dict:
    """晩ごとの平均の、全部の晩の平均。幅は、会社ごとの引き直しと、月ごとの引き直しの、5%点と95%点。"""
    rng, on = np.random.default_rng(seed), x.any(axis=0)
    z, w = np.where(x, r, 0.0)[:, on], x[:, on].astype(float)
    k = rng.multinomial(on.sum(), np.full(on.sum(), 1 / on.sum()), DRAWS).T.astype(float)        # 会社 × 引き直し
    n = w @ k
    by = np.nanmean(np.where(n > 0, (z @ k) / np.where(n > 0, n, 1), np.nan), axis=0)
    y = nightly(x, r)
    g = pd.DataFrame({"m": months, "y": y}).dropna().groupby("m")["y"].agg(["sum", "count"]).to_numpy()
    q = rng.integers(0, len(g), (DRAWS, len(g)))
    mo = g[q, 0].sum(axis=1) / g[q, 1].sum(axis=1)
    lo, hi = zip(np.quantile(by, [0.05, 0.95]), np.quantile(mo, [0.05, 0.95]))
    return dict(mean=float(np.nanmean(y)), firm=[float(v) for v in np.quantile(by, [0.05, 0.95])], month=[float(v) for v in np.quantile(mo, [0.05, 0.95])],
                lo=float(min(lo)), hi=float(max(hi)))


def summary(x: np.ndarray, r: np.ndarray, months: np.ndarray, gone: np.ndarray) -> dict:
    """1つの組・1つの期間のまとめ。5社より少なければ、数だけ。"""
    f = x.any(axis=0)
    out = dict(firms=int(f.sum()), firms_gone=int((f & gone).sum()), nights=int(x.any(axis=1).sum()), firm_nights=int(x.sum()))
    if out["firms"] < LEAST:
        return out
    v = r[x]
    if not np.isfinite(v).all():
        raise RuntimeError("騰落が計算できない晩があります")
    small = x & (np.abs(r) <= BIG)
    out |= spread(x, r, months) | dict(median=float(np.median(v)), pooled=float(v.mean()), big=int((np.abs(v) > BIG).sum()), up5=float((v >= 0.05).mean()), down5=float((v <= -0.05).mean()),
                                       up5_firms=int((x & (r >= 0.05)).any(axis=0).sum()), down5_firms=int((x & (r <= -0.05)).any(axis=0).sum()))
    if out["big"]:
        out["without_big"] = spread(small, r, months)
    for k, who in (("gone", gone), ("listed", ~gone)):                             # 後から分かる分け方（参考）
        y = x & who
        out[f"mean_{k}"] = float(np.nanmean(nightly(y, r))) if y.any(axis=0).sum() >= LEAST else None
    return out


def read(s: dict, line: float = LINE) -> str:
    """§175 の読み方。"""
    if s["firms"] < ENOUGH:
        return "数が足りないので言えない"
    if s["hi"] < line:
        return "外す方がよい"
    return "持っていても悪くない" if s["lo"] > line else "はっきりしない"


def verdict(s: dict, line: float = LINE) -> str:
    """外れ値を入れても抜いても同じ読みのときだけ、その読みにする。"""
    a = read(s, line)
    b = read({**s, **s["without_big"]}, line) if "without_big" in s else a
    return a if a == b else "はっきりしない"


def even(y: np.ndarray, x: np.ndarray) -> dict:
    """晩ごとの、買収の株の平均 y を、ほかの候補の平均 x に当てはめる（y = a + b x）。市場が年何%より下がる年なら、買収の株の方がましか。"""
    k = np.isfinite(y) & np.isfinite(x)
    b, a = np.polyfit(x[k], y[k], 1)
    down = k & (x < 0)
    side = lambda q: dict(nights=int(q.sum()), y=float(y[q].mean()), x=float(x[q].mean()))  # noqa: E731
    return dict(a=float(a), b=float(b), even_edge=float((a - EDGE + COST) / (1 - b) * YEAR), even_none=float((a + COST) / (1 - b) * YEAR), down=side(down), up=side(k & (x >= 0)), all=side(k))


# ---------------------------------------------------------------- 最後まで持ったとき
def held(m, x: np.ndarray, tag: np.ndarray) -> np.ndarray:
    """会社ごとに、その組に初めて入った晩の翌朝に買い、最後（上場をやめた日か、発表の印が消えた日）の終値まで持ったときの騰落（配当込み）と日数。"""
    out = []
    for j in np.nonzero(x.any(axis=0))[0]:
        i = int(np.argmax(x[:, j]))
        e = min(int(np.nonzero(m.seen[:, j])[0][-1]), int(np.nonzero(tag[:, j])[0][-1]) + 1)
        if e > i + 1:
            out.append(((m.c[e, j] + m.div[i + 2:e + 1, j].sum()) / m.o[i + 1, j] - 1, e - i - 1))
    return np.array(out).reshape(-1, 2)


def buckets(t: np.ndarray) -> dict:
    v, d = t[:, 0], t[:, 1]
    e = (-np.inf, -0.10, -0.03, 0.03, 0.10, np.inf)
    return dict(firms=len(v), mean=float(v.mean()), median=float(np.median(v)), days=float(np.median(d)), counts=[int(((v > a) & (v <= b)).sum()) for a, b in zip(e, e[1:])]) if len(v) >= LEAST else dict(firms=len(v))


# ---------------------------------------------------------------- まとめ
def study(m, gone: np.ndarray, td: pd.DataFrame, r: np.ndarray | None) -> dict:
    """r が None なら数だけ。"""
    at = lambda d: int(m.cal.searchsorted(pd.Timestamp(d)))  # noqa: E731
    i0, sp, i1 = at(START), at(SPLIT), int(m.cal.searchsorted(pd.Timestamp(END), side="right"))
    g, months = cells(m, td, i0, i1), np.array(m.cal.strftime("%Y-%m"))
    tag = D.banned(td, m, i0, min(len(m.cal), i1))
    out = dict(start=START, split=SPLIT, end=END, line=LINE, line_no_edge=LINE0, nights=[sp - i0, i1 - sp], stocks=len(m.codes), gone=int(gone.sum()))
    first = td[td["events"].str.contains("tob_target")].groupby("code")["pubdate"].min()
    new = np.argmax(m.seen, axis=0) > at("2024-07-30") + 5
    out["known"] = dict(announced=len(first), no_price=int((~first.index.isin(m.codes)).sum()), ends=int(td["events"].str.contains("tob_end").sum()))
    for name, a, b in (("前", i0, sp), ("後", sp, i1)):
        w = np.zeros(m.el.shape[0], bool)
        w[a:b] = True
        t = out[name] = {}
        for k in CELLS:
            x = g[k] & w[:, None]
            if r is None:
                t[k] = dict(firms=int(x.any(axis=0).sum()), firms_gone=int((x.any(axis=0) & gone).sum()), nights=int(x.any(axis=1).sum()), firm_nights=int(x.sum()))
            elif k == "z":
                t[k] = dict(firms=int(x.any(axis=0).sum()), mean=float(np.nanmean(nightly(x, r))))
            else:
                t[k] = summary(x, r, months, gone)
            t[k]["new_listed"] = int((x.any(axis=0) & new).sum())
        if r is not None:
            y = {k: nightly(g[k] & w[:, None], r) for k in ("a", "z")}
            t["even"] = even(y["a"], y["z"])
            t["held"] = buckets(held(m, g["a"] & w[:, None], tag))
            t["read"] = verdict(t["a"])
            t["read_no_edge"] = verdict(t["a"], LINE0)
            t["read_c"] = verdict(t["c"])
    return out


# ---------------------------------------------------------------- 見分け方を強くするための題名集め
WIDE = r"公開買付|ＭＢＯ|MBO|バイアウト|売渡請求|単元株式数|上場廃止|非公開化|株式交換|株式併合|完全子会社|合併|経営統合|株式移転|買収|意見表明|TOB|ＴＯＢ"


def titles(start: str, end: str, wait: float = 1.0) -> None:
    """日ごとの適時開示から、WIDE の言葉がある題名を1行ずつ出す（時刻|コード|会社名|題名）。公開の開示の題名だけ。
    土曜の日付の開示もあるので（§174 で取り直した734件のうち17件）、日曜だけを飛ばす。"""
    import re
    import time

    import requests

    from kabuscout import tdnet
    n, bad = 0, []
    for d in (x for x in pd.date_range(start, end) if x.weekday() != 6):
        for again in (0, 1):
            try:
                x = requests.get(tdnet.API.format(d=d.strftime("%Y%m%d")), headers=tdnet.UA, timeout=30)
                x.raise_for_status()
                for t in tdnet.items(x.json()):
                    n += 1
                    if re.search(WIDE, t["title"] or ""):
                        print("|".join(str(t.get(k) or "").replace("|", "／").replace("\n", " ") for k in ("pubdate", "company_code", "company_name", "title")), flush=False)
                break
            except Exception as e:
                log.warning("適時開示 %s: %s", d.date(), type(e).__name__)
                time.sleep(10)
        else:
            bad.append(str(d.date()))
        time.sleep(wait)
    print(f"#題名の合計 {n} 取れなかった日 {bad}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("count", "blind", "run", "titles"))
    ap.add_argument("--data", type=Path)
    ap.add_argument("--start", default="2024-07-01")
    ap.add_argument("--end", default="2026-12-29")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.what == "titles":
        return titles(a.start, a.end)
    from kabuscout.config import load_config
    cfg = load_config()
    cfg["data"]["price_dir"], cfg["data"]["db_path"] = a.data / "prices", a.data / "kabuscout.db"
    m, g = table(cfg, a.data / "jquants")
    gone = np.isin(m.codes, list(g.kind.index))
    td = pd.read_csv(D.TOB_CSV, dtype=str)
    td["pubdate"] = pd.to_datetime(td["pubdate"])
    r = None
    if a.what == "run":
        r = D.forward(m, H)
    elif a.what == "blind":
        rng = np.random.default_rng(0)
        r = np.where(np.isfinite(D.forward(m, H)), rng.normal(0.001, 0.02, m.c.shape), np.nan)     # 計算できるかどうかの形だけ本物、値は乱数
    out = dict(what=a.what, **study(m, gone, td, r))
    if a.what == "blind":
        for k in ("前", "後"):
            out[k]["held"] = {"firms": out[k]["held"]["firms"], "本物なので出さない": True}
    s = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        a.out.write_text(s)
    print(s)


if __name__ == "__main__":
    main()
