"""§170: まだ誰も見ていない国の株で、短期の AI の「版2」をそのまま試す（決まりと読み方は docs/JOURNAL.md §170。成績を見る前に commit）。

学び方・口座の決まりは short_168.py と同じものを使い、国ごとに変えるのは、通貨の線（売買代金・値段の下限）と暦（指数）だけ。
株価は実行の中でだけ使い、画面・成果物・リポジトリには残さない（残すのは、国ごとの集計だけ）。

  python research/world_170.py fetch --cc uk --dir w      # Yahoo の chart（1つずつ、ゆっくり）と、業種
  python research/world_170.py build --cc uk --dir w
  python research/world_170.py train --cc uk --dir w --job v2:0 [--until 06:05]
  python research/world_170.py read  --cc uk --dir w --out out
  python research/world_170.py table --out out
  python research/world_170.py japan                      # 日本の散らばりだけ（点数は使わない）
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
import types
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import short_168 as V, slow_167 as S  # noqa: E402

LIST = ROOT / "research" / "world_170" / "list.csv"        # 国・順番（決まった乱数）・記号
START, END = "2001-01-02", "2026-12-18"                    # 株価の期間（終わりは、版2 の日本の参考の計算と同じ日）
Y0, Y1 = 2010, 2026                                        # 点数を付ける年
F0, F1 = "2010-01-04", END
PARTS = {"2010〜18": ("2010-01", "2018-12"), "2019〜24": ("2019-01", "2024-12"), "2025〜26": ("2025-01", "2026-12")}
SETS, H, N = 3, 5, 25
JUMP = 5.0                                                 # 1日で終値が5倍より大きく（5分の1より小さく）動いた銘柄は、データの誤りの見込みで外す
BIG_DIV = 0.15                                             # 1回の配当が前日の終値の15%を超えるものは、単位の誤りの見込みで0にする


@dataclass(frozen=True)
class Country:
    name: str
    index: str
    turn: float       # 版2 の対象: 20日平均の売買代金の下限（3,000万円 ≒ 26万ドルを、その国の通貨で）
    floor: float      # 値段の下限（日本の100円と同じく、値の刻みが約1%以下になる値段）
    usd: float        # 1ドルの、その国の通貨での大まかな値（口座の元手を決めるためだけに使う）
    top: int          # 一覧の上から何番までを取るか


CC = {
    "us": Country("米国", "^GSPC", 2.6e5, 1.0, 1.0, 1500),
    "kr": Country("韓国", "^KS11", 3e8, 1000.0, 1150.0, 1100),
    "tw": Country("台湾", "^TWII", 8e6, 10.0, 30.0, 997),
    "cn": Country("中国本土", "000001.SS", 1.8e6, 2.0, 6.8, 1100),
    "hk": Country("香港", "^HSI", 2e6, 1.0, 7.8, 1125),
    "uk": Country("英国", "^FTSE", 2e7, 30.0, 75.0, 1010),     # 株価はペンス
    "ca": Country("カナダ", "^GSPTSE", 3.4e5, 1.0, 1.3, 1313),
}
SEEN = {("us", "2010〜18")}                                 # 案1・案7 を決めるときに見た期間（§168 の追加4）。まとめから外す
FORMS = {"base": V.Form(), "v2": V.V2}
H1 = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept": "application/json"}


def narrow(c: Country) -> float:
    """元の形の対象（日本では 1億円以上）。版2 の下限（3,000万円）の 10/3 倍。"""
    return c.turn * 10 / 3


# ---------------------------------------------------------------- 株価を取る
class Yahoo:
    def __init__(self, pause: float = 0.25):
        import requests
        self.s, self.pause, self.bad = requests.Session(), pause, 0

    def get(self, url: str, params: dict):
        for k in range(5):
            try:
                r = self.s.get(url, params=params, headers=H1, timeout=40)
                time.sleep(self.pause)
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (400, 404):
                    return None
                print("待つ", r.status_code, flush=True)
                time.sleep(45 * (k + 1))
            except Exception as e:  # noqa: BLE001  通信の失敗は待ってやり直す
                print("失敗", type(e).__name__, flush=True)
                time.sleep(8)
        self.bad += 1
        return None

    def prices(self, code: str):
        j = self.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}",
                     {"period1": 978307200, "period2": int(time.time()), "interval": "1d", "events": "div,splits"})
        try:
            return parse(j["chart"]["result"][0])
        except (TypeError, KeyError, IndexError):
            return None

    def sector(self, code: str) -> str:
        j = self.get("https://query1.finance.yahoo.com/v1/finance/search", {"q": code, "quotesCount": 3, "newsCount": 0})
        return next((q.get("sector") or "?" for q in (j or {}).get("quotes", []) if q.get("symbol") == code), "?")


def parse(j: dict):
    """chart の答え → (日足の表, 配当, 分割)。どれも、その取引所の日付。"""
    if not j.get("timestamp"):
        return None
    tz, q = j["meta"].get("exchangeTimezoneName") or "UTC", j["indicators"]["quote"][0]
    day = lambda x: pd.Timestamp(x, unit="s", tz="UTC").tz_convert(tz).normalize().tz_localize(None)  # noqa: E731
    ix = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")}, index=ix).astype("float64")
    ev = j.get("events", {})
    div = pd.Series({day(v["date"]): float(v["amount"]) for v in ev.get("dividends", {}).values()}, dtype="float64")
    spl = pd.Series({day(v["date"]): float(v["numerator"]) / float(v["denominator"])
                     for v in ev.get("splits", {}).values() if float(v["denominator"]) and float(v["numerator"])}, dtype="float64")
    return df[~df.index.duplicated(keep="last")], div, spl


def names_of(cc: str, code: str) -> list[str]:
    return [code + ".KS", code + ".KQ"] if cc == "kr" else [code + ".TW", code + ".TWO"] if cc == "tw" else [code]


def liquid(df: pd.DataFrame, turn: float) -> bool:
    return bool(((df.close * df.volume).rolling(20, min_periods=15).mean() >= turn).sum() >= 60)


def fetch(cc: str, d: Path, top: int | None = None, y: Yahoo | None = None) -> None:
    c, y, t0 = CC[cc], y or Yahoo(), time.time()
    codes = [r["symbol"] for r in csv.DictReader(LIST.open()) if r["cc"] == cc][:top or c.top]
    index, raw, sec = y.prices(c.index), {}, {}
    if index is None:
        raise SystemExit(f"{c.index}: 指数の株価を取れない")
    for k, code in enumerate(codes):
        for z in names_of(cc, code):
            x = y.prices(z)
            if x is not None:
                break
        if x is not None and len(x[0]) >= 300 and liquid(x[0], c.turn):
            raw[z] = x
        if k % 200 == 199:
            print(f"{k + 1}銘柄のうち、対象になる日がある {len(raw)}銘柄、{time.time() - t0:.0f}秒", flush=True)
        if y.bad > 15:
            raise SystemExit("株価を取れない回数が多いので止める")
    for z in raw:
        sec[z] = y.sector(z)
    d.mkdir(parents=True, exist_ok=True)
    pickle.dump((index[0], raw, sec), (d / f"{cc}_raw.pkl").open("wb"), protocol=4)
    print(f"{c.name}: 一覧 {len(codes)}、対象になる日がある {len(raw)}銘柄、業種が分からない {sum(v == '?' for v in sec.values())}、{time.time() - t0:.0f}秒")


# ---------------------------------------------------------------- 表を作る
def panel(raw: dict, index: pd.DataFrame):
    """銘柄ごとの日足 → 日付×銘柄の表。暦は指数の取引日（指数が空の日は外す）。"""
    cal = index.index[(index.index >= START) & (index.index <= END) & (index.close > 0)]
    A, names, out = {k: [] for k in ("open", "high", "low", "close", "volume", "fac", "div")}, [], dict(jump=0, div=0, days=len(cal))
    for code in sorted(raw):
        df, div, spl = raw[code]
        q = df.reindex(cal).where(lambda z: z > 0)
        c = q.close.dropna()
        if len(c) < 300:
            continue
        if np.log(c).diff().abs().max() > np.log(JUMP):
            out["jump"] += 1
            continue
        fac = pd.Series(1.0, index=cal)
        for day, r in spl.items():                          # その日より後の分割で、調整後 → その時の実際の値段に戻す
            fac[cal < day] *= r
        ds, pc = pd.Series(0.0, index=cal), q.close.ffill().shift(1)
        for day, v in div.items():
            i = cal.searchsorted(day)
            if i < len(cal) and cal[0] <= day:
                if v > BIG_DIV * pc.iloc[i]:
                    out["div"] += 1
                else:
                    ds.iloc[i] += v
        for k in ("open", "high", "low", "close", "volume"):
            A[k].append(q[k].to_numpy("float32"))
        A["fac"].append(fac.to_numpy("float64"))
        A["div"].append(ds.to_numpy("float64"))
        names.append(code)
    t = {k: pd.DataFrame(np.column_stack(v), index=cal, columns=names) for k, v in A.items()}
    t["volume"] = t["volume"].fillna(0)
    return {k: t[k] for k in ("open", "high", "low", "close", "volume")}, index.close.reindex(cal), t["fac"], t["div"], out


def tables(px, mkt, fac, div, sec: pd.Series, c: Country):
    """日本と同じコード（slow_167.build）で、元の形の対象の表と、版2 の対象に広げた表を作る。"""
    from autotrade import data as AD
    keep = S.load_prices, AD.sectors, AD.Universe
    S.load_prices = lambda cfg, start, end, repair=True: (px, mkt, fac, div, [])
    AD.sectors = lambda cfg: sec
    AD.Universe = lambda: types.SimpleNamespace(min_price=c.floor, min_turnover=narrow(c), score_turnover=c.turn, min_history=250)
    try:
        d, m = S.build({"data": {}}, horizons=(H,), fund=False)
    finally:
        S.load_prices, AD.sectors, AD.Universe = keep
    w = V.widen(d, m, floor=c.floor * (1 - 1e-6))
    for x in (d, w):
        x[f"r{H}"] = np.clip(x[f"r{H}"], -0.95, 2.0)          # 1つの誤りで平均が動かないように（§168 の追加4 と同じ）
    return d, w, m


def opens(d: dict, m: S.Mkt) -> dict:
    """始値が本物か: 対象の行のうち、始値が前日の終値と同じ割合（年ごと、%）。日本の誤りの期間は 100% に近かった。"""
    same = m.o == np.vstack([np.full((1, m.c.shape[1]), np.nan), m.c[:-1]])
    k = d["elig"]
    s = pd.Series(same[d["ii"][k], d["jj"][k]]).groupby(m.cal.year.to_numpy()[d["ii"][k]]).mean()
    return {int(y): round(100 * float(v), 1) for y, v in s.items()}


def build(cc: str, d: Path) -> None:
    t0, c = time.time(), CC[cc]
    index, raw, sec = pickle.load((d / f"{cc}_raw.pkl").open("rb"))
    px, mkt, fac, div, info = panel(raw, index)
    b, w, m = tables(px, mkt, fac, div, pd.Series(sec), c)
    np.save(d / f"{cc}_X.npy", b["X"])
    lab = {"base": b[f"y{H}"] - np.float32(0.5), "v2": S.label(w, "res", H, m.sector)}
    slim = lambda x: {k: v for k, v in x.items() if k != "X"}  # noqa: E731
    info.update(names=len(m.codes), opens=opens(w, m))
    pickle.dump((slim(b), slim(w), m, lab, info), (d / f"{cc}.pkl").open("wb"), protocol=4)
    yr = m.cal.year.to_numpy()
    per = lambda x: (pd.Series(x["elig"]).groupby(yr[x["ii"]]).sum() / pd.Series(yr).value_counts().sort_index()).round(0)  # noqa: E731
    a, e = per(b), per(w)
    print(f"{c.name}: {info['names']}銘柄・{info['days']}日（大きな段差で外した {info['jump']}銘柄、0にした配当 {info['div']}件）、{time.time() - t0:.0f}秒")
    print("1日の対象（元の形／版2）", " ".join(f"{y}:{a.get(y, 0):.0f}/{e.get(y, 0):.0f}" for y in range(Y0, Y1 + 1, 2)))
    print("始値＝前日の終値の割合 %", {y: v for y, v in info["opens"].items() if y >= 2005})


def load(cc: str, d: Path):
    b, w, m, lab, info = pickle.load((d / f"{cc}.pkl").open("rb"))
    b["X"] = w["X"] = np.load(d / f"{cc}_X.npy", mmap_mode="r")
    return b, w, m, lab, info


# ---------------------------------------------------------------- 学ぶ
def past(until: str | None) -> bool:
    """until（JST の HH:MM）を過ぎたか。"""
    return bool(until) and datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%H:%M") >= until


def train(cc: str, d: Path, form: str, seed: int, until: str | None = None) -> None:
    f = d / f"{cc}_{form}_{seed}.npy"
    if f.exists():
        return
    if past(until):
        print(f"{cc} {form} {seed}: {until} を過ぎたので始めない", flush=True)
        return
    t0 = time.time()
    b, w, m, lab, _ = load(cc, d)
    p = S.walk_forward(w if form == "v2" else b, m, lab[form], H, Y0, Y1, seed, V.B.EVERY)
    np.save(d / f"tmp_{cc}_{form}_{seed}.npy", p)
    (d / f"tmp_{cc}_{form}_{seed}.npy").rename(f)
    print(f"{datetime.now(ZoneInfo('Asia/Tokyo')):%H:%M:%S} {cc} {form} {seed}: {time.time() - t0:.0f}秒", flush=True)


# ---------------------------------------------------------------- 読む
def rank_ic(x: dict, m: S.Mkt, sc: np.ndarray, elig: np.ndarray) -> pd.Series:
    """その晩の点数の順位と、5営業日の騰落の順位の相関（対象の全銘柄）。上位25だけより、ぶれが小さい。"""
    a, b = (int(m.cal.searchsorted(pd.Timestamp(z), side=s)) for z, s in ((F0, "left"), (F1, "right")))
    r = pd.DataFrame(np.where(elig, S.to_wide(x, x[f"r{H}"], m), np.nan)[a:b])
    s = pd.DataFrame(np.where(elig, sc, np.nan)[a:b]).where(r.notna())
    r, s = r.where(s.notna()).rank(axis=1), s.rank(axis=1)
    return pd.Series(r.corrwith(s, axis=1).to_numpy(), index=m.cal[a:b]).where(r.notna().sum(axis=1).to_numpy() > 5 * N)


def spread(x: dict, m: S.Mkt, elig: np.ndarray) -> pd.Series:
    """その晩の対象の、5営業日の騰落の散らばり（両端1%を切った標準偏差）。選べる余地の大きさ。"""
    a, b = (int(m.cal.searchsorted(pd.Timestamp(z), side=s)) for z, s in ((F0, "left"), (F1, "right")))
    r = pd.DataFrame(np.where(elig, S.to_wide(x, x[f"r{H}"], m), np.nan)[a:b])
    return pd.Series(r.clip(r.quantile(0.01, axis=1), r.quantile(0.99, axis=1), axis=0).std(axis=1).to_numpy(), index=m.cal[a:b])


def rules(form: str, c: Country) -> tuple:
    """口座: 決まりは日本と同じ。値幅の上限で余力を押さえる決まりは日本のものなので使わず、1株単位の端数が効かない大きさの元手にする。"""
    f = FORMS[form]
    return replace(f.wide, reserve=False, capital=1e6 * c.usd), replace(f.five, reserve=False, capital=2e5 * c.usd)


def read(cc: str, d: Path, out: Path, workers: int = 4) -> dict:
    c = CC[cc]
    b, w, m, _, info = load(cc, d)
    V.SMALL = narrow(c)
    ks = [k for k in range(SETS) if all((d / f"{cc}_{f}_{s}.npy").exists() for f in FORMS for s in range(3 * k, 3 * k + 3))]
    if not ks:
        raise SystemExit(f"{cc}: 学習が1組も終わっていない")
    ew, res = None, dict(cc=cc, name=c.name, sets=len(ks), info=info, day={}, month={}, sums={})
    for f in FORMS:
        x = w if f == "v2" else b
        el = S.elig_wide(x, m)
        scs = [S.to_wide(x, np.mean([np.load(d / f"{cc}_{f}_{s}.npy") for s in range(3 * k, 3 * k + 3)], axis=0), m) for k in ks]
        ew = S.ew_monthly(m, el, F0, F1)
        day = {"edge": pd.concat([V.edge_daily(x, m, s, el, F0, F1) for s in scs], axis=1).mean(axis=1), "ic": pd.concat([rank_ic(x, m, s, el) for s in scs], axis=1).mean(axis=1)}
        if f == "v2":
            day["spread"], day["n"] = spread(x, m, el), pd.Series(el.sum(axis=1), index=m.cal)[F0:F1].astype(float)
        for k, v in day.items():
            res["month"][f"{f}_{k}"] = ser(v.groupby(v.index.to_period("M")).mean())
        for tag, r in zip(("25", "5"), rules(f, c)):
            t = V.accounts(m, scs, el, r, F0, F1, ew, workers=workers)
            mo = V.month_mean(t)
            mo.index = pd.PeriodIndex(mo.index, freq="M")
            res["month"][f"{f}_acc{tag}"] = ser(mo)
            res["sums"][f"{f}_{tag}"] = {k: round(float(t[k].mean()), 5) for k in ("after_tax", "dd")}
        res["month"][f"{f}_ew"] = ser(pd.Series(ew.to_numpy(), index=pd.PeriodIndex(ew.index, freq="M")))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cc}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(one(res))
    return res


def ser(x: pd.Series) -> dict:
    return {str(k): round(float(v), 6) for k, v in x.items() if np.isfinite(v)}


def col(r: dict, key: str) -> pd.Series:
    x = r["month"].get(key, {})
    return pd.Series(list(x.values()), index=pd.PeriodIndex(list(x), freq="M"), dtype="float64").sort_index()


def cut(x: pd.Series, part: str) -> pd.Series:
    a, b = PARTS[part]
    return x[(x.index >= pd.Period(a, "M")) & (x.index <= pd.Period(b, "M"))]


def one(r: dict) -> str:
    """国1つの表。"""
    p = lambda v, n=2: f"{100 * v:+.{n}f}%"  # noqa: E731
    e2, e1, ic = col(r, "v2_edge"), col(r, "base_edge"), col(r, "v2_ic")
    L = [f"## {r['name']}（{r['sets']}組）", "| 期間 | 選ぶ力 版2（月の t） | 元の形 | 順位の相関 版2 | 散らばり | 25銘柄の口座の差（版2−元、年） |", "|---|---|---|---|---|---|"]
    for q in PARTS:
        a, dif = cut(e2, q), cut(col(r, "v2_acc25") - col(r, "base_acc25"), q)
        L.append(f"| {q} | {p(a.mean())}（{S.nw_t(a, 2):.1f}） | {p(cut(e1, q).mean())} | {cut(ic, q).mean():+.3f} | {p(cut(col(r, 'v2_spread'), q).mean(), 1)} | {p(12 * dif.mean(), 1)}（{S.nw_t(dif, 2):.1f}） |")
    y = e2.groupby(e2.index.year).mean()
    L += ["版2 の選ぶ力（年ごと）: " + "、".join(f"{k} {p(v)}" for k, v in y.items()),
          "口座（税引後の年率・最大下落の平均）: " + "、".join(f"{k} {p(v['after_tax'], 1)}・{v['dd']:.0%}" for k, v in r["sums"].items())]
    return "\n".join(L)


# ---------------------------------------------------------------- まとめ（読み方は §170 で先に決めたもの）
def pool(rs: list[dict], key, part: str | None = None, least: int = 4) -> pd.Series:
    """国の月ごとの値の、単純な平均（その月に least か国以上ある月だけ）。key は列の名前か、国の結果から列を作る関数。見たことのある期間（SEEN）は外す。"""
    f = key if callable(key) else (lambda r: col(r, key))
    X = pd.DataFrame({r["cc"]: f(r) for r in rs})
    for cc, q in SEEN:
        if cc in X:
            X.loc[cut(X[cc], q).index, cc] = np.nan
    x = X.mean(axis=1).where(X.notna().sum(axis=1) >= min(least, len(rs))).dropna()
    return cut(x, part) if part else x


def gap(rs: list[dict]) -> dict:
    """直近2年（2025〜26）と、その前の6年（2019〜24）の、版2 の選ぶ力の差。"""
    a, b = pool(rs, "v2_edge", "2019〜24"), pool(rs, "v2_edge", "2025〜26")
    se = lambda x: x.mean() / S.nw_t(x, 2) if len(x) > 3 and S.nw_t(x, 2) else np.nan  # noqa: E731
    return dict(before=float(a.mean()), after=float(b.mean()), ratio=float(b.mean() / a.mean()), t=float((b.mean() - a.mean()) / np.hypot(se(a), se(b))))


def verdict(rs: list[dict]) -> list[str]:
    """先に決めた読み方（§170）。"""
    n = len(rs)
    e = pd.concat([pool(rs, "v2_edge", q) for q in ("2019〜24", "2025〜26")])
    pos = sum(pd.concat([cut(col(r, "v2_edge"), q) for q in ("2019〜24", "2025〜26")]).mean() > 0 for r in rs)
    t = S.nw_t(e, 2)
    a = "日本だけのたまたまではない見込みが高い" if t >= 3 and pos >= 0.75 * n else "海外では確かめられなかった（日本の見込みも割り引く）" if t < 2 or pos < 0.6 * n else "弱い支え"
    q = pool(rs, lambda r: col(r, "v2_acc25") - col(r, "base_acc25")).iloc[1:]
    pq, tq = sum((col(r, "v2_acc25") - col(r, "base_acc25")).mean() > 0 for r in rs), S.nw_t(q, 2)
    b = "版2 の直しは、海外でも効く" if tq >= 2 and pq >= 0.75 * n else "版2 の直しは、海外では効いたとは言えない"
    g = gap(rs)
    c = "世界中で弱くなった" if g["ratio"] <= 0.6 and g["t"] <= -1.5 else "日本だけの弱さの見込み" if g["ratio"] >= 0.85 else "どちらとも言えない"
    return [f"- 読み1（力は本物か、2019〜26年）: 選ぶ力 {100 * e.mean():+.2f}%（t={t:.1f}）、プラスの国 {pos}/{n} → **{a}**",
            f"- 読み2（版2 は元の形より強いか、25銘柄の口座・費用と税の後の月ごとの差）: 年 {1200 * q.mean():+.1f}pt（t={tq:.1f}）、プラスの国 {pq}/{n} → **{b}**",
            f"- 読み3（直近2年）: 2019〜24年 {100 * g['before']:+.2f}% → 2025〜26年 {100 * g['after']:+.2f}%（{g['ratio']:.2f}倍、差の t={g['t']:.1f}）→ **{c}**"]


def japan(cfg: dict) -> str:
    """日本の「散らばり」（選べる余地）を年ごとに。株価の性質だけで、点数も口座も計算しない。"""
    d, m = S.build(cfg, horizons=(H,), fund=False)
    w = V.widen(d, m)
    x = spread(w, m, S.elig_wide(w, m))
    return "日本の、5営業日の騰落の散らばり（版2 の対象、年ごとの平均）: " + "、".join(f"{k} {v:.2%}" for k, v in x.groupby(x.index.year).mean().items())


def table(out: Path) -> str:
    rs = sorted((json.loads(f.read_text()) for f in out.glob("*.json")), key=lambda r: list(CC).index(r["cc"]))
    L = [f"# §170 の結果: {len(rs)}か国（{'・'.join(r['name'] for r in rs)}）", "| 国 | " + " | ".join(PARTS) + " | 組 |", "|---|" + "---|" * (len(PARTS) + 1)]
    for r in rs:
        L.append(f"| {r['name']} | " + " | ".join(f"{100 * cut(col(r, 'v2_edge'), q).mean():+.2f}%（元 {100 * cut(col(r, 'base_edge'), q).mean():+.2f}%）" for q in PARTS) + f" | {r['sets']} |")
    L.append("| **平均** | " + " | ".join(f"**{100 * (x := pool(rs, 'v2_edge', q)).mean():+.2f}%**（t={S.nw_t(x, 2):.1f}。元 {100 * pool(rs, 'base_edge', q).mean():+.2f}%）" for q in PARTS) + " | |")
    L += ["", "順位の相関の平均: " + "、".join(f"{q} {pool(rs, 'v2_ic', q).mean():+.4f}" for q in PARTS) + " ／ 散らばり: " + "、".join(f"{q} {pool(rs, 'v2_spread', q).mean():.1%}" for q in PARTS)]
    y = pool(rs, "v2_edge")
    L += ["年ごとの平均: " + "、".join(f"{k} {100 * v:+.2f}%" for k, v in y.groupby(y.index.year).mean().items()), ""] + verdict(rs)
    return "\n".join(L)


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cmd", choices=["fetch", "build", "train", "read", "table", "japan"])
    a.add_argument("--cc", choices=list(CC))
    a.add_argument("--dir", type=Path, default=Path("w"))
    a.add_argument("--out", type=Path, default=Path("out"))
    a.add_argument("--job", default="")
    a.add_argument("--until")
    a.add_argument("--top", type=int)
    x = a.parse_args(argv)
    if x.cmd == "fetch":
        fetch(x.cc, x.dir, x.top)
    elif x.cmd == "build":
        build(x.cc, x.dir)
    elif x.cmd == "train":
        form, seed = x.job.split(":")
        train(x.cc, x.dir, form, int(seed), x.until)
    elif x.cmd == "read":
        read(x.cc, x.dir, x.out)
    elif x.cmd == "japan":
        from kabuscout.config import load_config
        print(japan(load_config()))
    else:
        print(table(x.out))
        for f in sorted(x.out.glob("*.json")):                # 国ごとの月の値（集計だけ）。成果物を開けない環境でも、ログから読めるように
            r = json.loads(f.read_text())
            print("DATA", r["cc"], json.dumps({k: {q: round(1e4 * v) for q, v in z.items()} for k, z in r["month"].items() if k != "v2_n"}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
