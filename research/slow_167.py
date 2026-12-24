"""§167: 夜だけ・1株単位・NISA に収まる「ゆっくり持つ AI」（研究だけ。本番のファイル・設定・データには書き込まない）。

autotrade の対象・特徴量・モデルの設定をそのまま借りて、次だけを変える。
- 答え: 60営業日先までの、配当込みの騰落の順位
- 特徴量: 財務（益回り・純資産・売上・ROE など）を足す。1株の値は、あとの株式分割で基準がずれるのを直してから使う（shares_today）
- 売買: 20銘柄・1株単位・20営業日ごと・順位が落ちるまで持ち続ける。売りは翌朝の寄付、買いはその次の朝の寄付（夜に1回ずつ注文するだけ）
設計の期間（2008〜2018）と判定の期間（2019〜）の分け方、合格の線は docs/JOURNAL.md の §167（計算を始める前に commit）。
"""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("slow167")
FUND = ["ep", "bp", "sp", "roe", "eqr", "sales_g", "dprof"]
SLOW = ["ret500", "ret750", "ltrev", "vol250", "hi750", "turn_chg", "div_chg", "seas60"]
LAG_DAYS = 95          # 決算期末から、財務の値を使ってよくなるまでの日数（kabuscout.edinet と同じ）
NOT_STOCKS = {"1306"}  # 指数の物差しに取った ETF（対象に入れない）
TAX = 0.20315
NISA_YEAR = 2_400_000  # 成長投資枠の1年の買い付けの上限（円）


# ---------------------------------------------------------------- 財務
def split_events(splits: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """銘柄ごとの分割の日と比率（1→r）。"""
    out = {}
    s = splits.where((splits > 0) & (splits != 1))
    for c in s.columns[s.notna().any()]:
        x = s[c].dropna()
        out[str(c)] = (x.index.to_numpy(), x.to_numpy("float64"))
    return out


def split_factor(self, index: pd.DatetimeIndex, codes) -> pd.DataFrame:
    """PriceStore.split_factor と同じ値を速く作る（元は1列ずつ表に書くので、全銘柄だと数分かかる）。
    この研究のプロセスの中だけで差し替えて使う（値が同じことは tests/test_slow_167.py で確かめる）。"""
    cols = [str(c) for c in codes]
    out = np.ones((len(index), len(cols)))
    if self.has_splits():
        ev = split_events(self._raw("splits"))
        for k, c in enumerate(cols):
            if c in ev:
                for d, r in zip(*ev[c]):
                    out[: index.searchsorted(d), k] *= r       # 分割日より前の日は、実際の株価 = 調整後 × 比率
    return pd.DataFrame(out, index=index, columns=list(codes))


def read_schema_once() -> None:
    """PriceStore.load_dividends は、株価の表の見出しを銘柄の数だけ（約3,700回）読み直すので数分かかる（kabuscout/data.py の185行目）。
    本番のコードは変えず、この研究のプロセスの中だけで、同じファイルの見出しを1回だけ読むようにする。"""
    import functools

    import pyarrow.parquet as pq
    if not hasattr(pq, "_read_schema_167"):
        pq._read_schema_167 = pq.read_schema
        pq.read_schema = functools.lru_cache(maxsize=None)(lambda path: pq._read_schema_167(path))


def factor_after(ev, code: str, d) -> float:
    """d より後に起きた分割の比率の積（その日の実際の株数 × これ = 今の基準の株数）。"""
    if code not in ev:
        return 1.0
    days, r = ev[code]
    return float(np.prod(r[days > np.datetime64(d)]))


def shares_today(f: pd.DataFrame, ev: dict) -> pd.Series:
    """各社・各期の株数（純利益 ÷ 1株利益）を、今の基準（分割調整後の株価と掛ければ時価総額になる株数）に直す。

    有報の「5期分の推移」の1株利益は、期の後・提出の前に分割があったとき、直してある会社とそのままの会社が混じる。
    提出日の基準だけで直すと、そのままの会社では株数を少なく見積もり、昔の時価総額が小さく（割安に）見える。
    分割する会社は値上がりした会社が多いので、これは先の情報の混入になる。そこで、期末〜提出日の間の分割を1つずつ
    当てはめた候補のうち、期末〜提出日の間に分割が無い（迷わない）期の株数に一番近いものを選ぶ。"""
    f = f.sort_values(["code", "period_end"])
    raw = (f["profit"] / f["eps"]).where(lambda s: np.isfinite(s) & (s > 0))
    out = pd.Series(np.nan, index=f.index, dtype="float64")
    for code, g in f.groupby("code", sort=False):
        cand, sure = {}, []
        for i, pe, fd in zip(g.index, g["period_end"], g["filed_d"]):
            s = raw[i]
            if not s == s:
                continue
            facs = [factor_after(ev, code, pe)]
            if code in ev:
                days, _ = ev[code]
                facs += [factor_after(ev, code, d) for d in days[(days > np.datetime64(pe)) & (days <= np.datetime64(fd))]]
            facs = sorted(set(facs))
            cand[i] = [s * x for x in facs]
            if len(facs) == 1:
                sure.append((pe, s * facs[0]))
        for i, c in cand.items():
            if len(c) == 1:
                out[i] = c[0]
            elif sure:
                pe = g.at[i, "period_end"]
                ref = min(sure, key=lambda t: abs((t[0] - pe).days))[1]
                out[i] = min(c, key=lambda x: abs(np.log(x / ref)))
            # 迷わない期が1つも無い会社は使わない（NaN）
    return out


def load_metrics(cfg: dict) -> pd.DataFrame:
    """財務の表。同じ会社・同じ期は、最初に出た報告書の値を使う（後から直された値をなるべく避ける）。"""
    from kabuscout import edinet
    _, met_p, _ = edinet._paths(cfg)
    parts = [pd.read_parquet(p) for p in (met_p, edinet._repo_metrics()) if p.exists()]
    m = pd.concat(parts, ignore_index=True).dropna(subset=["period_end", "filed"])
    m["filed_d"] = pd.to_datetime(m["filed"].astype(str).str[:10])
    return m.sort_values(["filed_d", "docID"]).drop_duplicates(["code", "period_end"], keep="first").reset_index(drop=True)


def fundamentals(cfg: dict, close: pd.DataFrame, splits: pd.DataFrame, fix_splits: bool = True) -> dict[str, pd.DataFrame]:
    """日付×銘柄の財務の特徴量。株価（分割調整後の終値）の分は毎日計算し直す。fix_splits=False は直す前（影響を測るため）。"""
    f = load_metrics(cfg)
    f = f[f["code"].isin(set(close.columns))].sort_values(["code", "period_end"]).reset_index(drop=True)
    ev = split_events(splits)
    if fix_splits:
        f["n"] = shares_today(f, ev)
    else:
        f["n"] = [(p / e if e and p / e > 0 else np.nan) * factor_after(ev, c, d)
                  for p, e, c, d in zip(f["profit"], f["eps"], f["code"], f["filed_d"])]
    raw_n = f["profit"] / f["eps"]
    f["equity"] = f["bps"] * raw_n                # 純資産の総額（1株純資産 × 同じ基準の株数）
    g = f.groupby("code")
    year = (f["period_end"] - g["period_end"].shift(1)).dt.days.between(330, 400)
    f["sales_g"] = (f["sales"] / g["sales"].shift(1) - 1).where(year & (g["sales"].shift(1) > 0)).clip(-0.9, 3)
    f["dprof"] = ((f["profit"] - g["profit"].shift(1)) / f["sales"].where(f["sales"] > 0)).where(year).clip(-0.5, 0.5)
    f["known"] = f["period_end"] + pd.Timedelta(days=LAG_DAYS)
    idx, cols = close.index, close.columns
    pos, ci = idx.searchsorted(f["known"].to_numpy()), cols.get_indexer(f["code"])
    ok = pos < len(idx)
    if not ok.all():
        f, pos, ci = f[ok], pos[ok], ci[ok]

    def wide(v: pd.Series) -> pd.DataFrame:
        a = np.full((len(idx), len(cols)), np.nan)
        m = v.notna().to_numpy()
        a[pos[m], ci[m]] = v.to_numpy("float64")[m]
        return pd.DataFrame(a, index=idx, columns=cols).ffill(limit=400)

    mcap = close * wide(f["n"])
    out = {"ep": wide(f["profit"]) / mcap, "bp": wide(f["equity"]) / mcap, "sp": wide(f["sales"]) / mcap,
           "roe": wide(f["roe"]), "eqr": wide(f["equity_ratio"]), "sales_g": wide(f["sales_g"]), "dprof": wide(f["dprof"])}
    return {k: v.replace([np.inf, -np.inf], np.nan).astype("float32") for k, v in out.items()}


# ---------------------------------------------------------------- 株価の誤りの直し
# 東証の制限値幅（基準値段がこの値未満なら、1日の動きは上下この円まで）。https://www.jpx.co.jp/equities/trading/domestic/06.html
_LIM = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700), (7000, 1000),
        (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000), (70000, 10000), (100000, 15000), (150000, 30000),
        (200000, 40000), (300000, 50000), (500000, 70000), (700000, 100000), (1000000, 150000), (1500000, 300000), (2000000, 400000),
        (3000000, 500000), (5000000, 700000), (7000000, 1000000), (10000000, 1500000)]
_EDGE, _WIDE = np.array([a for a, _ in _LIM], float), np.array([b for _, b in _LIM] + [3000000], float)


def limit_width(price):
    return _WIDE[np.searchsorted(_EDGE, price, side="right")]


_CLEAN = np.array([1 / x for x in (2, 3, 4, 5, 6, 10, 20, 30, 50, 100, 200, 300, 500, 1000)])


def _reach(p: float, days: int, up: bool, margin: float) -> float:
    """p から days 営業日で行ける一番遠い値段（毎日、制限値幅の margin 倍ずつ動いたとして）。"""
    for _ in range(min(int(days), 15)):
        w = float(limit_width(p)) * margin
        p = p + w if up else max(p - w, 0.0)
    return p


def _stop_high(c, fac) -> bool:
    """続いた終値の並びが、どの日もストップ高（前の終値からの上げが制限値幅の 0.95倍以上）か。"""
    raw = c[:-1] * fac[:-1]                     # 前の日の実際の株価
    return bool((raw * (c[1:] / c[:-1] - 1) >= 0.95 * limit_width(raw)).all())


def repair_prices(o, h, l, c, v, fac, div=None, back: int = 12):
    """制限値幅では行けない終値の動きは、実際には起こらないので「データの誤り」とみなして直す（配列は書き換える）。

    - 動きは実際の株価（調整後 × fac）で測る。値が付かなかった日（出来高0）が続いた後は、その日数の分だけ幅を足す（張り付きの後の動きを誤りにしない）
    - 2日続けてストップ高で終わった次の日は、取引所が値幅を4倍に広げるので、4.2倍まで本当の動きとみなす（6072 の 2026-02-13、328 → 648円）
    - 制限値幅の1.6倍ずつでも届かない動きが、back 営業日以内に元の水準へ戻る → 誤った足とみなして欠損にする
    - 戻らない場合は、上げは1.6倍ずつでも届かないとき、下げは次のどれかのときだけ誤りとみなす:
      比率がちょうど 1/2・1/3・1/10 など（分割の調整もれ）／売買が3日以上止まって値段も変わらず、再開で 40% 以上変わった（経営統合による入れ替わり）／
      出来高0なのに値段だけ変わった／制限値幅の4.2倍ずつでも届かない
      → 段差より前の調整後の株価を、後の水準につなぐ（段差の騰落を0にする。実際の株価 = 調整後 × fac は変えない。配当も同じ比率で直し、利回りを変えない）
        出来高は同じ比率で割り、売買代金（株価 × 出来高）を変えない
        ただし、近く（前後8営業日）に同じ比率の分割が記録されているときは、株価の古い分だけが直っていない（しまむら 2026-02）ので、fac と配当には触れない
        （買収の株式併合のような、50倍を超える・1/50 より小さい比率では、配当も直っていないので株価に合わせる）
    段差の後の値を見て直すが、直すのは起こりえない動きだけ。日本航空（2010年1月）やスカイマーク（2015年2月）のような本当の暴落は残る
    （整理銘柄は値幅が広げられるので、下げは4.2倍まで許す）。返す: 直した一覧（列・前の日・後の日・比率・種類）。"""
    T, N = c.shape
    done = []
    for j in range(N):
        k = np.nonzero(np.isfinite(c[:, j]) & (c[:, j] > 0))[0]
        if len(k) < 2:
            continue
        r = c[k[1:], j] / c[k[:-1], j]
        sus = np.nonzero((r > 1.9) | (r < 0.53))[0]          # 1日で 1.9倍以上・0.53倍以下だけを疑う（小さなゆれは残す）
        if not len(sus):
            continue
        vol = np.nan_to_num(v[:, j])
        has_vol = bool((vol > 0).any())
        skip = -1
        for q in sus:
            t0, t1 = int(k[q]), int(k[q + 1])
            if t1 <= skip or not np.isfinite(c[t0, j]) or not np.isfinite(c[t1, j]):
                continue
            still = flat = 0                        # 直前まで続いた、値の付かない日（出来高0）の数と、そのうち値段も同じままだった日の数
            while has_vol and t0 - still > 0 and vol[t0 - still] <= 0:
                still += 1
            while flat < still and c[t0 - flat, j] == c[t0, j]:
                flat += 1
            ratio = float(c[t1, j] / c[t0, j])
            up, days = ratio > 1, (t1 - t0) + min(still, 5)
            p0 = float(c[t0, j] * fac[t0, j])
            p1 = p0 * ratio                         # 分割の日をまたいでも、動きは調整後の比率で測る
            far = _reach(p0, days, up, 1.6)
            swap = flat >= 3 and (up or ratio < 0.6)  # 売買が止まったまま値段が変わらず、再開で大きく変わる = 別の会社への入れ替わり
            if up and not swap and q >= 2 and _stop_high(c[k[q - 2:q + 1], j], fac[k[q - 2:q + 1], j]):
                far = _reach(p0, days, True, 4.2)     # 値幅が4倍に広げられた日
            if not swap and ((p1 <= far) if up else (p1 >= far)):
                continue
            fut = [t for t in range(t1 + 1, min(T, t1 + back + 1)) if np.isfinite(c[t, j])]
            ret = next((t for t in fut if 0.72 < c[t, j] / c[t0, j] < 1.39), None)
            if ret is not None:
                for x in (o, h, l, c):
                    x[t1:ret, j] = np.nan
                done.append((j, t0, t1, ratio, "戻る"))
                skip = ret
                continue
            wrong = up or swap or bool((np.abs(ratio / _CLEAN - 1) < 0.035).any()) or (has_vol and vol[t1] <= 0) \
                or p1 < _reach(p0, days, False, 4.2)
            if wrong:
                f = fac[max(t1 - 8, 0):t1 + 8, j]
                known = bool((np.abs(f[:-1] / f[1:] * ratio - 1) < 0.12).any())       # 近くに同じ比率の分割が記録されている = 株価の古い分だけが直っていない
                for x in (o, h, l, c):
                    x[:t1, j] *= ratio
                v[:t1, j] /= ratio
                if not known:
                    fac[:t1, j] /= ratio
                if div is not None and (not known or not 0.02 < ratio < 50):
                    div[:t1, j] *= ratio
                done.append((j, t0, t1, ratio, "続く"))
    return done


def repair_dividends(div, fac, near: int = 3, side: int = 4):
    """分割の日の配当が、分割の前の単位のまま残っている、はっきりした誤りを直す（配列は書き換える）。例: 日本製鉄 2025-09-29 の 60円（5分割の日。正しくは 12円）。
    そのままだと配当が比率の分だけ多く入り、1年の利回りも高く見えるので、高配当の銘柄と間違えて選ばれる（2026-12-23 の一覧の阿波銀行）。

    直すのは、分割の前後3営業日の配当で、前の4回のどれよりも 2.2倍を超えて多く、分割の比率で割ると 1.6倍以内に入るもの。
    後の配当があるときは、割った額の方が後の4回にも近いときだけ（分割と同時の増配を、誤りと間違えないため。実際の額はその時に会社が発表しているので、
    値動きの先読みにはならない）。小さなずれ（2分割の多く）は増配と区別できないので、そのまま残す。返す: 直した一覧（列・日・比率・前の額・後の額）。"""
    off = lambda x, others: float(np.abs(np.log(x / others)).min())  # noqa: E731
    done = []
    for j in np.nonzero((div > 0).sum(axis=0) >= 2)[0]:
        f, k = fac[:, j], np.nonzero(div[:, j] > 0)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = f[:-1] / f[1:]
        for i in np.nonzero(ratio > 1.2)[0] + 1:
            r = float(ratio[i - 1])
            for n in np.nonzero(np.abs(k - i) <= near)[0]:
                x, old, new = float(div[k[n], j]), div[k[max(0, n - side):n], j], div[k[n + 1:n + 1 + side], j]
                if len(old) and x > 2.2 * old.max() and off(x / r, old) < np.log(1.6) and (not len(new) or off(x / r, new) < off(x, new)):
                    div[k[n], j] = x / r
                    done.append((int(j), int(k[n]), r, x, x / r))
    return done


# ---------------------------------------------------------------- ゆっくりした特徴量（1年より長い動き。autotrade の30本は長くて250営業日）
def slow_features(h: pd.DataFrame, c: pd.DataFrame, v: pd.DataFrame, div: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """ret500・ret750: 2年・3年の騰落／ltrev: 直近1年を除く3年の騰落（長期の逆張り）／vol250: 1年の値動きの大きさ／hi750: 3年の高値からの距離
    turn_chg: 売買代金の20日平均÷1年平均／div_chg: 直近1年の配当÷その前の1年の配当／seas60: 1〜3年前の同じ時期の60営業日の騰落の平均（季節性）"""
    lc = np.log(c.ffill(limit=5))
    r = lc.diff()
    t = c * v
    f = {"ret500": lc - lc.shift(500), "ret750": lc - lc.shift(750), "ltrev": lc.shift(250) - lc.shift(750),
         "vol250": r.rolling(250, min_periods=200).std(), "hi750": c / h.rolling(750, min_periods=400).max() - 1,
         "turn_chg": np.log(t.rolling(20, min_periods=16).mean() / t.rolling(250, min_periods=200).mean())}
    if div is not None:
        d = div.reindex(index=c.index, columns=c.columns).fillna(0.0)
        a = d.rolling(250, min_periods=1).sum()
        b = a.shift(250)
        f["div_chg"] = (a / b.where(b > 0)).clip(0, 5)
    else:
        f["div_chg"] = c * np.nan
    parts = [(lc.shift(250 * k - 60) - lc.shift(250 * k)) for k in (1, 2, 3)]
    n = sum(p.notna().astype("float32") for p in parts)
    f["seas60"] = sum(p.fillna(0.0) for p in parts) / n.where(n > 0)
    return {k: x.replace([np.inf, -np.inf], np.nan).astype("float32") for k, x in f.items()}


# ---------------------------------------------------------------- 学習表と値段の表
@dataclass
class Mkt:
    """値段の表（T×N）。口座は「分割調整後の株価 × 分割調整後の株数」で持つので、分割の日に何もしなくてよい。"""
    cal: pd.DatetimeIndex
    codes: np.ndarray
    o: np.ndarray        # 分割調整後の始値
    c: np.ndarray        # 分割調整後の終値（最後の値で埋めたもの）
    seen: np.ndarray     # その日に終値があったか
    fac: np.ndarray      # 実際の株価 = 調整後 × fac
    div: np.ndarray      # 分割調整後の1株配当（権利落ち日、無い日は0）
    can: np.ndarray      # その日の寄付・引けで売買できるか（出来高あり・値幅あり）
    turn20: np.ndarray
    sector: np.ndarray


def forward_total_return(o: pd.DataFrame, c: pd.DataFrame, div: pd.DataFrame | None, H: int) -> pd.DataFrame:
    """翌営業日の寄付で買い、H 営業日後の寄付で売ったときの騰落率（間に権利落ちした配当を含む）。"""
    r = o.shift(-1 - H) / o.shift(-1)
    if div is not None:
        g = np.log1p((div.fillna(0) / c.shift(1).ffill()).clip(0, 0.3)).cumsum()   # 権利落ち日の前日の終値に対する配当
        r = r * np.exp(g.shift(-1 - H) - g.shift(-1))  # 買った日が権利落ち日ならその配当は受け取れない。売る日が権利落ち日なら受け取れる
    return r - 1


def load_prices(cfg: dict, start: str, end: str | None, repair: bool = True):
    """autotrade.data.load_panel と同じ表（休場日を外す・暦は日経平均から）。repair なら、clean_panel の代わりに repair_prices で直す
    （clean_panel は段差の後の数日を欠損にするだけで、段差そのものの騰落は残る。本当の暴落の数日も欠損になる）。"""
    from autotrade import data as AD
    from kabuscout import data as KD
    KD.PriceStore.split_factor = split_factor
    read_schema_once()
    keep = KD.clean_panel
    if repair:
        KD.clean_panel = lambda p: p
    try:
        px, mkt, fac, _, div = AD.load_panel(cfg, start, end)
    finally:
        KD.clean_panel = keep
    drop = [c for c in fac.columns if c in NOT_STOCKS]
    if drop:
        px, fac = {k: x.drop(columns=drop) for k, x in px.items()}, fac.drop(columns=drop)
        div = div.drop(columns=[c for c in drop if c in div.columns]) if div is not None else None
    fixes = []
    if repair:
        a = {k: px[k].to_numpy("float64", copy=True) for k in ("open", "high", "low", "close")}
        for x in a.values():
            x[~(x > 0)] = np.nan
        f = fac.to_numpy("float64", copy=True)
        idx, cols = fac.index, fac.columns
        dv = div.reindex(index=idx, columns=cols).to_numpy("float64", copy=True) if div is not None else None
        vol = px["volume"].to_numpy("float64", copy=True)
        fixes = repair_prices(a["open"], a["high"], a["low"], a["close"], vol, f, dv)
        px = {**px, "volume": pd.DataFrame(vol, index=px["volume"].index, columns=px["volume"].columns).astype(px["volume"].dtypes.iloc[0])}
        if dv is not None:
            unit = repair_dividends(dv, f)
            log.info("分割の前の単位のままの配当を直した: %d件 %s", len(unit), [(cols[j], str(idx[t].date()), round(x, 2), round(y, 2)) for j, t, _, x, y in unit][-12:])
        div = pd.DataFrame(dv, index=idx, columns=cols) if div is not None else None
        px = {**px, **{k: pd.DataFrame(x, index=idx, columns=cols).astype("float32") for k, x in a.items()}}
        fac = pd.DataFrame(f, index=idx, columns=cols)
        fixes = [(cols[j], idx[t0], idx[t1], r, w) for j, t0, t1, r, w in fixes]
        log.info("株価の誤りを直した: %d件（%d銘柄、うち戻る誤り %d件）", len(fixes), len({x[0] for x in fixes}), sum(x[4] == "戻る" for x in fixes))
    return px, mkt, fac, div, fixes


def build(cfg: dict, horizons=(60,), start: str = "2002-01-01", end: str | None = None, events: bool = False,
          fix_splits: bool = True, repair: bool = True, slow: bool = False, fund: bool = True):
    """返す: dict(X, names, ii, jj, elig, y{H}) と Mkt。autotrade.data.build_core と同じ対象・同じ値の作り方。"""
    from autotrade import data as AD, features as F
    from kabuscout.data import PriceStore
    t0 = time.time()
    px, mkt, fac, div, fixes = load_prices(cfg, start, end, repair)
    o, h, l, c, v = (px[k] for k in ("open", "high", "low", "close", "volume"))
    sec = AD.sectors(cfg)
    feats = F.price_features(o, h, l, c, v, mkt, sec, div)
    names = list(F.PRICE_FEATURES)
    if fund:
        feats.update(fundamentals(cfg, c, PriceStore(cfg["data"]["price_dir"])._raw("splits"), fix_splits))
        names += FUND
    if slow:
        feats.update(slow_features(h, c, v, div))
        names += SLOW
    if events:
        feats.update(F.event_features(cfg, c, v, mkt))
        names += list(F.EVENT_FEATURES)
    u = AD.Universe()
    hist = c.notna().rolling(u.min_history, min_periods=1).sum()
    base = c.notna() & (v > 0) & (hist >= u.min_history * 0.9)
    score_mask = (base & (feats["turn20"] >= u.score_turnover)).to_numpy()
    elig = (base & (feats["turn20"] >= u.min_turnover) & ((c * fac) >= u.min_price))
    ii, jj = np.nonzero(score_mask)
    X = np.empty((len(ii), len(names)), dtype="float32")
    sm = pd.DataFrame(score_mask, index=c.index, columns=c.columns)
    turn20 = feats["turn20"].to_numpy("float64")
    for k, n in enumerate(names):
        X[:, k] = feats.pop(n).where(sm).rank(axis=1, pct=True).to_numpy("float32")[ii, jj]     # 使い終わった表は捨てる（メモリの節約）
    out = dict(X=X, names=names, ii=ii.astype("int32"), jj=jj.astype("int32"), elig=elig.to_numpy()[ii, jj], fixes=fixes)
    for H in horizons:
        fwd = forward_total_return(o, c, div, H).where(elig)
        out[f"y{H}"] = fwd.rank(axis=1, pct=True).to_numpy("float32")[ii, jj]
        out[f"r{H}"] = fwd.to_numpy("float32")[ii, jj]
    ff = c.ffill()
    m = Mkt(cal=c.index, codes=np.array(c.columns), o=o.to_numpy("float64"), c=ff.to_numpy("float64"), seen=c.notna().to_numpy(),
            fac=fac.to_numpy("float64"), div=(div.fillna(0).to_numpy("float64") if div is not None else np.zeros(c.shape)),
            can=((v > 0) & (h > l) & o.notna()).to_numpy(), turn20=turn20,
            sector=sec.reindex(c.columns).fillna("?").to_numpy())
    log.info("表: %d日×%d銘柄、学習の行 %d（新規に買える行 %d）、%.0f秒", *c.shape, len(ii), int(out["elig"].sum()), time.time() - t0)
    return out, m


def to_wide(d: dict, val: np.ndarray, m: Mkt) -> np.ndarray:
    a = np.full((len(m.cal), len(m.codes)), np.nan, dtype="float32")
    a[d["ii"], d["jj"]] = val
    return a


# ---------------------------------------------------------------- 学ぶ答え
def label(d: dict, kind: str, H: int, sector: np.ndarray | None = None) -> np.ndarray:
    """学ぶ答え（0 を中心にした値。新規に買える行だけ、ほかは NaN）。r{H} = H 日先までの配当込みの騰落。

    rank: その日の中での順位（−0.5〜+0.5）
    vol : 変動率（vol60）の5つの帯に分け、その帯の中での順位（低変動の銘柄に偏らないように）
    clip: その日の両端1%で切った騰落を、その日の平均との差 ÷ その日のばらつき（大きく上がる銘柄を区別する）
    res : 両端1%で切った騰落から、その日の業種（33業種）・値動きの大きさ・ベータ・売買代金で説明できる分を引いた残りの順位
          （60日先の騰落は業種や型の流行に左右され、独立な標本が1年に4回ほどしか無い。銘柄ごとの分だけにすると標本が増える）"""
    if kind == "rank":
        return d[f"y{H}"] - np.float32(0.5)
    r = d[f"r{H}"]
    k = np.nonzero(d["elig"] & np.isfinite(r))[0]
    out = np.full(len(r), np.nan, dtype="float32")
    x = pd.DataFrame({"i": d["ii"][k], "r": r[k].astype("float64")})
    if kind == "vol":
        v = d["X"][:, d["names"].index("vol60")][k]
        x["b"] = np.clip(np.floor(np.nan_to_num(v, nan=0.5) * 5), 0, 4).astype(int)
        g = x.groupby(["i", "b"])["r"]
        out[k] = ((g.rank() - 0.5) / g.transform("size") - 0.5).to_numpy("float32")
    elif kind == "clip":
        g = x.groupby("i")["r"]
        q = g.quantile([0.01, 0.99]).unstack()
        x["r"] = x["r"].clip(x["i"].map(q[0.01]), x["i"].map(q[0.99]))
        g = x.groupby("i")["r"]
        out[k] = ((x["r"] - g.transform("mean")) / g.transform("std").clip(lower=1e-4)).to_numpy("float32")
    elif kind == "res":
        S = pd.factorize(sector)[0][d["jj"][k]]
        Z = np.nan_to_num(np.column_stack([d["X"][:, d["names"].index(n)][k] for n in ("vol60", "beta120", "turn_log")]), nan=0.5).astype("float64")
        r, res = x["r"].to_numpy(), np.empty(len(k))
        cut = np.nonzero(np.diff(x["i"].to_numpy()))[0] + 1       # 行は日付の順に並んでいる
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(k)]):
            lo, hi = np.quantile(r[a:b], [0.01, 0.99])
            y, s = np.clip(r[a:b], lo, hi), S[a:b]
            n = np.bincount(s).clip(min=1)
            dm = lambda v: v - (np.bincount(s, v) / n)[s]          # 業種の平均を引く
            zz = np.column_stack([dm(Z[a:b, q]) for q in range(3)])
            yy = dm(y)
            res[a:b] = yy - zz @ np.linalg.lstsq(zz, yy, rcond=None)[0]
        out[k] = (pd.Series(res).groupby(x["i"]).rank(pct=True) - 0.5).to_numpy("float32")
    else:
        raise ValueError(kind)
    return out


# ---------------------------------------------------------------- 学習（1年ずつ）
def walk_forward(d: dict, m: Mkt, target, horizon: int, start_year: int, end_year: int, seed: int = 0, every: int = 10,
                 cols: list[str] | None = None, params: dict | None = None, min_train_days: int = 500) -> np.ndarray:
    """年ごとに学び直して、その年の全行に点数を付ける（autotrade.model.walk_forward と同じ考え方。学習日は every 日おき、種ごとにずらす）。
    target: "y60" のような順位の列の名前か、label() の配列（0 を中心にした値）。"""
    from autotrade.model import make_model
    names = d["names"]
    k = [names.index(c) for c in (cols or names)]
    years = m.cal.year.to_numpy()
    y, ii = (d[target] - np.float32(0.5) if isinstance(target, str) else target), d["ii"]
    out = np.full(len(ii), np.nan, dtype="float32")
    for yr in range(start_year, end_year + 1):
        first = int(np.searchsorted(m.cal, pd.Timestamp(f"{yr}-01-01")))
        if first >= len(m.cal) or first < min_train_days:
            continue
        purge = first - (horizon + 2)     # 正解の期間（H+1営業日）がテストの年にかからないように
        tr = (ii < purge) & d["elig"] & np.isfinite(y) & (ii % every == seed % every)
        te = years[ii] == yr
        if not te.any():
            continue
        mod = make_model(params, seed).fit(d["X"][tr][:, k], y[tr])
        out[te] = mod.predict(d["X"][te][:, k])
    return out


def rank_mean(parts: list[np.ndarray]) -> np.ndarray:
    """いくつかの点数（T×N）を、日ごとの順位（0〜1）にそろえて平均する。"""
    r = [pd.DataFrame(p).rank(axis=1, pct=True).to_numpy("float32") for p in parts]
    return np.nanmean(np.stack(r), axis=0) if len(r) > 1 else r[0]


def smooth(p: np.ndarray, n: int) -> np.ndarray:
    """点数（T×N）を日ごとの順位にそろえ、直近 n 営業日（その日を含む）で平均する。その日に点数が無い銘柄は点数なしのまま。"""
    r = pd.DataFrame(p).rank(axis=1, pct=True)
    a = r.rolling(n, min_periods=max(1, n // 2)).mean().to_numpy("float32")
    a[~np.isfinite(p)] = np.nan
    return a


# ---------------------------------------------------------------- 口座
@dataclass
class Rule:
    n: int = 20                 # 持つ銘柄の数
    every: int = 20             # 入れ替えの間隔（営業日）
    offset: int = 0             # 始める日のずらし（営業日）
    keep: int = 80              # この順位以内なら持ち続ける
    depth: int = 100            # 新しく買うときに見る順位の深さ
    buy: str = "next_open"      # 買いの約定: next_open=売りの次の朝の寄付 / same_open=売りと同じ寄付 / same_close=売りの日の引け
    cost: float = 0.002         # 往復の取引コスト
    lot: int = 1
    capital: float = 1_000_000
    even_cash: bool = True      # 現金が足りないとき、買う銘柄に等しく分ける（False は autotrade と同じ順に使い切る）
    dividends: bool = True
    sector_cap: int = 0         # 同じ業種は何銘柄まで（0 は制限なし）
    min_hold: int = 0           # 買ってからこの回数の入れ替えまでは順位では売らない
    reserve: bool = False       # True: 買いの注文は「株数 × 値幅の上限の値段」で余力を押さえられる（SBI の S株の成行）。入り切らない分は次の晩に注文する

    def to_dict(self):
        return asdict(self)


def simulate(m: Mkt, score: np.ndarray, elig: np.ndarray, r: Rule, start: str, end: str, lengths=None, rng=None) -> dict:
    """1日ずつ進める口座。score: T×N（NaN は点数なし）。elig: T×N の新しく買ってよいか。
    lengths と rng を渡すと「くじ引き」: 買う銘柄は対象から乱数で選び、持つ長さ（入れ替えの回数）は lengths から引く。"""
    i0, i1 = int(m.cal.searchsorted(pd.Timestamp(start))), int(m.cal.searchsorted(pd.Timestamp(end), side="right"))
    half = r.cost / 2
    cash, pos = float(r.capital), {}         # pos: 列 → [分割調整後の株数, 取得価格（調整後・コスト込み）, 買った日, 入れ替えの回数, 持つ長さ]
    sells: set[int] = set()                  # 売りの注文（寄らなければ翌日に回す）
    buys: list[tuple[int, float]] = []       # 買いの注文（列, 調整後の株数）
    want_buy = -1                            # 買いを決める日
    eq, inv, trades, turn, orders = np.empty(i1 - i0), np.empty(i1 - i0), [], {}, []
    missing: dict[int, int] = {}

    def value(i):
        return sum(p[0] * m.c[i, j] for j, p in pos.items())

    def fill_buy(i, px):
        nonlocal cash
        for j, u in buys:
            p = px[i, j]
            if not (m.can[i, j] and p > 0) or j in pos:
                continue                     # 寄らなかった買いは取り消し
            fp, lot_u = p * (1 + half), r.lot * m.fac[i, j]
            u = min(u, np.floor(cash / fp / lot_u + 1e-9) * lot_u)
            if u <= 0:
                continue
            cash -= u * fp
            pos[j] = [u, fp, i, 0, int(rng.choice(lengths)) if rng is not None else 0]
            y = m.cal[i].year
            turn[y] = turn.get(y, 0.0) + u * fp
        buys.clear()

    def sell(i, j, p, why):
        nonlocal cash
        u, e, d0, k, _ = pos.pop(j)
        fp = p * (1 - half)
        cash += u * fp
        trades.append((j, d0, i, e, fp, u, why))

    def decide_buys(i) -> bool:
        """i 日の引け後の点数で、空いた枠に買う銘柄と株数を決める。返す: 余力が押さえられて、次の晩に回した注文があるか。"""
        slots = r.n - len(pos) if r.buy == "next_open" else r.n - (len(pos) - len(sells))
        if slots <= 0:
            return False
        s = score[i]
        ok = elig[i] & np.isfinite(s)
        cand = np.nonzero(ok)[0]
        cand = rng.permutation(cand) if rng is not None else cand[np.argsort(-s[cand], kind="stable")]
        if rng is None:                      # 深さは、持っている銘柄も数えた順位で切る（autotrade と同じ）
            hv = np.array([j for j in pos if np.isfinite(s[j]) and not ok[j]], dtype=int)
            if len(hv):
                allc = np.concatenate([cand, hv])
                allc = allc[np.argsort(-s[allc], kind="stable")][:r.depth]
                cand = allc[ok[allc]]
            else:
                cand = cand[:r.depth]
        equity = cash + value(i)
        avail = cash + (0.0 if r.buy == "next_open" else sum(pos[j][0] * m.c[i, j] * (1 - half) for j in sells))
        cap = equity / r.n
        if r.even_cash:
            cap = min(cap, avail / slots)
        cnt = {}
        if r.sector_cap:
            for j in pos:
                if j not in sells:
                    cnt[m.sector[j]] = cnt.get(m.sector[j], 0) + 1
        for j in cand:
            if slots <= 0:
                break
            if j in pos or not m.seen[i, j]:
                continue
            if r.sector_cap and cnt.get(m.sector[j], 0) >= r.sector_cap:
                continue
            raw = m.c[i, j] * m.fac[i, j]    # 実際の株価
            n = np.floor(min(cap, avail) / (raw * (1 + half)) / r.lot + 1e-9) * r.lot
            need = raw * (1 + half)          # 1株の注文に使う余力
            if r.reserve:
                need = raw + float(limit_width(raw))
                if n * need > avail:
                    if buys:
                        return True
                    n = np.floor(avail / need / r.lot + 1e-9) * r.lot       # 1つも入り切らなければ、株数を減らして出す
            if n <= 0:
                continue
            buys.append((int(j), n * m.fac[i, j]))   # 調整後の株数 = 実際の株数 × fac
            avail -= n * need
            cnt[m.sector[j]] = cnt.get(m.sector[j], 0) + 1
            slots -= 1
        return False

    for i in range(i0, i1):
        # 1) 配当（前の日の引けから持っていた分だけ、権利落ち日に受け取る）
        if r.dividends and pos:
            cash += sum(p[0] * m.div[i, j] for j, p in pos.items() if m.div[i, j] > 0)
        # 2) 寄付: 売り → （同じ寄付で買う形なら）買い
        had_sells = bool(sells)
        for j in list(sells):
            if m.can[i, j]:
                sell(i, j, m.o[i, j], "順位")
                sells.discard(j)
        if buys and r.buy in ("same_open", "next_open"):
            fill_buy(i, m.o)
        # 3) 引け
        if buys and r.buy == "same_close":
            fill_buy(i, m.c)
        for j in list(pos):                  # 値段が6営業日以上途切れた銘柄は、最後の終値で現金にする
            missing[j] = 0 if m.seen[i, j] else missing.get(j, 0) + 1
            if missing[j] >= 6:
                sell(i, j, m.c[i, j], "途切れ")
                sells.discard(j)
        v = value(i)
        eq[i - i0], inv[i - i0] = cash + v, v / (cash + v)
        if i + 1 >= i1:
            break
        # 4) 夜: 判断
        k = i - i0 - r.offset
        if k >= 0 and k % r.every == 0 and np.isfinite(score[i]).any():
            s = score[i]
            pool = np.nonzero(np.isfinite(s) & elig[i])[0]
            held = np.array(list(pos), dtype=int)
            extra = held[np.isfinite(s[held]) & ~elig[i, held]] if len(held) else held
            allc = np.concatenate([pool, extra]).astype(int)
            rk = {int(j): q for q, j in enumerate(allc[np.argsort(-s[allc], kind="stable")])}
            for j, p in pos.items():
                p[3] += 1
                if rng is not None:
                    if p[3] >= p[4]:
                        sells.add(j)
                elif rk.get(j, 10 ** 9) >= r.keep and p[3] > r.min_hold:
                    sells.add(j)
            orders.append(len(sells))
            if r.buy == "next_open":
                want_buy = i + 1 if sells else i  # 売りが無ければ、その夜に買いを出せる
            else:
                want_buy = i
            again = 3                        # 余力が押さえられて残った買いを、次の晩に回す回数の上限
        if want_buy == i:
            more = decide_buys(i)
            want_buy = i + 1 if more and again > 0 else -1
            again -= 1
        del had_sells
    out = pd.Series(eq, index=m.cal[i0:i1])
    tr = pd.DataFrame(trades, columns=["j", "i0", "i1", "e", "x", "u", "why"])
    return dict(eq=out, inv=pd.Series(inv, index=out.index), trades=tr, bought=turn, sells_per_reb=orders, open=dict(pos))


# ---------------------------------------------------------------- 物差し
def month_ends(cal: pd.DatetimeIndex) -> np.ndarray:
    p = cal.to_period("M")
    return np.nonzero(np.r_[p[1:] != p[:-1], True])[0]


def ew_monthly(m: Mkt, elig: np.ndarray, start: str, end: str, group: np.ndarray | None = None) -> pd.Series:
    """対象の銘柄の等金額（配当込み・コストなし）: 前の月末に対象だった銘柄を等しく買い、1か月そのまま持つ。"""
    me = month_ends(m.cal)
    g = np.cumsum(np.log1p(np.clip(np.nan_to_num(m.div / np.vstack([m.c[:1], m.c[:-1]])), 0, 0.3)), axis=0)
    rows = {}
    for a, b in zip(me[:-1], me[1:]):
        d = m.cal[b]
        if d < pd.Timestamp(start) or d > pd.Timestamp(end) + pd.Timedelta(days=31):
            continue
        k = np.nonzero(elig[a] & (group[a] if group is not None else True))[0]
        if len(k):
            rows[d.to_period("M")] = float(np.nanmean(m.c[b, k] / m.c[a, k] * np.exp(g[b, k] - g[a, k])) - 1)
    return pd.Series(rows)


def monthly(eq: pd.Series) -> pd.Series:
    e = eq.groupby(eq.index.to_period("M")).last()
    return e / np.r_[eq.iloc[0], e.to_numpy()[:-1]] - 1


def nw_t(x, lag: int = 3) -> float:
    """平均が0より大きいかの t（Newey–West）。"""
    x = np.asarray(pd.Series(x).dropna(), dtype="float64")
    n = len(x)
    if n < 6:
        return float("nan")
    e = x - x.mean()
    s = (e @ e) / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def cagr(eq: pd.Series) -> float:
    return float((eq.iloc[-1] / eq.iloc[0]) ** (365.25 / max((eq.index[-1] - eq.index[0]).days, 1)) - 1)


def summary(res: dict, ew: pd.Series, capital: float = 1_000_000) -> dict:
    from kabuscout.backtest import after_tax
    eq = res["eq"]
    mo = monthly(eq)
    ex = (mo - ew.reindex(mo.index)).dropna()
    yr = eq.groupby(eq.index.year).last()
    yr = yr / np.r_[eq.iloc[0], yr.to_numpy()[:-1]] - 1
    first = eq.groupby(eq.index.year).first()
    to = pd.Series(res["bought"]).reindex(first.index).fillna(0) / first
    tr = res["trades"]
    return dict(cagr=cagr(eq), after_tax=after_tax(eq), dd=float((eq / eq.cummax() - 1).min()), worst=float(yr.min()),
                excess=float(ex.mean() * 12), t=nw_t(ex), turnover=float(to.iloc[1:].mean()), turnover_max=float(to.iloc[1:].max()),
                inv=float(res["inv"].mean()), trades=len(tr), win=float((tr["x"] > tr["e"]).mean()) if len(tr) else np.nan,
                hold=float((tr["i1"] - tr["i0"]).mean()) if len(tr) else np.nan)


def nisa_capped(res: dict, m: Mkt, cap: float = NISA_YEAR, rate: float = 0.20315) -> float:
    """参考の年率: 1年の買い付けのうち、早い順に cap 円までは NISA（非課税）、超えた分は特定口座とみなす。
    特定口座の分は、売った年ごとに損益を合わせて税を引く（損失は3年まで繰り越す。最後まで持っていた分は最後の日に売ったとみなす。配当の税は数えない）。"""
    eq, tr = res["eq"], res["trades"][["j", "i0", "i1", "e", "x", "u"]].copy()
    last = int(m.cal.searchsorted(eq.index[-1]))
    held = [(j, q[2], last, q[1], m.c[last, j], q[0]) for j, q in res["open"].items()]
    if held:
        tr = pd.concat([tr, pd.DataFrame(held, columns=tr.columns)], ignore_index=True)
    if not len(tr):
        return cagr(eq)
    tr = tr.sort_values("i0", kind="stable")
    tr["by"], tr["sy"], tr["cost"] = m.cal.year[tr.i0], m.cal.year[tr.i1], tr.u * tr.e
    before = tr.groupby("by")["cost"].cumsum() - tr["cost"]
    tr["out"] = ((before + tr["cost"] - cap).clip(lower=0) / tr["cost"]).clip(upper=1.0)       # この買いのうち枠の外の割合
    gain = (tr.u * (tr.x - tr.e) * tr.out).groupby(tr.sy).sum()
    ye, prev, after, carry = eq.groupby(eq.index.year).last(), float(eq.iloc[0]), float(eq.iloc[0]), []
    for y, v in ye.items():
        k = after / prev                                          # 税を払って小さくなった分だけ、損益も小さい
        after *= float(v) / prev
        prev = float(v)
        g = float(gain.get(y, 0.0)) * k
        carry = [(yy, a) for yy, a in carry if y - yy <= 3 and a > 0]
        if g < 0:
            carry.append((y, -g))
            continue
        for q, (yy, a) in enumerate(carry):
            use = min(g, a)
            g -= use
            carry[q] = (yy, a - use)
        after -= g * rate
    return float((after / eq.iloc[0]) ** (365.25 / max((eq.index[-1] - eq.index[0]).days, 1)) - 1)


def grid(m: Mkt, scores: dict[int, np.ndarray], elig: np.ndarray, r: Rule, start: str, end: str, offsets=(0, 5, 10, 15),
         ew: pd.Series | None = None) -> dict:
    """種 × 始める日のずらしの口座を全部回し、1通りごとの成績と、月ごとの騰落の平均を返す。"""
    ew = ew_monthly(m, elig, start, end) if ew is None else ew
    rows, mos, runs = [], [], []
    for s, sc in scores.items():
        for off in offsets:
            res = simulate(m, sc, elig, replace(r, offset=off), start, end)
            rows.append(dict(seed=s, offset=off, **summary(res, ew)))
            mos.append(monthly(res["eq"]))
            runs.append(res)
    mo = pd.concat(mos, axis=1).mean(axis=1)
    ex = (mo - ew.reindex(mo.index)).dropna()
    return dict(rows=pd.DataFrame(rows), month=mo, excess=ex, runs=runs, ew=ew)


# ---------------------------------------------------------------- 最終版と判定（クラウドで1回だけ。決まりは docs/JOURNAL.md §167）
@dataclass
class Spec:
    kinds: tuple = (("rank", 60),)    # 学ぶ答え（label の種類, 営業日）。2つ以上なら、日ごとの順位の平均
    cols: list | None = None          # 使う特徴量（None は表にある全部。名前の並びを2つ以上並べると、それぞれのモデルの、日ごとの順位の平均）
    every: int = 10                   # 学習日の間引き
    params: dict | None = None        # モデルの設定（None は autotrade.model の既定）
    members: int = 1                  # 1つの種の中で平均するモデルの数
    events: bool = False              # 決算反応・適時開示の9本を足すか
    slow: bool = False                # ゆっくりした特徴量の8本を足すか
    smooth: int = 0                   # 点数を直近何営業日で平均するか（0 はしない）
    rule: Rule = field(default_factory=Rule)


def col_sets(spec: Spec) -> list:
    """特徴量の組の並び（組が1つでも並びにして返す）。"""
    return list(spec.cols) if spec.cols and not isinstance(spec.cols[0], str) else [spec.cols]


def score(d: dict, m: Mkt, spec: Spec, seed: int, y0: int, y1: int, labels: dict | None = None) -> np.ndarray:
    """1つの種の点数（T×N）。members と kinds が1つずつなら、モデルの出力そのもの。"""
    parts = []
    for kind, H in spec.kinds:
        y = labels[kind, H] if labels and (kind, H) in labels else label(d, kind, H, m.sector)
        for cols in col_sets(spec):
            for q in range(spec.members):
                sd = seed + 7 * q         # 学習日のずらしは「種 ÷ every の余り」なので、7ずつずらすと3つのモデルの学習日が重ならない
                parts.append(to_wide(d, walk_forward(d, m, y, H, y0, y1, sd, spec.every, cols, spec.params), m))
    p = parts[0] if len(parts) == 1 else rank_mean(parts)
    return smooth(p, spec.smooth) if spec.smooth else p


def uses_fund(spec: Spec) -> bool:
    return any(c is None or set(c) & set(FUND) for c in col_sets(spec))


def top_by_turnover(m: Mkt, elig: np.ndarray, n: int) -> np.ndarray:
    """その日の対象のうち、売買代金（20日平均）の上位 n。"""
    r = pd.DataFrame(np.where(elig, m.turn20, np.nan)).rank(axis=1, ascending=False)
    return elig & (r.to_numpy() <= n)


def elig_wide(d: dict, m: Mkt) -> np.ndarray:
    e = np.zeros((len(m.cal), len(m.codes)), bool)
    e[d["ii"], d["jj"]] = d["elig"]
    return e


def _plain(fixes) -> list:
    """直した株価の一覧を [銘柄, 始め, 終わり, 比率, 種類] の文字と数の並びにする。"""
    return [[str(c), str(pd.Timestamp(a).date()), str(pd.Timestamp(b).date()), round(float(r), 4), str(w)] for c, a, b, r, w in fixes]


def _ser(x: pd.Series) -> list:
    return [[str(k)[:10], float(v)] for k, v in x.items()]


def account_rows(m: Mkt, sc: np.ndarray, elig: np.ndarray, spec: Spec, start: str, end: str, ew: pd.Series, seed: int, tag: str,
                 cost: float, offsets=(0, 5, 10, 15)) -> tuple[list[dict], list]:
    rows, trades = [], []
    for off in offsets:
        r = replace(spec.rule, offset=off, cost=cost)
        res = simulate(m, sc, elig, r, start, end)
        eq, bought = res["eq"], pd.Series(res["bought"], dtype="float64")
        yr = eq.groupby(eq.index.year).last()
        yr = yr / np.r_[eq.iloc[0], yr.to_numpy()[:-1]] - 1
        first = eq.groupby(eq.index.year).first()
        rows.append(dict(tag=tag, cost=cost, seed=seed, offset=off, **summary(res, ew, r.capital), capped=nisa_capped(res, m), month=_ser(monthly(eq)), years=_ser(yr),
                         bought=_ser(bought), turn=_ser((bought / first).dropna()), nisa_years=int((bought.reindex(first.index).fillna(0) <= NISA_YEAR).sum()),
                         orders=dict(sells_mean=float(np.mean(res["sells_per_reb"])), sells_max=int(max(res["sells_per_reb"]))),
                         held=len(res["open"])))
        trades.append(res["trades"])
    return rows, trades


def indices(cfg: dict, cal: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """比べる指数の月ごとの騰落の元（日ごと、cal の先頭を1とする）。S&P500 は本番の core と同じ作り方（円建て・配当込み・信託報酬0.1%）。
    TOPIX は 1306（配当込み）。1日で±12%を超える動き（2008年10月・2011年3月を除く）は誤りとみなし、日経平均の同じ日の騰落に置き換える（§161 と同じ）。"""
    import yfinance as yf

    from kabuscout import core

    def fetch():
        ix = core.load_indices(cfg)
        q = yf.download(["1306.T", "^N225"], start="2001-12-01", auto_adjust=True, progress=False, group_by="ticker")
        if min(q[k]["Close"].notna().sum() for k in ("1306.T", "^N225")) < 1000 or "S&P500" not in core.index_returns_jpy(ix, cal):
            raise RuntimeError("指数の株価が足りません")
        return ix, q
    for wait in (20, 60, 120, None):                              # ここだけ外と通信する。1回の失敗で判定全体を落とさない
        try:
            ix, raw = fetch()
            break
        except Exception as e:
            if wait is None:
                raise
            log.warning("指数の取得に失敗（%s）。%d秒待ってやり直します", e, wait)
            time.sleep(wait)
    spx = (1 + core.index_returns_jpy(ix, cal)["S&P500"]).cumprod()
    c = pd.DataFrame({k: raw[k]["Close"] for k in ("1306.T", "^N225")})
    c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
    c = c.reindex(cal).ffill()
    r = c.pct_change().fillna(0)
    calm = ~((r.index.year == 2008) & (r.index.month == 10)) & ~((r.index.year == 2011) & (r.index.month == 3))
    bad = (r["1306.T"].abs() > 0.12) & calm
    t = r["1306.T"].where(~bad, r["^N225"])
    log.info("TOPIX(1306): 置き換えた日 %d日 %s", int(bad.sum()), [str(x.date()) for x in r.index[bad]])
    return {"S&P500（円建て・配当込み）": spx, "TOPIX（1306、配当込み）": (1 + t).cumprod()}


def judge_seed(cfg: dict, spec: Spec, seed: int, start: str, end: str | None, extras: bool, lottery: int = 200) -> dict:
    """1つの種の計算。extras なら、指数・等金額・くじ引きも計算する。"""
    d, m = build(cfg, horizons=tuple(sorted({H for _, H in spec.kinds})), end=end, events=spec.events, slow=spec.slow, fund=uses_fund(spec))
    elig = elig_wide(d, m)
    end = end or str(m.cal[-1].date())
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    sc = score(d, m, spec, seed, y0 - (1 if spec.smooth else 0), y1)       # 点数のならしの助走のため、点数は1年前から（口座は start から）
    ew = ew_monthly(m, elig, start, end)
    out = dict(seed=seed, start=start, end=end, last_price=str(m.cal[-1].date()), spec=asdict(spec), fixes=len(d["fixes"]),
               fixes_after=[x for x in _plain(d["fixes"]) if x[2] >= start], rows=[], ew=_ser(ew))
    base = []
    for cost in (0.002, 0.005, 0.0):
        rows, tr = account_rows(m, sc, elig, spec, start, end, ew, seed, "main", cost)
        out["rows"] += rows
        base = base or tr
    big = top_by_turnover(m, elig, 500)
    out["rows"] += account_rows(m, np.where(big | ~elig, sc, np.nan), big, spec, start, end, ew, seed, "top500", 0.002)[0]
    if extras:
        cal = m.cal[(m.cal >= start) & (m.cal <= end)]
        out["index"] = {k: dict(cagr=cagr(v), dd=float((v / v.cummax() - 1).min()), month=_ser(monthly(v))) for k, v in indices(cfg, cal).items()}
        hold = np.concatenate([(t["i1"] - t["i0"]).to_numpy() for t in base])
        lengths = np.maximum(1, np.round(hold / spec.rule.every)).astype(int)
        draws = [simulate(m, sc, elig, replace(spec.rule, offset=int(5 * (q % 4))), start, end, lengths, np.random.default_rng(1000 + q)) for q in range(lottery)]
        out["lottery"] = [dict(cagr=cagr(x["eq"]), dd=float((x["eq"] / x["eq"].cummax() - 1).min())) for x in draws]
    return out


def kabuscout_ai(path: Path, start: str, end: str) -> dict:
    """今の kabuscout の AI（本番の stop_seeds.json の種7つ、往復0.2%）の start〜end の年率。税引き後は backtest.after_tax。"""
    import json

    from kabuscout.backtest import after_tax
    d = json.loads(path.read_text())
    eq = {k: pd.Series({pd.Timestamp(a): float(b) for a, b in v}) for k, v in d["curves"].items()}
    eq = {k: v[(v.index >= pd.Timestamp(start)) & (v.index <= pd.Timestamp(end))] for k, v in eq.items()}
    return dict(end=d["end"], created=d["created"], pool_version=d["pool_version"], pre=[cagr(v) for v in eq.values()], post=[after_tax(v) for v in eq.values()],
                dd=[float((v / v.cummax() - 1).min()) for v in eq.values()])


def series_line(seeds: list[dict]) -> str:
    """月ごとの騰落（28通りの平均・等金額・指数）を1行の JSON にする。後の確かめ用に、判定の表と一緒にログへ出す。"""
    import json
    ex = next(s for s in seeds if "index" in s)
    out = {"等金額": {k: round(v, 5) for k, v in ex["ew"]}}
    for k, v in ex["index"].items():
        out[k[:6]] = {a: round(b, 5) for a, b in v["month"]}
    R = [r for s in seeds for r in s["rows"]]
    for tag, cost in (("main", 0.002), ("top500", 0.002)):
        q = [dict(r["month"]) for r in R if r["tag"] == tag and r["cost"] == cost]
        out[tag] = {k: round(float(np.mean([x[k] for x in q])), 5) for k in q[0]}
    out["口座"] = [[r["tag"], r["cost"], r["seed"], r["offset"], round(r["cagr"], 4), round(r["dd"], 3), round(r["turnover"], 2)] for r in R]
    return json.dumps(out, ensure_ascii=False)


def verdict(seeds: list[dict], ai: dict) -> str:
    """決めた読み方（§167）で表と合否を作る。"""
    R = pd.DataFrame([r for s in seeds for r in s["rows"]])
    ex = next(s for s in seeds if "index" in s)
    ew = pd.Series({pd.Period(k[:7], "M"): v for k, v in ex["ew"]})
    main = {c: R[(R.tag == "main") & (R.cost == c)] for c in (0.002, 0.005, 0.0)}
    mon = lambda g: pd.concat([pd.Series({pd.Period(k[:7], "M"): v for k, v in x}) for x in g["month"]], axis=1).mean(axis=1)
    mo = {c: mon(g) for c, g in main.items()}
    exm = (mo[0.002] - ew).iloc[1:]                              # 最初の月は半端なので落とす
    t = nw_t(exm)
    ai_line = float(np.mean(ai["post"])) + 0.012
    c2, c5 = float(main[0.002].cagr.mean()), float(main[0.005].cagr.mean())
    idx = ex["index"]
    topix = next(v["cagr"] for k, v in idx.items() if k.startswith("TOPIX"))
    spx = next(v["cagr"] for k, v in idx.items() if k.startswith("S&P"))
    ok1, ok2, ok3 = (c2 - ai_line >= 0.03) and (c5 - ai_line >= 0.03), t >= 2.0, c2 >= topix
    P = lambda x: f"{x:+.1%}"
    fx = ex.get("fixes_after", [])
    L = [f"設定 {ex['spec']}", f"commit {ex.get('commit', '?')}、データ {ex.get('data', '?')}、期間の中で直した株価 {len(fx)}件 {fx[:40]}",
         f"期間 {ex['start']}〜{ex['end']}、口座 {len(main[0.002])}通り（種 {sorted(R.seed.unique().tolist())}）、株価の最後 {ex['last_price']}", "",
         "| 比べるもの | 年率 | 最大下落 |", "|---|---|---|"]
    L += [f"| {k}（NISA） | {P(v['cagr'])} | {v['dd']:.0%} |" for k, v in idx.items()]
    ewa = float((1 + ew.iloc[1:]).prod() ** (12 / (len(ew) - 1)) - 1)
    L.append(f"| 対象の等金額（配当込み、月ごと、コストなし） | {P(ewa)} | {float(((1 + ew).cumprod() / (1 + ew).cumprod().cummax() - 1).min()):.0%}（月末） |")
    for c, name in ((0.002, "新しい仕組み（NISA、往復0.2%）"), (0.005, "同（往復0.5%）"), (0.0, "同（往復0%）")):
        g = main[c]
        L.append(f"| **{name}** | **{P(g.cagr.mean())}**（{P(g.cagr.min())}〜{P(g.cagr.max())}） | 平均 {g.dd.mean():.0%}・最悪 {g.dd.min():.0%} |")
    g = main[0.002]
    L.append(f"| 参考: 同・元手100万円で、年240万円を超えた買い付けの分だけ税を払う | {P(g.capped.mean())} | |")
    L.append(f"| 同・特定口座（往復0.2%、税引後） | {P(g.after_tax.mean())} | |")
    h = R[R.tag == "top500"]
    L.append(f"| 参考 H1: 売買代金の上位500だけ（往復0.2%） | {P(h.cagr.mean())}（{P(h.cagr.min())}〜{P(h.cagr.max())}） | 平均 {h.dd.mean():.0%}・最悪 {h.dd.min():.0%} |")
    lo = pd.DataFrame(ex["lottery"])
    L.append(f"| 参考: くじ引き {len(lo)}回（同じ回転、往復0.2%） | {P(lo.cagr.mean())}（5%〜95%: {P(lo.cagr.quantile(.05))}〜{P(lo.cagr.quantile(.95))}） | 平均 {lo.dd.mean():.0%} |")
    L.append(f"| 今の kabuscout の AI（種7つ、往復0.2%、配当なし） | 税引前 {P(np.mean(ai['pre']))}・税引後 {P(np.mean(ai['post']))} | 最悪 {min(ai['dd']):.0%}（週ごと） |")
    pct = float((lo.cagr < c2).mean())
    L += ["", f"くじ引きのうち、新しい仕組みの平均（{P(c2)}）より下: {pct:.0%}",
          "種ごとの年率（往復0.2%、ずらし4通りの平均）: " + "、".join(f"種{s} {P(v)}" for s, v in g.groupby("seed").cagr.mean().items()),
          f"最悪の年（28通りの中） {g.worst.min():.0%}、年ごと（平均）: " + "、".join(
              f"{y} {P(v)}" for y, v in pd.DataFrame([dict((a[:4], b) for a, b in x) for x in g["years"]]).mean().items()),
          f"1年の買い付け÷資産: 平均 {g.turnover.mean():.2f}倍・最大の年 {g.turnover_max.max():.2f}倍。元手100万円で年240万円に収まった年: 平均 {g.nisa_years.mean():.1f}年/{len(g.iloc[0]['years'])}年"
          f"（資産の2.4倍以下だった年 平均 {np.mean([sum(v <= 2.4 for _, v in x) for x in g['turn']]):.1f}年。資産が増えると、同じ回転でも240万円を超える）",
          f"1回の入れ替えの売り: 平均 {np.mean([o['sells_mean'] for o in g.orders]):.1f}件・最大 {max(o['sells_max'] for o in g.orders)}件。株の割合 {g.inv.mean():.0%}、持つ日数 平均 {g.hold.mean():.0f}営業日",
          f"月ごとの等金額との差（往復0.2%の後、{len(exm)}か月）: 年 {exm.mean() * 12:+.2%}、t = {t:.2f}", "",
          "**合否（先に決めた線）**",
          f"1. 年率: 新しい仕組み {P(c2)}（0.5% なら {P(c5)}）− 今の AI 税引後＋配当 {P(ai_line)} = {100 * (c2 - ai_line):+.1f}pt（0.5% なら {100 * (c5 - ai_line):+.1f}pt）、線 +3.0pt → {'合格' if ok1 else '不合格'}",
          f"2. 選ぶ力: t = {t:.2f}、線 2.0 → {'合格' if ok2 else '不合格'}",
          f"3. 指数: {P(c2)} と TOPIX {P(topix)} → {'合格' if ok3 else '不合格'}", ""]
    if ok1 and ok2 and ok3:
        L.append("→ 読み方: 全部合格。前向きの比較用の口座に進め、手動の第一候補として勧める。")
    elif ok1 and ok2:
        L.append("→ 読み方: 比較用の口座に進める価値はあるが、「指数に勝つ」とは書かない。")
    elif not ok2:
        L.append("→ 読み方: 選ぶ力は確かめられなかった。この話題の過去データでの探索を止める。" + ("1 の合格は、投資比率・税・配当の効果。" if ok1 else ""))
    else:
        L.append("→ 読み方（2 が合格で 1 が不合格の組は、先に決めていなかった）: 選ぶ力の線は越えたが、今の AI との差が線に届かない。")
    L.append("S&P500 を持つだけに" + ("勝った。" if c2 >= spx else f"届かなかった（{P(spx)} に対して {P(c2)}）。"))
    return "\n".join(L)


# ---------------------------------------------------------------- 設計の期間だけの試し（クラウドのデータが要るもの。2019年以降は読まない）
DESIGN = ("2008-01-04", "2018-12-31")
KS = (40, 60, 80, 120, 160, 240)


def trial_specs() -> dict[str, Spec]:
    """T6 = ここまでの最善（株価・配当の30本、答えは「残り」の順位、20日のならし）。T8 = T6 に決算反応・適時開示の9本を足す。"""
    from autotrade import features as F
    base = Spec(kinds=(("res", 60),), cols=list(F.PRICE_FEATURES), smooth=20)
    return {"T6": base, "T8": replace(base, cols=list(F.PRICE_FEATURES) + list(F.EVENT_FEATURES), events=True)}


def trial_seed(cfg: dict, specs: dict[str, Spec], seed: int, start: str = DESIGN[0], end: str = DESIGN[1]) -> dict:
    """1つの種の、設計の期間の口座（幅 K の候補すべて × ずらし4通り）。どの K を使うかは compare_trials が回転だけで選ぶ。"""
    if pd.Timestamp(end) > pd.Timestamp(DESIGN[1]):
        raise ValueError("試しは設計の期間（2018-12-31 まで）だけ")
    d, m = build(cfg, horizons=tuple(sorted({H for q in specs.values() for _, H in q.kinds})), end=end,
                 events=any(q.events for q in specs.values()), slow=any(q.slow for q in specs.values()), fund=any(uses_fund(q) for q in specs.values()))
    assert m.cal[-1] <= pd.Timestamp(DESIGN[1])
    elig = elig_wide(d, m)
    ew = ew_monthly(m, elig, start, end)
    yr = m.cal.year.to_numpy()[d["ii"]]
    out = dict(seed=seed, start=start, end=end, last_price=str(m.cal[-1].date()), ew=_ser(ew), trials={}, cover={})
    for n in d["names"]:
        k = d["elig"]
        out["cover"][n] = {str(y): round(float(v), 3) for y, v in pd.Series(np.isfinite(d["X"][k, d["names"].index(n)])).groupby(yr[k]).mean().items()}
    labels = {q: label(d, *q, m.sector) for q in sorted({q for z in specs.values() for q in z.kinds})}
    for name, q in specs.items():
        sc = score(d, m, q, seed, pd.Timestamp(start).year, pd.Timestamp(end).year, labels)
        res = {}
        for K in KS:
            res[str(K)] = account_rows(m, sc, elig, replace(q, rule=replace(q.rule, keep=K)), start, end, ew, seed, name, 0.002)[0]
        out["trials"][name] = dict(rows=res, top={str(N): _ser(top_excess(d, m, sc, 60, N)) for N in (20, 80)})
    return out


def top_excess(d: dict, m: Mkt, sc: np.ndarray, H: int, N: int, step: int = 5) -> pd.Series:
    """点数の上位 N 銘柄の、その後 H 営業日の騰落 − 対象の平均（step 日おき、年ごとの平均を年率に直したもの）。"""
    r = to_wide(d, np.where(d["elig"], d[f"r{H}"], np.nan), m)
    s = np.where(np.isfinite(r), sc, np.nan)
    v = {}
    for i in range(0, len(m.cal), step):
        k = np.nonzero(np.isfinite(s[i]))[0]
        if len(k) > 5 * N:
            v[i] = float(r[i, k[np.argsort(-s[i, k])[:N]]].mean() - r[i, k].mean())
    v = pd.Series(v)
    return v.groupby(m.cal.year.to_numpy()[v.index]).mean() * 252 / H


def compare_trials(seeds: list[dict], base: str) -> str:
    """直す前（base）と、それぞれの試しの比べ。K は「1年の買い付け÷資産」が2.0倍以下になる一番狭い幅（無ければ一番広い幅）。"""
    ew = pd.Series({pd.Period(k[:7], "M"): v for k, v in seeds[0]["ew"]})
    L, mon = [], {}
    for name in seeds[0]["trials"]:
        rows = {K: pd.DataFrame([r for s in seeds for r in s["trials"][name]["rows"][str(K)]]) for K in KS}
        to = {K: float(g.turnover.mean()) for K, g in rows.items()}
        K = next((q for q in KS if to[q] <= 2.0), KS[-1])
        g = rows[K]
        mon[name] = pd.concat([pd.Series({pd.Period(k[:7], "M"): v for k, v in x}) for x in g["month"]], axis=1).mean(axis=1)
        ex = (mon[name] - ew).dropna().iloc[1:]
        half = [ex[ex.index.year <= 2013].mean() * 12, ex[ex.index.year >= 2014].mean() * 12]
        L += [f"{name} K={K} 年率{g.cagr.mean():+.1%} 税後{g.after_tax.mean():+.1%} 下落{g.dd.mean():.0%}/{g.dd.min():.0%} 最悪年{g.worst.min():.0%} | 上乗せ{ex.mean() * 12:+.2%} t={nw_t(ex):+.2f} "
              f"前半{half[0]:+.2%} 後半{half[1]:+.2%} | 買付{g.turnover.mean():.2f}倍(最大{g.turnover_max.max():.2f}) 株{g.inv.mean():.0%} 持つ{g.hold.mean():.0f}日",
              "   1年の買い付け " + " ".join(f"K{q}={v:.2f}" for q, v in to.items()),
              "   年ごとの上乗せ " + " ".join(f"{y}:{v:+.1%}" for y, v in (ex.groupby(ex.index.year).mean() * 12).items())]
        for N in ("20", "80"):
            t = pd.concat([pd.Series({k[:4]: v for k, v in s["trials"][name]["top"][N]}) for s in seeds], axis=1).mean(axis=1)
            L.append(f"   点数だけ 60日 上位{N}: " + " ".join(f"{y}:{v:+.1%}" for y, v in t.items()) + f" 平均{t.mean():+.1%}")
        if name != base:
            q = (mon[name] - mon[base]).dropna().iloc[1:]
            h = [q[q.index.year <= 2013].mean() * 12, q[q.index.year >= 2014].mean() * 12]
            ok = nw_t(q) >= 1.0 and min(h) >= 0
            L.append(f"   差 {name} − {base}: {q.mean() * 12:+.2%}/年 t={nw_t(q):+.2f} 前半{h[0]:+.2%} 後半{h[1]:+.2%} → {'採る条件を満たす' if ok else '満たさない'}")
    return "\n".join(L)


# 最終版の設定（ループの T6。2019年以降を見る前に commit した。変えない）: 株価・配当の30本、答えは60営業日先の「残り」の順位、
# 点数は20日のならし、20銘柄・20営業日ごと・順位が240位以内なら持ち続ける
FINAL = Spec(kinds=(("res", 60),), cols=[
    "ret1", "ret5", "ret20", "ret60", "ret120", "ret250", "mom12_1", "vol20", "vol60", "atr_pct", "dev5", "dev25", "dev75",
    "dev200", "hi252", "lo252", "vr5_60", "vr1_20", "turn_log", "amihud20", "max_ret20", "min_ret20", "gap20", "intra20",
    "skew60", "beta120", "ivol120", "rs_sector20", "sector_ret60", "div_yield"], smooth=20, rule=Rule(keep=240))
JUDGE_START = "2019-01-04"


def main(argv=None) -> int:
    import argparse
    import json

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["seed", "verdict", "trial", "compare"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="out")
    a.add_argument("--start", default=JUDGE_START)
    a.add_argument("--end", default=None, help="既定は本番の stop_seeds.json の最後の日（今の AI と同じ期間にする）")
    a.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    a.add_argument("--lottery", type=int, default=200)
    o = a.parse_args(argv)
    cfg = load_config()
    if o.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(o.data) / "prices", Path(o.data) / "kabuscout.db"
    ss = cfg["data"]["db_path"].parent / "stop_seeds.json"
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    if o.cmd == "trial":                                          # 設計の期間だけ
        import resource
        r = trial_seed(cfg, trial_specs(), o.seed, *((o.start, o.end) if o.end else DESIGN))
        (out / f"trial{o.seed}.json").write_text(json.dumps(r, ensure_ascii=False))
        log.info("試し 種 %d: %s、株価の最後 %s、メモリの最大 %.1fGB", o.seed, list(r["trials"]), r["last_price"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    elif o.cmd == "compare":
        seeds = [json.loads(p.read_text()) for p in sorted(Path(o.out).rglob("trial*.json"))]
        cov = seeds[0]["cover"]
        txt = compare_trials(seeds, next(iter(seeds[0]["trials"]))) + "\n特徴量がある割合（対象の行、年ごと）\n" + "\n".join(
            f"   {n}: " + " ".join(f"{y}:{v:.2f}" for y, v in c.items()) for n, c in cov.items() if min(c.values()) < 0.9)
        (out / "compare.txt").write_text(txt)
        print("=====167T=====\n" + txt + "\n=====167T=====")
    elif o.cmd == "seed":
        import os
        import resource
        if FINAL == Spec():
            raise SystemExit("最終版の設定（FINAL）がまだ仮のままです")
        end = o.end or json.loads(ss.read_text())["end"]
        r = judge_seed(cfg, FINAL, o.seed, o.start, end, extras=o.seed == 0, lottery=o.lottery)
        r.update(commit=os.environ.get("GITHUB_SHA", "?"), data=os.environ.get("CACHE_KEY", "?"))
        log.info("メモリの最大 %.1fGB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        if o.seed == 0:
            r["ai"] = kabuscout_ai(ss, o.start, end)
        (out / f"seed{o.seed}.json").write_text(json.dumps(r, ensure_ascii=False))
        log.info("種 %d: %d通り", o.seed, len(r["rows"]))
    else:
        seeds = [json.loads(p.read_text()) for p in sorted(Path(o.out).rglob("seed*.json"))]
        txt = verdict(seeds, next(s["ai"] for s in seeds if "ai" in s))
        (out / "verdict.md").write_text(txt)
        print("=====167=====\n" + txt + "\n=====167=====")
        print("167SERIES " + series_line(seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
