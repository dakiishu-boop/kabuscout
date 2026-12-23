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
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("slow167")
FUND = ["ep", "bp", "sp", "roe", "eqr", "sales_g", "dprof"]
LAG_DAYS = 95          # 決算期末から、財務の値を使ってよくなるまでの日数（kabuscout.edinet と同じ）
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


def build(cfg: dict, horizons=(60,), start: str = "2002-01-01", end: str | None = None, events: bool = False,
          fix_splits: bool = True):
    """返す: dict(X, names, ii, jj, elig, y{H}) と Mkt。autotrade.data.build_core と同じ対象・同じ値の作り方。"""
    from autotrade import data as AD, features as F
    from kabuscout.data import PriceStore
    t0 = time.time()
    PriceStore.split_factor = split_factor
    read_schema_once()
    px, mkt, fac, _, div = AD.load_panel(cfg, start, end)
    o, h, l, c, v = (px[k] for k in ("open", "high", "low", "close", "volume"))
    sec = AD.sectors(cfg)
    feats = F.price_features(o, h, l, c, v, mkt, sec, div)
    names = list(F.PRICE_FEATURES)
    feats.update(fundamentals(cfg, c, PriceStore(cfg["data"]["price_dir"])._raw("splits"), fix_splits))
    names += FUND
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
    for k, n in enumerate(names):
        X[:, k] = feats[n].where(sm).rank(axis=1, pct=True).to_numpy("float32")[ii, jj]
    out = dict(X=X, names=names, ii=ii.astype("int32"), jj=jj.astype("int32"), elig=elig.to_numpy()[ii, jj])
    for H in horizons:
        fwd = forward_total_return(o, c, div, H).where(elig)
        out[f"y{H}"] = fwd.rank(axis=1, pct=True).to_numpy("float32")[ii, jj]
        out[f"r{H}"] = fwd.to_numpy("float32")[ii, jj]
    ff = c.ffill()
    m = Mkt(cal=c.index, codes=np.array(c.columns), o=o.to_numpy("float64"), c=ff.to_numpy("float64"), seen=c.notna().to_numpy(),
            fac=fac.to_numpy("float64"), div=(div.fillna(0).to_numpy("float64") if div is not None else np.zeros(c.shape)),
            can=((v > 0) & (h > l) & o.notna()).to_numpy(), turn20=feats["turn20"].to_numpy("float64"),
            sector=sec.reindex(c.columns).fillna("?").to_numpy())
    log.info("表: %d日×%d銘柄、学習の行 %d（新規に買える行 %d）、%.0f秒", *c.shape, len(ii), int(out["elig"].sum()), time.time() - t0)
    return out, m


def to_wide(d: dict, val: np.ndarray, m: Mkt) -> np.ndarray:
    a = np.full((len(m.cal), len(m.codes)), np.nan, dtype="float32")
    a[d["ii"], d["jj"]] = val
    return a


# ---------------------------------------------------------------- 学習（1年ずつ）
def walk_forward(d: dict, m: Mkt, target: str, horizon: int, start_year: int, end_year: int, seed: int = 0, every: int = 10,
                 cols: list[str] | None = None, params: dict | None = None, min_train_days: int = 500) -> np.ndarray:
    """年ごとに学び直して、その年の全行に点数を付ける（autotrade.model.walk_forward と同じ考え方。学習日は every 日おき、種ごとにずらす）。"""
    from autotrade.model import make_model
    names = d["names"]
    k = [names.index(c) for c in (cols or names)]
    years = m.cal.year.to_numpy()
    y, ii = d[target], d["ii"]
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
        mod = make_model(params, seed).fit(d["X"][tr][:, k], y[tr] - 0.5)
        out[te] = mod.predict(d["X"][te][:, k])
    return out


def rank_mean(parts: list[np.ndarray]) -> np.ndarray:
    """いくつかの点数（T×N）を、日ごとの順位（0〜1）にそろえて平均する。"""
    r = [pd.DataFrame(p).rank(axis=1, pct=True).to_numpy("float32") for p in parts]
    return np.nanmean(np.stack(r), axis=0) if len(r) > 1 else r[0]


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

    def decide_buys(i):
        """i 日の引け後の点数で、空いた枠に買う銘柄と株数を決める。"""
        slots = r.n - len(pos) if r.buy == "next_open" else r.n - (len(pos) - len(sells))
        if slots <= 0:
            return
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
            if n <= 0:
                continue
            buys.append((int(j), n * m.fac[i, j]))   # 調整後の株数 = 実際の株数 × fac
            avail -= n * raw * (1 + half)
            cnt[m.sector[j]] = cnt.get(m.sector[j], 0) + 1
            slots -= 1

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
        if want_buy == i:
            decide_buys(i)
            want_buy = -1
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
