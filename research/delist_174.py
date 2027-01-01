"""§174: 上場をやめた会社（J-Quants の無料の2年分、261社）も表に入れて、フクロウ（short_168.V2、凍結したまま）の 2025-07-01〜2026-07-29 を測り直す。
何を測り、どう読むかは docs/JOURNAL.md §174（結果の前に書いた）。

  python research/delist_174.py count --out out               # 材料の数だけを確かめる（成績は出さない）
  python research/delist_174.py run --arm with --out out      # 消えた会社も入れた表（B と C）
  python research/delist_174.py run --arm without --out out   # 今までどおりの表（A）
  python research/delist_174.py table --out out

- A = 上場している会社だけ（今までどおり）、B = 消えた会社も表に入れて口座からは見えなくする、C = 消えた会社も買える。B と C は同じ点数。
- J-Quants の元データは再配布できない。銘柄ごとの株価・点数・騰落は、ログにも成果物にも出さない（数えた数と平均だけ）。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import short_168 as V  # noqa: E402
from research import slow_167 as S  # noqa: E402

log = logging.getLogger("delist_174")
START, SPLIT, END = "2025-07-01", "2026-01-30", "2026-07-29"      # 比べる晩。SPLIT までが前半（その後の半年に上場をやめた会社が全部入っている）
DATA_END = "2026-08-31"                           # 表を作る終わり（END の晩の5営業日後の寄付まで要る）
BAD_PEAK, BAD_60, FLAT, JUMP = -0.60, -0.40, 0.015, 0.10          # 終わり方の分け方（株価だけで決める。§174 に書いた値）
KINDS = ("悪い", "張り付き", "その他")
YEAR = 250 / V.H                                  # 5営業日の騰落の平均 → 1年あたり
MODES = ("除外なし", "除外あり")
FIELDS = {"open": "AdjO", "high": "AdjH", "low": "AdjL", "close": "AdjC", "volume": "AdjVo", "raw": "C"}
TOB_CSV = ROOT / "research" / "delist_result" / "tob.csv"          # 手元の開示の表に無い、昔の買収の発表（count が取り直したもの）


# ---------------------------------------------------------------- 消えた会社の表
@dataclass
class Gone:
    px: dict             # open・high・low・close・volume（分割調整後、暦 × コード）
    fac: pd.DataFrame    # 実際の株価 = 調整後 × fac
    div: pd.DataFrame    # 分割調整後の1株配当（権利落ち日）
    sector: pd.Series
    kind: pd.Series      # 終わり方


def ending(close: pd.Series) -> str:
    """終わり方（株価だけ）: 悪い = 高値の −60% より下か、60営業日前の −40% より下で終わった。張り付き = 最後の15営業日の終値のばらつきが 1.5% 未満。"""
    s = close.dropna()
    if len(s) < 5:
        return "その他"
    if s.iloc[-1] / s.max() - 1 < BAD_PEAK or s.iloc[-1] / (s.iloc[-61] if len(s) > 60 else s.iloc[0]) - 1 < BAD_60:
        return "悪い"
    return "張り付き" if s.iloc[-15:].std() / s.iloc[-15:].mean() < FLAT else "その他"


def dividends(fins: pd.DataFrame, codes, cal: pd.DatetimeIndex, last: pd.Series) -> pd.DataFrame:
    """決算の要約の配当の実績を、権利落ち日（基準日か、その前の最後の営業日の、1営業日前）に置く。同じ基準日は、最後に出た値を使う。円のまま。
    last: 会社ごとの最後の値段の日の番号。それより後の権利落ちは無い。"""
    out = pd.DataFrame(0.0, index=cal, columns=list(codes))
    f = fins.assign(code=fins["Code"].astype(str).str[:4])
    f = f[f["code"].isin(set(codes)) & fins["Code"].astype(str).str.endswith("0")].sort_values(["DiscDate", "DiscTime"])
    st, en = pd.to_datetime(f["CurFYSt"], errors="coerce"), pd.to_datetime(f["CurFYEn"], errors="coerce")
    got = {}
    for col, n in (("Div1Q", 3), ("Div2Q", 6), ("Div3Q", 9), ("DivFY", 0)):
        day = en if n == 0 else st + pd.DateOffset(months=n) - pd.Timedelta(days=1)
        for c, d, v in zip(f["code"], day, pd.to_numeric(f[col], errors="coerce")):
            if pd.notna(d) and np.isfinite(v):
                got[c, d] = float(v)
    for (c, d), v in got.items():
        k = int(cal.searchsorted(d, side="right")) - 2           # 基準日（かその前の最後の営業日）の1営業日前
        if v > 0 and 0 <= k <= last[c] and d <= cal[-1]:
            out.iat[k, out.columns.get_loc(c)] += v
    return out


def read_gone(folder: Path, cal: pd.DatetimeIndex, have=()) -> Gone:
    """J-Quants の一覧と4本値から、消えた会社の表を作る。株でないもの（コードの5桁目が 0 でない新株予約権証券など）と、
    本番の株価に今もあるコードは入れない（4桁にすると、別の会社の株価を上書きしてしまう）。"""
    lst = pd.read_parquet(folder / "delisted_list.parquet").astype(str)
    lst = lst[(lst["Code"].str.len() == 5) & lst["Code"].str.endswith("0")]
    lst = lst.assign(code=lst["Code"].str[:4]).set_index("code")
    over = sorted(set(lst.index) & set(map(str, have)))
    if over:
        log.warning("本番の株価にもあるので、足さない会社: %d社", len(over))
    lst = lst.drop(index=over)
    b = pd.read_parquet(folder / "delisted_bars.parquet")
    b = b[b["Date"].notna() & b["Code"].astype(str).isin(set(lst["Code"]))]
    b = b.assign(code=b["Code"].astype(str).str[:4], date=pd.to_datetime(b["Date"]))
    w = {k: b.assign(v=pd.to_numeric(b[c], errors="coerce")).pivot_table(index="date", columns="code", values="v", aggfunc="last") for k, c in FIELDS.items()}
    codes = w["close"].columns
    away = w["close"].index.difference(cal)
    if len(away):
        log.warning("暦に無い日の値段は使わない: %d日", len(away))
    w = {k: x.reindex(index=cal, columns=codes) for k, x in w.items()}
    w["volume"] = w["volume"].where(w["close"].notna())
    fac = (w["raw"] / w["close"]).ffill().bfill().fillna(1.0)
    seen = w["close"].notna().to_numpy()
    last = pd.Series(len(cal) - 1 - seen[::-1].argmax(axis=0), index=codes)
    fins = folder / "fins_summary.parquet"
    div = dividends(pd.read_parquet(fins), codes, cal, last) if fins.exists() else pd.DataFrame(0.0, index=cal, columns=codes)
    sec = lst["S33Nm"].reindex(codes).str.replace("･", "・").str.replace("証券・商品", "証券、商品")
    return Gone(px={k: w[k] for k in ("open", "high", "low", "close", "volume")}, fac=fac, div=div / fac, sector=sec,
                kind=pd.Series({c: ending(w["close"][c]) for c in codes}))


@contextlib.contextmanager
def injected(folder: Path):
    """この中で slow_167.build を呼ぶと、株価の誤りを直した後の表に、消えた会社の列が（右側に）足される。返す箱の gone に、足した表が入る。"""
    from autotrade import data as AD
    keep_load, keep_sec, box = S.load_prices, AD.sectors, {}

    def load(cfg, start, end, repair=True):
        px, mkt, fac, div, fixes = keep_load(cfg, start, end, repair)
        g = box["gone"] = read_gone(folder, fac.index, fac.columns)
        put = lambda x, y: pd.concat([x, y.astype(x.dtypes.iloc[0])], axis=1)  # noqa: E731
        div = pd.DataFrame(0.0, index=fac.index, columns=fac.columns) if div is None else div
        return {k: put(px[k], g.px[k]) for k in g.px}, mkt, put(fac, g.fac), put(div, g.div), fixes

    def sectors(cfg):
        return pd.concat([keep_sec(cfg), box["gone"].sector])
    S.load_prices, AD.sectors = load, sectors
    try:
        yield box
    finally:
        S.load_prices, AD.sectors = keep_load, keep_sec


# ---------------------------------------------------------------- 買収の発表・その先の騰落
def disclosures(cfg: dict, extra: Path | None = TOB_CSV) -> pd.DataFrame:
    """買収の発表と終わりの表（本番の適時開示の表＋取り直した昔の分）。"""
    from kabuscout import tdnet
    td = tdnet.load(cfg)
    parts = [] if td is None else [td[["pubdate", "code", "events"]]]
    if extra is not None and Path(extra).exists():
        x = pd.read_csv(extra, dtype=str)
        parts.append(x.assign(pubdate=pd.to_datetime(x["pubdate"]))[["pubdate", "code", "events"]])
    if not parts:
        raise RuntimeError("適時開示の表がありません")
    t = pd.concat(parts, ignore_index=True)
    return t[t["events"].str.contains("tob_target|tob_end")].drop_duplicates()


def banned(td: pd.DataFrame, m: S.Mkt, i0: int, i1: int) -> np.ndarray:
    """その晩までに買収の発表があり、不成立・撤回の発表が無い銘柄（毎晩の一覧と同じ pending_buyouts）。日 × 銘柄。"""
    from kabuscout import tdnet
    out, at = np.zeros((len(m.cal), len(m.codes)), bool), {c: j for j, c in enumerate(m.codes)}
    for i in range(i0, i1):
        k = [at[c] for c in tdnet.pending_buyouts(td, m.cal[i]) if c in at]
        out[i, k] = True
    return out


def pinned(m: S.Mkt, i0: int, i1: int, back: int = 120, wait: int = 5, width: float = 0.03) -> np.ndarray:
    """控えの決まり（発表の取れ方が8割に足りないときだけ使う）: 過去120営業日の中に1日で +10% 以上の上げがあり、その後5営業日以上たって、終値の高い安いの差が 3% 未満。"""
    out = np.zeros(m.c.shape, bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.vstack([np.zeros((1, m.c.shape[1])), m.c[1:] / m.c[:-1] - 1]) >= JUMP
    for j in np.nonzero(up[max(i0 - back, 0):i1].any(axis=0))[0]:
        days = np.nonzero(up[:, j])[0]
        for i in range(i0, i1):
            q = days[(days <= i - wait) & (days > i - back)]
            if len(q):
                x = m.c[days[days <= i][-1]:i + 1, j]
                out[i, j] = len(x) > wait and x.max() / x.min() - 1 < width
    return out


def forward(m: S.Mkt, h: int = V.H, wait: int = 5) -> np.ndarray:
    """翌朝の寄付から h 営業日後の寄付までの騰落（配当込み）。寄付が無い日は、その後5営業日の中で次に付いた寄付。それも無ければ、最後の終値で売れたとする。"""
    fr = lambda x: pd.DataFrame(x, m.cal, m.codes)  # noqa: E731
    p = fr(np.where(m.seen, m.o, np.nan)).bfill(limit=wait)
    return S.forward_total_return(p.where(p.notna(), fr(m.c)), fr(np.where(m.seen, m.c, np.nan)), fr(m.div), h).to_numpy("float64")


# ---------------------------------------------------------------- 上位の比べ（C − B）
def pick(s: np.ndarray, ok: np.ndarray, n: int) -> np.ndarray:
    k = np.nonzero(ok & np.isfinite(s))[0]
    return k[np.argsort(-s[k], kind="stable")[:n]]


def paired(sc: np.ndarray, el: np.ndarray, gone: np.ndarray, r: np.ndarray, nights, n: int | None = 25) -> dict:
    """同じ点数で、消えた会社を選べる上位（C）と選べない上位（B）の、その先の騰落の平均。n=None は上位1割（B の数の1割）。
    part: 差（C − B）を、消えた会社ごとに分けたもの（日 × 消えた会社）。合計は差とぴったり同じになる。"""
    gi = np.nonzero(gone)[0]
    at = np.full(len(gone), -1)
    at[gi] = np.arange(len(gi))
    out = dict(b=np.empty(len(nights)), c=np.empty(len(nights)), pool_b=np.empty(len(nights)), pool_c=np.empty(len(nights)), part=np.zeros((len(nights), len(gi))),
               size=np.empty(len(nights)), hit=np.zeros((len(nights), len(gi)), bool), empty=0)
    for t, i in enumerate(nights):
        live = el[i] & np.isfinite(sc[i])
        k = n or int(round(0.1 * (live & ~gone).sum()))
        b, c = pick(sc[i], el[i] & ~gone, k), pick(sc[i], el[i], k)
        if len(b) < k:
            raise RuntimeError("候補が足りない晩があります")
        x = r[i]
        out["empty"] += int((~np.isfinite(x[np.union1d(b, c)])).sum())
        x = np.nan_to_num(x)
        g = c[gone[c]]
        if len(g):
            out["part"][t, at[g]] = (x[g] - x[b[k - len(g):]].mean()) / k
            out["hit"][t, at[g]] = True
        out["b"][t], out["c"][t], out["size"][t] = x[b].mean(), x[c].mean(), k
        out["pool_b"][t], out["pool_c"][t] = x[live & ~gone].mean(), x[live].mean()
    return out


def spread(parts: np.ndarray, n: int = 5000, seed: int = 174) -> tuple[float, float]:
    """会社ごとに引き直した、合計の 5%点と 95%点。"""
    parts = np.asarray(parts, dtype=float)
    if not len(parts):
        return 0.0, 0.0
    x = parts[np.random.default_rng(seed).integers(0, len(parts), (n, len(parts)))].sum(axis=1)
    return float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))


def read_line(d: float, lo: float, hi: float, firms: int) -> str:
    """§174 の読み方（年あたりの pt）。"""
    if firms < 5:
        return "数が足りないので言えない"
    if hi < 0 and d <= -1.0:
        return "この1年では水増しがあった（見込みから引く）"
    if lo > 0 and d >= 1.0:
        return "この1年では、逆に低く見えていた（見込みは上げない）"
    return "この1年の実測では、どちらとも言えない（見込みは変えない）"


# ---------------------------------------------------------------- 計算
def scored(cfg: dict, ks, add: bool, y0: int = 2025, y1: int = 2026, end: str = DATA_END):
    """フクロウの形のまま、表・候補の印・7組の点数を作る。"""
    folder = Path(cfg["data"]["db_path"]).parent / "jquants"
    with (injected(folder) if add else contextlib.nullcontext({})) as box:
        d, m = S.build(cfg, horizons=sorted({V.H, *V.V2.horizons}), end=end, events=True, fund=False)
    g = box.get("gone")
    gone = np.isin(m.codes, list(g.kind.index)) if g is not None else np.zeros(len(m.codes), bool)
    if g is not None and ((m.sector[gone] == "?").any() or gone.sum() != len(g.kind)):
        raise RuntimeError("消えた会社の業種か列が、表に正しく入っていません")
    q = V.widen(d, m, V.V2.horizons)
    scs = V.form_scores(q, m, V.V2, list(ks), y0, y1, [c for c in d["names"] if c not in V.DROP])
    return m, g, gone, S.elig_wide(q, m), scs                    # 学習の表（約2GB）は、ここで手放す


def rows(t: pd.DataFrame) -> list[dict]:
    return t[["k", "offset", "after_tax", "cagr", "dd", "worst", "inv", "turnover"]].astype(float).round(5).to_dict("records")


def run(cfg: dict, add: bool, ks=V.SETS, workers: int = 4, use_pin: bool = False, start: str = START, split: str = SPLIT, end: str = END, y=(2025, 2026), data_end: str = DATA_END) -> dict:
    ks = list(ks)
    m, g, gone, el, scs = scored(cfg, ks, add, *y, end=data_end)
    i0, i1 = int(m.cal.searchsorted(pd.Timestamp(start))), int(m.cal.searchsorted(pd.Timestamp(end), side="right"))
    nights, early = np.arange(i0, i1), m.cal[i0:i1] <= pd.Timestamp(split)
    ban = banned(disclosures(cfg), m, i0, i1)
    if use_pin:
        ban |= pinned(m, i0, i1)
    r = forward(m)
    out = dict(arm="with" if add else "without", ks=ks, start=start, end=end, nights=len(nights), last=str(m.cal[-1].date()), form=repr(V.V2), pin=use_pin,
               stocks=float((el[i0:i1] & ~gone).sum(axis=1).mean()), gone=float((el[i0:i1] & gone).sum(axis=1).mean()), top={}, accounts={})
    kind = g.kind.reindex(m.codes[gone]).to_numpy() if add else np.array([])
    pool = el[i0:i1][:, gone]
    if add:
        out["firms"] = {k: int(pool[:, kind == k].any(axis=0).sum()) for k in KINDS}
        out["pool"] = {k: int(pool[:, kind == k].sum()) for k in KINDS}
        out["pool_all"] = int(el[i0:i1].sum())
    for mode in MODES:
        ok = el & ~ban if mode == "除外あり" else el
        for tag, n in (("上位25", 25), ("上位50", 50), ("上位1割", None)):
            p = [paired(s, ok, gone, r, nights, n) for s in scs]
            one = dict(b=[float(x["b"].mean()) for x in p], c=[float(x["c"].mean()) for x in p], edge_b=[float((x["b"] - x["pool_b"]).mean()) for x in p],
                       edge_c=[float((x["c"] - x["pool_c"]).mean()) for x in p], empty=int(sum(x["empty"] for x in p)), size=float(np.mean([x["size"].mean() for x in p])))
            if add:
                part = np.mean([x["part"] for x in p], axis=0) * YEAR * 100                       # 7組の平均、年あたりの pt（晩 × 会社）
                hit, cand = np.mean([x["hit"] for x in p], axis=0), pool & (ok[i0:i1][:, gone])
                for w, q in (("全体", np.ones(len(nights), bool)), ("前半", early), ("後半", ~early)):
                    by = part[q].sum(axis=0) / max(q.sum(), 1)
                    lo, hi = spread(by[pool.any(axis=0)])
                    one[w] = dict(d=float(by.sum()), lo=lo, hi=hi, nights=int(q.sum()), sets=[float((x["c"][q] - x["b"][q]).mean() * YEAR * 100) for x in p])
                one["firms"] = {k: int((hit[:, kind == k] > 0).any(axis=0).sum()) for k in KINDS}
                one["days"] = {k: float(hit[:, kind == k].sum()) for k in KINDS}                  # 1組あたりの、上位に入った延べの晩
                one["cand"] = {k: int(cand[:, kind == k].sum()) for k in KINDS}
                one["by_kind"] = {k: float(part[:, kind == k].sum() / len(nights)) for k in KINDS}
                one["cand_all"] = int(ok[i0:i1].sum())
            out["top"][f"{mode}・{tag}"] = one
        arms = {"A": (scs, ok)} if not add else {"B": ([np.where(gone, np.nan, s) for s in scs], ok & ~gone), "C": (scs, ok)}
        for arm, (sq, eq) in arms.items():
            ew = S.ew_monthly(m, eq, start, end)
            for name, rule in (("5銘柄", V.V2.five), ("25銘柄", V.V2.wide)):
                t = V.accounts(m, sq, eq, rule, start, end, ew, workers)
                out["accounts"][f"{mode}・{name}・{arm}"] = rows(t.assign(k=[ks[int(x)] for x in t["k"]]))
            if arm == "C":
                seen = [V.simulate(m, s, eq, V.V2.five, start, end) for s in sq]
                got = [set(x["trades"]["j"].astype(int)) | set(x["open"]) for x in seen]
                names = {int(j): kind[a] for a, j in enumerate(np.nonzero(gone)[0])}
                out.setdefault("bought", {})[mode] = dict(per_set=float(np.mean([sum(gone[j] for j in x) for x in got])), firms={k: len({j for x in got for j in x if names.get(j) == k}) for k in KINDS},
                                                          all_per_set=float(np.mean([len(x) for x in got])))
    if add:
        out["jumps"] = jumps(m, scs, el, gone, kind, i0, i1)
        out["filled"] = int((np.isfinite(r[i0:i1]) & el[i0:i1] & ~_plain(m, i0, i1)).sum())
    return out


def _plain(m: S.Mkt, i0: int, i1: int, h: int = V.H) -> np.ndarray:
    """翌朝と h 営業日後の寄付が、両方とも本当にあるか（無ければ forward が埋めた値）。"""
    o = np.where(m.seen, m.o, np.nan)
    pad = np.vstack([o, np.full((h + 1, o.shape[1]), np.nan)])
    return np.isfinite(pad[i0 + 1:i1 + 1]) & np.isfinite(pad[i0 + 1 + h:i1 + 1 + h])


def jumps(m: S.Mkt, scs, el, gone, kind, i0: int, i1: int) -> dict:
    """買収などで1日に +10% 以上跳ねた（張り付きで終わった会社の、いちばん大きい上げの）前の晩に、フクロウが何位に置いていたか。数だけ。"""
    rank, up = [], []
    for a, j in enumerate(np.nonzero(gone)[0]):
        if kind[a] != "張り付き":
            continue
        at = np.nonzero(m.seen[:, j])[0][-251:]                   # 値段の付いた日だけ。最後の250営業日の中
        x = m.c[at[1:], j] / m.c[at[:-1], j] - 1
        if not len(x) or x.max() < JUMP:
            continue
        q = int(np.argmax(x))
        i = int(at[q])                                            # 跳ねる前の、最後に値段の付いた日の晩（発表の翌日に寄らなかったときは、その前の日）
        if i0 <= i < i1 and el[i, j]:
            row = []
            for s in scs:
                ok = el[i] & np.isfinite(s[i])
                row.append([(s[i, ok] > s[i, j]).sum() + 1, ok.sum()] if ok[j] else [np.nan, np.nan])
            rank.append(row)
            up.append(x[q])
    q = np.array(rank, dtype=float).reshape(len(rank), len(scs), 2)
    return dict(n=len(rank), up=float(np.mean(up)) if up else None, top25=float((q[:, :, 0] <= 25).mean(axis=1).sum()) if len(q) else 0.0,
                top50=float((q[:, :, 0] <= 50).mean(axis=1).sum()) if len(q) else 0.0, tenth=float((q[:, :, 0] / q[:, :, 1] <= 0.1).mean(axis=1).sum()) if len(q) else 0.0,
                expect25=float(np.nanmean(25 / q[:, 0, 1]) * len(q)) if len(q) else 0.0)


# ---------------------------------------------------------------- まとめ
def table(res: dict) -> str:
    w, a = res.get("with"), res.get("without")
    P = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    L = [f"期間 {w['start']}〜{w['end']}（{w['nights']}晩）、{len(w['ks'])}組×ずらし{len(V.OFFS)}、形 {w['form'][:60]}…、控えの決まり {'使う' if w['pin'] else '使わない'}",
         f"1晩の候補: 上場している会社 {w['stocks']:.0f}社、消えた会社 {w['gone']:.1f}社。消えた会社の数 {w['firms']}、延べの晩 {w['pool']}", ""]
    for mode in MODES:
        L += [f"## {mode}", "", "| 上位 | B | C | C − B（1年あたり） | 90%の範囲 | 前半 | 後半 | 組ごと |", "|---|---|---|---|---|---|---|---|"]
        for tag in ("上位25", "上位50", "上位1割"):
            t = w["top"][f"{mode}・{tag}"]
            z = t["全体"]
            L.append(f"| {tag}（{t['size']:.0f}） | {np.mean(t['b']):+.3%} | {np.mean(t['c']):+.3%} | **{z['d']:+.2f}pt** | {z['lo']:+.2f}〜{z['hi']:+.2f} | {t['前半']['d']:+.2f}（{t['前半']['lo']:+.2f}〜{t['前半']['hi']:+.2f}） | "
                     f"{t['後半']['d']:+.2f}（{t['後半']['lo']:+.2f}〜{t['後半']['hi']:+.2f}） | {min(z['sets']):+.2f}〜{max(z['sets']):+.2f} |")
        L += ["", "| 上位に入った消えた会社 | 社数（どれかの組） | 延べの晩（1組） | 上位の中の割合 ÷ 候補の中の割合 | C − B の内訳 |", "|---|---|---|---|---|"]
        for tag in ("上位25", "上位50", "上位1割"):
            t = w["top"][f"{mode}・{tag}"]
            slots = t["size"] * w["nights"]
            for k in KINDS:
                base = t["cand"][k] / t["cand_all"]
                L.append(f"| {tag}・{k} | {t['firms'][k]} | {t['days'][k]:.1f} | {(t['days'][k] / slots / base if base else float('nan')):.2f}倍 | {t['by_kind'][k]:+.2f}pt |")
        L += ["", "| 口座（税引後・年） | A | B | C | C − B | B − A | 組ごとの C − B | 最大下落 A・B・C |", "|---|---|---|---|---|---|---|---|"]
        for name in ("5銘柄", "25銘柄"):
            T = {arm: pd.DataFrame(src["accounts"][f"{mode}・{name}・{arm}"]) for arm, src in (("A", a), ("B", w), ("C", w)) if src}
            f = {arm: t["after_tax"].mean() for arm, t in T.items()}
            by = 100 * (T["C"].groupby("k")["after_tax"].mean() - T["B"].groupby("k")["after_tax"].mean())
            ba = f"{100 * (f['B'] - f['A']):+.1f}pt" if "A" in f else "—"
            L.append(f"| {name} | {P(f['A']) if 'A' in f else '—'} | {P(f['B'])} | {P(f['C'])} | **{100 * (f['C'] - f['B']):+.1f}pt** | {ba} | {by.min():+.1f}〜{by.max():+.1f}pt | "
                     + "・".join(f"{t['dd'].mean():.0%}" for t in T.values()) + " |")
        t = w["top"][f"{mode}・上位25"]
        ea = np.mean(a["top"][f"{mode}・上位25"]["edge_b"]) if a else float("nan")
        L += ["", f"選ぶ力（上位25 − 候補の平均、5営業日）: A {ea:+.3%}・B {np.mean(t['edge_b']):+.3%}・C {np.mean(t['edge_c']):+.3%}",
              f"5銘柄の口座が買った消えた会社: 1組あたり {w['bought'][mode]['per_set']:.1f}社（全部で {w['bought'][mode]['all_per_set']:.0f}社のうち）、種類ごとの社数（どれかの組）{w['bought'][mode]['firms']}", ""]
    j = w["jumps"]
    if j["n"]:
        L += [f"1日に +10% 以上跳ねた会社（張り付きで終わった会社）の、前の晩の順位: {j['n']}社（跳ねの平均 {P(j['up'])}）。上位25 に {j['top25']:.2f}社（まんべんなく選ぶと {j['expect25']:.2f}社）、上位50 に {j['top50']:.2f}社、上位1割に {j['tenth']:.2f}社（まんべんなくなら {0.1 * j['n']:.1f}社）", ""]
    z, t = w["top"]["除外あり・上位25"]["全体"], w["top"]["除外あり・上位25"]
    L.append(f"→ 読み方（§174、除外あり・上位25・全体）: D = {z['d']:+.2f}pt/年（{z['lo']:+.2f}〜{z['hi']:+.2f}）、上位25に入った消えた会社 {sum(t['firms'].values())}社。**{read_line(z['d'], z['lo'], z['hi'], sum(t['firms'].values()))}**")
    return "\n".join(L)


# ---------------------------------------------------------------- 材料の数（成績は出さない）
def fetch_tob(days, wait: float = 1.0) -> pd.DataFrame:
    """その日の適時開示から、買収の発表と終わりだけを拾う（今の分類のまま）。"""
    import requests

    from kabuscout import tdnet
    out, bad = [], []
    for d in days:
        for again in (0, 1):
            try:
                x = requests.get(tdnet.API.format(d=d.strftime("%Y%m%d")), headers=tdnet.UA, timeout=30)
                x.raise_for_status()
                for t in tdnet.items(x.json()):
                    ev = [e for e in tdnet.classify(t["title"]) if e.startswith("tob_")]
                    if ev:
                        out.append(dict(pubdate=pd.Timestamp(t["pubdate"]), code=str(t["company_code"])[:4], events=",".join(ev)))
                break
            except Exception as e:
                log.warning("適時開示 %s: %s", d.date(), type(e).__name__)
                time.sleep(10)
        else:
            bad.append(str(d.date()))
        time.sleep(wait)
    if bad:
        log.warning("取れなかった日 %d: %s", len(bad), bad[:10])
    return pd.DataFrame(out, columns=["pubdate", "code", "events"]).drop_duplicates()


def coverage(close: pd.DataFrame, kind: pd.Series, td: pd.DataFrame, start: str = START, end: str = END) -> dict:
    """張り付きで終わった会社のうち、いちばん大きい上げ（+10% 以上、最後の250営業日の中）の日までに、買収の発表が取れている割合。"""
    n = ok = eve = n_in = ok_in = 0
    first = td[td["events"].str.contains("tob_target")].groupby("code")["pubdate"].min()
    for c in kind.index[kind == "張り付き"]:
        x = close[c].dropna().pct_change(fill_method=None).iloc[-250:]
        if x.notna().any() and x.max() >= JUMP:
            d = x.idxmax()
            have = c in first and first[c].normalize() <= d
            n, ok, eve = n + 1, ok + have, eve + (c in first and first[c].normalize() < d)
            if pd.Timestamp(start) < d <= pd.Timestamp(end):
                n_in, ok_in = n_in + 1, ok_in + have
    return dict(firms=n, before_or_same_day=ok, before=eve, in_window=n_in, in_window_ok=ok_in)


def jpx_pages(base: str = "https://www.jpx.co.jp/listing/stocks/delisted/") -> pd.DataFrame:
    """東証の「上場廃止銘柄一覧」（今年と、過去の年のページ）→ 日付・コード・市場・理由。"""
    import re

    import requests

    from kabuscout import alerts
    top = requests.get(base + "index.html", headers=alerts.UA, timeout=30)
    top.raise_for_status()
    top.encoding = "utf-8"
    links = sorted(set(re.findall(r"[\w-]*archives[\w-]*\.html", top.text)))
    print("COUNT 東証のページの、過去の年へのつながり", links)
    out = []
    for p in ["index.html", *(links or [f"archives-{n:02d}.html" for n in range(1, 11)])]:
        try:
            every = alerts._rows(base + p)
        except Exception as e:                                    # 無い年のページ
            print("COUNT 東証", p, "読めない", type(e).__name__)
            continue
        got = [c for c in every if len(c) >= 5 and pd.notna(pd.to_datetime(c[0], errors="coerce")) and re.fullmatch(r"[0-9A-Z]{4,5}", c[2])]
        print("COUNT 東証", p, f"{len(got)}行（表の行は {len(every)}）", "見出し", every[0][:6] if every else None)
        out += [dict(page=p, day=pd.to_datetime(c[0]), code=c[2], market=c[3], reason=re.sub(r"\s+", " ", c[4])) for c in got]
        time.sleep(1.0)
    return pd.DataFrame(out).drop_duplicates(["day", "code"])


def count_jpx(g: Gone, have, last: pd.Timestamp) -> None:
    """東証の一覧の、年ごと・理由ごとの社数と、J-Quants の分・本番の株価との重なり（数だけ）。"""
    j = jpx_pages()
    j["year"] = j["day"].dt.year
    print("COUNT 東証の一覧", len(j), "行", j["day"].min().date(), "〜", j["day"].max().date())
    for (y, r), n in j.groupby(["year", "reason"]).size().items():
        print(f"JPX,{y},{n},{r}")
    c4 = j["code"].str[:4]
    late = j[(j["day"] >= "2026-07-30") & (j["day"] <= last)]
    print("COUNT 2026-07-30 から今日までに上場をやめた", len(late), "社。本番の株価にある", int(late["code"].isin(set(map(str, have))).sum()), "社、J-Quants の分にある", int(late["code"].isin(set(g.kind.index)).sum()), "社")
    print("COUNT J-Quants の消えた会社のうち、東証の一覧にある", len(set(g.kind.index) & set(c4)), "社")
    x = j.drop_duplicates("code", keep="last").set_index("code")["reason"].reindex(g.kind.index).fillna("一覧に無い")
    for (k, r), n in pd.DataFrame({"k": g.kind, "r": x}).groupby(["k", "r"]).size().items():
        print(f"KIND,{k},{n},{r}")


def count(cfg: dict, out: Path, tob_from: str = "2024-07-01") -> None:
    from kabuscout import tdnet
    from kabuscout.data import PriceStore
    folder = Path(cfg["data"]["db_path"]).parent
    for f in ("jquants/delisted_list.parquet", "jquants/delisted_bars.parquet", "jquants/fins_summary.parquet", "tdnet.parquet", "earnings.parquet"):
        print("COUNT 材料", f, "ある" if (folder / f).exists() else "無い")
    close = PriceStore(cfg["data"]["price_dir"])._raw("close")
    have = [c for c in close.columns if not str(c).startswith("^")]
    print(f"COUNT 本番の株価 {len(have)}銘柄、{close.index[0].date()}〜{close.index[-1].date()}")
    g = read_gone(folder / "jquants", close.index, have)
    print("COUNT 消えた会社", len(g.kind), "終わり方", g.kind.value_counts().to_dict(), "業種なし", int(g.sector.isna().sum()), "配当のある会社", int((g.div > 0).any().sum()),
          "配当 ÷ 前日の終値の最大", round(float((g.div / g.px["close"].ffill().shift(1)).max().max()), 3))
    try:
        count_jpx(g, have, close.index[-1])
    except Exception as e:
        print("COUNT 東証の一覧を読めませんでした", type(e).__name__, e)
    td = tdnet.load(cfg)
    mine = td[td["code"].isin(set(g.kind.index))]
    print("COUNT 適時開示", len(td), "行。消えた会社で開示がある", mine["code"].nunique(), "社。種類", mine[mine["pubdate"] >= "2024-07-01"]["events"].str.split(",").explode().value_counts().to_dict())
    tob = td[td["events"].str.contains("tob_target|tob_end")]
    lo = tob["pubdate"].min().normalize()
    print("COUNT 手元の表の、買収の発表の最初の日", lo.date(), "月ごと", tob["pubdate"].dt.strftime("%Y-%m").value_counts().sort_index().to_dict())
    print("COUNT 取り直す前の取れ方", coverage(g.px["close"], g.kind, tob))
    more = fetch_tob(pd.date_range(tob_from, lo + pd.Timedelta(days=7)))
    more = more.merge(tob[["pubdate", "code", "events"]], how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    print("COUNT 取り直した発表", len(more), "件、月ごと", more["pubdate"].dt.strftime("%Y-%m").value_counts().sort_index().to_dict())
    print("COUNT 取り直した後の取れ方", coverage(g.px["close"], g.kind, pd.concat([tob[["pubdate", "code", "events"]], more])))
    for r in more.sort_values(["pubdate", "code"]).itertuples():
        print(f"TOB,{r.code},{r.pubdate:%Y-%m-%d %H:%M},{r.events}")
    out.mkdir(parents=True, exist_ok=True)
    more.sort_values(["pubdate", "code"]).to_csv(out / "tob.csv", index=False)


def main(argv=None) -> int:
    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["count", "run", "table"])
    p.add_argument("--arm", choices=["with", "without"], default="with")
    p.add_argument("--set", type=int, nargs="*", default=list(V.SETS), dest="k")
    p.add_argument("--pin", action="store_true", help="発表の取れ方が8割に足りないときの、控えの決まりも使う")
    p.add_argument("--out", default="out")
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "table":
        print("=====174=====\n" + table({q: json.loads((out / f"d174_{q}.json").read_text()) for q in ("with", "without") if (out / f"d174_{q}.json").exists()}) + "\n=====174=====")
        return 0
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    if a.cmd == "count":
        count(cfg, out)
        return 0
    (out / f"d174_{a.arm}.json").write_text(json.dumps(run(cfg, a.arm == "with", a.k, use_pin=a.pin), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
