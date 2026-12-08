"""データ取得層。

- 銘柄一覧: JPX「東証上場銘柄一覧」(無料・毎月更新)
- 株価: Yahoo Finance (yfinance, 無料・日足)。分割調整済みの OHLCV を Parquet にキャッシュし、
  毎日は直近分だけを差分取得する。株式分割を検知したらその銘柄だけ全期間を取り直す。
"""
from __future__ import annotations

import io
import json
import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq
import requests
import yfinance as yf

log = logging.getLogger(__name__)

JPX_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
FIELDS = ["open", "high", "low", "close", "volume"]
# 株価と一緒に取得・保存する項目（配当は権利落ち日に1株あたり配当額、分割調整済み。分割は分割日に分割比率、無い日は0）
STORE_FIELDS = FIELDS + ["dividends", "splits"]
_YF_NAME = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
            "dividends": "Dividends", "splits": "Stock Splits"}


# ---------------------------------------------------------------- universe
def fetch_jpx_universe(markets: list[str]) -> pd.DataFrame:
    page = requests.get(JPX_PAGE, timeout=30)
    page.raise_for_status()
    m = re.search(r'href="([^"]+data_j\.xlsx?)"', page.text)
    if not m:
        raise RuntimeError("JPXの銘柄一覧ファイルが見つかりません")
    r = requests.get("https://www.jpx.co.jp" + m.group(1), timeout=60)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content), dtype=str)
    df = df.rename(columns={
        "コード": "code", "銘柄名": "name", "市場・商品区分": "market",
        "33業種区分": "sector33", "17業種区分": "sector17", "規模区分": "scale",
    })
    df = df[df["market"].str.contains("内国株式", na=False)]
    df = df[df["market"].apply(lambda s: any(k in s for k in markets))]
    df["code"] = df["code"].str.strip()
    return df[["code", "name", "market", "sector33", "sector17", "scale"]].reset_index(drop=True)


def refresh_universe(con, cfg: dict, force: bool = False) -> pd.DataFrame:
    cur = pd.read_sql("SELECT * FROM universe", con)
    if not cur.empty and not force:
        age = (datetime.now() - pd.to_datetime(cur["updated"]).max()).days
        if age < cfg["universe"]["refresh_days"]:
            return cur
    try:
        df = fetch_jpx_universe(cfg["universe"]["markets"])
    except Exception as e:  # ネットワーク障害時は既存の一覧で続行
        if cur.empty:
            raise
        log.warning("銘柄一覧の更新に失敗（既存を使用）: %s", e)
        return cur
    df["updated"] = datetime.now().isoformat(timespec="seconds")
    con.execute("DELETE FROM universe")
    df.to_sql("universe", con, if_exists="append", index=False)
    con.commit()
    log.info("銘柄一覧を更新: %d 銘柄", len(df))
    return df


# ---------------------------------------------------------------- prices
MARKET_PROXY = "^N225"
STALE_SHARE = 0.9   # 前の日と終値が同じ銘柄がこの割合を超える日は、株価が取れていない日とみなす（ふだんの日の最大は約0.38、§111）
STALE_MIN_CODES = 50
PROXY_GAP_SHARE = 0.5  # 日経平均が空の日の祝日の行は 95/96 日で全銘柄が止まっている（残り1日はファイルの最初の行、§111）
_CLOSED: dict = {}


def closed_days(close: pd.DataFrame, proxy: str = MARKET_PROXY) -> pd.DatetimeIndex:
    """取引所が休みの日の行（日経平均が空で、銘柄にも前の日の値が入っている）と、
    ほとんどの銘柄の終値が前の日と同じ日（2018-07-16 の祝日や、株価が取れていない取引日）を返す。
    出来高は使わない（2002〜2003年は出来高が無い）。いちばん新しい日は外さない（日経平均の更新の遅れで今日を消さないため）。
    日経平均の列が無い保存データ（米国株の研究）では何も外さない。"""
    if close.empty or proxy not in close.columns:
        return pd.DatetimeIndex([])
    s = close[[c for c in close.columns if not str(c).startswith("^")]]
    both = s.notna() & s.shift(1).notna()
    n = both.sum(axis=1)
    same = (s.eq(s.shift(1)) & both).sum(axis=1) / n.clip(lower=1)
    stale = (same > STALE_SHARE) & (n >= STALE_MIN_CODES)
    # 日経平均が空の日は、銘柄の値も止まっているとき（半分超）だけ外す。値が動いていれば取引日で、日経平均の取り漏れなので残す。
    # ファイルの最初の行は前の日と比べられないので、日経平均が空なら外す（2002-01-01）
    first = close.index == close.index.min()
    proxy_gap = close[proxy].isna() & s.notna().any(axis=1) & (((same > PROXY_GAP_SHARE) & (n >= STALE_MIN_CODES)) | first)
    bad = stale | proxy_gap
    bad &= close.index < close.index.max()
    return close.index[bad.to_numpy()]


def market_series(s: pd.Series, limit: int | None = None) -> pd.Series:
    """指数（^N225）の列を前の値で埋める。埋めるのは途中の欠けだけで、最後に値がある日より後（最新日に指数が無い）は空のまま。
    前は最新日の指数が無くても前の営業日の値で埋まり、地合い・日経平均に対する強さが黙って1日古い値になっていた（2026-11-30、§126）。"""
    f = s.ffill(limit=limit)
    last = s.last_valid_index()
    return f if last is None else f.where(f.index <= last)


def proxy_has(store: "PriceStore", day, proxy: str = MARKET_PROXY) -> bool:
    """保存した株価で、day の日に指数（^N225）の終値があるか。"""
    day = pd.Timestamp(day).normalize()
    c = store.load(start=day.strftime("%Y-%m-%d"), end=day.strftime("%Y-%m-%d"), fields=["close"], codes=[proxy],
                   drop_closed=False)["close"]
    return bool(proxy in c.columns and day in c.index and pd.notna(c.at[day, proxy]))


class PriceStore:
    """株価を「日付×銘柄」のワイド行列として項目ごとに Parquet 保存する（25年×全銘柄でも数百MB）。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "meta.json"

    def _path(self, f: str) -> Path:
        return self.root / f"{f}.parquet"

    def exists(self) -> bool:
        return self._path("close").exists()

    def meta(self) -> dict:
        return json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {}

    def save_meta(self, meta: dict) -> None:
        self.meta_path.write_text(json.dumps(meta))

    def closed_days(self) -> pd.DatetimeIndex:
        """取引所が休みの日の行と、ほとんどの銘柄の株価が取れていない日（§111）。株価ファイル全体から決める。"""
        p = self._path("close")
        key = (str(p.resolve()), p.stat().st_mtime_ns)
        if key not in _CLOSED:
            c = pd.read_parquet(p)
            c.index = pd.to_datetime(c.index)
            _CLOSED.clear()
            _CLOSED[key] = closed_days(c)
            if len(_CLOSED[key]):
                log.info("休場日・株価の欠けた日を除外: %d 日", len(_CLOSED[key]))
        return _CLOSED[key]

    def load(self, start: str | None = None, end: str | None = None,
             codes: list[str] | None = None, fields: list[str] | None = None, clean: bool = True,
             drop_closed: bool | None = None) -> dict:
        """drop_closed（既定は clean と同じ）: 休場日・株価の欠けた日の行を外す（§111）。保存し直す時は外さない。"""
        if not self.exists():
            return {f: pd.DataFrame() for f in (fields or FIELDS)}
        closed = self.closed_days() if (clean if drop_closed is None else drop_closed) else None
        cols = None
        if codes is not None:
            have = set(pq.read_schema(self._path("close")).names)
            cols = [c for c in codes if c in have]
        out = {}
        for f in fields or FIELDS:
            df = pd.read_parquet(self._path(f), columns=cols)
            df.index = pd.to_datetime(df.index)
            if start:
                df = df[df.index >= pd.Timestamp(start)]
            if end:
                df = df[df.index <= pd.Timestamp(end)]
            if closed is not None and len(closed):
                df = df[~df.index.isin(closed)]
            out[f] = df
        return clean_panel(out) if clean and fields is None else out

    def load_dividends(self, start: str | None = None, end: str | None = None, codes: list[str] | None = None) -> pd.DataFrame:
        """権利落ち日ごとの1株配当（日付×銘柄）。未取得なら空。"""
        if not self._path("dividends").exists():
            return pd.DataFrame()
        have = set(pq.read_schema(self._path("dividends")).names)
        df = pd.read_parquet(self._path("dividends"), columns=None if codes is None else [c for c in codes if c in have])
        df.index = pd.to_datetime(df.index)
        # Yahoo の配当には桁違いの誤り（株価の10万倍など）が混じるので、1回で株価の30%を超える配当は除く
        # （普通配当は通常10%未満、特別配当でも30%を超えることはまず無い・ジャーナル ラウンド9）
        close = pd.read_parquet(self._path("close"), columns=[c for c in df.columns if c in set(pq.read_schema(self._path("close")).names)])
        close.index = pd.to_datetime(close.index)
        ref = close.reindex(df.index.union(close.index)).ffill().shift(1).reindex(df.index)  # 権利落ち日の前日の終値
        df = df.mask((df / ref.reindex(columns=df.columns)) > 0.3)
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]
        return df

    def _raw(self, f: str) -> pd.DataFrame:
        if not self._path(f).exists():
            return pd.DataFrame()
        df = pd.read_parquet(self._path(f))
        df.index = pd.to_datetime(df.index)
        return df

    def has_splits(self) -> bool:
        return self._path("splits").exists()

    def split_factor(self, index: pd.DatetimeIndex, codes) -> pd.DataFrame:
        """分割調整済みの株価を「その日の実際の株価」に戻す倍率（その日より後に起きた分割の比率の積）。
        Yahoo の株価は過去にさかのぼって分割調整されているので、後で分割した銘柄の古い株価は実際より低く見える
        （例: 2023年に25分割したNTTの2015年の株価は、実際の1/25に見える）。呼値の単位・株価の水準・最低株価の判定に使う。"""
        cols = list(codes)
        out = pd.DataFrame(1.0, index=index, columns=cols)
        if not self.has_splits():
            return out
        have = set(pq.read_schema(self._path("splits")).names)
        sp = pd.read_parquet(self._path("splits"), columns=[c for c in cols if c in have])
        sp.index = pd.to_datetime(sp.index)
        sp = sp.where(sp > 0)
        for c in sp.columns:
            ev = sp[c].dropna()
            ev = ev[(ev > 0) & (ev != 1)]
            if ev.empty:
                continue
            f = pd.Series(1.0, index=index)
            for d, ratio in ev.items():
                f[index < d] *= float(ratio)  # 分割日より前の日は、実際の株価 = 調整後 × 比率
            out[c] = f.to_numpy()
        return out

    def save(self, panel: dict) -> None:
        for f in STORE_FIELDS:
            if f not in panel or panel[f] is None or (f in ("dividends", "splits") and panel[f].empty):
                continue
            df = panel[f].sort_index()
            df.index.name = "date"
            df.columns = [str(c) for c in df.columns]
            df.astype("float32").to_parquet(self._path(f), compression="zstd")

    def upsert(self, new: dict, replace: set[str] = frozenset()) -> None:
        """new の値で上書き。replace の銘柄は既存データを捨ててから入れ直す。"""
        if not new or new["close"].empty:
            return
        old = self.load(clean=False)
        for f in ("dividends", "splits"):  # 生のまま（読み込み時の補正をかけずに）引き継ぐ
            old[f] = self._raw(f)
        merged = {}
        for f in STORE_FIELDS:
            n = new.get(f, pd.DataFrame())
            o = old[f].drop(columns=[c for c in replace if c in old[f].columns]) if not old[f].empty else old[f]
            merged[f] = n.combine_first(o) if not o.empty and not n.empty else (n if not n.empty else o)
        self.save(merged)

    def last_dates(self) -> pd.Series:
        if not self.exists():
            return pd.Series(dtype=object)
        c = self.load(fields=["close"])["close"]
        return c.apply(lambda s: s.last_valid_index()).dropna().map(lambda d: d.strftime("%Y-%m-%d"))

    def first_dates(self) -> pd.Series:
        if not self.exists():
            return pd.Series(dtype=object)
        c = self.load(fields=["close"])["close"]
        return c.apply(lambda s: s.first_valid_index()).dropna().map(lambda d: d.strftime("%Y-%m-%d"))


SUFFIX = ".T"  # Yahoo のティッカーの末尾（東証）。米国株の研究（kabuscout/us.py）では "" にする


def ticker(code: str) -> str:
    """Yahoo のティッカー。指数（^N225 など）はそのまま、個別株は「コード.T」。"""
    return code if code.startswith("^") else f"{code}{SUFFIX}"


def _wide(raw: pd.DataFrame, codes: list[str]) -> dict:
    out = {f: [] for f in STORE_FIELDS}
    if raw is None or raw.empty:
        return out
    if not isinstance(raw.columns, pd.MultiIndex):
        raw.columns = pd.MultiIndex.from_product([[ticker(codes[0])], raw.columns])
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    for f in STORE_FIELDS:
        try:
            w = raw.xs(_YF_NAME[f], axis=1, level=1)
        except KeyError:
            continue
        w.columns = [str(c)[: -len(SUFFIX)] if SUFFIX and str(c).endswith(SUFFIX) else str(c) for c in w.columns]
        out[f].append(w.astype("float32"))
    return out


def _download(codes: list[str], batch: int, **kw) -> dict:
    parts = {f: [] for f in STORE_FIELDS}
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        for attempt in range(3):
            try:
                raw = yf.download([ticker(c) for c in chunk], group_by="ticker",
                                  auto_adjust=False, actions=True, progress=False, threads=True, **kw)
                for f, lst in _wide(raw, chunk).items():
                    parts[f] += lst
                break
            except Exception as e:
                log.warning("取得失敗 (%d/%d) 再試行 %d: %s", i, len(codes), attempt + 1, e)
                time.sleep(5 * (attempt + 1))
        if (i // batch) % 5 == 0:
            log.info("  株価取得 %d / %d", min(i + batch, len(codes)), len(codes))
        time.sleep(0.5)
    out = {}
    for f in STORE_FIELDS:
        if parts[f]:
            df = pd.concat(parts[f], axis=1)
            df = df.loc[:, ~df.columns.duplicated()]
            out[f] = df
        else:
            out[f] = pd.DataFrame()
    out = fill_blank_close(out, batch)  # 下の dropna で、終値だけ空の日を丸ごと落とす前に埋める
    if not out["close"].empty:
        keep = out["close"].dropna(how="all", axis=1).columns
        out = {f: v.reindex(columns=keep).dropna(how="all", axis=0) if f == "close" else v.reindex(columns=keep)
               for f, v in out.items()}
        idx = out["close"].index
        out = {f: v.reindex(idx) for f, v in out.items()}
    return out


def _meta_last_price(codes: list[str], day: pd.Timestamp, batch: int = 0) -> dict[str, float]:
    """Yahoo の日足の応答（v8 chart）の meta.regularMarketPrice（銘柄 → 値）。最後の取引の時刻が day の日のものだけ。
    終値が空の時間帯もこの値は前の営業日の終値のまま残る（2026-12-02 夜の全銘柄の検証で 3,440 銘柄が正式な終値と一致・§125）。
    yfinance 経由の1時間足の最後の値は使わない（2026-12-05 の夜の検証で正式な終値との一致は3割）。銘柄ごとに1回取る（8本ずつ並行）。"""
    from concurrent.futures import ThreadPoolExecutor
    from yfinance.data import YfData
    tz = ZoneInfo("Asia/Tokyo")

    def one(code):
        for k in range(3):
            try:
                r = YfData().get(url=f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker(code)}",
                                 params={"range": "5d", "interval": "1d"}, timeout=30)
                if r.status_code != 200:
                    time.sleep(2 * (k + 1))
                    continue
                m = r.json()["chart"]["result"][0].get("meta", {})
                px, t = m.get("regularMarketPrice"), m.get("regularMarketTime")
                if px is None or t is None or datetime.fromtimestamp(t, tz).date() != day.date():
                    return code, None
                return code, float(px)
            except Exception:
                time.sleep(2 * (k + 1))
        return code, None

    with ThreadPoolExecutor(8) as ex:
        return {c: v for c, v in ex.map(one, codes) if v is not None}


def fill_blank_close(out: dict, batch: int, source=None) -> dict:
    """Yahoo は日本時間 0:00〜6:40 ごろ、前の営業日の日足の終値だけを空にする（始値・高値・安値・出来高は残る。ジャーナル §125）。
    最新の日がその形（始値がある銘柄の半分以上で終値が空）のときだけ、空の終値を Yahoo の meta の最後の取引の値で埋める
    （_meta_last_price。最後の取引がその日のものだけ）。日足の終値があるときは何もしない。埋めた値は、後の実行の差分取得で Yahoo の正式な値に置き換わる（upsert は新しい値を優先）。"""
    o, c = out.get("open", pd.DataFrame()), out.get("close", pd.DataFrame())
    if o.empty or c.empty or o.dropna(how="all").empty:
        return out
    day = o.dropna(how="all").index.max()
    has_open = o.loc[day].notna()
    cl = c.reindex(index=[day], columns=o.columns).iloc[0]
    blank = has_open & cl.isna()
    n_open = int(has_open.sum())
    if not n_open or int(blank.sum()) < max(3, 0.5 * n_open):
        return out
    codes = [str(x) for x in blank[blank].index]
    got = (source or _meta_last_price)(codes, day, batch)
    fill = pd.Series(got, dtype="float64").reindex(codes).dropna()
    c = c.reindex(index=c.index.union([day]), columns=c.columns.union(fill.index))
    if len(fill):
        c.loc[day, fill.index] = fill.astype("float32").to_numpy()
    out = dict(out)
    out["close"] = c
    log.warning("%s の日足の終値が %d/%d 銘柄で空（Yahoo の夜中の切り替え・ジャーナル §125）。最後の取引の値（meta）で %d 銘柄を埋めました",
                day.date(), int(blank.sum()), n_open, len(fill))
    return out


def last_final_day(now: datetime | None = None) -> pd.Timestamp:
    """値段が確定している最新の日付（JST 15:40 より前なら前の日まで。場中の途中の足は保存しない）。"""
    now = now or datetime.now(ZoneInfo("Asia/Tokyo"))
    today = pd.Timestamp(now.date())
    return today if (now.hour, now.minute) >= (15, 40) else today - pd.Timedelta(days=1)


def drop_unfinished(out: dict, last: pd.Timestamp) -> dict:
    """last より後の足（場中の途中経過）を落とす。朝の予備起動が途中の値段を保存して、
    夕方の差分で「分割の疑い」と取り違えないように（ジャーナル §100）。"""
    return {f: (v if v.empty else v[v.index <= last]) for f, v in out.items()}


def update_prices(store: PriceStore, codes: list[str], cfg: dict) -> None:
    """差分更新。新規銘柄・分割検知銘柄・履歴が設定より短い銘柄は全期間取得。"""
    batch = cfg["data"]["batch_size"]
    hstart = cfg["data"]["history_start"]
    last = store.last_dates().to_dict()
    meta = store.meta()

    cutoff = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d")
    today = datetime.now().strftime("%Y-%m-%d")
    recently_tried = lambda c: meta.get(f"tried:{c}", "") >= (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    # データが1本も無い銘柄（新規上場直後など）は週1回だけ取り直す
    fresh = [c for c in codes if (c not in last and not recently_tried(c))
             or (c in last and (last[c] < cutoff or meta.get(c, "9999") > hstart))]
    probe = ["7203"] if "7203" in codes else codes[:50]  # 配当のある銘柄で確かめる（米国株の研究では先頭の50銘柄）
    if last and (not store.load_dividends(codes=probe).shape[1] or not store.has_splits()):
        # 配当・分割のデータを持っていない旧形式の保存データ → 一度だけ全期間を取り直して揃える
        log.info("配当・分割のデータを揃えるため、全銘柄の全期間を取り直します（初回のみ）")
        fresh = [c for c in codes if c in last or not recently_tried(c)]
    incremental = [c for c in codes if c in last and c not in set(fresh)]

    replace: set[str] = set()
    if incremental:
        start = (pd.to_datetime(min(last[c] for c in incremental)) - timedelta(days=10)).strftime("%Y-%m-%d")
        log.info("差分取得: %d 銘柄 (%s〜)", len(incremental), start)
        recent = drop_unfinished(_download(incremental, batch, start=start), last_final_day())
        if not recent["close"].empty:
            # 分割・併合の検知: 既存データと重なる期間の終値が2%以上ずれたら取り直し
            old = store.load(start=start, fields=["close"])["close"]
            common = recent["close"].columns.intersection(old.columns)
            a = recent["close"][common]
            b = old[common].reindex(a.index)
            diff = (a / b - 1).abs().max()
            split_codes = sorted(diff[diff > 0.02].index)
            if len(split_codes) > max(20, 0.2 * len(common)):
                # 大量の銘柄が一斉にずれるのは分割ではなく Yahoo 側の一時的な不具合（日付ずれ等）
                log.warning("株価データの不整合が多すぎます（%d銘柄）。今回の差分は取り込みません", len(split_codes))
                return
            if split_codes:
                log.info("分割等を検知、全期間再取得: %s", split_codes[:20])
                fresh += split_codes
                recent = {f: v.drop(columns=split_codes, errors="ignore") for f, v in recent.items()}
            store.upsert(recent)

    if fresh:
        log.info("全期間取得: %d 銘柄 (%s〜)", len(fresh), hstart)
        full = drop_unfinished(_download(fresh, batch, start=hstart), last_final_day())
        replace = set(full["close"].columns) if not full["close"].empty else set()
        store.upsert(full, replace=replace)
        for c in fresh:
            meta[c] = hstart  # 取得を試みた開始日（上場が新しい銘柄を毎回取り直さないため）
            meta[f"tried:{c}"] = today
        store.save_meta(meta)


def load_panel(store: PriceStore, start: str | None = None, end: str | None = None,
               codes: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """日付×銘柄のワイド形式 DataFrame の辞書 {open, high, low, close, volume} を返す。"""
    return store.load(start=start, end=end, codes=codes)


def clean_panel(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Yahoo の記録ミス（1日だけ価格が1/10になる等）を除去する。
    東証には値幅制限があり、数日で2.5倍/0.4倍以上動くことはまずないので、
    その日より前の7本（3本以上）の中央値から2.5倍以上離れた足を欠損扱いにする。
    その日までのデータだけを見る（後ろ向きの窓、§129）。前は前後1週間の中央値（center=True）で、検証の表（先の日まである）と
    本番の表（その日で終わる）で消す足が変わり、市場全体・業種の平均がずれていた（lab-pdiag、2026-12-09）。"""
    c = panel["close"]
    med = c.rolling(7, min_periods=3).median().shift(1)
    ratio = (c / med).abs()
    bad = (ratio > 2.5) | (ratio < 0.4) | (c <= 0)
    n = int(bad.to_numpy().sum())
    if n:
        log.info("異常値を除去: %d 本", n)
        panel = {k: v.mask(bad) for k, v in panel.items()}
    return panel
