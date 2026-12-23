"""買って持つだけの ETF（配当込み・円）の成績。銘柄を選ぶ仕組みの「比べる相手」（docs/JOURNAL.md §167）。

  python research/etf_hold.py --start 2019-01-04 --end 2026-12-18

Yahoo の ETF の値には誤りが2種類あり、そのまま足すと成績が良く見える。ここで直してから使う:
- 同じ配当の二重計上（1489 は3回、1577 は5回）。1489 の 2023-01-10 の 145円は、30分割の前の単位の額が、分割後の株価に付いている（それだけで +10%）。
- 分割の反映が数日ずれる（1489 の 2024-01-17〜18、1306 の 2026-03-30〜31）。
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

log = logging.getLogger("etf_hold")
HIGH = {"1489.T": "日経高配当株50", "1577.T": "野村高配当70", "1651.T": "TOPIX高配当40", "1478.T": "MSCI高配当"}      # 上乗せの比べに使う4本
MORE = {"1698.T": "東証配当フォーカス100", "1494.T": "S&P/JPX 配当貴族", "1399.T": "MSCI 高配当低ボラ", "1477.T": "MSCI 最小分散", "1591.T": "JPX日経400", "1306.T": "TOPIX"}


def total_return(close: pd.Series, div: pd.Series) -> tuple[pd.Series, list[str]]:
    """配当込みの日ごとの騰落と、直した所。配当は、その日の終値で同じ ETF を買い直した計算。"""
    c, q, notes = close.dropna().copy(), div.reindex(close.dropna().index).fillna(0.0), []
    jump = (c / c.shift(1)).to_numpy()
    for i in np.nonzero((jump < 0.5) | (jump > 2))[0]:              # 1日で半分以下か2倍以上になり、1週間のうちに元の高さへ戻る間の値は使わない
        back = [j for j in range(i + 1, min(i + 6, len(c))) if 0.7 < c.iloc[j] / c.iloc[i - 1] < 1.4]
        if back and np.isfinite(c.iloc[i - 1]):
            notes.append(f"{c.index[i].date()} から {back[0] - i}日の株価")
            c.iloc[i:back[0]] = np.nan
    c = c.ffill()
    paid = q.index[q > 0]
    for a, b in zip(paid[:-1], paid[1:]):                           # 1週間のうちに続けて付いた配当は、最初の1回だけ数える
        if (b - a).days <= 7:
            notes.append(f"{b.date()} の配当 {q[b]:g}円（{a.date()} の {q[a]:g}円と二重）")
            q[b] = 0.0
    return ((c + q) / c.shift(1) - 1).fillna(0.0), notes


def fetch(codes, start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Yahoo の終値（分割だけ直したもの）と配当。1本ずつ、だめなら待ってやり直す。取れなかったものは入らない。"""
    import yfinance as yf
    out = {}
    for k in codes:
        for wait in (0, 10, 30):
            time.sleep(wait)
            try:
                h = yf.Ticker(k).history(start=start, end=end, auto_adjust=False, actions=True)
                if len(h):
                    h.index = h.index.tz_localize(None).normalize()
                    out[k] = h[["Close", "Dividends"]]
                    break
            except Exception as e:
                log.warning("%s が取れません: %s", k, type(e).__name__)
    return out


def average(raw: dict[str, pd.DataFrame], cal: pd.DatetimeIndex) -> pd.Series:
    """4本を同じ額ずつ、cal の先頭の引けで買って持ち続けたときの資産（先頭を1とする）。1本でも無ければ止める。"""
    if set(HIGH) - set(raw):
        raise RuntimeError("ETF の株価が足りません: " + " ".join(sorted(set(HIGH) - set(raw))))
    w = pd.DataFrame({k: (1 + total_return(raw[k]["Close"], raw[k]["Dividends"])[0]).cumprod() for k in HIGH}).reindex(cal).ffill()
    return (w / w.iloc[0]).mean(axis=1)


def table(raw: dict[str, pd.DataFrame], start: str, end: str) -> str:
    L = [f"買って持つだけの ETF（配当込み、{start}〜{end}）", "", "| ETF | 年率 | 最大下落 | 年ごと | 直した所 |", "|---|---|---|---|---|"]
    for k, h in raw.items():
        r, notes = total_return(h["Close"], h["Dividends"])
        r = r.loc[start:end]
        w = (1 + r.where(r.index != r.index[0], 0.0)).cumprod()
        y = w.groupby(w.index.year).last()
        y = y / y.shift(1).fillna(1.0) - 1
        L.append(f"| {k[:-2]} {(HIGH | MORE).get(k, '')} | {w.iloc[-1] ** (365.25 / (w.index[-1] - w.index[0]).days) - 1:+.1%} | {(w / w.cummax() - 1).min():.0%} | "
                 + " ".join(f"{int(a) % 100}:{v * 100:+.0f}" for a, v in y.items()) + f" | {'、'.join(x for x in notes if x[:10] >= start) or 'なし'} |")
    return "\n".join(L)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2019-01-04")
    p.add_argument("--end", default=str(pd.Timestamp.now().date()))
    a = p.parse_args()
    lead = str((pd.Timestamp(a.start) - pd.Timedelta(days=30)).date())
    print(table(fetch(HIGH | MORE, lead, str((pd.Timestamp(a.end) + pd.Timedelta(days=1)).date())), a.start, a.end))
