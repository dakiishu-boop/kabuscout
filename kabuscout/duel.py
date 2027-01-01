"""Webページの「直感 vs AI」タブに渡すデータ。

見る人が自分で2つ選び、10営業日後に「自分の2つ・AIの上位2つ・候補全体の平均」を比べる練習。お金は動かさない。
ここで作るのは公開の株価から計算できる値だけ。**見る人の選択はその人のブラウザ（localStorage）にだけ残り、
このリポジトリ・DB・AI の学習には入らない**（ページ側から送る先も無い）。"""
from __future__ import annotations

import pandas as pd

WAIT = 3  # 欠けた株価を待つ営業日数。過ぎたら、欠けた銘柄を外して数える


def next_trading_day(d: str) -> str:
    from .pipeline import is_trading_day
    t = pd.Timestamp(d) + pd.Timedelta(days=1)
    while not is_trading_day(t):
        t += pd.Timedelta(days=1)
    return t.strftime("%Y-%m-%d")


def hold_returns(cfg: dict, signals: pd.DataFrame) -> dict:
    """{候補日: {entry, exit, ret: {銘柄: 騰落率}}}。候補日の翌営業日の寄付きで買い、候補日から H 営業日目の終値で売る。
    learner.forward_paths の「期限切れ」と同じ窓。利確・損切・コストは入れない。H 日目が来ていない候補日は出さない。"""
    from .data import PriceStore
    H = int(cfg["labeling"]["horizon_days"])
    if signals.empty:
        return {}
    start = (pd.Timestamp(signals["date"].min()) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    p = PriceStore(cfg["data"]["price_dir"]).load(start=start, codes=sorted(set(signals["code"])))
    o, c = p["open"], p["close"]
    pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(c.index)}
    out = {}
    for day, g in signals.groupby("date"):
        i = pos.get(day)
        if i is None or i + H >= len(c.index):
            continue
        ret = {}
        for code in g["code"]:
            if code not in c.columns:
                continue
            a, b = o[code].iloc[i + 1], c[code].iloc[i + H]
            if a > 0 and b > 0:  # 欠けている（NaN）銘柄は入れない
                ret[code] = round(float(b / a - 1), 6)
        if len(ret) < len(g) and i + H + WAIT >= len(c.index):  # 株価が遅れて届くことがあるので、欠けがあれば数日待つ
            continue
        out[day] = dict(entry=c.index[i + 1].strftime("%Y-%m-%d"), exit=c.index[i + H].strftime("%Y-%m-%d"), ret=ret)
    return out


def collect(con, cfg: dict, signals: pd.DataFrame) -> dict | None:
    """表示用。失敗しても日々の実行（売買・保存・ほかのタブ）は止めない。"""
    try:
        if signals.empty:
            return None
        latest = str(signals["date"].max())
        sec = dict(con.execute("SELECT code, sector33 FROM universe").fetchall())
        codes = signals.loc[signals["date"] == latest, "code"]
        return dict(signal_date=latest, pick_date=next_trading_day(latest), horizon=int(cfg["labeling"]["horizon_days"]),
                    sectors={k: sec[k] for k in codes if sec.get(k)}, res=hold_returns(cfg, signals))
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("直感 vs AI のデータ作りに失敗（表示だけ省略）: %s", e)
        return None
