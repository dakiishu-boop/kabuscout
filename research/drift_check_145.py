"""§145: 前向きの記録の特徴量の食い違い（ローソク足の形）が §129（clean_panel の後ろ向きの窓）から来ているかの確かめ。

本番は変えない。記録（バックアップの scored/）と、後で取った株価から計算し直した値を、forward.drift と同じ基準で比べる。
- 後の株価 2つ: local = 手元の株価（11/17 16:19 JST 保存、10/28〜11/16 の記録日）、fresh = 今日 Yahoo から取り直した足（全22日）
- 消す足の判定 2つ: old_live = 古い判定（前後1週間の中央値）を記録した日で終わる表で（記録した時の見え方）、new = §129 の判定
使い方: PYTHONPATH=. python research/drift_check_145.py [--fetch]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from kabuscout import data as kdata

ROOT = Path("/Users/enomotodaiki/claude株学習/data")
OUT = ROOT / "research_cache" / "drift_145"
FEATS = ["lower_shadow", "upper_shadow", "close_pos", "body", "atr_pct"]
LAST_DAY = pd.Timestamp("2026-12-01")       # 12/15 の forward.json で比べた最後の日（22日）
LOCAL_LAST = pd.Timestamp("2026-11-16")     # 手元の株価は 11/17 16:19 JST に保存。11/17 の記録（17:08 JST）より前なので外す
START = "2025-06-01"
FIELDS = ["open", "high", "low", "close", "volume"]


def load_logged() -> pd.DataFrame:
    fs = sorted(glob.glob(str(OUT / "scored" / "*.parquet")))
    cols = ["date", "code", "run_at", "open", "high", "low", "close", "atr"] + FEATS
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["run_at"] == df.groupby("date")["run_at"].transform("min")]   # forward.load(first_only=True) と同じ
    return df[df["date"] <= LAST_DAY].reset_index(drop=True)


def local_panel(codes) -> dict:
    st = kdata.PriceStore(ROOT / "prices")
    p = st.load(start=START, codes=list(codes), fields=FIELDS, clean=False, drop_closed=True)
    return {k: v.astype("float64") for k, v in p.items()}


def fresh_panel(codes, fetch: bool) -> dict:
    d = OUT / "fresh"
    if fetch:
        d.mkdir(parents=True, exist_ok=True)
        parts = kdata._download(sorted(codes), 200, start=START, end="2026-12-03")
        for f in FIELDS:
            v = parts.get(f)
            w = pd.concat(v, axis=1) if isinstance(v, list) else v
            w = w.loc[:, ~w.columns.duplicated()]
            w.to_parquet(d / f"{f}.parquet")
    p = {f: pd.read_parquet(d / f"{f}.parquet") for f in FIELDS}
    p = {f: v.astype("float32").astype("float64") for f, v in p.items()}  # 本番の保存（float32）に揃える
    closed = kdata.closed_days(p["close"])
    return {f: v[~v.index.isin(closed)] for f, v in p.items()}


def mask_new(c):
    med = c.rolling(7, min_periods=3).median().shift(1)
    r = (c / med).abs()
    return (r > 2.5) | (r < 0.4) | (c <= 0)


def mask_old(c):
    med = c.rolling(7, center=True, min_periods=3).median()
    r = (c / med).abs()
    return (r > 2.5) | (r < 0.4) | (c <= 0)


def features(p: dict, bad) -> dict:
    """indicators.compute と同じ式（ローソク足の形・ATR だけ）。"""
    p = {k: v.mask(bad) for k, v in p.items()}
    c = p["close"].ffill(limit=5)
    o, h, l = p["open"].fillna(c), p["high"].fillna(c), p["low"].fillna(c)
    prev = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - prev).abs(), (l - prev).abs()))
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rng = (h - l).replace(0, np.nan)
    return dict(atr_pct=atr / c, body=(c - o) / atr, lower_shadow=(np.minimum(o, c) - l) / rng,
                upper_shadow=(h - np.maximum(o, c)) / rng, close_pos=(c - l) / rng, close=c, open=o, high=h, low=l)


def differs(x, y):
    x, y = x.astype(float), y.astype(float)
    return (x.isna() != y.isna()) | ((x - y).abs() > 1e-6 * np.maximum(1.0, y.abs()))


def pick(frame: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    s = frame.stack(future_stack=True)
    idx = pd.MultiIndex.from_arrays([rows["date"], rows["code"]])
    return s.reindex(idx).to_numpy()


def analyse(name: str, p: dict, rows: pd.DataFrame) -> dict:
    c = p["close"]
    rows = rows[rows["date"].isin(c.index) & rows["code"].isin(c.columns)].reset_index(drop=True)
    bn, bo_full = mask_new(c), mask_old(c)
    fn = features(p, bn)
    # 本番の表に行があるか（新しい判定で終値がある）。forward.drift は記録と今の表の両方にある行だけを比べる
    rows["in_new"] = ~np.isnan(pick(fn["close"].where(~bn), rows))
    pos = {d: i for i, d in enumerate(c.index)}
    res_old = {f: np.full(len(rows), np.nan) for f in FEATS}
    flip_bar = np.zeros(len(rows), bool)
    flip_hist = np.zeros(len(rows), bool)
    for t, g in rows.groupby("date"):
        i = pos[t]
        bo = bo_full.iloc[: i + 1].copy()
        tail = c.iloc[max(0, i - 6): i + 1]
        bo.iloc[-3:] = mask_old(tail).iloc[-3:].to_numpy()   # 記録した日で終わる表での古い判定（最後の3本は先が無い）
        sub = {k: v.iloc[: i + 1] for k, v in p.items()}
        fo = features(sub, bo)
        cols = g["code"].to_numpy()
        for f in FEATS:
            res_old[f][g.index] = fo[f].loc[t, cols].to_numpy()
        fl = (bo != bn.iloc[: i + 1])
        flip_bar[g.index] = fl.loc[t, cols].to_numpy()
        flip_hist[g.index] = fl.iloc[-61:][cols].any().to_numpy()
    rows["flip_bar"], rows["flip_hist"] = flip_bar, flip_hist
    # 足そのもの: 記録の 高値/終値・安値/終値・始値/終値 と後の足（新しい判定の後）の比
    for k in ("high", "low", "open"):
        rows[f"r_{k}_now"] = pick(fn[k] / fn["close"], rows)
        rows[f"r_{k}_log"] = rows[k] / rows["close"]
    rows["bar_changed"] = np.any([differs(rows[f"r_{k}_log"], rows[f"r_{k}_now"]) & ~(
        (rows[f"r_{k}_log"] - rows[f"r_{k}_now"]).abs() < 1e-5) for k in ("high", "low", "open")], axis=0)
    rows["close_ratio"] = rows["close"] / pick(fn["close"], rows)
    out = dict(snapshot=name, days=int(rows["date"].nunique()), rows=int(len(rows)), rows_in_new=int(rows["in_new"].sum()),
               flip_bar_rows=int(rows["flip_bar"].sum()), flip_hist_rows=int(rows["flip_hist"].sum()),
               bar_changed_rows=int(rows["bar_changed"].sum()))
    bc = rows[rows["bar_changed"]]
    out["bar_change_kind"] = dict(  # 足のどこが変わったか（記録 → 後の足）
        high_rel_up=int((bc["r_high_now"] > bc["r_high_log"] + 1e-5).sum()), high_rel_down=int((bc["r_high_now"] < bc["r_high_log"] - 1e-5).sum()),
        low_rel_down=int((bc["r_low_now"] < bc["r_low_log"] - 1e-5).sum()), low_rel_up=int((bc["r_low_now"] > bc["r_low_log"] + 1e-5).sum()),
        open_rel_diff=int(((bc["r_open_now"] - bc["r_open_log"]).abs() > 1e-5).sum()),
        close_diff=int(((bc["close_ratio"] - 1).abs() > 1e-5).sum()), close_diff_all_rows=int(((rows["close_ratio"] - 1).abs() > 1e-5).sum()))
    r = rows[rows["in_new"]].copy()
    ri = rows["in_new"].to_numpy()
    for f in FEATS:
        new = pd.Series(pick(fn[f], r), index=r.index)
        old = pd.Series(res_old[f][ri], index=r.index)
        dn, do = differs(r[f], new), differs(r[f], old)
        nanmis = r[f].isna() != new.isna()
        out[f] = dict(
            share_new=round(float(dn.mean()), 4), share_old_live=round(float(do.mean()), 4), n_new=int(dn.sum()),
            n_old_live=int(do.sum()), nan_vs_value=int((dn & nanmis).sum()), value_vs_value=int((dn & ~nanmis).sum()),
            on_flip_bar=int((dn & r["flip_bar"]).sum()), on_flip_hist=int((dn & r["flip_hist"]).sum()),
            on_bar_changed=int((dn & r["bar_changed"]).sum()),
            share_if_bar_same=round(float(dn[~r["bar_changed"]].mean()), 4),
            share_if_bar_changed=round(float(dn[r["bar_changed"]].mean()), 4) if r["bar_changed"].any() else None,
            share_if_flip_hist=round(float(dn[r["flip_hist"]].mean()), 4) if r["flip_hist"].any() else None,
            share_if_no_flip=round(float(dn[~r["flip_hist"]].mean()), 4))
    by_day = r.assign(m=differs(r["lower_shadow"], pd.Series(pick(fn["lower_shadow"], r), index=r.index)))
    out["lower_shadow_by_day"] = {str(d.date()): [int(g["m"].sum()), int(len(g)), int(g["bar_changed"].sum())]
                                  for d, g in by_day.groupby("date")}
    out["run_at_by_day"] = {str(d.date()): g["run_at"].iloc[0] for d, g in rows.groupby("date")}
    return out


def main():
    fetch = "--fetch" in sys.argv
    logged = load_logged()
    print("記録の行（最初の回、〜12/1）:", len(logged), "日数:", logged["date"].nunique())
    res = dict(logged_rows=int(len(logged)), logged_days=int(logged["date"].nunique()))
    codes = sorted(logged["code"].astype(str).unique())
    res["local"] = analyse("local", local_panel(codes), logged[logged["date"] <= LOCAL_LAST])
    print(json.dumps(res["local"], ensure_ascii=False, indent=1))
    try:
        res["fresh"] = analyse("fresh", fresh_panel(codes, fetch), logged)
        print(json.dumps(res["fresh"], ensure_ascii=False, indent=1))
    except Exception as e:
        res["fresh_error"] = repr(e)
        print("fresh:", repr(e))
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
