"""^N225 が欠けた日の調査と、breadth25・sector_mom20・rs_sector20 の本番／検証のずれの調査（2026-12-08 の依頼）。

読むだけ。キャッシュ・台帳・本番の設定には書かない。結果はログに JSON で出す（=====NAME_BEGIN===== 〜 _END=====）。
  python research/n225_audit.py dump        … ^N225 の保存値・各日の銘柄数・過去の ^N225 が空の取引日
  python research/n225_audit.py three       … 3 列を本番の経路（その日までの約 800 日）と検証の経路（build_full の 3 年ごとの区切り）で
                                              計算し直し、差の大きさと原因（平均に入る銘柄の違い・その中の「後で基準を満たす銘柄」）を分ける

3 列の計算は indicators.compute の該当行と同じ式（c = 終値.ffill(limit=5)、25日線より上の割合、業種ごとの 20 日騰落率の中央値）を、
pool.build_window と同じ手順（data.load_panel＝clean_panel つき → 流動性で銘柄を絞る → float32）で作った表に当てる。
一部の日は indicators.compute そのものでも計算して、式の写しが一致することを確かめる（check_exact）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

THREE = ["breadth25", "sector_mom20", "rs_sector20"]


def _emit(name: str, obj) -> None:
    print(f"====={name}_BEGIN=====")
    print(json.dumps(obj, ensure_ascii=False, default=str))
    print(f"====={name}_END=====", flush=True)


def _env():
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    cfg = load_config()
    store = PriceStore(cfg["data"]["price_dir"])
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    return cfg, store, uni


def dump() -> None:
    cfg, store, uni = _env()
    proxy = cfg["universe"]["market_proxy"]
    raw = store.load(fields=["close", "open"], clean=False, drop_closed=False)
    c, o = raw["close"], raw["open"]
    stocks = [x for x in c.columns if not str(x).startswith("^")]
    n = c[stocks].notna().sum(axis=1)
    no = o[stocks].notna().sum(axis=1)
    closed = set(store.closed_days())
    s = c[proxy]
    recent = c.index[c.index >= pd.Timestamp("2023-01-01")]
    _emit("N225SERIES", dict(
        last_date=str(c.index.max().date()), n_rows=len(c),
        rows=[[str(d.date()), None if pd.isna(s[d]) else float(s[d]), None if pd.isna(o.at[d, proxy]) else float(o.at[d, proxy]),
               int(n[d]), int(no[d]), d in closed] for d in recent]))
    gap = c.index[s.isna() & (n >= 50)]
    same = (c[stocks].eq(c[stocks].shift(1)) & c[stocks].notna() & c[stocks].shift(1).notna()).sum(axis=1) / n.clip(lower=1)
    rows = [[str(d.date()), int(n[d]), round(float(same[d]), 3), d in closed] for d in gap]
    _emit("N225GAPS", dict(n=len(rows), n_kept_as_trading=sum(1 for r in rows if not r[3]), rows=rows))
    # 検証（バックテスト）の暦: ^N225 が空でない日（backtest.run・seed_drawdowns と同じ読み方）
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy]
    cal = m.dropna().index
    load_idx = m.index
    missing_from_cal = load_idx.difference(cal)
    _emit("BTCAL", dict(rows_after_closed_drop=len(load_idx), cal_days=len(cal),
                        trading_rows_without_n225=[str(d.date()) for d in missing_from_cal]))
    # scored（本番の全候補の記録）の先頭行の地合いの値
    sd = cfg["data"]["db_path"].parent / "scored"
    out = []
    for f in sorted(sd.glob("*.parquet")):
        d = pd.read_parquet(f, columns=None)
        r = d.iloc[0]
        out.append(dict(file=f.name, date=str(pd.Timestamp(r["date"]).date()),
                        **{k: (None if pd.isna(r.get(k)) else float(r.get(k))) for k in
                           ("mkt_dev75", "mkt_ret5", "mkt_ret20", "mkt_vol20", "breadth25", "stress")}))
    _emit("SCOREDMKT", out)


# ---------------------------------------------------------------- three columns
def _three_from(close: pd.DataFrame, sectors: pd.Series) -> dict:
    """indicators.compute の該当行と同じ式。close は build_window と同じく絞った後の float32 の終値（^N225 を含む）。"""
    c = close.ffill(limit=5)
    sma25 = c.rolling(25, min_periods=25).mean()
    above = (c > sma25).where(sma25.notna())
    breadth = above.mean(axis=1)
    r20 = c / c.shift(20) - 1
    sec = sectors.reindex(c.columns)
    sec_med = r20.T.groupby(sec).median().T
    mapped = sec_med.reindex(columns=sec.values)
    mapped.columns = c.columns
    return dict(breadth25=breadth, sector_mom20=mapped, rs_sector20=r20 - mapped)


def _window(raw: dict, start: pd.Timestamp, end: pd.Timestamp, cfg: dict, proxy: str):
    """pool.build_window の前半と同じ: その期間の表 → clean_panel → 流動性で絞る → float32。"""
    from kabuscout.data import clean_panel
    sl = {k: v[(v.index >= start) & (v.index <= end)] for k, v in raw.items()}
    sl = clean_panel(sl)
    tvroll = (sl["close"] * sl["volume"]).rolling(20, min_periods=10).mean()
    tv = tvroll.max()
    thr = cfg["universe"]["min_turnover_jpy"]
    keep = [c for c in sl["close"].columns if tv.get(c, 0) >= thr or c == proxy]
    return sl, keep, tvroll


def three(sample: str = "monthly") -> None:
    from kabuscout import pool
    cfg, store, uni = _env()
    proxy = cfg["universe"]["market_proxy"]
    codes = uni["code"].tolist()
    sectors = uni.set_index("code")["sector33"]
    raw = store.load(codes=codes + [proxy], clean=False, drop_closed=True)  # 休場日・欠けた日は外す（本番の load と同じ）。clean_panel は期間ごとに後でかける
    raw = {k: raw[k] for k in ("close", "volume")}
    idx = raw["close"].index
    thr = cfg["universe"]["min_turnover_jpy"]
    minp = cfg["universe"]["min_price"]
    # 検証の経路: build_full の区切り
    start = pd.Timestamp(cfg["data"]["history_start"])
    end_all = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    look = pool._lookahead(cfg)
    windows, y = [], start
    while y < end_all:
        y2 = min(y + pd.DateOffset(years=3), end_all)
        windows.append((y, y2))
        y = y2
    V = {}
    for (y, y2) in windows:
        ws, we = y - pd.Timedelta(days=pool.WARMUP_DAYS), y2 + pd.Timedelta(days=look)
        sl, keep, tvroll = _window(raw, ws, we, cfg, proxy)
        cl = sl["close"][keep].astype("float32")
        t = _three_from(cl, sectors)
        # 平均に入った銘柄のうち、その日より後に初めて基準を満たす銘柄（＝後のデータで顔ぶれが決まる）
        first_ok = (tvroll[keep] >= thr).idxmax().where((tvroll[keep] >= thr).any())
        V[(y, y2)] = dict(three=t, keep=set(keep), first_ok=first_ok, close=cl, sl=sl, ws=ws, we=we)
        print(f"検証の区切り {y.date()}〜{y2.date()}（読み込み {ws.date()}〜{we.date()}）: 銘柄 {len(keep)}", flush=True)

    def vwin(d):
        for (y, y2), v in V.items():
            if y <= d < y2:
                return v
        return None

    # 比べる日: 2008 年以降の毎月の最終取引日 ＋ 本番の実行日（data/scored のある日）
    days = pd.Series(idx[idx >= pd.Timestamp("2008-01-01")], index=idx[idx >= pd.Timestamp("2008-01-01")])
    sample_days = list(days.groupby([days.index.year, days.index.month]).max())
    sd = cfg["data"]["db_path"].parent / "scored"
    run_days = sorted({pd.Timestamp(f.name[:10]) for f in sd.glob("*.parquet")})
    run_days = [d for d in run_days if d in idx]
    check_days = sorted(set(sample_days) | set(run_days))
    rows, detail = [], []
    for d in check_days:
        v = vwin(d)
        if v is None:
            continue
        ps = d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)
        sl, keep, tvroll = _window(raw, ps, d, cfg, proxy)
        cl = sl["close"][keep].astype("float32")
        tp = _three_from(cl, sectors)
        kp, kv = set(keep), v["keep"]
        fo = v["first_ok"]
        only_v = kv - kp
        fut = {c for c in only_v if pd.notna(fo.get(c)) and fo[c] > d}
        old = {c for c in only_v if pd.notna(fo.get(c)) and fo[c] < ps}
        # 検証の顔ぶれから「その日より後に初めて基準を満たす銘柄」を除いた版（先読みだけを取り除いた検証）
        kv_nf = [c for c in v["close"].columns if c in kv and not (pd.notna(fo.get(c)) and fo[c] > d)]
        t_nf = _three_from(v["close"][kv_nf], sectors)
        # 本番の期間に、検証の顔ぶれを当てた版（顔ぶれだけで差が全部説明できるか）
        kv_in_p = [c for c in sl["close"].columns if c in kv]
        t_pv = _three_from(sl["close"][kv_in_p].astype("float32"), sectors)
        # clean_panel（前後 1 週間の中央値で異常値を消す）の結果がその日で違うか
        cp_mask = sl["close"].loc[d].isna() & raw["close"].loc[d, sl["close"].columns].notna()
        cv_mask = v["sl"]["close"].loc[d].isna() & raw["close"].loc[d, v["sl"]["close"].columns].notna()
        # 判定の対象になりうる銘柄（本番の経路で売買代金・株価の基準を満たす）
        tvd = tvroll.loc[d]
        elig = [c for c in keep if c != proxy and tvd.get(c, 0) >= thr and cl.at[d, c] >= minp]
        rec = dict(date=str(d.date()), run_day=d in set(run_days), n_keep_prod=len(kp), n_keep_verify=len(kv),
                   only_verify=len(only_v), only_verify_future=len(fut), only_verify_old=len(old), only_prod=len(kp - kv),
                   clean_mask_prod=int(cp_mask.sum()), clean_mask_verify=int(cv_mask.sum()),
                   clean_mask_diff=int((cp_mask.reindex(cv_mask.index, fill_value=False) != cv_mask).sum()),
                   n_elig=len(elig))
        b = dict(prod=float(tp["breadth25"].loc[d]), verify=float(v["three"]["breadth25"].loc[d]),
                 verify_nofuture=float(t_nf["breadth25"].loc[d]), prod_win_verify_set=float(t_pv["breadth25"].loc[d]))
        rec["breadth25"] = b
        for col in ("sector_mom20", "rs_sector20"):
            a = tp[col].loc[d].reindex(elig).astype("float64")
            bb = v["three"][col].loc[d].reindex(elig).astype("float64")
            nf = t_nf[col].loc[d].reindex(elig).astype("float64")
            pv = t_pv[col].loc[d].reindex(elig).astype("float64")
            dd = (a - bb).dropna()
            rec[col] = dict(n=int(len(dd)), mean=float(dd.mean()) if len(dd) else None, mean_abs=float(dd.abs().mean()) if len(dd) else None,
                            max_abs=float(dd.abs().max()) if len(dd) else None, share_prod_higher=float((dd > 0).mean()) if len(dd) else None,
                            share_equal=float((dd == 0).mean()) if len(dd) else None,
                            mean_abs_nofuture=float((a - nf).abs().mean()) if len(dd) else None,
                            mean_abs_prodwin_verifyset=float((a - pv).abs().mean()) if len(dd) else None)
        rows.append(rec)
        if len(detail) < 3 and fut:
            detail.append(dict(date=str(d.date()), future_codes=sorted(fut)[:30],
                               first_ok={c: str(fo[c].date()) for c in sorted(fut)[:30]}))
        print(f"{d.date()}: 本番 {len(kp)} 検証 {len(kv)}（検証だけ {len(only_v)}・うち後で基準 {len(fut)}） "
              f"breadth {b['prod']:.4f} / {b['verify']:.4f}", flush=True)
    _emit("THREE", dict(windows=[(str(a.date()), str(b.date())) for a, b in windows], rows=rows, detail=detail))
    check_exact(cfg, store, uni, raw, run_days[-3:] + [d for d in sample_days if d.year in (2012, 2019)][:2], V, vwin, sectors)


def check_exact(cfg, store, uni, raw, days, V, vwin, sectors) -> None:
    """式の写しの確認: pool.build_window（本番の経路）が返す 3 列と、写しで作った 3 列が一致するか。"""
    from kabuscout import pool
    proxy = cfg["universe"]["market_proxy"]
    out = []
    for d in days:
        ps = d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)
        ind, _ = pool.build_window(store, cfg, uni, ps.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"),
                                   keep_from=(d - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
        sl, keep, _ = _window(raw, ps, d, cfg, proxy)
        tp = _three_from(sl["close"][keep].astype("float32"), sectors)
        r = dict(date=str(d.date()), cols_same=sorted(ind["close"].columns) == sorted(keep))
        for col in THREE:
            a = ind[col].loc[d]
            b = tp[col].loc[d]
            if col == "breadth25":
                a, b = float(a.iloc[0]), float(np.float32(b))
                r[col] = dict(build_window=a, copy=b, same=bool(abs(a - b) < 1e-6))
            else:
                b = b.reindex(a.index).astype("float32")
                diff = (a.astype("float64") - b.astype("float64")).abs()
                r[col] = dict(max_abs=float(diff.max()), n=int(diff.notna().sum()))
        out.append(r)
        print("check", r, flush=True)
    # 検証の経路の写しの確認（最後の区切り 1 つ）: pool.build_full と同じ呼び方の build_window
    d = days[0]
    v = vwin(d)
    y, y2 = next(k for k, vv in V.items() if vv is v)
    ind, _ = pool.build_window(store, cfg, uni, v["ws"].strftime("%Y-%m-%d"), v["we"].strftime("%Y-%m-%d"),
                               keep_from=y.strftime("%Y-%m-%d"), keep_to=y2.strftime("%Y-%m-%d"))
    r = dict(date=str(d.date()), path="verify", cols_same=sorted(ind["close"].columns) == sorted(v["keep"]))
    for col in THREE:
        a = ind[col].loc[d]
        b = v["three"][col].loc[d]
        if col == "breadth25":
            r[col] = dict(build_window=float(a.iloc[0]), copy=float(np.float32(b)))
        else:
            r[col] = dict(max_abs=float((a.astype("float64") - b.reindex(a.index).astype("float64")).abs().max()))
    out.append(r)
    print("check", r, flush=True)
    _emit("CHECK", out)


# ---------------------------------------------------------------- impact on production days
def _bundle(cfg, ver):
    import joblib
    f = cfg["data"]["model_dir"] / f"model_{ver}.joblib"
    return joblib.load(f) if f.exists() else None


def _weights_at(con, d: str) -> dict:
    rows = con.execute("SELECT strategy, weight FROM strategy_stats WHERE date = (SELECT MAX(date) FROM strategy_stats WHERE date <= ?)",
                       (d,)).fetchall()
    return dict(rows)


def _picks(sc: pd.DataFrame, wc: float, k: int = 2) -> list:
    """paper._candidates の地合いの部分だけ（保有中・業種の上限・資金は見ない）: 75日線割れなら合意 wc 以上だけ、上から k 本。"""
    c = sc
    if wc and "agreement" in c and c["agreement"].notna().any() and float(c["mkt_dev75"].iloc[0]) < 0:
        c = c[c["agreement"] >= wc]
    return c["code"].head(k).tolist()


class _BlankStore:
    """PriceStore の読み出しで、^N225 の day の値だけを空にする（本番で ^N225 が欠けたまま判定した形を再現する）。"""

    def __init__(self, store, proxy, day):
        self._s, self._p, self._d = store, proxy, pd.Timestamp(day)

    def __getattr__(self, k):
        return getattr(self._s, k)

    def load(self, *a, **kw):
        out = self._s.load(*a, **kw)
        for k, v in out.items():
            if isinstance(v, pd.DataFrame) and self._p in v.columns and self._d in v.index:
                v = v.copy()
                v.loc[self._d, self._p] = np.nan
                out[k] = v
        return out


def _mkt_true(store, proxy, d):
    """本番の経路と同じ窓（約 800 日）で、今の保存値から作った地合いの値（indicators.compute と同じ式）。"""
    from kabuscout import pool
    from kabuscout.regimes import market_stress
    ps = d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)
    m = store.load(start=ps.strftime("%Y-%m-%d"), end=d.strftime("%Y-%m-%d"), fields=["close"], codes=[proxy])["close"][proxy]
    res = {}
    for name, mm in (("true", m.astype("float32").ffill(limit=5)),
                     ("blank", m.where(m.index != d).astype("float32").ffill(limit=5))):
        r = mm.pct_change()
        res[name] = dict(have_value=bool(pd.notna(m.get(d))),
                         mkt_dev75=float(mm.iloc[-1] / mm.rolling(75).mean().iloc[-1] - 1),
                         mkt_ret5=float(mm.iloc[-1] / mm.iloc[-6] - 1), mkt_ret20=float(mm.iloc[-1] / mm.iloc[-21] - 1),
                         mkt_vol20=float(r.rolling(20).std().iloc[-1] * np.sqrt(250)), stress=float(market_stress(mm).iloc[-1]))
    return res


def impact() -> None:
    from kabuscout.db import connect
    cfg, store, uni = _env()
    con = connect(cfg["data"]["db_path"])
    proxy = cfg["universe"]["market_proxy"]
    wc = cfg["paper_trading"].get("weak_consensus") or 0
    sectors = uni.set_index("code")["sector33"]
    raw = store.load(codes=uni["code"].tolist() + [proxy], clean=False, drop_closed=True)
    raw = {k: raw[k] for k in ("close", "volume")}
    # 検証の経路の 3 列（2026 年の区切り）
    start = pd.Timestamp(cfg["data"]["history_start"])
    end_all = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    wins, y = [], start
    while y < end_all:
        y2 = min(y + pd.DateOffset(years=3), end_all)
        wins.append((y, y2))
        y = y2
    vcache = {}
    sd = cfg["data"]["db_path"].parent / "scored"
    files = {}
    for f in sorted(sd.glob("*.parquet")):
        files.setdefault(f.name[:10], f)  # その日の最初の実行（注文に使った記録）
    orders = pd.read_sql("SELECT code, signal_date, status FROM paper_positions", con)
    out = []
    for ds_, f in files.items():
        try:
            out.append(_impact_day(cfg, store, uni, con, proxy, wc, sectors, raw, wins, vcache, orders, ds_, f))
        except Exception as e:  # 1 日の失敗で全体を止めない
            import traceback
            out.append(dict(date=ds_, error=repr(e), tb=traceback.format_exc()[-1500:]))
        print(ds_, out[-1].get("n225_state"), out[-1].get("three", {}).get("top2_same"), out[-1].get("error"), flush=True)
    _emit("IMPACT", out)


def _impact_day(cfg, store, uni, con, proxy, wc, sectors, raw, wins, vcache, orders, ds_, f):
    from kabuscout import learner, pool
    from kabuscout.pipeline import dataset
    if True:
        d = pd.Timestamp(ds_)
        rec = dict(date=ds_, file=f.name)
        sc = pd.read_parquet(f)
        ver = sc["model_version"].iloc[0]
        b = _bundle(cfg, ver)
        w = _weights_at(con, ds_)
        rec.update(model=ver, model_found=b is not None, rows=len(sc),
                   ordered=orders.loc[orders["signal_date"] == ds_, "code"].tolist())
        base_cols = [c for c in sc.columns if c not in ("rule_score", "prob", "ai_score", "exp_ret", "agreement", "final_score",
                                                      "model_version", "live_rank", "run_at") and not c.startswith(("score_", "version_"))]
        X = sc[base_cols].copy()
        if b is not None:
            r0 = learner.score(X, b, w)
            rec["rescore_same_order"] = r0["code"].tolist() == sc["code"].tolist()
            rec["rescore_max_abs_final"] = float((r0.set_index("code")["final_score"] - sc.set_index("code")["final_score"]).abs().max())
            rec["top2_recorded"] = _picks(sc, wc)
            # 3 列を検証の経路の値に置き換えて付け直す
            yy = next((a for a in wins if a[0] <= d < a[1]), None)
            if yy not in vcache:
                ws, we = yy[0] - pd.Timedelta(days=pool.WARMUP_DAYS), yy[1] + pd.Timedelta(days=pool._lookahead(cfg))
                sl, keep, _ = _window(raw, ws, we, cfg, proxy)
                vcache[yy] = _three_from(sl["close"][keep].astype("float32"), sectors)
            vt = vcache[yy]
            ps = d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)
            sl, keep, _ = _window(raw, ps, d, cfg, proxy)
            pt = _three_from(sl["close"][keep].astype("float32"), sectors)
            X3 = X.copy()
            if d in vt["breadth25"].index:
                X3["breadth25"] = float(vt["breadth25"].loc[d])
                for col in ("sector_mom20", "rs_sector20"):
                    X3[col] = X3["code"].map(vt[col].loc[d]).astype("float32")
                rec["recorded_vs_prodcopy"] = dict(
                    breadth25=float(sc["breadth25"].iloc[0] - pt["breadth25"].loc[d]),
                    sector_mom20_max_abs=float((sc["sector_mom20"] - sc["code"].map(pt["sector_mom20"].loc[d])).abs().max()))
                r3 = learner.score(X3, b, w)
                top = sc["code"].head(15).tolist()
                rec["three"] = dict(
                    breadth_prod=float(sc["breadth25"].iloc[0]), breadth_verify=float(vt["breadth25"].loc[d]),
                    top15_same=r3["code"].head(15).tolist() == top, top15_overlap=len(set(r3["code"].head(15)) & set(top)),
                    top2_verify=_picks(r3, wc), top2_same=_picks(r3, wc) == rec["top2_recorded"],
                    rank_moves=int((r3["code"].reset_index(drop=True) != sc["code"].reset_index(drop=True)).sum()),
                    max_abs_final=float((r3.set_index("code")["final_score"] - sc.set_index("code")["final_score"]).abs().max()))
        # ^N225: 記録の地合いと、今の保存値で作った値（当日あり／当日を空にした場合）
        mt = _mkt_true(store, proxy, d)
        recd = {k: float(sc[k].iloc[0]) for k in ("mkt_dev75", "mkt_ret5", "mkt_ret20", "mkt_vol20", "stress")}
        rec["mkt_recorded"], rec["mkt_now"] = recd, mt
        dist = {k: max(abs(recd[c] - mt[k][c]) for c in ("mkt_dev75", "mkt_ret5", "mkt_ret20")) for k in ("true", "blank")}
        rec["n225_state"] = ("stale" if dist["blank"] < 1e-5 and dist["true"] > 1e-5 else
                             "ok" if dist["true"] < 1e-5 else "other")
        rec["n225_dist"] = dist
        if rec["n225_state"] != "ok" and b is not None:
            res = {}
            for name, st in (("correct", store), ("blank", _BlankStore(store, proxy, d))):
                ind, pl = pool.build_window(st, cfg, uni, ps.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"),
                                            keep_from=(d - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
                td = dataset(cfg, pl)
                td = td[td["date"] == d]
                r = learner.score(td, b, w)
                res[name] = dict(n=len(r), codes=r["code"].tolist(), top15=r["code"].head(15).tolist(), top2=_picks(r, wc),
                                 mkt_dev75=float(ind["mkt_dev75"].loc[d].iloc[0]), mkt_ret5=float(ind["mkt_ret5"].loc[d].iloc[0]),
                                 stress=float(ind["stress"].loc[d].iloc[0]),
                                 rs_dip=int(r["s_rs_dip"].sum()) if "s_rs_dip" in r else None,
                                 strategies=r.set_index("code")["strategies"].to_dict())
            a, bb = res["correct"], res["blank"]
            rec["rejudge"] = dict(
                blank_matches_recorded_top15=bb["top15"] == sc["code"].head(15).tolist(),
                blank_n=bb["n"], correct_n=a["n"], recorded_n=len(sc),
                only_correct=sorted(set(a["codes"]) - set(bb["codes"])), only_blank=sorted(set(bb["codes"]) - set(a["codes"])),
                top15_same=a["top15"] == bb["top15"], top15_overlap=len(set(a["top15"]) & set(bb["top15"])),
                top2_correct=a["top2"], top2_blank=bb["top2"],
                mkt=dict(correct=dict(dev75=a["mkt_dev75"], ret5=a["mkt_ret5"], stress=a["stress"]),
                         blank=dict(dev75=bb["mkt_dev75"], ret5=bb["mkt_ret5"], stress=bb["stress"])),
                rs_dip=dict(correct=a["rs_dip"], blank=bb["rs_dip"]),
                strat_changed={c: [bb["strategies"].get(c), a["strategies"].get(c)] for c in set(a["strategies"]) | set(bb["strategies"])
                               if a["strategies"].get(c) != bb["strategies"].get(c)})
        return rec


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "dump":
        dump()
    elif cmd == "three":
        three()
    elif cmd == "impact":
        impact()
    else:
        raise SystemExit(__doc__)
