"""PR 63 のマージ前の確認（ユーザーの決定 2026-12-08、完全一致の代わりの 1・2）。読むだけ。台帳には書かない。

1. diff: 12/6 のデータ（キャッシュ A）で、PR 63 の前（未来側を平日で数える）と後（JPX の営業日で数える）のシグナル表を作り、
   値が変わったセル（列・日付・銘柄）と、片方にしか無い行を全件出す。各セルを次の基準で分類する（結果を見る前に決めた基準）:
   - 列: 権利取り関連（days_to_ex）か
   - 日付: そのセルを作った期間（build_full の3年ごとの区切り）のデータの最後の日 E より先に、推定の権利落ち日 target があり、
     (E, target] に「平日だが JPX の休場日」が1日以上ある（＝平日で数えると祝日の分だけずれる日付）
   - 値: 期間ごとに dividends.wide_features を古い数え方・新しい数え方で計算し直した値と、表の値が一致する
   - 片方にしか無い行: 新しい値で権利取り（緩い条件）が当たり、古い値では当たらず、他の網には当たらない
   1つでも外れたら fail に入れる（止めて報告）。
2. parity: 同じ日付について、本番の経路（pool.refresh と同じ build_window：その日までのデータ）と
   検証の経路（build_full の表）の特徴量（pool.FIELDS）が完全に一致するか。年末年始・GW・祝日の前後を入れる。

  python research/featcheck_q3.py run OUT     （キャッシュ A の data/ がある lab で）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LAST_DAY = pd.Timestamp("2026-12-06")
DIV_COLS = ("days_to_ex",)
# 本番の経路と比べる日付（年末年始・GW・2〜3月の祝日・シルバーウィークの前後、最初に見つかった 2019-01-29、データの終わりの近く）
PARITY_DATES = [
    "2010-12-24", "2013-12-24", "2019-12-20", "2019-12-27", "2020-01-06", "2022-12-27", "2023-12-28", "2024-01-04",
    "2025-12-25", "2025-12-26", "2026-01-05",
    "2019-04-26", "2019-05-07", "2023-04-28", "2024-04-26", "2025-04-30", "2026-04-30",
    "2019-01-29", "2019-01-31", "2024-02-09", "2025-02-21", "2026-02-20",
    "2015-09-18", "2019-09-13",
    "2026-12-01", "2026-12-03",
]


def _cfg():
    from kabuscout.config import load_config
    return load_config()


def _set_counting(old: bool):
    """old=True: PR 63 の前（データの最後の日より先を平日で足す）。False: PR 63 のコード。"""
    from kabuscout import dividends
    if not hasattr(dividends, "_jpx_orig"):
        dividends._jpx_orig = dividends.jpx_business_days
    dividends.jpx_business_days = (lambda start, n: pd.bdate_range(start, periods=n)) if old else dividends._jpx_orig


def _jpx_closed_weekdays(a: pd.Timestamp, b: pd.Timestamp) -> list[pd.Timestamp]:
    """(a, b] の平日のうち JPX の休場日（祝日・振替休日・12/31〜1/3）。"""
    from kabuscout import dividends
    _set_counting(False)
    wk = pd.bdate_range(a + pd.Timedelta(days=1), b)
    if len(wk) == 0:
        return []
    biz = set(dividends.jpx_business_days(wk[0], len(wk) + 10))
    return [d for d in wk if d not in biz]


def _windows(cfg, today: pd.Timestamp):
    """pool.build_full と同じ区切り: (データの始め, 残す始め, 残す終わり, データの終わり)。"""
    from kabuscout import pool
    start = pd.Timestamp(cfg["data"]["history_start"])
    end = today.normalize() + pd.Timedelta(days=1)
    out, y = [], start
    while y < end:
        y2 = min(y + pd.DateOffset(years=3), end)
        out.append((y - pd.Timedelta(days=pool.WARMUP_DAYS), y, y2, y2 + pd.Timedelta(days=pool._lookahead(cfg))))
        y = y2
    return out


def build_pool(old: bool, cfg, store, uni) -> pd.DataFrame:
    from kabuscout import pool
    _set_counting(old)
    try:
        pl = pool.build_full(store, cfg, uni)
    finally:
        _set_counting(False)
    pl = pl.sort_values(["date", "code"]).reset_index(drop=True)
    if pl["date"].max() > LAST_DAY:
        raise SystemExit(f"12/7 以降の行がある: {pl['date'].max()}")
    return pl


def _num_eq(x: pd.Series, y: pd.Series) -> np.ndarray:
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        return np.isclose(x.astype("float64"), y.astype("float64"), rtol=0, atol=0, equal_nan=True)
    return (x.astype(str) == y.astype(str)).to_numpy()


def raw_diff(A: pd.DataFrame, B: pd.DataFrame):
    """A（前）と B（後）の違い: 値が変わったセルの一覧と、片方にしか無い行。"""
    key = ["date", "code"]
    A, B = A.set_index(key), B.set_index(key)
    common = A.index.intersection(B.index)
    only_a, only_b = A.index.difference(B.index), B.index.difference(A.index)
    Ac, Bc = A.loc[common], B.loc[common]
    cells = []
    cols_a_only = [c for c in A.columns if c not in B.columns]
    cols_b_only = [c for c in B.columns if c not in A.columns]
    for c in [c for c in A.columns if c in B.columns]:
        ne = ~_num_eq(Ac[c], Bc[c])
        for (d, code), o, n in zip(common[ne], Ac[c].to_numpy()[ne], Bc[c].to_numpy()[ne]):
            cells.append(dict(date=d, code=code, column=c, old=o, new=n))
    return cells, only_a, only_b, cols_a_only, cols_b_only, B


def _win_of(wins, d):
    for i, (_, k0, k1, _) in enumerate(wins):
        if k0 <= d < k1:
            return i
    return None


def recompute(cfg, store, wins, need: dict[int, set]) -> dict:
    """期間ごとに、必要な銘柄だけ dividends.wide_features を古い・新しい数え方で計算し直す。
    返り値 {期間: dict(E, idx, old, new)}。idx は市場の代わりの銘柄（毎日取引がある）を含めて読んだ日付。"""
    from kabuscout import dividends
    proxy = cfg["universe"]["market_proxy"]
    out = {}
    for w, codes in need.items():
        ws, _, _, we = wins[w]
        codes = sorted(codes)
        panel = store.load(start=ws.strftime("%Y-%m-%d"), end=we.strftime("%Y-%m-%d"), codes=codes + [proxy])
        close = panel["close"]
        div = store.load_dividends(codes=list(close.columns))
        _set_counting(True)
        o = dividends.wide_features(div, close)["days_to_ex"]
        _set_counting(False)
        n = dividends.wide_features(div, close)["days_to_ex"]
        out[w] = dict(E=close.index[-1], idx=close.index, old=o, new=n)
    return out


def classify(cells, only_a, only_b, B, cfg, store, wins) -> dict:
    from kabuscout.strategies import BY_KEY, STRATEGIES, loose_params
    need: dict[int, set] = {}
    for c in cells:
        w = _win_of(wins, c["date"])
        if w is not None:
            need.setdefault(w, set()).add(c["code"])
    for d, code in list(only_a) + list(only_b):
        w = _win_of(wins, d)
        if w is not None:
            need.setdefault(w, set()).add(code)
    rc = recompute(cfg, store, wins, need)
    lp = loose_params()
    out_cells, fails = [], []

    def target_and_holidays(w, d, o, n):
        r = rc[w]
        idx, E = r["idx"], r["E"]
        p = idx.get_loc(d)
        old_ext = idx.append(pd.bdate_range(E + pd.Timedelta(days=1), periods=80))
        from kabuscout import dividends
        new_ext = idx.append(dividends.jpx_business_days(E + pd.Timedelta(days=1), 80))
        tg = []
        if o == o and o is not None:
            tg.append(old_ext[p + int(o)])
        if n == n and n is not None:
            tg.append(new_ext[p + int(n)])
        if not tg:
            return None, E, []
        t = max(tg)
        return t, E, _jpx_closed_weekdays(E, t) if t > E else []

    for c in cells:
        d, code = c["date"], c["code"]
        w = _win_of(wins, d)
        why = []
        rec = dict(date=str(d.date()), code=code, column=c["column"], old=_f(c["old"]), new=_f(c["new"]))
        if c["column"] not in DIV_COLS:
            why.append("権利取り関連の列ではない")
        if w is None:
            why.append("どの期間にも入らない日付")
        else:
            r = rc[w]
            ro, rn = r["old"].at[d, code], r["new"].at[d, code]
            if c["column"] == "days_to_ex" and not (_same(ro, c["old"]) and _same(rn, c["new"])):
                why.append(f"計算し直した値と合わない（古い {_f(ro)}・新しい {_f(rn)}）")
            t, E, hol = target_and_holidays(w, d, c["old"], c["new"])
            rec.update(window_end=str(E.date()), target=str(t.date()) if t is not None else None,
                       closed_weekdays=[str(h.date()) for h in hol])
            if t is None or t <= E:
                why.append("推定の権利落ち日がデータの最後の日より先にない")
            elif not hol:
                why.append("その間に平日の休場日がない")
        rec["ok"] = not why
        rec["why"] = why
        out_cells.append(rec)
        if why:
            fails.append(rec)

    Bi = B
    rows = []
    for side, keys in (("only_before", only_a), ("only_after", only_b)):
        for d, code in keys:
            w = _win_of(wins, d)
            why = []
            rec = dict(side=side, date=str(d.date()), code=code)
            if side == "only_before":
                why.append("PR 63 の後で消えた行（直す前の想定に無い）")
            if w is None:
                why.append("どの期間にも入らない日付")
            else:
                r = rc[w]
                ro, rn = r["old"].at[d, code], r["new"].at[d, code]
                rec.update(old_days_to_ex=_f(ro), new_days_to_ex=_f(rn))
                if side == "only_after":
                    row = Bi.loc[[(d, code)]].reset_index()
                    if not _same(row["days_to_ex"].iloc[0], rn):
                        why.append("表の値が計算し直した新しい値と合わない")
                    hits = {}
                    for s in STRATEGIES:
                        try:
                            hits[s.key] = bool(s.detect(row, lp[s.key]).fillna(False).astype(bool).iloc[0])
                        except Exception as e:  # 行だけでは判定できない網
                            hits[s.key] = f"判定できない: {type(e).__name__}"
                    row_old = row.copy()
                    row_old["days_to_ex"] = ro
                    old_hit = bool(BY_KEY["dividend_runup"].detect(row_old, lp["dividend_runup"]).fillna(False).iloc[0])
                    rec.update(hits_after={k: v for k, v in hits.items() if v is not False}, runup_hit_before=old_hit)
                    if hits.get("dividend_runup") is not True:
                        why.append("新しい値で権利取り（緩い条件）が当たらない")
                    if old_hit:
                        why.append("古い値でも権利取りが当たる（行が増えた理由にならない）")
                    # days_to_ex を使う網は権利取りだけ（strategies.py）。他の網が当たるなら直す前の表にも行があったはずで、説明がつかない
                    others = [k for k, v in hits.items() if k != "dividend_runup" and v is True]
                    if others:
                        why.append(f"他の網にも当たる: {others}")
                t, E, hol = target_and_holidays(w, d, ro, rn)
                rec.update(window_end=str(E.date()), target=str(t.date()) if t is not None else None,
                           closed_weekdays=[str(h.date()) for h in hol])
                if t is None or t <= E:
                    why.append("推定の権利落ち日がデータの最後の日より先にない")
                elif not hol:
                    why.append("その間に平日の休場日がない")
            rec["ok"] = not why
            rec["why"] = why
            rows.append(rec)
            if why:
                fails.append(rec)
    return dict(cells=out_cells, rows=rows, fails=fails)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return None if x != x else x


def _same(a, b) -> bool:
    a, b = _f(a), _f(b)
    return a == b


def parity(cfg, store, uni, full: pd.DataFrame) -> dict:
    """本番の経路（その日までのデータで build_window、pool.refresh と同じ引数）と検証の経路（build_full の表）の特徴量を比べる。"""
    from kabuscout import pool
    _set_counting(False)
    cal = set(full["date"].unique())
    res = []
    for ds in PARITY_DATES:
        d = pd.Timestamp(ds)
        if d not in cal:
            res.append(dict(date=ds, skipped="表にその日の行が無い（休場日など）"))
            continue
        _, recent = pool.build_window(store, cfg, uni,
                                      (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                                      d.strftime("%Y-%m-%d"), keep_from=(d - pd.Timedelta(days=pool.RECENT_DAYS)).strftime("%Y-%m-%d"))
        P = recent[recent["date"] == d].set_index("code").sort_index()
        V = full[full["date"] == d].set_index("code").sort_index()
        r = dict(date=ds, rows_prod=len(P), rows_verify=len(V),
                 only_prod=sorted(set(P.index) - set(V.index))[:20], only_verify=sorted(set(V.index) - set(P.index))[:20],
                 n_only_prod=len(set(P.index) - set(V.index)), n_only_verify=len(set(V.index) - set(P.index)))
        common = P.index.intersection(V.index)
        cols = [c for c in pool.FIELDS if c in P.columns and c in V.columns]
        diff = {}
        for c in cols:
            ne = ~_num_eq(P.loc[common, c], V.loc[common, c])
            if ne.any():
                ex = common[ne][:5]
                diff[c] = dict(n=int(ne.sum()), examples=[(code, _f(P.at[code, c]), _f(V.at[code, c])) for code in ex])
        r["columns_compared"] = len(cols)
        r["columns_differ"] = diff
        r["days_to_ex_equal"] = "days_to_ex" not in diff
        r["all_equal"] = not diff and not r["n_only_prod"] and not r["n_only_verify"]
        res.append(r)
        print(f"parity {ds}: 本番 {len(P)} 行・検証 {len(V)} 行・違う列 {list(diff)}", flush=True)
    return dict(dates=res, all_equal=all(x.get("all_equal", False) for x in res if "skipped" not in x),
                days_to_ex_all_equal=all(x.get("days_to_ex_equal", False) for x in res if "skipped" not in x))


def run(out: str) -> None:
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    cfg = _cfg()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today()
    store = PriceStore(cfg["data"]["price_dir"])
    uni = pd.read_sql("SELECT * FROM universe", connect(cfg["data"]["db_path"]))
    wins = _windows(cfg, today)
    new = build_pool(False, cfg, store, uni)
    old = build_pool(True, cfg, store, uni)
    old.to_parquet(o / "pool_before.parquet")
    new.to_parquet(o / "pool_after.parquet")
    cells, only_a, only_b, ca, cb, Bi = raw_diff(old, new)
    cl = classify(cells, only_a, only_b, Bi, cfg, store, wins)
    by_col = pd.Series([c["column"] for c in cl["cells"]]).value_counts().to_dict() if cl["cells"] else {}
    hol = pd.Series([h for c in cl["cells"] + cl["rows"] for h in c.get("closed_weekdays", [])]).value_counts()
    summary = dict(rows_before=len(old), rows_after=len(new), cells_changed=len(cl["cells"]), by_column=by_col,
                   columns_only_before=ca, columns_only_after=cb, rows_only_before=len(only_a), rows_only_after=len(only_b),
                   windows=[[str(x.date()) for x in w] for w in wins],
                   cells_by_date=pd.Series([c["date"] for c in cl["cells"]]).value_counts().sort_index().to_dict() if cl["cells"] else {},
                   closed_weekdays_seen=hol.sort_index().to_dict(), fails=len(cl["fails"]), passed=not cl["fails"])
    print("=====Q3DIFF_BEGIN=====")
    print(json.dumps(summary, ensure_ascii=False, default=str))
    print("=====Q3DIFF_END=====")
    print("=====Q3FAILS_BEGIN=====")
    print(json.dumps(cl["fails"][:500], ensure_ascii=False, default=str))
    print("=====Q3FAILS_END=====")
    print("=====Q3ROWS_BEGIN=====")
    print(json.dumps(cl["rows"], ensure_ascii=False, default=str))
    print("=====Q3ROWS_END=====")
    print("=====Q3CELLS_BEGIN=====")  # 全件（1行1セル、CSV）
    print("date,code,column,old,new,window_end,target,closed_weekdays,ok")
    for c in cl["cells"]:
        print(f'{c["date"]},{c["code"]},{c["column"]},{c["old"]},{c["new"]},{c.get("window_end")},{c.get("target")},'
              f'{"|".join(c.get("closed_weekdays", []))},{int(c["ok"])}')
    print("=====Q3CELLS_END=====")
    (o / "q3_diff.json").write_text(json.dumps(dict(summary=summary, **cl), ensure_ascii=False, default=str))
    del old
    par = parity(cfg, store, uni, new)
    print("=====Q3PARITY_BEGIN=====")
    print(json.dumps(par, ensure_ascii=False, default=str))
    print("=====Q3PARITY_END=====")
    (o / "q3_parity.json").write_text(json.dumps(par, ensure_ascii=False, default=str))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        raise SystemExit(__doc__)
