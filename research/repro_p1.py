"""PR 63（権利落ち日までの日数を JPX の営業日で数える）の影響範囲の確認（ユーザーの依頼、2026-12-07 フェーズ1）。読むだけ・台帳に書かない。

12/6 のデータ（Actions のキャッシュ kabuscout-data-47656661657。§117 の数字を作ったデータ）で、次の3通りを比べる:
  cached_old : キャッシュにあるシグナル表（12/6 に古いコードで作ったもの）＝ 12/6 の結果そのもの（§126 で §117 と完全一致を確認済み）
  fresh_old  : シグナル表を作り直す。ただし権利落ち日の日数は古い数え方（平日）に戻す ＝ 作り直しだけの影響
  fresh_new  : シグナル表を PR 63 のコードで作り直す ＝ PR 63 のコード

  python research/repro_p1.py pools OUT            # 3つのシグナル表の違い（行・列ごと・権利取りのシグナル）
  python research/repro_p1.py seed VARIANT SEED OUT # 本番と同じ設定の過去ペーパートレード（walk_forward → simulate）1つの種
  python research/repro_p1.py compare DIR [OUT]    # seed・pools の成果物を 12/6 の stop_seeds.json と突き合わせる（lab_p1c.yml）
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LAST_DAY = pd.Timestamp("2026-12-06")  # 12/7 の行は使わない


def _cfg():
    from kabuscout.config import load_config
    return load_config()


def _old_days(monkey: bool):
    """古い数え方（データの最後の日より先を平日で足す）に戻す。"""
    from kabuscout import dividends
    if monkey:
        dividends.jpx_business_days = lambda start, n: pd.bdate_range(start, periods=n)


def build(variant: str, cfg) -> pd.DataFrame:
    """本番と同じ読み方（保存したシグナル表を pool.load で読む＝日付・銘柄の順に保存されたもの）。並べ替え・切り取りはしない。"""
    from kabuscout import pool
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    if variant != "cached_old":
        _old_days(variant == "fresh_old")
        con = connect(cfg["data"]["db_path"])
        pool.build_full(PriceStore(cfg["data"]["price_dir"]), cfg, pd.read_sql("SELECT * FROM universe", con))
    pl = pool.load(cfg)
    if pl is None:
        raise SystemExit("シグナル表が読めない")
    if pl["date"].max() > LAST_DAY:
        raise SystemExit(f"12/7 以降の行がある: {pl['date'].max()}")
    return pl


def _h(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:16]


def pools(out: str) -> None:
    from kabuscout.strategies import apply_flags, load_params
    from kabuscout.pipeline import params_path
    cfg = _cfg()
    P = {}
    for v in ("cached_old", "fresh_new", "fresh_old"):  # 古い数え方に戻すのは最後（戻した後は元に戻さない）
        P[v] = build(v, cfg).copy()
    params = load_params(params_path(cfg))
    res = dict(rows={k: len(v) for k, v in P.items()}, last_date={k: str(v["date"].max().date()) for k, v in P.items()},
               hash={k: _h(v) for k, v in P.items()})
    key = ["date", "code"]
    for a, b in (("cached_old", "fresh_old"), ("fresh_old", "fresh_new"), ("cached_old", "fresh_new")):
        A, B = P[a].set_index(key), P[b].set_index(key)
        common = A.index.intersection(B.index)
        r = dict(only_a=int(len(A.index.difference(B.index))), only_b=int(len(B.index.difference(A.index))), common=int(len(common)))
        A, B = A.loc[common], B.loc[common]
        cols = [c for c in A.columns if c in B.columns]
        diff = {}
        for c in cols:
            x, y = A[c], B[c]
            if x.dtype.kind in "fc" or y.dtype.kind in "fc":
                ne = ~(np.isclose(x.astype("float64"), y.astype("float64"), rtol=0, atol=0, equal_nan=True))
            else:
                ne = (x.astype(str) != y.astype(str)).to_numpy()
            n = int(ne.sum())
            if n:
                d = common[ne].get_level_values(0)
                diff[c] = dict(rows=n, first=str(d.min().date()), last=str(d.max().date()),
                               by_year={str(k): int(v) for k, v in pd.Series(d.year).value_counts().sort_index().items()})
        r["columns_differ"] = diff
        fa, fb = apply_flags(P[a], params), apply_flags(P[b], params)
        sa = set(zip(fa.loc[fa["s_dividend_runup"] == 1, "date"], fa.loc[fa["s_dividend_runup"] == 1, "code"]))
        sb = set(zip(fb.loc[fb["s_dividend_runup"] == 1, "date"], fb.loc[fb["s_dividend_runup"] == 1, "code"]))
        dd = sorted(sa ^ sb)
        r["dividend_runup_signals"] = dict(a=len(sa), b=len(sb), only_a=len(sa - sb), only_b=len(sb - sa),
                                           examples=[(str(d.date()), c, (d, c) in sa) for d, c in dd[:40]],
                                           by_date={str(k.date()): int(v) for k, v in pd.Series([d for d, _ in dd]).value_counts().sort_index().items()} if dd else {})
        allf = [c for c in fa.columns if c.startswith("s_")]
        ka = set(zip(fa["date"], fa["code"]))
        kb = set(zip(fb["date"], fb["code"]))
        r["any_rule_rows"] = dict(a=len(ka), b=len(kb), only_a=len(ka - kb), only_b=len(kb - ka))
        res[f"{a}_vs_{b}"] = r
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "pools.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print("=====POOLS_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====POOLS_END=====")


def seed(variant: str, s: int, out: str, order: str = "legacy") -> None:
    """order: 学習の行の並べ方（"legacy" = 12/6 までの本番、"stable" = (日付, 銘柄) で固定）。出力のファイル名の variant に付ける。"""
    from kabuscout import backtest, learner
    from kabuscout.data import PriceStore
    from kabuscout.pipeline import dataset
    cfg = _cfg()
    pl = build(variant, cfg)
    ds = dataset(cfg, pl)
    p = dict(learner.model_params(cfg), random_state=s)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, order=order)
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    r = backtest.simulate(pr, cal, cfg, "ai")
    st, si = backtest._stats(r["equity"], r["trades"]), backtest.period_stats(r, backtest.BASE_START)
    if order != "legacy":
        variant = f"{variant}+{order}"
    rep = os.environ.get("REPRO_REP")
    if rep and rep != "1":
        variant = f"{variant}#{rep}"
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    r["equity"].rename("equity").to_csv(o / f"equity_{variant}_{s}.csv")
    r["trades"].to_csv(o / f"trades_{variant}_{s}.csv", index=False)
    pr[["date", "code", "prob"]].sort_values(["date", "code"]).to_csv(o / f"preds_{variant}_{s}.csv.gz", index=False)
    res = dict(variant=variant, seed=s, cagr=st["cagr"], max_dd=st["max_dd"], sharpe=st["sharpe"], trades=st["trades"],
               worst_year=st["worst_year"], since_cagr=si["cagr"], since_max_dd=si["max_dd"], end=str(cal[-1].date()),
               pool_rows=len(pl), preds_hash=_h(pr[["date", "code", "prob"]].sort_values(["date", "code"]).reset_index(drop=True)))
    (o / f"stats_{variant}_{s}.json").write_text(json.dumps(res, default=float))
    print("=====SEED_BEGIN=====")
    print(json.dumps(res, default=float))
    print("=====SEED_END=====")


def _seed_files(D: Path, kind: str, variant: str, s: int) -> Path | None:
    hits = sorted(D.rglob(f"{kind}_{variant}_{s}.*"))
    return hits[0] if hits else None


def compare(d: str, out: str | None = None, variants=("cached_old", "fresh_old", "fresh_new"),
            pairs=(("cached_old", "fresh_new"), ("cached_old", "fresh_old"), ("fresh_old", "fresh_new"))) -> dict:
    """seed の成果物（p1-* を1つのフォルダに落としたもの）と、12/6 の stop_seeds.json（pools の成果物に写したもの）を突き合わせる。
    - 12/6 の結果（stop_seeds.json の年率・最大下落・取引数）と、各方式の各種の数字が完全に一致するか
    - cached_old（12/6 の表そのもの）と fresh_new（PR 63 のコード）: 毎日の資産・取引・予測が最初に違う日と、違う銘柄・日付"""
    D = Path(d)
    ss = json.loads(next(D.rglob("stop_seeds.json")).read_text())
    ref = {int(r["seed"]): r for r in ss["seeds"]}
    res = dict(stop_seeds_created=ss.get("created"), stop_seeds_pool_version=ss.get("pool_version"), seeds={})
    for s in sorted(ref):
        row = dict(ref={k: ref[s].get(k) for k in ("cagr", "max_dd", "trades", "worst_year")})
        st = {}
        for v in variants:
            f = _seed_files(D, "stats", v, s)
            if f is None:
                st[v] = None
                continue
            x = json.loads(f.read_text())
            st[v] = dict(cagr=x["cagr"], max_dd=x["max_dd"], trades=x["trades"], sharpe=x["sharpe"], worst_year=x["worst_year"],
                         preds_hash=x["preds_hash"], pool_rows=x["pool_rows"], end=x["end"],
                         equal_to_ref=all(x[k] == ref[s][k] for k in ("cagr", "max_dd", "trades")))
        row["runs"] = st
        # cached_old と fresh_new の詳しい違い
        det = {}
        for a, b in pairs:
            fa, fb = _seed_files(D, "equity", a, s), _seed_files(D, "equity", b, s)
            if fa is None or fb is None:
                continue
            ea = pd.read_csv(fa, index_col=0, parse_dates=True).iloc[:, 0]
            eb = pd.read_csv(fb, index_col=0, parse_dates=True).iloc[:, 0]
            j = pd.concat([ea, eb], axis=1, keys=["a", "b"])
            ne = j[~np.isclose(j["a"], j["b"], rtol=0, atol=0, equal_nan=True)]
            pa = pd.read_csv(_seed_files(D, "preds", a, s), dtype={"code": str}, parse_dates=["date"])
            pb = pd.read_csv(_seed_files(D, "preds", b, s), dtype={"code": str}, parse_dates=["date"])
            m = pa.merge(pb, on=["date", "code"], how="outer", suffixes=("_a", "_b"), indicator=True)
            both = m[m["_merge"] == "both"]
            pdiff = both[both["prob_a"] != both["prob_b"]]
            ta = pd.read_csv(_seed_files(D, "trades", a, s), parse_dates=["date"])
            tb = pd.read_csv(_seed_files(D, "trades", b, s), parse_dates=["date"])
            ka = set(zip(ta["date"], ta["net"].round(12)))
            kb = set(zip(tb["date"], tb["net"].round(12)))
            only_rows = m[m["_merge"] != "both"]
            det[f"{a}_vs_{b}"] = dict(
                equity_days=len(j), equity_days_differ=len(ne), equity_first_differ=str(ne.index.min().date()) if len(ne) else None,
                equity_end=[float(ea.iloc[-1]), float(eb.iloc[-1])],
                preds_rows=[len(pa), len(pb)], preds_only_a=int((m["_merge"] == "left_only").sum()),
                preds_only_b=int((m["_merge"] == "right_only").sum()), preds_differ=len(pdiff),
                preds_first_differ=str(pdiff["date"].min().date()) if len(pdiff) else None,
                preds_differ_by_year={str(k): int(v) for k, v in pdiff["date"].dt.year.value_counts().sort_index().items()},
                preds_only_examples=[(str(dd.date()), cc, str(mm)) for dd, cc, mm in zip(only_rows["date"].head(10), only_rows["code"].head(10), only_rows["_merge"].head(10))],
                trades=[len(ta), len(tb)], trades_only_a=len(ka - kb), trades_only_b=len(kb - ka),
                trades_first_differ=str(min(d for d, _ in (ka ^ kb)).date()) if ka ^ kb else None)
        row["detail"] = det
        res["seeds"][s] = row
    if out:
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print("=====COMPARE_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("=====COMPARE_END=====")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "pools":
        pools(sys.argv[2])
    elif sys.argv[1] == "seed":
        seed(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "legacy")
    elif sys.argv[1] == "compare-fixed":  # ユーザーの決定（12/8）: PR 63＋並び固定。rep1・rep2 は同じ条件の2回
        compare(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None,
                variants=("fresh_new+stable", "fresh_new+stable#2", "fresh_old+stable"),
                pairs=(("fresh_new+stable", "fresh_new+stable#2"), ("fresh_old+stable", "fresh_new+stable")))
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
