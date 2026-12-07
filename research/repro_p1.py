"""PR 63（権利落ち日までの日数を JPX の営業日で数える）の影響範囲の確認（ユーザーの依頼、2026-12-07 フェーズ1）。読むだけ・台帳に書かない。

12/6 のデータ（Actions のキャッシュ kabuscout-data-47656661657。§117 の数字を作ったデータ）で、次の3通りを比べる:
  cached_old : キャッシュにあるシグナル表（12/6 に古いコードで作ったもの）＝ 12/6 の結果そのもの（§126 で §117 と完全一致を確認済み）
  fresh_old  : シグナル表を作り直す。ただし権利落ち日の日数は古い数え方（平日）に戻す ＝ 作り直しだけの影響
  fresh_new  : シグナル表を PR 63 のコードで作り直す ＝ PR 63 のコード

  python research/repro_p1.py pools OUT            # 3つのシグナル表の違い（行・列ごと・権利取りのシグナル）
  python research/repro_p1.py seed VARIANT SEED OUT # 本番と同じ設定の過去ペーパートレード（walk_forward → simulate）1つの種
  python research/repro_p1.py compare DIR          # 手元で: ダウンロードした結果を並べる
"""
from __future__ import annotations

import hashlib
import json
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


def seed(variant: str, s: int, out: str) -> None:
    from kabuscout import backtest, learner
    from kabuscout.data import PriceStore
    from kabuscout.pipeline import dataset
    cfg = _cfg()
    pl = build(variant, cfg)
    ds = dataset(cfg, pl)
    p = dict(learner.model_params(cfg), random_state=s)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p)
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    r = backtest.simulate(pr, cal, cfg, "ai")
    st, si = backtest._stats(r["equity"], r["trades"]), backtest.period_stats(r, backtest.BASE_START)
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


if __name__ == "__main__":
    if sys.argv[1] == "pools":
        pools(sys.argv[2])
    elif sys.argv[1] == "seed":
        seed(sys.argv[2], int(sys.argv[3]), sys.argv[4])
