"""PR 68（autotrade の ^N225）の回帰テスト（ユーザーの決定 2026-12-08 の 4a・4c）。読むだけ（口座の状態・キャッシュは書かない）。

今いるフォルダのコード（変更前＝main／変更後＝PR 68）で、同じデータ（本番のキャッシュ）を使って次を書き出す。
  cd <コード> && python <このファイル> days PART NPARTS OUT   直近60営業日（^N225 がある日）の PART 番目の組:
      その日までのデータで live.daily と同じ D.build(start=その日−900日, end=その日) → その日の行の特徴量（全列）、
      AI の点数（同じモデルのファイル）、買い候補（新規に買える銘柄の点数順、上位 depth）、
      注文（空の口座で strategy.decide。本番と比較用の口座の設定それぞれ）、地合いの判定（75日・200日）
  cd <コード> && python <このファイル> full OUT    学習と同じ全期間の D.build（horizons は設定どおり）の行数・期間・暦・中身のハッシュ
  python <このファイル> compare BEFORE AFTER          全部を突き合わせ、違う日・列・差を全部出す
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NDAYS = 60


def _ctx():
    from kabuscout.config import load_config
    from autotrade import live
    cfg = load_config(Path("config.yaml"))
    s = live.load_settings()
    return cfg, s, live


def _days(cfg) -> list[pd.Timestamp]:
    from autotrade import data as D
    px, mkt, *_ = D.load_panel(cfg, start=(pd.Timestamp.today() - pd.Timedelta(days=200)).strftime("%Y-%m-%d"))
    ok = mkt[np.isfinite(mkt.to_numpy(dtype="float64"))].index
    return list(ok[-NDAYS:])


def _model(cfg, live):
    import joblib
    p = live.state_dir(cfg) / "model.joblib"
    if not p.exists():
        raise SystemExit("本番のキャッシュに autotrade のモデル（model.joblib）が無い")
    return joblib.load(p), hashlib.sha256(p.read_bytes()).hexdigest()


def days(part: int, nparts: int, out: str) -> None:
    from autotrade import data as D
    from autotrade.broker import PaperBroker
    from autotrade.sim import _Row
    from autotrade.strategy import Params, decide
    cfg, s, live = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    bundle, msha = _model(cfg, live)
    danger = live._danger(cfg)
    accounts = {"本番": s["strategy"]}
    for name, diff in (s.get("shadow_accounts") or {}).items():
        accounts[name] = {**s["strategy"], **{k: v for k, v in diff.items() if k != "risk"}}
    all_days = _days(cfg)
    mine = all_days[part::nparts]
    rows_all, res = [], []
    for d in mine:
        ds, market, masks = D.build(cfg, horizons=(), start=(d - pd.Timedelta(days=900)).strftime("%Y-%m-%d"), end=d.strftime("%Y-%m-%d"))
        assert market.cal[-1] == d, (market.cal[-1], d)
        rows = ds[ds["date"] == d].sort_values("code").reset_index(drop=True)
        rows_all.append(rows)
        sc = live.score(bundle, rows) if len(rows) else pd.Series(dtype=float)
        scores = dict(zip(rows["code"], sc))
        elig = set(rows.loc[rows["elig"], "code"]) - set(danger)
        cix = {c: j for j, c in enumerate(market.codes)}
        i = len(market.cal) - 1
        crow = _Row(market.close[i], cix)
        tw = _Row(market.turn20[i], cix) if market.turn20 is not None else None
        r = dict(date=str(d.date()), cal_len=len(market.cal), cal_first=str(market.cal[0].date()), mkt=float(masks["mkt"].iloc[-1]),
                 weak75=bool(market.weak_ma[75][-1]), weak200=bool(market.weak_ma[200][-1]), rows=len(rows),
                 scores={k: float(v) for k, v in scores.items()}, accounts={})
        for name, prm in accounts.items():
            p = Params(**prm)
            ranked = [c for c in sorted(scores, key=lambda c: -scores[c]) if c in elig][:p.depth]
            weak = bool(market.weak_ma.get(p.regime_ma, market.weak)[i]) if p.regime_ma else False
            b = PaperBroker(s["account"]["capital"], p.cost, p.lot)
            orders = decide(b, scores, elig, crow, True, weak, p, tw)
            r["accounts"][name] = dict(candidates=ranked, orders=[[x.code, x.side, int(x.shares), float(x.ref_px), x.reason] for x in orders])
        res.append(r)
        print(f"{d.date()}: 行 {len(rows)}・注文 {len(r['accounts']['本番']['orders'])}", flush=True)
    R = pd.concat(rows_all, ignore_index=True)
    R.to_parquet(o / f"rows_{part}.parquet")
    (o / f"days_{part}.json").write_text(json.dumps(dict(model_sha256=msha, days=res), ensure_ascii=False))
    print(f"=====ATDAYS {part}===== days={len(res)} model={msha[:12]}", flush=True)


def full(out: str) -> None:
    from autotrade import data as D
    cfg, s, live = _ctx()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    hs = tuple(s["model"]["horizons"])
    ds, market, masks = D.build(cfg, horizons=hs)
    ds = ds.sort_values(["date", "code"]).reset_index(drop=True)
    h = hashlib.sha256(pd.util.hash_pandas_object(ds, index=False).to_numpy().tobytes()).hexdigest()
    res = dict(rows=len(ds), elig_rows=int(ds["elig"].sum()), first=str(ds["date"].min().date()), last=str(ds["date"].max().date()),
               days=int(ds["date"].nunique()), cal_len=len(market.cal), cal_first=str(market.cal[0].date()), cal_last=str(market.cal[-1].date()),
               label_rows={f"y{H}": int(ds[f"y{H}"].notna().sum()) for H in hs}, train_rows={f"y{H}": int(ds.loc[ds["elig"], f"y{H}"].notna().sum()) for H in hs},
               mkt_nan_days=int(masks["mkt"].isna().sum()), weak75_days=int(market.weak_ma[75].sum()), weak200_days=int(market.weak_ma[200].sum()),
               sha256=h, columns=list(ds.columns))
    (o / "full.json").write_text(json.dumps(res, ensure_ascii=False))
    print("=====ATFULL=====", json.dumps(res, ensure_ascii=False), flush=True)


def compare(a: str, b: str) -> None:
    A, B = Path(a), Path(b)
    out = dict()
    ra = pd.concat([pd.read_parquet(p) for p in sorted(A.rglob("rows_*.parquet"))]).sort_values(["date", "code"]).reset_index(drop=True)
    rb = pd.concat([pd.read_parquet(p) for p in sorted(B.rglob("rows_*.parquet"))]).sort_values(["date", "code"]).reset_index(drop=True)
    out["rows"] = [len(ra), len(rb)]
    out["same_keys"] = bool(ra[["date", "code"]].equals(rb[["date", "code"]]))
    diffs = []
    if out["same_keys"] and list(ra.columns) == list(rb.columns):
        for c in ra.columns:
            if c in ("date", "code"):
                continue
            x, y = ra[c].to_numpy(), rb[c].to_numpy()
            if x.dtype.kind in "fc" or y.dtype.kind in "fc":
                x, y = x.astype("float64"), y.astype("float64")
                bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            else:
                bad = x != y
            for k in np.flatnonzero(bad):
                diffs.append(dict(date=str(ra["date"].iloc[k].date()), code=ra["code"].iloc[k], col=c, before=str(x[k]), after=str(y[k])))
    else:
        out["columns"] = [list(ra.columns), list(rb.columns)]
    out["feature_diffs"] = len(diffs)
    out["feature_diff_rows"] = diffs[:2000]
    da = {r["date"]: r for p in sorted(A.rglob("days_*.json")) for r in json.loads(p.read_text())["days"]}
    db = {r["date"]: r for p in sorted(B.rglob("days_*.json")) for r in json.loads(p.read_text())["days"]}
    ma = {json.loads(p.read_text())["model_sha256"] for p in A.rglob("days_*.json")}
    mb = {json.loads(p.read_text())["model_sha256"] for p in B.rglob("days_*.json")}
    out["model_same"] = ma == mb and len(ma) == 1
    out["days"] = sorted(da)
    out["n_days"] = [len(da), len(db)]
    dd = []
    for d in sorted(set(da) | set(db)):
        x, y = da.get(d), db.get(d)
        if x is None or y is None:
            dd.append(dict(date=d, what="片方にだけある日"))
            continue
        for k in ("cal_len", "cal_first", "mkt", "weak75", "weak200", "rows"):
            if x[k] != y[k]:
                dd.append(dict(date=d, what=k, before=x[k], after=y[k]))
        if x["scores"] != y["scores"]:
            ks = set(x["scores"]) | set(y["scores"])
            m = max(abs(x["scores"].get(k, np.nan) - y["scores"].get(k, np.nan)) for k in ks)
            dd.append(dict(date=d, what="AIの点数", max_abs_diff=m))
        for name in x["accounts"]:
            for k in ("candidates", "orders"):
                if x["accounts"][name][k] != y["accounts"][name][k]:
                    dd.append(dict(date=d, what=f"{name}の{'買い候補' if k == 'candidates' else '注文'}", before=x["accounts"][name][k], after=y["accounts"][name][k]))
    out["day_diffs"] = dd
    out["orders_total"] = sum(len(r["accounts"]["本番"]["orders"]) for r in da.values())
    fa, fb = json.loads(next(A.rglob("full.json")).read_text()), json.loads(next(B.rglob("full.json")).read_text())
    out["full_before"], out["full_after"] = fa, fb
    out["full_diff"] = {k: [fa[k], fb[k]] for k in fa if fa[k] != fb.get(k)}
    out["all_equal"] = bool(out["same_keys"] and not diffs and not dd and out["model_same"] and not out["full_diff"])
    print("=====ATCMP_BEGIN=====")
    print(json.dumps(out, ensure_ascii=False, default=str))
    print("=====ATCMP_END=====")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "days":
        days(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif c == "full":
        full(sys.argv[2])
    elif c == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
