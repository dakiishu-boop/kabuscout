"""新旧のモデルの対決（learner.train）を、過去の学び直しの日ごとに作り直して測る（研究用・読むだけ。本番は変えない）。
事前の取り決め: research/duel/PLAN.md。main のコード（kabuscout/）をそのまま import して使う。

  python duel_lab.py fit <job> <njobs> events.json out   # モデルを作って out/ に保存（ジョブで分ける）
  python duel_lab.py eval events.json models_dir          # 対決を作り直し、結果を DUEL_* の行でログに出す

「N の日の時点のデータ」は、今のシグナル表から (1) 日付が N 以前、(2) 共通のラベルと戦略ごとの売買ルールの両方の結果が
N の日までに出ている（日付の位置＋exit の日数 ≦ N の位置）行として作る（推測を含む作り直し。本番の当時の表とは版が違う）。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from kabuscout import learner, pool
from kabuscout.config import load_config
from kabuscout.data import PriceStore
from kabuscout.pipeline import dataset
from kabuscout.snapshot import log_fp

HINDSIGHT_DAYS = 20  # 後から見た勝ち負け: N の翌営業日から20営業日の行（今の時点で結果が出ている行）


def load_all():
    cfg = load_config()
    pl = pool.load(cfg)
    if pl is None:
        raise SystemExit("pool.parquet が今の定義と合わない（作り直しはしない、止める）")
    ds = dataset(cfg, pl)
    fp = log_fp(ds, "duel")
    proxy = cfg["universe"]["market_proxy"]
    cal = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"].index
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    d = d[d["complete_plan"]]
    pos = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
    p = pos.reindex(pd.DatetimeIndex(d["date"])).to_numpy()
    if np.isnan(p).any():
        raise SystemExit(f"暦に無い日付の行が {int(np.isnan(p).sum())} 行（止める）")
    d = d.assign(_pos=p.astype(int), _done=(p + np.maximum(d["exit_days"].to_numpy(), d["exit_plan"].to_numpy())))
    return cfg, ds, d, pos, fp


def asof(d: pd.DataFrame, pos: pd.Series, day: str) -> pd.DataFrame:
    n = int(pos[pd.Timestamp(day)])
    return learner.order_rows(d[(d["date"] <= pd.Timestamp(day)) & (d["_done"] <= n)].drop(columns=["_pos", "_done"]))


def asof_common(ds: pd.DataFrame, pos: pd.Series, day: str) -> int:
    """本番ログの「学習データ N 件」（ds の complete の数）を N の日の時点に直したもの（確かめ用）。"""
    n = int(pos[pd.Timestamp(day)])
    x = ds[ds["complete"] & (ds["date"] <= pd.Timestamp(day))]
    p = pos.reindex(pd.DatetimeIndex(x["date"])).to_numpy()
    return int((p + x["exit_days"].to_numpy() <= n).sum())


def split_of(dN: pd.DataFrame, cfg: dict):
    H = learner.plan_horizon(cfg)
    dates = np.array(sorted(dN["date"].unique()))
    split = dates[int(len(dates) * (1 - cfg["learning"]["holdout_fraction"]))]
    purge_end = dates[max(0, np.searchsorted(dates, split) - H)]
    return pd.Timestamp(split), pd.Timestamp(purge_end)


def tasks(events):
    F = sorted({e["C"] for e in events} | {e["N"] for e in events})
    N = sorted({e["N"] for e in events})
    return [("final", x) for x in F] + [("chal", x) for x in N]


def cmd_fit(job: int, njobs: int, ev_path: str, out: str):
    events = json.loads(Path(ev_path).read_text())["events"]
    mine = [t for i, t in enumerate(tasks(events)) if i % njobs == job]
    cfg, ds, d, pos, fp = load_all()
    seeds = int(cfg["learning"].get("seeds", 1))
    Path(out).mkdir(parents=True, exist_ok=True)
    for kind, day in mine:
        t0 = time.time()
        dN = asof(d, pos, day)
        split, purge_end = split_of(dN, cfg)
        tr = dN if kind == "final" else dN[dN["date"] < purge_end]
        m = learner.fit_models(tr, cfg, seeds=seeds)
        joblib.dump(dict(models=m, kind=kind, day=day, rows=len(tr), train_end=str(tr["date"].max().date()),
                         split=str(split.date()), purge_end=str(purge_end.date())), Path(out) / f"{kind}_{day}.joblib", compress=3)
        print("DUEL_FIT " + json.dumps(dict(kind=kind, day=day, rows=int(len(tr)), asof_rows=int(len(dN)),
                                             train_end=str(tr["date"].max().date()),
                                             split=str(split.date()), purge_end=str(purge_end.date()), seeds=seeds,
                                             sec=round(time.time() - t0, 1), data=fp)), flush=True)


def _ev(models, df):
    prob, sc = learner.predict(models, df)
    return learner._evaluate(df.assign(ret=df["ret_plan"]), sc, prob)


def _duel(new, old, w, min_rows=300):
    """本番と同じ判定: 行が300以上なら _merit で比べ、挑戦者が下なら現役を残す（同点は挑戦者）。"""
    if len(w) == 0:
        return dict(n=0, verdict="不足" if min_rows > 0 else "行なし")
    a, b = _ev(new, w), _ev(old, w)
    out = dict(n=int(len(w)), new_ret=a["daily_top_ret"], old_ret=b["daily_top_ret"], base_ret=a["base_ret"],
               new_auc=a["auc"], old_auc=b["auc"], new_merit=learner._merit(a), old_merit=learner._merit(b))
    out["verdict"] = "不足" if len(w) < min_rows else ("負け" if out["new_merit"] < out["old_merit"] else "勝ち")
    return out


def cmd_eval(ev_path: str, mdir: str):
    events = json.loads(Path(ev_path).read_text())["events"]
    cfg, ds, d, pos, fp = load_all()
    M = {p.stem: joblib.load(p) for p in Path(mdir).rglob("*.joblib")}
    need = {f"{k}_{x}" for k, x in tasks(events)}
    missing = sorted(need - set(M))
    print("DUEL_CHECK " + json.dumps(dict(models=len(M), missing=missing, data=fp)), flush=True)
    if missing:
        raise SystemExit("モデルが欠けているので判定しない")
    last = ds["date"].max()
    # 確かめ: 最後の日の「その時点のデータ」は、今の学習データ（complete かつ complete_plan）と同じ行数のはず
    print("DUEL_CHECK " + json.dumps(dict(asof_last=int(len(asof(d, pos, str(last.date())))), now_rows=int(len(d)))), flush=True)
    cal = pos.index
    for e in events:
        C, N = pd.Timestamp(e["C"]), pd.Timestamp(e["N"])
        dN = asof(d, pos, e["N"])
        dC_keys = set(map(tuple, asof(d, pos, e["C"])[["date", "code"]].astype(str).to_numpy()))
        split, purge_end = split_of(dN, cfg)
        ho = dN[dN["date"] >= split]
        chal, champ, final = M[f"chal_{e['N']}"]["models"], M[f"final_{e['C']}"]["models"], M[f"final_{e['N']}"]["models"]
        w_now = ho[ho["date"] > C]                                        # 今の比べ方
        seen = ho[["date", "code"]].astype(str).apply(tuple, axis=1).isin(dC_keys).to_numpy()
        w_c = ho[~seen]                                                    # ■4 の案 c: 現役が学んでいない行すべて
        i0 = int(pos[N]) + 1
        hs_days = cal[i0:i0 + HINDSIGHT_DAYS]
        hs = d[d["date"].isin(hs_days)].drop(columns=["_pos", "_done"])  # 後から見た勝ち負け（今の時点で結果が出ている行）
        row = dict(id=e["id"], when=e["when"], run=e["run"], prod=e["prod"], C=e["C"], N=e["N"],
                   split=str(split.date()), chal_train_end=M[f"chal_{e['N']}"]["train_end"], purge_end=str(purge_end.date()),
                   gap_days=int((C - purge_end).days), gap_years=round((C - purge_end).days / 365.25, 2),
                   asof_rows=int(len(dN)), prod_log_rows=e.get("prod_log_rows"),
                   asof_common=asof_common(ds, pos, e["N"]),
                   now=_duel(chal, champ, w_now), c=_duel(chal, champ, w_c),
                   hindsight=dict(days=[str(hs_days[0].date()), str(hs_days[-1].date())] if len(hs_days) else None,
                                  **_duel(final, champ, hs, min_rows=0)))
        print("DUEL_EVENT " + json.dumps(row, ensure_ascii=False, default=float), flush=True)


def cmd_hind(ev_path: str, hind_path: str, mdir: str):
    """後から見た勝ち負け（research/duel/PLAN_hind.md）。選んだ側ともう一方を、N より後の日付の行で比べる。"""
    events = {e["id"]: e for e in json.loads(Path(ev_path).read_text())["events"]}
    hind = json.loads(Path(hind_path).read_text())["events"]
    cfg, ds, d, pos, fp = load_all()
    M = {p.stem: joblib.load(p) for p in Path(mdir).rglob("*.joblib")}
    need = {f"final_{events[h['id']][k]}" for h in hind for k in ("C", "N")}
    missing = sorted(need - set(M))
    print("HIND_CHECK " + json.dumps(dict(models=len(M), missing=missing, data=fp, last_complete=str(d["date"].max().date()))), flush=True)
    if missing:
        raise SystemExit("モデルが欠けているので判定しない")
    dd = d.drop(columns=["_pos", "_done"])
    for h in hind:
        e = events[h["id"]]
        C, N = e["C"], e["N"]
        new, old = M[f"final_{N}"]["models"], M[f"final_{C}"]["models"]
        chosen, other = (new, old) if h["chosen"] == "new" else (old, new)
        row = dict(id=e["id"], when=e["when"], run=e["run"], prod=e["prod"], C=C, N=N, chosen=h["chosen"], next_N=h["next_N"],
                   same_model=(C == N), prod_new=e.get("prod_new"), prod_old=e.get("prod_old"))
        for name, end in (("to_next", h["next_N"]), ("to_last", None)):
            w = dd[dd["date"] > pd.Timestamp(N)]
            if end is not None:
                w = w[w["date"] <= pd.Timestamp(end)]
            r = dict(n=int(len(w)), first=str(w["date"].min().date()) if len(w) else None,
                     last=str(w["date"].max().date()) if len(w) else None)
            if len(w) and not row["same_model"]:
                a, b = _ev(chosen, w), _ev(other, w)
                r.update(chosen_ret=a["daily_top_ret"], other_ret=b["daily_top_ret"], base_ret=a["base_ret"],
                         chosen_auc=a["auc"], other_auc=b["auc"], chosen_merit=learner._merit(a), other_merit=learner._merit(b))
            if row["same_model"]:
                r["result"] = "同じモデル（判定しない）"
            elif len(w) < 300:
                r["result"] = "判定しない（300行未満）"
            else:
                r["result"] = "正しかった" if r["chosen_merit"] >= r["other_merit"] else "間違っていた"
            row[name] = r
        print("HIND_EVENT " + json.dumps(row, ensure_ascii=False, default=float), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fit":
        cmd_fit(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif c == "hind":
        cmd_hind(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == "eval":
        cmd_eval(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
