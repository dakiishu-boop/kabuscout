"""1本固定とアンサンブルの比較（research/ensemble/PLAN.md）。lab 専用・読むだけ（本番のファイル・台帳には書かない）。

  python research/ensemble_lab.py members JOB MEMBERS_JSON PREP_DIR OUT    # 1ジョブ分（5メンバー）: 予測の和・各メンバーを1本で回した成績
  python research/ensemble_lab.py check SEED ORDER PREP_DIR OUT            # 確認用: 1本を同じ道具で（lab-m127 と照らす）
  python research/ensemble_lab.py ensembles SIZE FIRST LAST MEMBERS_JSON PREP_DIR SUMS_DIR OUT  # アンサンブルの成績

ワークフローでは 9f6709f＋fix127.patch の research/ に写して動かす（robust_p5.series_stats を使うため）。
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ensemble_lab")
KEY = ["date", "code"]
PARTS = ["win", "ret", "rank"]


def _cfg():
    from kabuscout.config import load_config
    return load_config()


def _base(cfg, prep_dir: str):
    """シグナル表 → 学習に使う行（walk_forward と同じ: complete → with_plan_outcomes → complete_plan）。指紋も確かめる。"""
    from kabuscout import learner, snapshot
    from kabuscout.pipeline import dataset
    pl = pd.read_parquet(Path(prep_dir) / "pool.parquet")
    ds = dataset(cfg, pl)
    fp = snapshot.fingerprint(ds)
    want = json.loads((Path(prep_dir) / "prep.json").read_text())["dataset"]
    if (fp["sha256"], fp["rows"]) != (want["sha256"], want["rows"]):
        raise SystemExit(f"データの指紋が prep と違う: {fp} vs {want}")
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    return d[d["complete_plan"]], fp


def _years(cfg, d: pd.DataFrame):
    """walk_forward と同じ年の区切り（学習・テストの行の集合は並びによらない）。"""
    from kabuscout import learner
    H = learner.plan_horizon(cfg)
    out = []
    for y in range(cfg["backtest"]["start_year"], d["date"].dt.year.max() + 1):
        y0 = pd.Timestamp(f"{y}-01-01")
        train_dates = d.loc[d["date"] < y0, "date"].unique()
        if len(train_dates) < 500:
            continue
        purge = np.sort(train_dates)[-H]
        if not (d["date"].dt.year == y).any():
            continue
        out.append((y, purge))
    return out


def member_parts(cfg, base: pd.DataFrame, seed: int, order) -> dict:
    """1メンバー分: 年ごとに walk_forward と同じに学習し、テストの行を (日付, 銘柄) 順にした生の予測を返す。
    あわせて walk_forward そのものの AIの評価（その並びのまま learner.predict）と、作り直した評価の一致を数える。"""
    from kabuscout import learner
    params = dict(learner.model_params(cfg), random_state=seed)
    d = learner.order_rows(base, order)
    main, spec, keys, chk, fit_sec = [], {}, [], dict(rows=0, max_abs_diff=0.0, n_diff=0), {}
    for y, purge in _years(cfg, d):
        tr = d[d["date"] < purge]
        te = d[d["date"].dt.year == y]
        t0 = time.time()
        models = learner.fit_models(tr, cfg, params=params)
        fit_sec[y] = time.time() - t0
        _, sc_orig = learner.predict(models, te)
        te_s = te.assign(_sc=sc_orig).sort_values(KEY, kind="mergesort")
        if te_s.duplicated(KEY).any():
            raise SystemExit(f"{y}年: (日付, 銘柄) の重複がある")
        pm = learner._parts(models, te_s)
        sp = {}
        for k, sm in (models.get("spec") or {}).items():
            mask = (te_s[f"s_{k}"] == 1).to_numpy() if f"s_{k}" in te_s else np.zeros(len(te_s), bool)
            sp[k] = (mask, learner._parts(sm, te_s[mask]) if mask.any() else None)
        sc_new = score_from_parts(te_s, pm, sp)
        diff = np.abs(sc_new - te_s["_sc"].to_numpy())
        chk["rows"] += len(diff)
        chk["n_diff"] += int((diff > 1e-12).sum())
        chk["max_abs_diff"] = max(chk["max_abs_diff"], float(diff.max()) if len(diff) else 0.0)
        keys.append(te_s[KEY].reset_index(drop=True))
        main.append(pm.to_numpy("float64"))
        for k, (mask, p) in sp.items():
            spec.setdefault(k, []).append((y, mask, None if p is None else p.to_numpy("float64")))
        log.info("  種%s 並び%s %d年: %d件で学習（%.0f秒） → %d件", seed, order, y, len(tr), fit_sec[y], len(te))
    return dict(keys=pd.concat(keys, ignore_index=True), main=np.vstack(main), spec=spec, check=chk, fit_sec=fit_sec)


def score_from_parts(te: pd.DataFrame, parts: pd.DataFrame, spec: dict) -> np.ndarray:
    """learner.predict と同じ計算を、生の予測（平均済みでもよい）から行う。te は (日付, 銘柄) 順。"""
    from kabuscout import learner
    dates = te["date"].to_numpy()
    sc = parts.groupby(dates).rank(pct=True).mean(axis=1).to_numpy()
    for k, (mask, sp_parts) in spec.items():
        if sp_parts is None or not mask.any():
            continue
        sc = _with_spec(te, sc, mask, sp_parts)
    return sc


def _with_spec(te, sc, mask, sp_parts):
    """learner._with_specialist と同じ並べ直し（専門モデルの生の予測を引数でもらう）。"""
    sub_dates = te["date"].to_numpy()[mask]
    sp = pd.DataFrame(np.asarray(sp_parts), columns=PARTS).groupby(sub_dates).rank(pct=True).mean(axis=1).to_numpy()
    g = pd.DataFrame({"d": sub_dates, "v": sc[mask], "sp": sp})
    g["new"] = 0.5 * g.groupby("d")["v"].rank(pct=True) + 0.5 * g.groupby("d")["sp"].rank(pct=True)
    out = g["v"].to_numpy().copy()
    for _, x in g.groupby("d"):
        pos = x.index.to_numpy()
        out[pos[np.argsort(x["new"].to_numpy(), kind="stable")]] = np.sort(x["v"].to_numpy())
    sc = sc.copy()
    sc[mask] = out
    return sc


def account(cfg, base_sorted: pd.DataFrame, main_avg: np.ndarray, spec_avg: dict) -> dict:
    """平均した生の予測から AIの評価・勝率・合意を作り、1本の30回と同じ口座のシミュレーションをする。"""
    from kabuscout import backtest
    from kabuscout.data import PriceStore
    import robust_p5
    parts = pd.DataFrame(main_avg, columns=PARTS, index=base_sorted.index)
    sc = score_from_parts(base_sorted, parts, spec_avg)
    agree = parts.groupby(base_sorted["date"].to_numpy()).rank(pct=True).min(axis=1).to_numpy()
    pr = base_sorted.assign(prob=sc, win_prob=parts["win"].to_numpy(), agreement=agree)
    pr = pr.assign(ret=pr["ret_plan"], label=pr["label_plan"], exit_days=pr["exit_plan"], complete=pr["complete_plan"], _relabeled=1)
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr["date"].min()]
    r = backtest.simulate(pr, cal, cfg, "ai")
    st = backtest._stats(r["equity"], r["trades"])
    return dict(cagr=st["cagr"], trades=st["trades"], **robust_p5.series_stats(r["equity"]), end=str(cal[-1].date()))


def _test_rows(cfg, base):
    """テストの行を (日付, 銘柄) 順に（どのメンバーでも同じ集合）。"""
    from kabuscout import learner
    d = learner.order_rows(base, "stable")
    years = [y for y, _ in _years(cfg, d)]
    return d[d["date"].dt.year.isin(years)].sort_values(KEY, kind="mergesort").reset_index(drop=True)


def _spec_full(spec_list, n_rows_by_year):
    """年ごとの (mask, parts) を全テスト行の (mask, parts) にまとめる。"""
    masks, parts = [], []
    for y, n in n_rows_by_year:
        hit = [s for s in spec_list if s[0] == y]
        if hit and hit[0][2] is not None:
            masks.append(hit[0][1])
            parts.append(hit[0][2])
        else:
            masks.append(np.zeros(n, bool))
    return np.concatenate(masks), (np.vstack(parts) if parts else None)


def _marker(tag, obj):
    print(f"====={tag}_BEGIN=====")
    print(json.dumps(obj, default=float, ensure_ascii=False))
    print(f"====={tag}_END=====", flush=True)


def cmd_members(job: int, members_json: str, prep: str, out: str) -> None:
    cfg = _cfg()
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    M = json.loads(Path(members_json).read_text())
    ids = M["jobs"][job]["members"]
    base, fp = _base(cfg, prep)
    te = _test_rows(cfg, base)
    nby = te.groupby(te["date"].dt.year).size()
    n_rows_by_year = list(zip(nby.index.tolist(), nby.tolist()))
    tot_main, tot_spec = None, {}
    for i in ids:
        mem = M["members"][i]
        t0 = time.time()
        r = member_parts(cfg, base, mem["seed"], mem["order"])
        if not r["keys"].equals(te[KEY]):
            raise SystemExit("テストの行の並びが揃わない")
        spec = {k: _spec_full(v, n_rows_by_year) for k, v in r["spec"].items()}
        wall = time.time() - t0
        single = account(cfg, te, r["main"], spec)
        if os.environ.get("ENS_SAVE_MEMBERS") == "1":  # 3本・10本の比較（PLAN_3v10.md）: メンバーごとの予測も残す
            np.save(o / f"m{i}_main.npy", r["main"])
            for k, (mask, p) in spec.items():
                np.save(o / f"m{i}_spec_{k}_mask.npy", mask)
                if p is not None:
                    np.save(o / f"m{i}_spec_{k}.npy", p)
        tot_main = r["main"].copy() if tot_main is None else tot_main + r["main"]
        for k, (mask, p) in spec.items():
            if k in tot_spec:
                if not np.array_equal(tot_spec[k][0], mask):
                    raise SystemExit(f"専門モデル {k} の行がメンバーで違う")
                tot_spec[k] = (mask, tot_spec[k][1] + p)
            else:
                tot_spec[k] = (mask, None if p is None else p.copy())
        last_y = max(r["fit_sec"])
        _marker("ENS_MEMBER", dict(i=i, seed=mem["seed"], order=mem["order"], **single, check=r["check"],
                                   fit_sec_last_year=r["fit_sec"][last_y], last_year=last_y, fit_sec_total=sum(r["fit_sec"].values()),
                                   wall_sec=wall, data=fp))
    np.save(o / "main_sum.npy", tot_main)
    for k, (mask, p) in tot_spec.items():
        np.save(o / f"spec_{k}_mask.npy", mask)
        if p is not None:
            np.save(o / f"spec_{k}_sum.npy", p)
    (o / "job.json").write_text(json.dumps(dict(job=job, members=ids, n=len(ids), spec=list(tot_spec), data=fp)))


def cmd_check(seed: int, order, prep: str) -> None:
    cfg = _cfg()
    base, fp = _base(cfg, prep)
    te = _test_rows(cfg, base)
    nby = te.groupby(te["date"].dt.year).size()
    r = member_parts(cfg, base, seed, order)
    spec = {k: _spec_full(v, list(zip(nby.index.tolist(), nby.tolist()))) for k, v in r["spec"].items()}
    _marker("ENS_CHECK", dict(seed=seed, order=order, **account(cfg, te, r["main"], spec), check=r["check"],
                              fit_sec=r["fit_sec"], data=fp))


def cmd_ensembles(size: int, first: int, last: int, members_json: str, prep: str, sums: str) -> None:
    cfg = _cfg()
    M = json.loads(Path(members_json).read_text())
    base, fp = _base(cfg, prep)
    te = _test_rows(cfg, base)
    jobs = {}
    for jf in Path(sums).rglob("job.json"):
        j = json.loads(jf.read_text())
        jobs[j["job"]] = (jf.parent, j)
    ens = M[f"ensembles_{size}"][first:last + 1]
    for e in ens:
        need = sorted({b["job"] for b in M["jobs"] if set(b["members"]) & set(e["members"])})
        got = [b for b in need if b in jobs]
        cover = sorted(i for b in got for i in jobs[b][1]["members"])
        if cover != sorted(e["members"]):
            _marker("ENS_STATS", dict(id=e["id"], size=size, incomplete=True, have_jobs=got, need_jobs=need))
            continue
        main = sum(np.load(jobs[b][0] / "main_sum.npy") for b in got) / size
        spec = {}
        for k in jobs[got[0]][1]["spec"]:
            mask = np.load(jobs[got[0]][0] / f"spec_{k}_mask.npy")
            fs = [jobs[b][0] / f"spec_{k}_sum.npy" for b in got]
            spec[k] = (mask, sum(np.load(f) for f in fs) / size if all(f.exists() for f in fs) else None)
        t0 = time.time()
        st = account(cfg, te, main, spec)
        _marker("ENS_STATS", dict(id=e["id"], size=size, members=e["members"], **st, sim_sec=time.time() - t0, data=fp))


def cmd_groups(key: str, first: int, last: int, groups_json: str, prep: str, mems: str) -> None:
    """メンバーごとに保存した予測から、groups_json[key] の組（重ならないメンバーの組）の口座を回す（PLAN_3v10.md）。"""
    cfg = _cfg()
    G = json.loads(Path(groups_json).read_text())[key][first:last + 1]
    base, fp = _base(cfg, prep)
    te = _test_rows(cfg, base)
    files = {int(f.name[1:].split("_")[0]): f.parent for f in Path(mems).rglob("m*_main.npy")}
    for g in G:
        miss = [i for i in g["members"] if i not in files]
        if miss:
            _marker("ENS_GROUP", dict(id=g["id"], key=key, incomplete=True, missing=miss))
            continue
        n = len(g["members"])
        main = sum(np.load(files[i] / f"m{i}_main.npy") for i in g["members"]) / n
        spec = {}
        first_dir = files[g["members"][0]]
        for mf in sorted(first_dir.glob(f"m{g['members'][0]}_spec_*_mask.npy")):
            k = mf.name[len(f"m{g['members'][0]}_spec_"):-len("_mask.npy")]
            mask = np.load(mf)
            ps = [files[i] / f"m{i}_spec_{k}.npy" for i in g["members"]]
            for i in g["members"]:
                if not np.array_equal(np.load(files[i] / f"m{i}_spec_{k}_mask.npy"), mask):
                    raise SystemExit(f"専門モデル {k} の行がメンバーで違う")
            spec[k] = (mask, sum(np.load(f) for f in ps) / n if all(f.exists() for f in ps) else None)
        t0 = time.time()
        st = account(cfg, te, main, spec)
        _marker("ENS_GROUP", dict(id=g["id"], key=key, members=g["members"], **st, sim_sec=time.time() - t0, data=fp))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "members":
        cmd_members(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5])
    elif c == "check":
        o = sys.argv[3]
        cmd_check(int(sys.argv[2]), int(o) if o.lstrip("-").isdigit() else o, sys.argv[4])
    elif c == "ensembles":
        cmd_ensembles(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7])
    elif c == "groups":
        cmd_groups(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7])
