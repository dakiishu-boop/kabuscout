"""研究ループ: 過去データで戦略の条件を自動調整する（市場が動くのを待たずに学習を回す部分）。

同じ過去データで何百通りも試すと「たまたま過去にだけ当てはまった条件」が必ず見つかる。
それを本番に持ち込まないため、次の4つの安全装置を通った条件だけを採用する。

1. 金庫（vault）: 直近 vault_days 営業日は研究中に一切見ない。最後に1回だけ、
   研究で選ばれた条件を金庫のデータで試し、現行の条件に負けたら不採用。
   金庫を開けた回数も記録し、開けるほど合格ラインを上げる（覗き見の積み重ねを罰する）。
2. 年ごとの安定性: 「全期間の平均」ではなく「平常時の年ごとの成績の中央値」で比べ、
   さらに過半の年でプラスであることを求める（一部の年だけの大当たりを排除）。
3. 多重検定の補正: これまでに試した条件の累計数が多いほど、現行条件との差の
   統計的な有意性（年ごとの差のt値）に厳しい基準を課す（Bonferroni補正）。
4. 危機局面は特例: リーマン・コロナ等の危機局面（regimes.py）は年ごとの採点から外し、
   別枠で「現行より大きく悪化していないこと」だけを確認する。危機時の極端な値動きに合わせて
   条件を最適化しないため。

取引コスト（手数料・スプレッド・滑り）は1往復 cost として差し引いて評価する。

売買ルール（利確・損切の幅と最長保有日数）も同じ安全装置で探す（plan_search）。
保有日数が違うと1回あたりの損益は比べられないので、「1枠あたりの年率換算」
（期間中の損益合計 ÷ 保有日数合計 × 250）で比べる。
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import ledger, learner, pool, regimes
from .data import PriceStore
from .strategies import STRATEGIES, apply_flags, load_params

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS research_log(
  run_at TEXT, strategy TEXT, trials INTEGER, cum_trials INTEGER, incumbent TEXT, candidate TEXT,
  inc_score REAL, cand_score REAL, t_stat REAL, t_needed REAL, vault_inc REAL, vault_cand REAL,
  vault_n INTEGER, vault_uses INTEGER, adopted INTEGER, reason TEXT
);
"""


def _yearly(net: np.ndarray, year_idx: np.ndarray, n_years: int, sel: np.ndarray, min_n: int):
    cnt = np.bincount(year_idx[sel], minlength=n_years)
    tot = np.bincount(year_idx[sel], weights=net[sel], minlength=n_years)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = tot / cnt
    mean[cnt < min_n] = np.nan
    return mean, cnt


def _sample(space: dict, rng, around: dict | None = None, scale: float = 0.25) -> dict:
    p = {}
    for k, (lo, hi, _d, _l) in space.items():
        if around is None:
            v = rng.uniform(lo, hi)
        else:
            v = float(np.clip(around[k] + rng.normal(0, (hi - lo) * scale), lo, hi))
        p[k] = round(v) if isinstance(lo, int) and isinstance(hi, int) else round(v, 4)
    return p


def _score(yearly: np.ndarray, min_years: int):
    valid = yearly[~np.isnan(yearly)]
    if len(valid) < min_years:
        return None
    return dict(median=float(np.median(valid)), pos=float((valid > 0).mean()), years=int(len(valid)))


def run(con, cfg: dict, trials: int | None = None, budget_min: float | None = None, seed: int | None = None) -> dict:
    rc = cfg["research"]
    trials = trials or rc["trials_per_strategy"]
    budget = 60 * (budget_min or rc["budget_min"])
    con.executescript(SCHEMA)
    t0 = time.time()
    rng = np.random.default_rng(seed if seed is not None else int(datetime.now().timestamp()))
    from .pipeline import params_path
    ppath = params_path(cfg)
    params = load_params(ppath)

    pl = pool.load(cfg)
    if pl is None:
        raise RuntimeError("シグナル表がありません。先に daily を実行してください")
    H = cfg["labeling"]["horizon_days"]
    d = pl[pl["complete"]].reset_index(drop=True)
    d["net"] = d["ret"] - rc["cost"]
    dates = np.array(sorted(d["date"].unique()))
    vault_start = dates[-rc["vault_days"]]
    search_end = dates[-rc["vault_days"] - H]  # ラベル期間が金庫にかからないように間を空ける
    S = d[d["date"] < search_end].reset_index(drop=True)
    V = d[d["date"] >= vault_start].reset_index(drop=True)
    years = sorted(S["date"].dt.year.unique())
    yidx = (S["date"].dt.year - years[0]).to_numpy()
    normal = S["crisis"].to_numpy() == 0
    crisis = ~normal
    log.info("研究ループ: 探索期間 %s〜%s（%d件）/ 金庫 %s〜（%d件）", str(dates[0])[:10], str(search_end)[:10],
             len(S), str(vault_start)[:10], len(V))

    prev = pd.read_sql("SELECT strategy, SUM(trials) AS n FROM research_log GROUP BY strategy", con)
    cum_prev = dict(zip(prev["strategy"], prev["n"]))
    vault_uses = con.execute("SELECT COUNT(*) FROM research_log WHERE vault_n > 0 AND run_at >= ?",
                             (str(vault_start)[:10],)).fetchone()[0]
    results, changed = [], False
    per_strategy_budget = budget / len(STRATEGIES)
    tried = []  # 試行台帳用（合否に関わらず全部）。計算は探索の時間の外で行う（kabuscout/ledger.py）

    for s in STRATEGIES:
        st0 = time.time()
        loose = s.loose()
        sub_m = s.detect(S, loose).fillna(False).to_numpy()
        Ssub = S[sub_m]
        ys, net, nm, cr = yidx[sub_m], Ssub["net"].to_numpy(), normal[sub_m], crisis[sub_m]
        Vsub = V[s.detect(V, loose).fillna(False).to_numpy()]

        def evaluate(p):
            m = s.detect(Ssub, p).fillna(False).to_numpy()
            yearly, cnt = _yearly(net, ys, len(years), m & nm, rc["min_trades_per_year"])
            sc = _score(yearly, rc["min_years"])
            cm = net[m & cr]
            return sc, yearly, (float(cm.mean()) if len(cm) >= 30 else None), int(m.sum())

        inc = params[s.key]
        inc_sc, inc_y, inc_cr, inc_n = evaluate(inc)
        best = None
        n_done = 0
        for t in range(trials):
            if time.time() - st0 > per_strategy_budget:
                break
            around = best[0] if (best and t % 2) else (inc if t % 4 == 1 else None)
            cand = _sample(s.space, rng, around)
            sc, yearly, cr_mean, n = evaluate(cand)
            n_done += 1
            tried.append((s, cand))
            # 年ごとの安定性: 現行より「プラスの年の割合」が下がる条件は不採用（現行が基準以上なら基準も満たすこと）
            if sc is None or sc["pos"] < min(rc["min_positive_years"], inc_sc["pos"] if inc_sc else 1):
                continue
            if inc_cr is not None and cr_mean is not None and cr_mean < inc_cr - rc["crisis_tolerance"]:
                continue  # 危機局面で現行より大きく悪化する条件は不採用
            if best is None or sc["median"] > best[1]["median"]:
                best = (cand, sc, yearly, cr_mean)

        cum = int(cum_prev.get(s.key, 0) + n_done)
        row = dict(strategy=s.key, name=s.name, trials=n_done, cum_trials=cum, incumbent=inc,
                   profitable=bool(inc_sc and inc_sc["median"] > 0 and inc_sc["pos"] >= rc["min_positive_years"]),
                   inc_score=inc_sc and inc_sc["median"], inc_pos=inc_sc and inc_sc["pos"], inc_n=inc_n,
                   candidate=None, cand_score=None, t_stat=None, t_needed=None,
                   vault_inc=None, vault_cand=None, vault_n=0, adopted=False, reason="")
        if best is None or inc_sc is None:
            row["reason"] = "条件を満たす候補なし" if inc_sc else "現行条件のデータ不足"
        else:
            cand, sc, yearly, _ = best
            both = ~np.isnan(yearly) & ~np.isnan(inc_y)
            diff = yearly[both] - inc_y[both]
            t_needed = NormalDist().inv_cdf(1 - rc["alpha"] / max(cum, 1))
            t = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if len(diff) >= 3 and diff.std(ddof=1) > 0 else 0.0
            row.update(candidate=cand, cand_score=sc["median"], t_stat=t, t_needed=t_needed)
            if t < t_needed:
                row["reason"] = f"改善が偶然の範囲（t={t:.2f} < 必要{t_needed:.2f}）"
            else:
                # 金庫を開ける（この条件で1回だけ）
                vm_c = s.detect(Vsub, cand).fillna(False).to_numpy()
                vm_i = s.detect(Vsub, inc).fillna(False).to_numpy()
                vn = Vsub["net"].to_numpy()
                vc = float(vn[vm_c].mean()) if vm_c.sum() else None
                vi = float(vn[vm_i].mean()) if vm_i.sum() else 0.0
                margin = rc["vault_margin"] * vault_uses
                row.update(vault_inc=vi, vault_cand=vc, vault_n=int(vm_c.sum()))
                vault_uses += 1
                if vm_c.sum() < rc["vault_min_trades"]:
                    row["reason"] = f"金庫期間の取引が少なすぎる（{int(vm_c.sum())}件）"
                elif vc < vi + margin:
                    row["reason"] = f"金庫期間で現行に負け（{vc:+.2%} vs {vi:+.2%}）"
                else:
                    row.update(adopted=True, reason=f"採用: 年ごとの中央値 {inc_sc['median']:+.2%}→{sc['median']:+.2%}、金庫でも {vi:+.2%}→{vc:+.2%}"
                                                    + ("" if sc["median"] > 0 else "（ただしコスト控除後はまだマイナス）"))
                    params[s.key] = cand
                    changed = True
        log.info("  %s: %d通り試行（累計%d）→ %s", s.name, n_done, cum, row["reason"])
        con.execute("INSERT INTO research_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            datetime.now().isoformat(timespec="seconds"), s.key, n_done, cum, json.dumps(inc),
            json.dumps(row["candidate"]) if row["candidate"] else None, row["inc_score"], row["cand_score"],
            row["t_stat"], row["t_needed"], row["vault_inc"], row["vault_cand"], row["vault_n"], vault_uses,
            int(row["adopted"]), row["reason"]))
        results.append(row)
    con.commit()
    _ledger_params(cfg, S, tried, rc["cost"])

    saved = json.loads(ppath.read_text()) if ppath.exists() else {}
    plan_res = plan_search(con, cfg, pl, params, vault_start, rng, vault_uses)
    plan_changed = plan_res["adopted"]
    per_adopted = {r["strategy"]: r["candidate"] for r in plan_res["per_strategy"] if r["adopted"]}
    if changed or plan_changed or per_adopted:
        hist = saved.get("history", [])
        adopted = {r["strategy"]: r["candidate"] for r in results if r["adopted"]}
        if plan_changed:
            adopted["売買ルール（共通）"] = plan_res["candidate"]
        adopted.update({f"売買ルール:{k}": v for k, v in per_adopted.items()})
        hist.append(dict(at=datetime.now().isoformat(timespec="seconds"), adopted=adopted))
        # 他の研究で採用済みの設定（AIのモデル設定・特徴量・買い控え・同時保有数など）は残す
        # （以前は作り直していたため、売買ルールが採用されるとそれらが消えていた＝ラウンド9で発見）
        out = {**saved, "params": params, "history": hist}
        plan = plan_res["candidate"] if plan_changed else saved.get("plan")
        if plan:
            out["plan"] = plan
        plans = {**saved.get("plans", {}), **per_adopted}
        if plans:
            out["plans"] = plans
        ppath.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    summary = dict(run_at=datetime.now().isoformat(timespec="seconds"), search_from=str(dates[0])[:10],
                   search_to=str(search_end)[:10], vault_from=str(vault_start)[:10], cost=rc["cost"],
                   minutes=round((time.time() - t0) / 60, 1), changed=changed, plan_changed=plan_changed,
                   per_plan_changed=bool(per_adopted),
                   plan=plan_res, results=results,
                   eras=era_table(S, params))
    (cfg["data"]["db_path"].parent / "research.json").write_text(json.dumps(summary, ensure_ascii=False, default=float))
    return summary


LEDGER_MINUTES = 30  # 試行台帳の日次の計算にかける時間の上限（超えた分は Sharpe なしで行だけ残す＝数え漏れはしない）


def _ledger_params(cfg: dict, S: pd.DataFrame, tried: list, cost: float, closes=None) -> None:
    """戦略の条件の試行を試行台帳に書く（kabuscout/ledger.py）。失敗しても研究ループは止めない。
    closes: S の各行の約定日から H 日分の終値（H×行数）。省略すると株価を読んで作る。読めなければ Sharpe なしで行だけ残す。"""
    try:
        rec = ledger.Recorder(cfg, S["date"], cost)
        if closes is None:
            closes = _forward_closes(cfg, S)
        t0 = time.time()
        loose_cache = {}
        for s, p in tried:
            if closes is None or time.time() - t0 > LEDGER_MINUTES * 60:
                rec.rows.append(ledger.trial_row(s.key, p, None, 0, {}, source="research:params"))
                continue
            if s.key not in loose_cache:
                loose_cache = {s.key: np.flatnonzero(s.detect(S, s.loose()).fillna(False).to_numpy())}
            rows = loose_cache[s.key]
            m = s.detect(S.iloc[rows], p).fillna(False).to_numpy()
            ix = rows[m]
            g = S.iloc[ix]
            steps = ledger.trade_steps(g["entry"].to_numpy("float64"), closes[:, ix], g["exit_days"].to_numpy("float64"),
                                       g["ret"].to_numpy("float64"), cost)
            rec.add(s.key, p, g["date"].to_numpy(), steps, source="research:params")
        rec.flush()
    except Exception as e:
        log.warning("試行台帳（戦略の条件）の記録に失敗（研究は続行）: %s", e)


def _forward_closes(cfg: dict, S: pd.DataFrame):
    """S の各行の約定日（シグナルの翌営業日）から H 日分の終値（分割調整済み）。読めなければ None。"""
    try:
        H = int(cfg["labeling"]["horizon_days"])
        c = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=sorted(S["code"].unique()))["close"].ffill(limit=5)
        tix = {d: i for i, d in enumerate(c.index)}
        cix = {k: i for i, k in enumerate(c.columns)}
        ti = S["date"].map(tix).fillna(-1).to_numpy(np.int64)
        ci = S["code"].map(cix).fillna(-1).to_numpy(np.int64)
        found = (ti >= 0) & (ci >= 0)
        if found.mean() < 0.99:  # 株価の無い取引を約定値のままで埋めると、作り物の系列になってしまう
            log.warning("試行台帳用の終値が %.0f%% の取引にしか無いので、Sharpe なしで記録します", found.mean() * 100)
            return None
        C = c.to_numpy("float32")
        out = np.full((H, len(S)), np.nan, dtype="float32")
        for k in range(1, H + 1):
            idx = ti + k
            ok = (ti >= 0) & (ci >= 0) & (idx < len(C))
            out[k - 1, ok] = C[idx[ok], ci[ok]]
        return out
    except Exception as e:
        log.warning("試行台帳用の終値が読めません（Sharpe なしで記録）: %s", e)
        return None


def era_table(S: pd.DataFrame, params: dict) -> list[dict]:
    """現行条件の戦略ごと・時代ごとの成績（平常時と危機局面を分けて）。"""
    era = regimes.era_of(S["date"])
    out = []
    for s in STRATEGIES:
        m = s.detect(S, params[s.key]).fillna(False).to_numpy()
        for e in dict.fromkeys(era):
            for flag, lab in ((0, "平常時"), (1, "危機局面")):
                sel = m & (era == e) & (S["crisis"].to_numpy() == flag)
                if sel.sum() < 20:
                    continue
                out.append(dict(strategy=s.key, era=e, regime=lab, n=int(sel.sum()),
                                win=float(S["label"].to_numpy()[sel].mean()), net=float(S["net"].to_numpy()[sel].mean())))
    return out


# ---------------------------------------------------------------- 売買ルールの研究
def _annual(net, days, yidx, n_years, sel, min_n):
    """年ごとの「1枠あたりの年率換算」= 損益合計 ÷ 保有日数合計 × 250。"""
    cnt = np.bincount(yidx[sel], minlength=n_years)
    tot = np.bincount(yidx[sel], weights=net[sel], minlength=n_years)
    dsum = np.bincount(yidx[sel], weights=days[sel], minlength=n_years)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = tot / dsum * 250
    a[cnt < min_n] = np.nan
    return a


def _pooled(net, days, sel):
    return float(net[sel].sum() / days[sel].sum() * 250) if sel.sum() and days[sel].sum() > 0 else None


def plan_search(con, cfg: dict, pl: pd.DataFrame, params: dict, vault_start, rng, vault_uses: int) -> dict:
    """売買ルールの研究。全戦略共通のルール（AIの学習ラベルに使う）と、戦略ごとのルール
    （決算後ドリフトのように長めに持つべき戦略があるため）を、同じ安全装置で探す。"""
    rc, lab = cfg["research"], cfg["labeling"]
    grid = rc["plan_grid"]
    glob = dict(tp_atr=lab["tp_atr"], sl_atr=lab["sl_atr"], horizon_days=lab["horizon_days"])
    per = dict(lab.get("per_strategy") or {})
    plans = [dict(tp_atr=t, sl_atr=sl, horizon_days=h) for t in grid["tp_atr"] for sl in grid["sl_atr"] for h in grid["horizon_days"]]
    for extra in [glob] + list(per.values()):
        if extra not in plans:
            plans.append(extra)
    Hmax = max(p["horizon_days"] for p in plans)

    sig = apply_flags(pl, params)[["date", "code", "atr", "crisis"] + [f"s_{s.key}" for s in STRATEGIES]]
    codes = sorted(sig["code"].unique())
    store = PriceStore(cfg["data"]["price_dir"])
    px = store.load(codes=codes)
    c = px["close"].ffill(limit=5)
    o, h, l = (px[k].fillna(c) for k in ("open", "high", "low"))
    fac = store.split_factor(c.index, c.columns).to_numpy()
    tix = {d: i for i, d in enumerate(c.index)}
    cix = {k: i for i, k in enumerate(c.columns)}
    sig = sig[sig["date"].map(tix).notna() & sig["code"].map(cix).notna()].reset_index(drop=True)
    paths = learner.forward_paths(*(x.to_numpy("float32") for x in (o, h, l, c)),
                                  sig["date"].map(tix).to_numpy(int), sig["code"].map(cix).to_numpy(int), Hmax, fac=fac)
    del px, c, o, h, l

    dates = np.array(sorted(sig["date"].unique()))
    search_end = dates[max(0, np.searchsorted(dates, vault_start) - Hmax)]
    ctx = dict(in_s=(sig["date"] < search_end).to_numpy(), in_v=(sig["date"] >= vault_start).to_numpy(),
               normal=sig["crisis"].to_numpy() == 0, atr=sig["atr"].to_numpy("float64"),
               stop=cfg["labeling"].get("stop_mode", "intraday"))
    years = sorted(sig.loc[ctx["in_s"], "date"].dt.year.unique())
    ctx["yidx"] = (sig["date"].dt.year - years[0]).clip(lower=0).to_numpy()
    ctx["n_years"] = len(years)
    ctx["dates"] = sig["date"].to_numpy()
    ctx["rec"] = ledger.Recorder(cfg, sig["date"], rc["cost"])  # 試行台帳（失敗しても止めない）
    log.info("売買ルールの研究: %d通り × %d件のシグナル（全体＋戦略ごと）", len(plans), int(ctx["in_s"].sum()))

    state = dict(vault_uses=vault_uses)
    out = _search_one(con, rc, "_plan", "全戦略共通", np.ones(len(sig), bool), glob, plans, paths, ctx, state)
    out["per_strategy"] = []
    for s in STRATEGIES:
        m = sig[f"s_{s.key}"].to_numpy() == 1
        if m.sum() < 200:
            continue
        r = _search_one(con, rc, f"_plan:{s.key}", s.name, m, per.get(s.key, glob), plans, paths, ctx, state)
        r.update(strategy=s.key, name=s.name)
        out["per_strategy"].append(r)
    con.commit()
    try:
        ctx["rec"].flush()
    except Exception as e:
        log.warning("試行台帳（売買ルール）の記録に失敗（研究は続行）: %s", e)
    return out


def _search_one(con, rc, key, name, mask, inc, plans, paths, ctx, state) -> dict:
    sub = {k: (v[:, mask] if v.ndim == 2 else v[mask]) for k, v in paths.items()}
    atr, in_s, in_v, normal, yidx = (ctx[k][mask] for k in ("atr", "in_s", "in_v", "normal", "yidx"))
    evals = []
    for p in plans:
        r = learner.outcomes(sub, atr, p["tp_atr"], p["sl_atr"], p["horizon_days"], stop=ctx["stop"])
        ok = r["complete"]
        net = np.where(ok, r["ret"] - rc["cost"], 0.0)
        days = np.where(ok, r["exit_days"], 0.0)
        _ledger_plan(ctx, key, p, ok & in_s, sub, r, mask, rc["cost"])
        yearly = _annual(net, days, yidx, ctx["n_years"], ok & in_s & normal, rc["min_trades_per_year"])
        evals.append(dict(plan=p, score=_score(yearly, rc["min_years"]), yearly=yearly,
                          crisis=_pooled(net, days, ok & in_s & ~normal),
                          vault=_pooled(net, days, ok & in_v), vault_n=int((ok & in_v).sum()),
                          win=float(r["label"][ok & in_s].mean()) if (ok & in_s).any() else None,
                          avg_days=float(days[ok & in_s].mean()) if (ok & in_s).any() else None))
    inc_e = next(e for e in evals if e["plan"] == inc)
    inc_sc = inc_e["score"]
    prev = con.execute("SELECT COALESCE(SUM(trials),0) FROM research_log WHERE strategy=?", (key,)).fetchone()[0]
    cum = int(prev + len(plans))
    cands = [e for e in evals if e["plan"] != inc and e["score"]
             and e["score"]["pos"] >= min(rc["min_positive_years"], inc_sc["pos"] if inc_sc else 1)
             and not (inc_e["crisis"] is not None and e["crisis"] is not None
                      and e["crisis"] < inc_e["crisis"] - rc["plan_crisis_tolerance"])]
    best = max(cands, key=lambda e: e["score"]["median"]) if cands else None
    res = dict(incumbent=inc, inc_score=inc_sc and inc_sc["median"], inc_pos=inc_sc and inc_sc["pos"],
               inc_win=inc_e["win"], inc_days=inc_e["avg_days"], trials=len(plans), cum_trials=cum,
               candidate=None, cand_score=None, cand_pos=None, t_stat=None, t_needed=None, vault_inc=None,
               vault_cand=None, vault_n=0, adopted=False, reason="",
               top=[dict(plan=e["plan"], median=e["score"]["median"], pos=e["score"]["pos"], win=e["win"],
                         days=e["avg_days"], crisis=e["crisis"])
                    for e in sorted([e for e in evals if e["score"]], key=lambda e: -e["score"]["median"])[:12]])
    if best is None or inc_sc is None:
        res["reason"] = "条件を満たす候補なし" if inc_sc else "データ不足"
    else:
        both = ~np.isnan(best["yearly"]) & ~np.isnan(inc_e["yearly"])
        diff = best["yearly"][both] - inc_e["yearly"][both]
        t_needed = NormalDist().inv_cdf(1 - rc["alpha"] / max(cum, 1))
        t = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if len(diff) >= 3 and diff.std(ddof=1) > 0 else 0.0
        res.update(candidate=best["plan"], cand_score=best["score"]["median"], cand_pos=best["score"]["pos"],
                   t_stat=t, t_needed=t_needed)
        if t < t_needed:
            res["reason"] = f"改善が偶然の範囲（t={t:.2f} < 必要{t_needed:.2f}）"
        else:
            vc, vi = best["vault"], inc_e["vault"] or 0.0
            margin = rc["plan_vault_margin"] * state["vault_uses"]
            res.update(vault_inc=vi, vault_cand=vc, vault_n=best["vault_n"])
            state["vault_uses"] += 1
            if best["vault_n"] < rc["vault_min_trades"] or vc is None:
                res["reason"] = f"金庫期間の取引が少なすぎる（{best['vault_n']}件）"
            elif vc < vi + margin:
                res["reason"] = f"金庫期間で現行に負け（年率換算 {vc:+.1%} vs {vi:+.1%}）"
            else:
                res.update(adopted=True, reason=f"採用: 年率換算の中央値 {inc_sc['median']:+.1%}→{best['score']['median']:+.1%}、"
                                                 f"金庫でも {vi:+.1%}→{vc:+.1%}")
    log.info("  売買ルール（%s）: %d通り（累計%d）→ %s", name, len(plans), cum, res["reason"])
    con.execute("INSERT INTO research_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        datetime.now().isoformat(timespec="seconds"), key, len(plans), cum, json.dumps(inc),
        json.dumps(res["candidate"]) if res["candidate"] else None, res["inc_score"], res["cand_score"],
        res["t_stat"], res["t_needed"], res["vault_inc"], res["vault_cand"], res["vault_n"], state["vault_uses"],
        int(res["adopted"]), res["reason"]))
    return res


def _ledger_plan(ctx, key, plan, sel, sub, r, mask, cost) -> None:
    rec = ctx.get("rec")
    if rec is None:
        return
    try:
        steps = ledger.trade_steps(sub["entry"][sel], sub["c"][:, sel], r["exit_days"][sel], r["ret"][sel], cost)
        rec.add(key, plan, ctx["dates"][mask][sel], steps, source="research:plan")
    except Exception as e:
        log.warning("試行台帳（売買ルール）の計算に失敗（研究は続行）: %s", e)


def _flag_inputs(pl: pd.DataFrame) -> list[str]:
    """戦略判定に必要な列（シグナル表のうち日付・銘柄・ATR・危機フラグ以外の特徴量）。"""
    return [c for c in pl.columns if c not in ("date", "code", "atr", "crisis")]


# ---------------------------------------------------------------- 地合いによる買い控えの研究
def gate_search(con, cfg: dict, preds: pd.DataFrame, cal: pd.DatetimeIndex) -> dict:
    """相場全体が弱いときに新規の買いを控えるルールを、過去ペーパートレード（ウォークフォワード）の
    年ごとの成績で比較する。資金をどれだけ使うかの話なので、1取引あたりではなくポートフォリオ全体の年間リターンで見る。"""
    from . import backtest
    rc = cfg["research"]
    inc = cfg["paper_trading"].get("gate")
    variants = [None] + rc["gate_candidates"]
    vault_start = cal[-rc["vault_days"]]

    def yearly(eq):
        out = {}
        for y, g in eq.groupby(eq.index.year):
            prev = eq[eq.index.year < y]
            out[y] = g.iloc[-1] / (prev.iloc[-1] if len(prev) else eq.iloc[0]) - 1
        return pd.Series(out)

    rows = []
    for v in variants:
        sim = backtest.simulate(preds, cal, cfg, "ai", gate=v)
        eq = sim["equity"]
        search = eq[eq.index < vault_start]
        vault = eq[eq.index >= vault_start]
        rows.append(dict(gate=v, name=(v or {}).get("name", "買い控えなし"), yearly=yearly(search),
                         stats=backtest._stats(search), vault=float(vault.iloc[-1] / vault.iloc[0] - 1)))
    inc_row = next(r for r in rows if r["gate"] == inc)
    prev = con.execute("SELECT COALESCE(SUM(trials),0) FROM research_log WHERE strategy='_gate'").fetchone()[0]
    cum = int(prev + len(variants))
    t_needed = NormalDist().inv_cdf(1 - rc["alpha"] / max(cum, 1))
    best, t_best = None, 0.0
    for r in rows:
        if r is inc_row:
            continue
        d = (r["yearly"] - inc_row["yearly"]).dropna()
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) >= 3 and d.std(ddof=1) > 0 else 0.0
        r["t"] = t
        if best is None or t > t_best:
            best, t_best = r, t
    res = dict(incumbent=(inc or {}).get("name", "買い控えなし"), trials=len(variants), cum_trials=cum, t_needed=t_needed,
               adopted=False, reason="",
               table=[dict(name=r["name"], cagr=r["stats"]["cagr"], max_dd=r["stats"]["max_dd"], vault=r["vault"],
                           pos_years=float((r["yearly"] > 0).mean()), t=r.get("t")) for r in rows])
    if best is None:
        res["reason"] = "候補なし"
    elif t_best < t_needed:
        res["reason"] = f"最有力「{best['name']}」も改善が偶然の範囲（t={t_best:.2f} < 必要{t_needed:.2f}）"
    elif best["vault"] < inc_row["vault"]:
        res["reason"] = f"最有力「{best['name']}」は金庫期間で現行に負け（{best['vault']:+.1%} vs {inc_row['vault']:+.1%}）"
    else:
        res.update(adopted=True, candidate=best["gate"],
                   reason=f"採用「{best['name']}」: 年率 {inc_row['stats']['cagr']:+.1%}→{best['stats']['cagr']:+.1%}、"
                          f"最大下落 {inc_row['stats']['max_dd']:.0%}→{best['stats']['max_dd']:.0%}、金庫でも {inc_row['vault']:+.1%}→{best['vault']:+.1%}")
    _as_proposal(cfg, res)
    log.info("  地合いによる買い控え: %d通り（累計%d）→ %s", len(variants), cum, res["reason"])
    con.execute("INSERT INTO research_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        datetime.now().isoformat(timespec="seconds"), "_gate", len(variants), cum, json.dumps(inc),
        json.dumps(res.get("candidate")), inc_row["stats"]["cagr"], best["stats"]["cagr"] if best else None, t_best,
        t_needed, inc_row["vault"], best["vault"] if best else None, 0, 0, int(res["adopted"]), res["reason"]))
    con.commit()
    if res["adopted"]:
        from .pipeline import params_path
        p = params_path(cfg)
        saved = json.loads(p.read_text()) if p.exists() else {}
        saved["gate"] = res["candidate"]
        saved.setdefault("history", []).append(dict(at=datetime.now().isoformat(timespec="seconds"), adopted={"買い控え": res["candidate"]}))
        p.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
    return res


# ---------------------------------------------------------------- 同時保有数・1日の新規数の研究
def portfolio_search(con, cfg: dict, preds: pd.DataFrame, cal: pd.DatetimeIndex) -> dict:
    """同時に持つ銘柄数と1日に新しく買う数を、過去ペーパートレード全体の年ごとの成績で比較する（安全装置は同じ）。
    分散を増やすと下落は小さくなりやすいが、AIの上位以外も買うことになるので、どちらが良いかは確かめるしかない。"""
    from . import backtest
    rc, pc = cfg["research"], cfg["paper_trading"]
    sec0 = pc.get("max_per_sector") or 0
    inc = dict(max_positions=pc["max_positions"], picks_per_day=pc["picks_per_day"], max_per_sector=sec0)
    variants = [dict(max_positions=m, picks_per_day=k, max_per_sector=sec0) for m in rc["portfolio_grid"]["max_positions"]
                for k in rc["portfolio_grid"]["picks_per_day"] if k <= m]
    # 同じ業種は何銘柄まで持つか（現行の保有数のまま）。1業種1銘柄はAIのモデルによって効いたり効かなかったりした（ジャーナル ラウンド9）
    for sec in rc["portfolio_grid"].get("max_per_sector", []):
        variants.append(dict(inc, max_per_sector=sec))
    if inc not in variants:
        variants.append(inc)
    variants = [v for i, v in enumerate(variants) if v not in variants[:i]]
    vault_start = cal[-rc["vault_days"]]
    rows = []
    for v in variants:
        eq = backtest.simulate(preds, cal, cfg, "ai", max_positions=v["max_positions"], picks_per_day=v["picks_per_day"],
                               account=dict(max_per_sector=v["max_per_sector"]))["equity"]
        s_, vt = eq[eq.index < vault_start], eq[eq.index >= vault_start]
        yr = pd.Series({y: g.iloc[-1] / (s_[s_.index.year < y].iloc[-1] if (s_.index.year < y).any() else s_.iloc[0]) - 1
                        for y, g in s_.groupby(s_.index.year)})
        rows.append(dict(v=v, yearly=yr, stats=backtest._stats(s_), vault=float(vt.iloc[-1] / vt.iloc[0] - 1)))
    inc_row = next(r for r in rows if r["v"] == inc)
    prev = con.execute("SELECT COALESCE(SUM(trials),0) FROM research_log WHERE strategy='_portfolio'").fetchone()[0]
    cum = int(prev + len(variants))
    t_needed = NormalDist().inv_cdf(1 - rc["alpha"] / max(cum, 1))
    best, t_best = None, -9.0
    for r in rows:
        d = (r["yearly"] - inc_row["yearly"]).dropna()
        r["t"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if r is not inc_row and len(d) >= 3 and d.std(ddof=1) > 0 else None
        # 年率が下がらず（t>0）、最大下落が小さいものを優先: 年率の改善の t 値で選ぶ
        if r["t"] is not None and r["t"] > t_best:
            best, t_best = r, r["t"]
    name = lambda v: (f"同時{v['max_positions']}銘柄・1日{v['picks_per_day']}銘柄まで"
                      + (f"・同じ業種{v['max_per_sector']}銘柄まで" if v.get("max_per_sector") else ""))
    res = dict(incumbent=name(inc), trials=len(variants), cum_trials=cum, t_needed=t_needed, adopted=False,
               table=[dict(name=name(r["v"]), cagr=r["stats"]["cagr"], max_dd=r["stats"]["max_dd"], vault=r["vault"],
                           pos_years=float((r["yearly"] > 0).mean()), t=r["t"]) for r in rows])
    if best is None or t_best < t_needed:
        res["reason"] = (f"最有力「{name(best['v'])}」も改善が偶然の範囲（t={t_best:.2f} < 必要{t_needed:.2f}）" if best else "候補なし")
    elif best["vault"] < inc_row["vault"]:
        res["reason"] = f"最有力「{name(best['v'])}」は金庫期間で現行に負け（{best['vault']:+.1%} vs {inc_row['vault']:+.1%}）"
    else:
        res.update(adopted=True, candidate=best["v"],
                   reason=f"採用「{name(best['v'])}」: 年率 {inc_row['stats']['cagr']:+.1%}→{best['stats']['cagr']:+.1%}、最大下落 "
                          f"{inc_row['stats']['max_dd']:.0%}→{best['stats']['max_dd']:.0%}、金庫でも {inc_row['vault']:+.1%}→{best['vault']:+.1%}")
    _as_proposal(cfg, res)
    log.info("  同時保有数・1日の新規数: %d通り（累計%d）→ %s", len(variants), cum, res["reason"])
    con.execute("INSERT INTO research_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        datetime.now().isoformat(timespec="seconds"), "_portfolio", len(variants), cum, json.dumps(inc),
        json.dumps(res.get("candidate")), inc_row["stats"]["cagr"], best["stats"]["cagr"] if best else None,
        t_best, t_needed, inc_row["vault"], best["vault"] if best else None, 0, 0, int(res["adopted"]), res["reason"]))
    con.commit()
    if res["adopted"]:
        from .pipeline import params_path
        p = params_path(cfg)
        saved = json.loads(p.read_text()) if p.exists() else {}
        saved["portfolio"] = res["candidate"]
        saved.setdefault("history", []).append(dict(at=datetime.now().isoformat(timespec="seconds"), adopted={"ポートフォリオ": res["candidate"]}))
        p.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
    return res


def _wf_row(cfg: dict, ds: pd.DataFrame, cal: pd.DatetimeIndex, params: dict | None = None, features: list[str] | None = None,
            specialists: list[str] | None = None) -> dict:
    """ウォークフォワードで過去ペーパートレードをして、金庫より前の年ごとの成績と金庫期間の成績を返す。
    乱数の種だけでも年ごとの成績が大きくぶれる（ラウンド9）ので、research.compare_seeds 個の種の平均で比べる。
    返す予測（preds）は最初の種のもの（続く過去ペーパートレードに使う）。"""
    from . import backtest
    vault_start = cal[-cfg["research"]["vault_days"]]
    base = params or learner.model_params(cfg)
    runs = []
    for k in range(int(cfg["research"].get("compare_seeds", 1))):
        p = dict(base, random_state=42 + k)
        pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, features=features, specialists=specialists)
        pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
        eq = backtest.simulate(pr, cal[cal >= pr["date"].min()], cfg, "ai")["equity"]
        s_, vt = eq[eq.index < vault_start], eq[eq.index >= vault_start]
        yr = pd.Series({y: g.iloc[-1] / (s_[s_.index.year < y].iloc[-1] if (s_.index.year < y).any() else s_.iloc[0]) - 1
                        for y, g in s_.groupby(s_.index.year)})
        runs.append(dict(preds=pr, yearly=yr, stats=backtest._stats(s_), vault=float(vt.iloc[-1] / vt.iloc[0] - 1)))
    stats = {k: float(np.mean([r["stats"][k] for r in runs])) for k in ("cagr", "max_dd", "total", "worst_year")}
    return dict(preds=runs[0]["preds"], yearly=pd.concat([r["yearly"] for r in runs], axis=1).mean(axis=1),
                stats=stats, vault=float(np.mean([r["vault"] for r in runs])), seeds=len(runs))


def _judge(con, cfg: dict, key: str, label: str, inc_row: dict, rows: list[dict], name) -> dict:
    """候補を現行と比べて採否を決める（年ごとの差の t 値・累計の試行回数で補正・金庫・最大下落の大きな悪化は不可）。"""
    rc = cfg["research"]
    prev = con.execute("SELECT COALESCE(SUM(trials),0) FROM research_log WHERE strategy=?", (key,)).fetchone()[0]
    cum = int(prev + len(rows))
    # AIのモデル同士の比較は、乱数の種を変えただけでも t が 2 前後になることがある（ジャーナル ラウンド9）ので、
    # 試行回数が少なくても合格ラインは min_t_model（既定2.5）を下回らないようにする
    t_needed = max(NormalDist().inv_cdf(1 - rc["alpha"] / max(cum, 1)), rc.get("min_t_model", 2.5))
    best, t_best = None, -9.0
    for r in rows:
        d = (r["yearly"] - inc_row["yearly"]).dropna()
        r["t"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) >= 3 and d.std(ddof=1) > 0 else None
        if r["t"] is not None and r["t"] > t_best:
            best, t_best = r, r["t"]
    res = dict(incumbent=name(inc_row), trials=len(rows), cum_trials=cum, t_needed=t_needed, adopted=False,
               table=[dict(name=name(r), cagr=r["stats"]["cagr"], max_dd=r["stats"]["max_dd"], vault=r["vault"], t=r.get("t"))
                      for r in [inc_row] + rows])
    # 合格した候補が複数あれば、最大下落の一番小さいものを選ぶ（資金100万円の実運用向け。
    # 年率の t 値だけで選ぶと、似た候補の間で実行ごとに入れ替わって不安定だった＝ラウンド9）
    ok = [r for r in rows if r["t"] is not None and r["t"] >= t_needed and r["vault"] >= inc_row["vault"]
          and r["stats"]["max_dd"] >= inc_row["stats"]["max_dd"] - 0.05]
    if ok:
        best = max(ok, key=lambda r: r["stats"]["max_dd"])
        t_best = best["t"]
    if best is None or t_best < t_needed:
        res["reason"] = (f"最有力「{name(best)}」も改善が偶然の範囲（t={t_best:.2f} < 必要{t_needed:.2f}）" if best else "候補なし")
    elif best["vault"] < inc_row["vault"]:
        res["reason"] = f"最有力「{name(best)}」は金庫期間で現行に負け（{best['vault']:+.1%} vs {inc_row['vault']:+.1%}）"
    elif best["stats"]["max_dd"] < inc_row["stats"]["max_dd"] - 0.05:
        res["reason"] = f"最有力「{name(best)}」は最大下落が大きく悪化（{inc_row['stats']['max_dd']:.0%}→{best['stats']['max_dd']:.0%}）"
    else:
        res.update(adopted=True, winner=best,
                   reason=f"採用「{name(best)}」: 年率 {inc_row['stats']['cagr']:+.1%}→{best['stats']['cagr']:+.1%}、最大下落 "
                          f"{inc_row['stats']['max_dd']:.0%}→{best['stats']['max_dd']:.0%}、金庫でも {inc_row['vault']:+.1%}→{best['vault']:+.1%}")
    log.info("  %s: %d通り（累計%d）→ %s", label, len(rows), cum, res["reason"])
    con.execute("INSERT INTO research_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        datetime.now().isoformat(timespec="seconds"), key, len(rows), cum, name(inc_row), name(best) if best else None,
        inc_row["stats"]["cagr"], best["stats"]["cagr"] if best else None, t_best, t_needed, inc_row["vault"],
        best["vault"] if best else None, 0, 0, int(res["adopted"]), res["reason"]))
    con.commit()
    return res


def _save_param(cfg: dict, key: str, value, label: str) -> None:
    from .pipeline import params_path
    p = params_path(cfg)
    saved = json.loads(p.read_text()) if p.exists() else {}
    saved[key] = value
    saved.setdefault("history", []).append(dict(at=datetime.now().isoformat(timespec="seconds"), adopted={label: value}))
    p.write_text(json.dumps(saved, ensure_ascii=False, indent=1))

def _as_proposal(cfg: dict, res: dict) -> dict:
    """口座の形（買い控え・同時保有数・弱い相場の合意）は、合格しても本番を変えずに「提案」にする（ジャーナル §110）。
    持つ数や投資量はユーザーのリスクの選択で、研究の採用ではない（docs/RESEARCH_RULES.md の 2）。
    比べるのは種1つの予測の口座なので、反映するかはユーザーが決める。research.auto_apply_account_rules: true で前の動き。"""
    if not res.get("adopted") or cfg["research"].get("auto_apply_account_rules", False):
        return res
    res.update(adopted=False, proposed=True,
               reason="提案（本番は変えていない。反映はユーザーのOKの後）" + res["reason"].removeprefix("採用"))
    return res



def _to_shadow(cfg: dict, res: dict, kind: str, value, label: str) -> None:
    """研究ループで合格したAIの変更を、本番ではなく影に登録する（判定日に基準を満たせば本番へ昇格。shadow.py）。
    本番の設定は変わらないので、この後の再学習・過去ペーパートレードは現行のまま。"""
    from . import shadow
    v = shadow.register_from_research(cfg, kind, value, label, res["reason"])
    res.update(adopted=False, shadowed=True, shadow=v,
               reason=f"影で試験運用へ（判定 {v['judge']}）: " + res["reason"].replace("採用", "合格", 1))


def model_search(con, cfg: dict, ds: pd.DataFrame, cal: pd.DatetimeIndex) -> dict:
    """AIのモデル設定（正則化の強さ）を、過去ペーパートレード全体の年ごとの成績で比べる（安全装置は同じ）。
    ラウンド9の裏取りで、正則化の弱い設定の方が良く見えたが、何通りか見て一番を選ぶのは選択バイアスなので、
    ここで多重検定の補正と金庫をかけて判定する。勝った設定の予測を返すので、続く研究と過去ペーパートレードにそのまま使える。"""
    inc = learner.model_params(cfg)
    name = lambda r: f"葉{r['p']['max_leaf_nodes']}・最小{r['p']['min_samples_leaf']}件・学習率{r['p']['learning_rate']}"
    inc_row = dict(_wf_row(cfg, ds, cal, params=inc), p=inc)
    from . import shadow
    rows = [dict(_wf_row(cfg, ds, cal, params=p), p=p) for p in learner.CANDIDATES if p != inc and p not in shadow.in_shadow(cfg, "model_params")]
    for r in [inc_row] + rows:
        log.info("  モデル設定 %s: 年率 %+.1f%%・最大下落 %.1f%%・金庫 %+.1f%%", name(r), r["stats"]["cagr"] * 100,
                 r["stats"]["max_dd"] * 100, r["vault"] * 100)
    res = _judge(con, cfg, "_model", "AIのモデル設定", inc_row, rows, name)
    winner = inc_row
    if res["adopted"]:  # いきなり本番に入れず、影で前向きに走らせてから昇格する（shadow.py）
        w = res.pop("winner")
        res["candidate"] = w["p"]
        _to_shadow(cfg, res, "model_params", w["p"], f"AIのモデル設定（{name(w)}）")
    res["_preds"], res["_row"] = winner["preds"], winner
    return res


def feature_search(con, cfg: dict, ds: pd.DataFrame, cal: pd.DatetimeIndex, inc_row: dict) -> dict:
    """候補の特徴量のグループをAIに足すかを、同じ安全装置で判定する。inc_row は現行（model_search の勝者）の結果。"""
    from .edinet import FIN_FEATURES
    from .indicators import CANDIDATE_FEATURES
    # 自前の利益の予想（forecast.FC_FEATURES）は、AIに足すと4つの種すべてで悪化したので候補にしない（ジャーナル 47）
    groups = {"値動き・出来高の追加特徴量": CANDIDATE_FEATURES, "財務（EDINET: PBR・PER・ROEなど）": FIN_FEATURES}
    have = set(cfg["learning"].get("extra_features") or [])
    from . import shadow
    shadowed = [set(x) for x in shadow.in_shadow(cfg, "extra_features")]
    groups = {k: v for k, v in groups.items() if not set(v) <= have and not any(set(v) <= x for x in shadowed)}
    # データがまだ揃っていない候補は試さない（試行回数だけ増えて合格ラインが上がるため）。直近8年のシグナルの3割以上に値があること
    recent = ds[ds["date"] >= ds["date"].max() - pd.Timedelta(days=365 * 8)]
    groups = {k: v for k, v in groups.items() if all(f in recent and recent[f].notna().mean() >= 0.3 for f in v)}
    if not groups:
        return dict(adopted=False, reason="候補なし（すべて採用済み）", trials=0, cum_trials=0, _preds=inc_row["preds"], _row=inc_row)
    base = learner.model_features(cfg)
    rows = [dict(_wf_row(cfg, ds, cal, features=base + [f for f in v if f not in base]), g=k, add=v) for k, v in groups.items()]
    name = lambda r: ("現行の特徴量" if "g" not in r else f"＋{r['g']}（{len(r['add'])}個）")
    for r in rows:
        log.info("  特徴量 %s: 年率 %+.1f%%・最大下落 %.1f%%・金庫 %+.1f%%", name(r), r["stats"]["cagr"] * 100,
                 r["stats"]["max_dd"] * 100, r["vault"] * 100)
    res = _judge(con, cfg, "_features", "AIの特徴量", inc_row, rows, name)
    preds, row = inc_row["preds"], inc_row
    if res["adopted"]:  # 本番ではなく影へ
        w = res.pop("winner")
        res["candidate"] = sorted(have | set(w["add"]))
        _to_shadow(cfg, res, "extra_features", res["candidate"], f"AIの特徴量（{name(w)}）")
    res["_preds"], res["_row"] = preds, row
    return res


def specialist_search(con, cfg: dict, ds: pd.DataFrame, cal: pd.DatetimeIndex, inc_row: dict) -> dict:
    """専門モデル（その戦略のシグナルだけで学ぶモデル）を加えるかを、同じ安全装置で判定する（ジャーナル 50）。
    手元の検証（2016〜2026年・4つの種）では決算好反応の専門モデルで年率・最大下落・最悪の年がすべて改善したが、
    決めるのに使っていない 2008〜2015年 では差が無かった（当時は学習データが少ない）ので、ここで判定させる。"""
    from .strategies import STRATEGY_NAMES
    have = learner.specialists(cfg)
    from . import shadow
    shadowed = {k for x in shadow.in_shadow(cfg, "specialists") for k in x}
    cands = [k for k in learner.SPECIALIST_CANDIDATES if k not in have and k not in shadowed]
    if not cands:
        return dict(adopted=False, reason="候補なし（すべて採用済み）", trials=0, cum_trials=0, _preds=inc_row["preds"])
    rows = [dict(_wf_row(cfg, ds, cal, specialists=have + [k]), k=k) for k in cands]
    name = lambda r: "現行" if "k" not in r else f"＋専門モデル（{STRATEGY_NAMES.get(r['k'], r['k'])}）"
    for r in rows:
        log.info("  %s: 年率 %+.1f%%・最大下落 %.1f%%・金庫 %+.1f%%", name(r), r["stats"]["cagr"] * 100, r["stats"]["max_dd"] * 100, r["vault"] * 100)
    res = _judge(con, cfg, "_specialists", "専門モデル", inc_row, rows, name)
    preds = inc_row["preds"]
    if res["adopted"]:  # 本番ではなく影へ
        w = res.pop("winner")
        res["candidate"] = have + [w["k"]]
        _to_shadow(cfg, res, "specialists", res["candidate"], name(w))
    res["_preds"] = preds
    return res


def weak_consensus_search(con, cfg: dict, preds: pd.DataFrame, cal: pd.DatetimeIndex) -> dict:
    """「弱い相場のときだけ合意モード」のしきい値（0=使わない）を毎週確かめ直す。
    下落を抑えるリスク管理として採用したもの（ジャーナル ラウンド9）なので、別の値（やめる、を含む）が
    年率で偶然の範囲を超えて良く、金庫でも負けず、最大下落も大きく悪化しない場合だけ切り替える（自分で直る仕組み）。"""
    from . import backtest
    if "agreement" not in preds:
        return dict(adopted=False, reason="予測に合意の値がない", trials=0, cum_trials=0)
    rc, pc = cfg["research"], cfg["paper_trading"]
    inc = float(pc.get("weak_consensus") or 0)
    vault_start = cal[-rc["vault_days"]]
    rows = []
    for v in sorted({0.0, 0.85, 0.9, 0.93, inc}):
        eq = backtest.simulate(preds, cal, cfg, "ai", account=dict(weak_consensus=v))["equity"]
        s_, vt = eq[eq.index < vault_start], eq[eq.index >= vault_start]
        yr = pd.Series({y: g.iloc[-1] / (s_[s_.index.year < y].iloc[-1] if (s_.index.year < y).any() else s_.iloc[0]) - 1
                        for y, g in s_.groupby(s_.index.year)})
        rows.append(dict(v=v, yearly=yr, stats=backtest._stats(s_), vault=float(vt.iloc[-1] / vt.iloc[0] - 1)))
    inc_row = next(r for r in rows if r["v"] == inc)
    others = [r for r in rows if r is not inc_row]
    name = lambda r: "使わない" if r["v"] == 0 else f"弱い相場では3つのモデルがそろって上位{1 - r['v']:.0%}"
    prev = con.execute("SELECT COALESCE(SUM(trials),0) FROM research_log WHERE strategy='_weak_consensus'").fetchone()[0]
    cum = int(prev + len(others))
    t_needed = NormalDist().inv_cdf(1 - rc["alpha"] / max(cum, 1))
    best, t_best = None, -9.0
    for r in others:
        d = (r["yearly"] - inc_row["yearly"]).dropna()
        r["t"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) >= 3 and d.std(ddof=1) > 0 else None
        if r["t"] is not None and r["t"] > t_best:
            best, t_best = r, r["t"]
    res = dict(incumbent=name(inc_row), trials=len(others), cum_trials=cum, t_needed=t_needed, adopted=False,
               table=[dict(name=name(r), cagr=r["stats"]["cagr"], max_dd=r["stats"]["max_dd"], vault=r["vault"], t=r.get("t")) for r in rows])
    if best is None or t_best < t_needed:
        res["reason"] = f"最有力「{name(best)}」も改善が偶然の範囲（t={t_best:.2f} < 必要{t_needed:.2f}）" if best else "候補なし"
    elif best["vault"] < inc_row["vault"]:
        res["reason"] = f"最有力「{name(best)}」は金庫期間で現行に負け"
    elif best["stats"]["max_dd"] < inc_row["stats"]["max_dd"] - 0.05:
        res["reason"] = f"最有力「{name(best)}」は最大下落が大きく悪化（{inc_row['stats']['max_dd']:.0%}→{best['stats']['max_dd']:.0%}）"
    else:
        res.update(adopted=True, candidate=best["v"],
                   reason=f"採用「{name(best)}」: 年率 {inc_row['stats']['cagr']:+.1%}→{best['stats']['cagr']:+.1%}、最大下落 "
                          f"{inc_row['stats']['max_dd']:.0%}→{best['stats']['max_dd']:.0%}")
    _as_proposal(cfg, res)
    if res["adopted"]:
        _save_param(cfg, "weak_consensus", best["v"], "弱い相場の合意モード")
    log.info("  弱い相場の合意モード: %d通り（累計%d）→ %s", len(others), cum, res["reason"])
    con.execute("INSERT INTO research_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        datetime.now().isoformat(timespec="seconds"), "_weak_consensus", len(others), cum, name(inc_row),
        name(best) if best else None, inc_row["stats"]["cagr"], best["stats"]["cagr"] if best else None, t_best, t_needed,
        inc_row["vault"], best["vault"] if best else None, 0, 0, int(res["adopted"]), res["reason"]))
    con.commit()
    return res
