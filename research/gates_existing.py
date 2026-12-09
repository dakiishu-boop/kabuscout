"""フェーズ3: 既存の13本のルールと本番の AI を、パラメータを変えずに検証ゲート（research/gates.py）に通す。

実行: python -m kabuscout gates（GitHub Actions の research.yml、command=gates）。株価・シグナル表は Actions のキャッシュにある。
書くもの: data/verdicts/<id>.json（1戦略1ファイル）、data/gates.json（まとめ）、試行台帳 data/trials.jsonl、ログに表。
本番の設定・パラメータ・DB は変えない（読むだけ）。

- ルール: 本番のパラメータ（strategy_params.json）と、戦略ごとに採用済みの売買ルール（無ければ共通ルール）で、
  シグナル1つを1取引とみなす（資金の制約なし。同じ銘柄のシグナルが続けば重なって数える。重ならない数も extra に書く）
- 本番の AI: 本番と同じ口座の過去ペーパートレード（walk_forward → simulate、種42）の毎日の資産で判定する
- G1 の打ち切りテスト: 銘柄を150に絞り、2016年〜の指標とシグナルを「ある日までの株価だけ」で作り直して、全期間で作ったものと比べる
- V（日次 Sharpe の分散）: 台帳の行がまだ少ないとき（研究ループが台帳つきで回る前）は、各ルールの探索範囲から
  研究ループと同じ方法で200通りずつ条件を引いて計算し、その行も台帳に書いて N に数える（source=gates:v_sample）
- 生存バイアスの確認: 2005・2010・2015年の最初の営業日に株価のある銘柄数と、今の銘柄一覧に無い銘柄の数
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gates  # noqa: E402
from kabuscout import backtest, learner, ledger, pool  # noqa: E402
from kabuscout import research as rs  # noqa: E402
from kabuscout.data import PriceStore  # noqa: E402
from kabuscout.db import connect  # noqa: E402
from kabuscout.strategies import STRATEGIES, apply_flags, load_params, plan_for  # noqa: E402

log = logging.getLogger(__name__)
YEARS = (2005, 2010, 2015)
V_MIN_ROWS = 500
V_SAMPLES = 200
TRUNC_CODES = 150
TRUNC_FROM = "2016-01-01"
CHUNK = 40_000


# ---------------------------------------------------------------- 生存バイアス
def universe_counts(close: pd.DataFrame, universe: set, proxy: str) -> dict:
    c = close.drop(columns=[proxy], errors="ignore")
    out = {}
    for y in YEARS:
        days = c.index[c.index >= pd.Timestamp(f"{y}-01-01")]
        if len(days):
            out[str(y)] = dict(date=str(days[0].date()), codes_with_price=int(c.loc[days[0]].notna().sum()))
    out["latest"] = dict(date=str(c.index[-1].date()), codes_with_price=int(c.iloc[-1].notna().sum()))
    cols = set(c.columns)
    out.update(codes_in_store=len(cols), universe_now=len(universe), store_not_in_universe=len(cols - universe),
               note="シグナル表は今の銘柄一覧にある銘柄だけを使う（pool.build_window の in_uni）。上場廃止の銘柄は Yahoo から取れない")
    return out


# ---------------------------------------------------------------- 取引と毎日の終値
class Prices:
    def __init__(self, store, codes):
        px = store.load(codes=codes)
        c = px["close"].ffill(limit=5)
        self.cal = c.index
        self.fac = store.split_factor(c.index, c.columns).to_numpy() if hasattr(store, "split_factor") else None
        o, h, l = (px[k].fillna(c) for k in ("open", "high", "low"))
        self.arrs = [x.to_numpy("float32") for x in (o, h, l, c)]
        self.tix = {d: i for i, d in enumerate(c.index)}
        self.cix = {k: i for i, k in enumerate(c.columns)}


def outcomes(rows: pd.DataFrame, P: Prices, plan: dict, stop: str):
    """rows（シグナル行）を plan で売買した結果。返す: 取引の表（結果の確定したものだけ）と、約定日から hz 日分の終値。"""
    hz = int(plan["horizon_days"])
    keep = (rows["date"].map(P.tix).notna() & rows["code"].map(P.cix).notna()).to_numpy()
    pos = np.flatnonzero(keep)  # 入力の何行目か（row 列に入れる）
    rows = rows[keep]
    ti_all = rows["date"].map(P.tix).to_numpy(np.int64)
    ci_all = rows["code"].map(P.cix).to_numpy(np.int64)
    atr_all = rows["atr"].to_numpy("float64")
    parts, closes = [], []
    for a in range(0, len(rows), CHUNK):
        ti, ci, atr = ti_all[a:a + CHUNK], ci_all[a:a + CHUNK], atr_all[a:a + CHUNK]
        p = learner.forward_paths(*P.arrs, ti, ci, hz, fac=P.fac)
        r = learner.outcomes(p, atr, plan["tp_atr"], plan["sl_atr"], hz, stop=stop)
        ok = r["complete"] & (ti + 1 < len(P.cal))
        parts.append(pd.DataFrame(dict(row=pos[a:a + len(ti)][ok], ti=ti[ok], code=rows["code"].to_numpy()[a:a + CHUNK][ok],
                                       entry=r["entry"][ok], exit_days=r["exit_days"][ok], ret=r["ret"][ok])))
        closes.append(p["c"][:, ok])
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["row", "ti", "code", "entry", "exit_days", "ret"])
    t["signal_date"] = P.cal[t["ti"].to_numpy(np.int64)]
    t["entry_date"] = P.cal[t["ti"].to_numpy(np.int64) + 1]
    return t, (np.concatenate(closes, axis=1) if closes else np.zeros((hz, 0), "float32"))


def non_overlapping(t: pd.DataFrame) -> int:
    """同じ銘柄の保有が重ならないように数えた取引数（参考）。"""
    n = 0
    for _, g in t.sort_values(["code", "ti"]).groupby("code"):
        busy = -1
        for ti, x in zip(g["ti"].to_numpy(), g["exit_days"].to_numpy()):
            if ti + 1 > busy:
                n += 1
                busy = ti + int(x)
    return n


# ---------------------------------------------------------------- G1 打ち切りテスト
def truncation(store, cfg, uni: pd.DataFrame, params: dict, cal: pd.DatetimeIndex, seed: int = 0, cuts: int = 5) -> dict:
    """ある日 c までの株価だけで作ったシグナル（本番の pool.build_window → strategies.apply_flags）が、
    全期間で作ったシグナルの c までと一致するか。戦略ごとに一致・不一致を返す。"""
    rng = np.random.default_rng(seed)
    u = uni.sort_values("code")
    u = u.iloc[np.sort(rng.choice(len(u), size=min(TRUNC_CODES, len(u)), replace=False))]
    start = (pd.Timestamp(TRUNC_FROM) - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d")
    lo = max(pd.Timestamp("2019-01-01"), pd.Timestamp(TRUNC_FROM) + pd.Timedelta(days=365))
    days = cal[(cal >= lo) & (cal <= cal[-30])]
    picks = sorted(rng.choice(days, size=cuts, replace=False))

    def flags(end):
        _, df = pool.build_window(store, cfg, u, start, end, keep_from=TRUNC_FROM)
        f = apply_flags(df, params) if len(df) else df
        return {s.key: set(zip(f.loc[f[f"s_{s.key}"] == 1, "date"], f.loc[f[f"s_{s.key}"] == 1, "code"])) if len(f) else set()
                for s in STRATEGIES}

    full = flags(None)
    res = {s.key: dict(ok=True, cuts=[str(pd.Timestamp(c).date()) for c in picks], mismatches=[], signals=0) for s in STRATEGIES}
    for c in picks:
        c = pd.Timestamp(c)
        part = flags(c.strftime("%Y-%m-%d"))
        for s in STRATEGIES:
            a = {x for x in full[s.key] if x[0] <= c}
            b = {x for x in part[s.key] if x[0] <= c}
            res[s.key]["signals"] += len(a)
            if a != b:
                diff = sorted(a ^ b)
                res[s.key]["ok"] = False
                res[s.key]["mismatches"].append(dict(cut=str(c.date()), cells=len(diff), first_diff=str(pd.Timestamp(diff[0][0]).date())))
    for k, v in res.items():
        v["codes"] = int(len(u))
        v["from"] = TRUNC_FROM
        if v["signals"] == 0:  # 1件も無ければ確かめられていない
            v["ok"] = False
            v["note"] = "打ち切りテストの範囲にこのルールのシグナルが無く、確かめられない"
    return res


# ---------------------------------------------------------------- V の材料
def v_sample(cfg, pl: pd.DataFrame, P: Prices, seed: int = 0) -> list[dict]:
    rc, lab = cfg["research"], cfg["labeling"]
    rng = np.random.default_rng(seed)
    rows = []
    rec = ledger.Recorder(cfg, P.cal, rc["cost"])
    for s in STRATEGIES:
        sub = pl[s.detect(pl, s.loose()).fillna(False).to_numpy()].reset_index(drop=True)
        plan = plan_for([s.key], lab)
        t, closes = outcomes(sub, P, plan, lab.get("stop_mode", "intraday"))
        sub = sub.iloc[t["row"].to_numpy()].reset_index(drop=True)
        for _ in range(V_SAMPLES):
            p = rs._sample(s.space, rng)
            m = s.detect(sub, p).fillna(False).to_numpy()
            steps = ledger.trade_steps(t["entry"].to_numpy()[m], closes[:, m], t["exit_days"].to_numpy()[m], t["ret"].to_numpy()[m], rc["cost"])
            rec.add(s.key, p, t["signal_date"].to_numpy()[m], steps, source="gates:v_sample")
        log.info("  V の材料: %s %d通り", s.name, V_SAMPLES)
    rows = rec.rows
    rec.flush()
    return rows


# ---------------------------------------------------------------- 本体
SNAPSHOT = Path(__file__).resolve().parent / "ledger_snapshots" / "trials_393c2c5.jsonl"
RERUN_IDS = Path(__file__).resolve().parent / "ledger_snapshots" / "gates_20261207_ids.json"


def _restore_ledger(cfg) -> int:
    """やり直しの実行で、台帳がこのキャッシュに無ければ、2026-12-07 のゲート実行の後の台帳（バックアップの写し）を置く。
    既にある台帳は上書きしない。"""
    p = ledger.path(cfg)
    if p.exists() and p.stat().st_size > 0:
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(SNAPSHOT.read_bytes())
    return len(ledger.read(cfg))


def main(cfg: dict, rerun: bool = False) -> dict:
    """rerun=True: バグ修正の後のやり直し（kind="bugfix_rerun"、元の試行 id つき、N に数えない）。シグナル表を作り直す。"""
    t0 = datetime.now(timezone.utc)
    con = connect(cfg["data"]["db_path"])
    store = PriceStore(cfg["data"]["price_dir"])
    from kabuscout.pipeline import dataset, params_path
    ids = json.loads(RERUN_IDS.read_text())["ids"] if rerun else {}
    if rerun:
        log.info("やり直し: 台帳を写しから置いた行数 %d", _restore_ledger(cfg))
        pl = pool.build_full(store, cfg, pd.read_sql("SELECT * FROM universe", con))  # 特徴量の作り方が変わったので作り直す
    else:
        pl = pool.load(cfg)
    if pl is None:
        raise SystemExit("シグナル表がありません（先に daily / research を実行）")
    uni = pd.read_sql("SELECT code, sector33 FROM universe", con)
    proxy = cfg["universe"]["market_proxy"]
    close_all = store.load(fields=["close"])["close"]
    counts = universe_counts(close_all, set(uni["code"]), proxy)
    log.info("銘柄数: %s", json.dumps(counts, ensure_ascii=False))
    del close_all

    from kabuscout.snapshot import check_and_record
    check_and_record(cfg, dataset(cfg, pl), "gates")  # データの指紋。以後の台帳の行に data として書く（夜間 フェーズ3。メモリを抱えないよう表は捨てる）
    params = load_params(params_path(cfg))
    lab, rc = cfg["labeling"], cfg["research"]
    stop = lab.get("stop_mode", "intraday")
    done = pl[pl["complete"]].reset_index(drop=True)
    flagged = apply_flags(done, params).reset_index(drop=True)
    P = Prices(store, sorted(done["code"].unique()))
    log.info("ゲート: シグナル表 %d行（%s〜%s）、本番の条件に当たる行 %d", len(done), done["date"].min().date(), done["date"].max().date(), len(flagged))

    # V の材料
    have_v = ledger.sharpe_variance(ledger.read(cfg))[1]
    if rerun and have_v < V_MIN_ROWS:
        raise SystemExit("やり直しなのに台帳に V の材料がありません")
    vs = v_sample(cfg, done, P) if have_v < V_MIN_ROWS else []
    log.info("V の材料: 台帳に元から %d行、今回の抽出 %d行", have_v, len(vs))

    # G1 打ち切りテスト
    trunc = truncation(store, cfg, uni, params, P.cal)
    log.info("打ち切りテスト: %s", {k: v["ok"] for k, v in trunc.items()})

    out_dir = cfg["data"]["db_path"].parent / "verdicts"
    results = []
    for s in STRATEGIES:
        plan = plan_for([s.key], lab)
        t, closes = outcomes(flagged[flagged[f"s_{s.key}"] == 1].reset_index(drop=True), P, plan, stop)
        c = gates.Candidate(s.key, dict(params=params[s.key], plan={k: plan[k] for k in ("tp_atr", "sl_atr", "horizon_days")}),
                            t, closes, P.cal, lookahead=trunc[s.key], note=s.name,
                            extra=dict(non_overlapping_trades=non_overlapping(t), plan_source=plan.get("source") or "共通"))
        r = gates.run(c, cfg, out_dir=out_dir, con=con, **_kind(rerun, ids, s.key))
        results.append(r)
        log.info("  %s: %s（最初に落ちたゲート %s）", s.name, r["verdict"], r["failed_gate"])

    # 本番の AI（本番と同じ口座、種42）
    ds = dataset(cfg, pl)
    preds = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"])
    preds = backtest.with_sectors(backtest.with_stops(preds[preds["complete"]], cfg), cfg)
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= preds["date"].min()]
    sim = backtest.simulate(preds, cal, cfg, "ai")
    eq = sim["equity"]
    daily = eq.pct_change().fillna(0.0)
    tr = sim["trades"]
    t_ai = pd.DataFrame(dict(ret=tr["net"].to_numpy("float64") + rc["cost"]))  # ret はコスト前（G3 で 0.4% を引く）
    look_all = dict(ok=all(v["ok"] for v in trunc.values()), by_strategy={k: v["ok"] for k, v in trunc.items()},
                    note="AI は13本のルールのシグナルから選ぶので、ルールすべての打ち切りテストの結果を使う。学習はその年より前だけ（walk_forward）")
    c = gates.Candidate("production_ai", dict(model=learner.model_params(cfg), seed=42), t_ai, np.zeros((1, len(t_ai))), cal,
                        lookahead=look_all, note="本番のAI（口座の毎日の資産。種42）", daily=daily, entry_next_day=True,
                        extra=dict(series="account", warning="V は資金の制約なしの簡易版の試行から計算しているので、口座の系列とは作り方が違う"))
    r = gates.run(c, cfg, out_dir=out_dir, con=con, **_kind(rerun, ids, "production_ai"))
    results.append(r)
    log.info("  本番のAI: %s（最初に落ちたゲート %s）", r["verdict"], r["failed_gate"])

    rows = [dict(name=r["strategy_name"], label=r["note"], n_trades=r["n_trades"],
                 non_overlapping=r["extra"].get("non_overlapping_trades"), sharpe_annual=r["sharpe_annual"], t=r["t_stat"],
                 dsr=r["gates"]["G7"]["value"], gates={k: r["gates"][k]["result"] for k in gates.ORDER},
                 first_failed=r["failed_gate"], verdict=r["verdict"], id=r["id"]) for r in results]
    summary = dict(rerun=rerun, created=t0.isoformat(timespec="seconds"), git_commit=ledger.git_commit(), N=results[-1]["N_detail"],
                   V=results[-1]["gates"]["G7"].get("V"), v_sample_rows=len(vs), counts=counts, truncation=trunc,
                   data_range=[str(done["date"].min().date()), str(done["date"].max().date())], rows=rows)
    (cfg["data"]["db_path"].parent / "gates.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=gates._jsonable))
    print("===GATES-SUMMARY-BEGIN===")
    print(json.dumps(summary, ensure_ascii=False, default=gates._jsonable))
    print("===GATES-SUMMARY-END===")
    print(table(rows))
    from kabuscout import site  # 他のコマンドと同じく Webページを作り直す（中身は変えない。公開の手順が失敗しないように）
    site.build(con, cfg)
    return summary


def _kind(rerun: bool, ids: dict, name: str) -> dict:
    return dict(kind="bugfix_rerun", original_id=ids.get(name)) if rerun else dict(kind="trial")


def _f(x, fmt):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, fmt)


def table(rows: list[dict]) -> str:
    head = "| 戦略 | トレード数（重ならない数） | 年率Sharpe | t | DSR | " + " | ".join(gates.ORDER) + " | 最初に落ちたゲート |"
    lines = [head, "|" + "---|" * (6 + len(gates.ORDER))]
    for r in rows:
        lines.append(f"| {r['label']} | {r['n_trades']}（{r['non_overlapping'] if r['non_overlapping'] is not None else '—'}） | "
                     f"{_f(r['sharpe_annual'], '.2f')} | {_f(r['t'], '.2f')} | {_f(r['dsr'], '.3f')} | "
                     + " | ".join("○" if r["gates"][k] == "PASS" else "×" for k in gates.ORDER)
                     + f" | {r['first_failed'] or '（全部合格）'} |")
    return "\n".join(lines)
