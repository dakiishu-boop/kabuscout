"""前の晩の注文だけでペーパーの売買を再現できるか（research/manual_orders/PLAN.md、ジャーナル §153）。研究用・読むだけ。

形（AI の点数・候補・株数の決め方は同じ。売りの結果だけを計算し直す）:
  P  : 過去ペーパートレード（backtest.simulate）と同じ。利確・損切は約定した寄付 ± ATR、期限は H 日目の引け。
  M1 : 利確・損切は「シグナルの日の終値 ± ATR」で前の晩に固定し、買った日から有効。期限は H 日目の翌営業日の寄付。
  M2 : 利確・損切は実際の寄付 ± ATR。買った日の夜に置き、翌営業日から有効。期限は M1 と同じ。
  M1R・M2R（続き、PLAN.md の追記3）: M1・M2 で、値段が翌日の制限値幅の外の注文は置けないものとする。損切を置けない日は利確だけ。
       次に置ける晩に同じ値段で置き直す。終値がもう損切以下なら、翌朝の寄付で売る。

  python research/manual_orders.py groups FIRST LAST GROUPS_JSON BASELINE_JSONL PREP_DIR MEMS_DIR OUT   # 組の口座（P の一致も確かめる）
  python research/manual_orders.py smoke  FIRST LAST GROUPS_JSON BASELINE_JSONL PREP_DIR MEMS_DIR OUT   # 同じ計算。P の確認だけ出し、M の成績は出さない
  python research/manual_orders.py cut PRICE_DIR LAST_DAY                                               # 株価の写しを LAST_DAY までに切る
  python research/manual_orders.py report ALL_DIR OUT PRIOR_JSONL                                       # 100組をまとめて読む（PRIOR＝§153 の組ごとの結果）

groups・smoke はワークフローで 9f6709f＋fix127.patch の research/ に写して動かす（ensemble_lab.py・robust_p5.py を使う）。
本番のファイル・台帳・キャッシュには書かない。
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "research")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("manual_orders")

FORMS = ("P", "M1", "M2", "M1R", "M2R")
BASE = {"M1": "M1", "M2": "M2", "M1R": "M1", "M2R": "M2"}  # 利確・損切の値段と、効き始める日の決め方
START = "2019-01-01"      # 主な口座を始める年（この日以降の最初の営業日から）
MAIN_COST = 0.002
REF_COSTS = (0.0, 0.005)
VALID_DAYS = 15           # 注文の有効期限（営業日）
PASS_DIFF = -0.01         # 税引き後の年率の差の平均がこれ以上
PASS_DD = 0.389           # 最大下落の100組の最悪がこれ以内
N_BOOT = 10_000
BOOT_SEED = 153
TAX = 0.20315
MAX_SPLIT = 100           # これより極端な比（上場廃止に伴う株式併合など）は使わない。Yahoo が過去の株価をこの比で調整していないので、元に戻す必要がない
OPEN_END = 10 ** 6        # データの終わりまでに売りが決まらない取引（時価のまま持ち続ける）
P_KEYS = ("cagr", "max_dd", "sharpe_annual", "t_stat", "last30_sharpe_annual")
# 東証の制限値幅（基準値段がこの値「未満」なら、この幅）。https://www.jpx.co.jp/equities/trading/domestic/06.html
LIMITS = ((100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700),
          (7000, 1000), (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000), (70000, 10000),
          (100000, 15000), (150000, 30000), (200000, 40000), (300000, 50000), (500000, 70000), (700000, 100000),
          (1000000, 150000), (1500000, 300000))


# ---------------------------------------------------------------- 1取引の結果
def exits(p: dict, close0, atr, k_tp: float, k_sl: float, H: int, form: str, beyond, block_take: bool = True) -> dict:
    """M1・M2 の売りの結果。p は learner.forward_paths を H+1 日分で作ったもの、close0 はシグナルの日の終値、
    beyond は「約定日を1日目として H+1 日目がデータの終わりより後」の印。
    P と同じきまり: 同じ日に両方に触れたら損切、2日目以降に窓を開けて超えたら寄付、損切は1ティック不利。
    M1R・M2R は、前の晩の終値から見て翌日の制限値幅の外になる注文を、その日は無いものとする（block_take=False なら損切だけ。確かめ用）。
    返す exit_days は約定日を1とする日数。売りがデータの中で決まらなければ OPEN_END。"""
    from kabuscout.risk import tick_size
    entry = np.asarray(p["entry"], dtype="float64")
    close0, atr = np.asarray(close0, dtype="float64"), np.asarray(atr, dtype="float64")
    n = len(entry)
    real, form = form.endswith("R"), BASE[form]
    base = {"M1": close0, "M2": entry}[form]
    first = {"M1": 1, "M2": 2}[form]
    tp, sl = base + k_tp * atr, base - k_sl * atr
    fac = np.nan_to_num(np.asarray(p.get("fac", np.ones(n)), dtype="float64"), nan=1.0)
    slip = tick_size(np.nan_to_num(entry, nan=1000.0) * fac) / fac
    done, px, day, why = np.zeros(n, bool), np.full(n, np.nan), np.full(n, OPEN_END, dtype="int64"), np.full(n, "", dtype="U7")
    last = entry.copy()  # 最後にあった終値
    touched = np.zeros(n, bool)  # M1R・M2R: 損切を置けなかった日に、損切の値段に触れた
    out_nights = np.zeros(n, "int64")  # 損切の値段が翌日の制限値幅の下限より下で、逆指値を置けない・失効する晩の数（参考）

    def close(mask, price, k, name):
        nonlocal done
        m = mask & ~done
        px[m], day[m], why[m] = np.broadcast_to(price, n)[m], k, name
        done = done | m

    for k in range(1, H + 1):
        o, h, l, c = (np.asarray(p[f][k - 1], dtype="float64") for f in ("o", "h", "l", "c"))
        have = np.isfinite(c)
        close(~have & ~np.asarray(beyond) & (k > 1), last, k, "gone")  # 値段の途切れ（6営業日目）: 最後の終値で現金に（§118 と同じ考え）
        if k >= first:
            prev = close0 if k == 1 else last
            w = limit_width(prev * fac) / fac
            no_sl = sl < prev - w
            out_nights += ~done & no_sl
            if real:
                if k > 1:  # 前の晩の終値がもう損切以下 → 寄付の成行で売る
                    close(have & (prev <= sl), o, k, "under")
                touched |= ~done & have & no_sl & (l <= sl)
                can_sl, can_tp = ~no_sl, ~((tp > prev + w) & block_take)
            else:
                can_sl = can_tp = np.ones(n, bool)
            if k == 1:  # M1 だけ: 寄付の時点でもう利確・損切の外
                close(have & can_sl & (entry <= sl), entry - slip, k, "stop")
                close(have & can_tp & (entry >= tp), entry, k, "take")
            close(have & can_sl & (l <= sl), (np.minimum(o, sl) if k > 1 else sl) - slip, k, "stop")
            close(have & can_tp & (h >= tp), np.maximum(o, tp) if k > 1 else tp, k, "take")
        last = np.where(have, c, last)
    o = np.asarray(p["o"][H], dtype="float64")  # 期限: H 日目の翌営業日の寄付
    close(np.isfinite(o), o, H + 1, "time")
    close(~np.isfinite(o) & ~np.asarray(beyond), last, H + 1, "gone")
    return dict(ret=np.where(done, px / entry - 1, 0.0), exit_days=day, why=why, tp=tp, sl=sl, out_nights=out_nights, touched=touched)


def renewals(exit_days, H, form: str):
    """有効期限（VALID_DAYS 営業日、有効になる最初の日を1日目と数える）が切れて、前の晩に同じ値段で置き直した回数。
    期限の売り（H+1 日目の寄付）は別の注文なので、利確・損切の注文が要るのは H 日目まで。"""
    first = {"M1": 1, "M2": 2}[BASE[form]]
    last = np.minimum(np.asarray(exit_days), np.asarray(H))
    return np.maximum(last - first, 0) // VALID_DAYS


def limit_width(raw):
    """前の日の終値（実際の株価）を基準値段とした制限値幅。連続ストップ高・安のあとの拡大は入れていない。"""
    raw = np.asarray(raw, dtype="float64")
    return np.select([raw < b for b, _ in LIMITS], [float(x) for _, x in LIMITS], default=400000.0)


def build_rows(cfg: dict, pr: pd.DataFrame, store, chunk: int = 60_000) -> tuple[pd.DataFrame, dict]:
    """候補の全部の行に、M1・M2 の結果と、同じ株価で計算し直した P の結果を付ける（行の並びは pr と同じ）。"""
    from kabuscout import learner
    from kabuscout.strategies import plan_for
    lab = cfg["labeling"]
    if lab.get("stop_mode", "intraday") != "intraday":
        raise SystemExit("損切の出し方が intraday でない")
    px = store.load(codes=sorted(pr["code"].unique()))
    c = px["close"].ffill(limit=5)
    fac = store.split_factor(c.index, c.columns).to_numpy()
    o, h, l = (px[k].fillna(c) for k in ("open", "high", "low"))
    arrs = [x.to_numpy("float32") for x in (o, h, l, c)]
    T = len(c)
    ti = pr["date"].map({d: i for i, d in enumerate(c.index)}).to_numpy(int)
    ci = pr["code"].map({k: i for i, k in enumerate(c.columns)}).to_numpy(int)
    try:
        div = store.load_dividends(codes=list(c.columns)).reindex(index=c.index, columns=c.columns)
        exd = np.vstack([np.zeros((1, len(c.columns)), int), np.cumsum(div.fillna(0).to_numpy() > 0, axis=0)])  # exd[i] = i 日目より前の権利落ちの数
    except Exception as e:  # 参考の数だけに使う
        log.warning("配当を読めないので、権利落ちをまたぐ数は出しません: %s", e)
        exd = None
    atr = pr["atr"].to_numpy("float64")
    plans = {s: plan_for(s.split(","), lab) for s in pr["strategies"].unique()}
    key = pr["strategies"].map({s: (p["tp_atr"], p["sl_atr"], int(p["horizon_days"])) for s, p in plans.items()})
    n = len(pr)
    out = {"H": np.zeros(n, "int64"), "P2_ret": np.full(n, np.nan), "P2_exit": np.full(n, np.nan)}
    for f in FORMS[1:]:
        out.update({f"{f}_touch": np.zeros(n, bool), f"{f}_tkdiff": np.zeros(n, bool)})
        out.update({f"{f}_ret": np.zeros(n), f"{f}_exit": np.zeros(n, "int64"), f"{f}_why": np.full(n, "", "U7"), f"{f}_out": np.zeros(n, "int64")})
    out["hit_at_close"] = np.zeros(n, bool)
    c0_all = arrs[3][ti, ci].astype("float64")
    for (kt, ks, H), g in pd.Series(np.arange(n)).groupby(key.to_numpy()):
        idx = g.to_numpy()
        for s in range(0, len(idx), chunk):
            j = idx[s:s + chunk]
            p = learner.forward_paths(*arrs, ti[j], ci[j], H + 1, fac=fac)
            p0 = {**p, **{k: p[k][:H] for k in ("o", "h", "l", "c")}}
            r = learner.outcomes(p0, atr[j], kt, ks, H, stop="intraday")
            out["H"][j], out["P2_ret"][j], out["P2_exit"][j] = H, r["ret"], r["exit_days"]
            beyond = ti[j] + H + 1 >= T
            for f in FORMS[1:]:
                m = exits(p, c0_all[j], atr[j], kt, ks, H, f, beyond)
                out[f"{f}_ret"][j], out[f"{f}_exit"][j], out[f"{f}_why"][j] = m["ret"], m["exit_days"], m["why"]
                out[f"{f}_out"][j], out[f"{f}_touch"][j] = m["out_nights"], m["touched"]
                if f.endswith("R"):  # 利確を値幅の外に置けないことで、結果が変わる行（無いはず）
                    q = exits(p, c0_all[j], atr[j], kt, ks, H, f, beyond, block_take=False)
                    out[f"{f}_tkdiff"][j] = (q["exit_days"] != m["exit_days"]) | (q["ret"] != m["ret"])
                if f == "M2":  # 買った日の終値がもう損切以下・利確以上（夜に置く注文が条件を満たしている）
                    c1 = p["c"][0].astype("float64")
                    out["hit_at_close"][j] = (c1 <= m["sl"]) | (c1 >= m["tp"])
    d = pd.DataFrame(out, index=pr.index)
    f0 = fac[ti, ci].astype("float64")
    d["limit_px"] = c0_all + limit_width(c0_all * f0) / f0  # 翌営業日の制限値幅の上限（分割調整後の単位）
    for f in FORMS:  # 保有中の権利落ちの数（約定日の翌日〜売った日）
        x = pr["exit_days"].to_numpy("float64") if f == "P" else d[f"{f}_exit"].to_numpy("float64")
        end = np.minimum(ti + np.minimum(x, T), T - 1).astype(int)
        d[f"{f}_exdiv"] = 0 if exd is None else exd[end + 1, ci] - exd[np.minimum(ti + 2, T), ci]
    e2 = arrs[0][np.minimum(ti + 1, T - 1), ci].astype("float64")
    same = lambda a, b: np.isclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)
    chk = dict(rows=n, entry_diff=int((~same(e2, pr["entry"].to_numpy("float64"))).sum()),
               close_diff=int((~same(c0_all, pr["close"].to_numpy("float64"))).sum()),
               p_ret_diff=int((~same(d["P2_ret"], pr["ret"])).sum()), p_exit_diff=int((~same(d["P2_exit"], pr["exit_days"])).sum()),
               plans={str(k): int(v) for k, v in key.value_counts().items()}, open_end={f: int((d[f"{f}_exit"] == OPEN_END).sum()) for f in FORMS[1:]},
               gone={f: int((d[f"{f}_why"] == "gone").sum()) for f in FORMS[1:]},
               touched={f: int(d[f"{f}_touch"].sum()) for f in ("M1R", "M2R")}, take_diff={f: int(d[f"{f}_tkdiff"].sum()) for f in ("M1R", "M2R")}, price_end=str(c.index[-1].date()))
    return d, chk


# ---------------------------------------------------------------- 口座（backtest.simulate の AI の道筋と同じ。取引の記録を足しただけ）
def day_table(pr: pd.DataFrame, cfg: dict) -> dict:
    """日ごとの、上から順の候補（本番の通知と同じ上位 top_n、弱い相場の合意も当てはめた後）と、その日に買ってよい数の上限。"""
    from kabuscout import backtest, learner
    pc = cfg["paper_trading"]
    if pc.get("size_by_agreement"):
        raise SystemExit("size_by_agreement には対応していない")
    out = {}
    for d, g in pr.assign(_pos=np.arange(len(pr))).groupby("date"):
        crisis = g["crisis"].iloc[0] == 1
        cap = min(pc["picks_per_day"], 1) if crisis else pc["picks_per_day"]
        if backtest.gate_active(pc.get("gate"), g["mkt_dev75"].iloc[0], g["mkt_ret20"].iloc[0], crisis):
            cap = min(cap, pc["gate"]["max_new"])
        weak = g["mkt_dev75"].iloc[0] < 0
        g = learner.order_by(g, "prob").head(cfg["screening"]["top_n"])
        if pc.get("consensus"):
            g = g[g["agreement"] >= pc["consensus"]]
        elif pc.get("weak_consensus") and weak:
            g = g[g["agreement"] >= pc["weak_consensus"]]
        out[d] = (cap, list(zip(g["_pos"], g["code"], g["close"].astype(float), g["_stop"].astype(float), g["entry"].astype(float), g["sector"])))
    return out


def account(days: dict, ret, exit_days, limit_px, close: pd.DataFrame, cal: pd.DatetimeIndex, cfg: dict, cost: float) -> dict:
    """backtest.simulate(pick="ai") と同じ計算（tests/test_manual_orders.py と、ワークフローの中でも一致を確かめる）。"""
    from kabuscout.core import ai_capital
    from kabuscout.risk import order_shares
    pc = cfg["paper_trading"]
    cash, half, maxp, lot = float(ai_capital(cfg)), cost / 2, pc["max_positions"], pc["lot_size"]
    cap_sec = pc.get("max_per_sector")
    cix = {k: j for j, k in enumerate(close.columns)}
    C = close.reindex(cal).ffill(limit=5).to_numpy("float64")
    held_pos, pending, curve, trades = [], [], [], []
    cnt = dict(orders=0, reduced=0, unfilled=0, limit_short=0)
    for i, d in enumerate(cal):
        for o in pending:
            n = min(o["n"], int(cash / (o["entry"] * (1 + half)) // lot) * lot)
            cnt["reduced"] += int(0 < n < o["n"])
            cnt["unfilled"] += int(n <= 0)
            if n <= 0:
                continue
            cash -= n * (o["entry"] * (1 + half))
            held_pos.append(dict(o, n=n))
        pending, still = [], []
        for p in held_pos:
            if p["exit_i"] <= i:
                got, paid = p["n"] * p["exit_px"] * (1 - half), p["n"] * p["entry"] * (1 + half)
                cash += got
                trades.append((d, p["pos"], got / paid - 1, got - paid))
            else:
                still.append(p)
        held_pos = still
        value = 0.0
        for p in held_pos:
            c = C[i, p["ci"]]
            value += p["n"] * (c if np.isfinite(c) else p["entry"])
        eq = cash + value
        curve.append(eq)
        t = days.get(d)
        if t is None or i + 1 >= len(cal):
            continue
        n_new = min(maxp - len(held_pos), t[0])
        held, secs = {p["code"] for p in held_pos}, [p["sector"] for p in held_pos]
        avail = room = cash
        for pos, code, px, stop, entry, sector in t[1]:
            if n_new <= 0:
                break
            if code in held or code not in cix or (cap_sec and secs.count(sector) >= cap_sec):
                continue
            n = order_shares(pc, eq, avail, px * (1 + half), stop, eq / maxp)
            if n <= 0:
                continue
            secs.append(sector)
            held.add(code)
            cnt["orders"] += 1
            need = n * limit_px[pos]  # 寄付の成行の買いに要る余力（制限値幅の上限×株数）。数えるだけで、口座の計算には使わない
            cnt["limit_short"] += int(need > room)
            room -= need
            pending.append(dict(pos=pos, code=code, ci=cix[code], n=n, entry=entry, sector=sector, exit_i=i + int(exit_days[pos]),
                                exit_px=entry * (1 + float(ret[pos]))))
            avail -= n * px * (1 + half)
            n_new -= 1
    return dict(equity=pd.Series(curve, index=cal), trades=pd.DataFrame(trades, columns=["date", "pos", "net", "pnl"]), counts=cnt)


def month_ratio(eq: pd.Series) -> pd.Series:
    """月ごとの資産の倍率（最初の月は最初の日から）。"""
    e = eq.groupby(eq.index.to_period("M")).last()
    return e / np.r_[eq.iloc[0], e.to_numpy()[:-1]]


# ---------------------------------------------------------------- 組ごとの計算
def marker(tag: str, obj) -> None:
    print(f"====={tag}_BEGIN=====\n{json.dumps(obj, default=float, ensure_ascii=False)}\n====={tag}_END=====", flush=True)


def notice(text: str) -> None:
    print("::notice::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)


def _stats(r: dict) -> dict:
    from kabuscout import backtest
    import robust_p5
    st = backtest._stats(r["equity"], r["trades"])
    return {**{k: st.get(k) for k in ("cagr", "after_tax", "max_dd", "worst_year", "trades", "win", "avg", "per_year")},
            **{k: v for k, v in robust_p5.series_stats(r["equity"]).items() if k != "max_dd"}}


def _detail(form: str, r: dict, rows: pd.DataFrame) -> dict:
    """参考の数: 買った日に損切・置き直し・権利落ち・余力。"""
    pos = r["trades"]["pos"].to_numpy(int)
    x = rows.iloc[pos]
    ex = x["P2_exit"] if form == "P" else x[f"{form}_exit"]
    out = dict(r["counts"], closed=int(len(pos)), exdiv_trades=int((x[f"{form}_exdiv"] > 0).sum()), over15=int((ex > VALID_DAYS).sum()))
    if form == "P":
        out["stop_day1"] = int(((ex == 1) & (x["P2_ret"] < 0) & (x["H"] > 1)).sum())
        return out
    out["stop_day1"] = int(((ex == 1) & (x[f"{form}_why"] == "stop")).sum())
    rn = renewals(x[f"{form}_exit"], x["H"], form)
    out.update(renewals=int(rn.sum()), renewed_trades=int((rn > 0).sum()),
               **{f"n_{k}": int((x[f"{form}_why"] == k).sum()) for k in ("stop", "take", "time", "gone", "under")})
    out.update(out_nights=int(x[f"{form}_out"].sum()), out_trades=int((x[f"{form}_out"] > 0).sum()))
    if form.endswith("R"):  # 損切を置けなかった日に損切の値段に触れた取引: 結果と、置けたとした場合（§153 の形）の結果
        t, b = x[x[f"{form}_touch"] & (ex < OPEN_END)], BASE[form]
        out.update(touched=int(len(t)), touched_ret_sum=float(t[f"{form}_ret"].sum()), touched_base_ret_sum=float(t[f"{b}_ret"].sum()),
                   touched_worse=int((t[f"{form}_ret"] < t[f"{b}_ret"]).sum()), touched_ret_min=float(t[f"{form}_ret"].min()) if len(t) else 0.0,
                   touched_base_ret_min=float(t[f"{b}_ret"].min()) if len(t) else 0.0, take_diff=int(x[f"{form}_tkdiff"].sum()))
    if BASE[form] == "M2":
        out["hit_at_close"] = int((x["hit_at_close"] & (ex > 1)).sum())
    return out


def cmd_groups(first: int, last: int, groups_json: str, baseline: str, prep: str, mems: str, out: str, smoke: bool,
               p_only: bool = False) -> None:
    import ensemble_lab as E
    from kabuscout import backtest
    from kabuscout.data import PriceStore
    cfg = E._cfg()
    if cfg["research"]["cost"] != MAIN_COST:
        raise SystemExit("往復コストの設定が 0.2% でない")
    G = json.loads(Path(groups_json).read_text())["groups_3"][first:last + 1]
    want = {r["id"]: r for r in map(json.loads, Path(baseline).read_text().splitlines()) if r["key"] == "groups_3"}
    base, fp = E._base(cfg, prep)
    te = E._test_rows(cfg, base)
    log.info("テストの行 %d", len(te))
    store = PriceStore(cfg["data"]["price_dir"])
    pr0 = te.assign(ret=te["ret_plan"], label=te["label_plan"], exit_days=te["exit_plan"], complete=te["complete_plan"], _relabeled=1)
    if not pr0["complete"].all():
        raise SystemExit("結果の確定していない行がある")
    pr0 = backtest.with_sectors(backtest.with_stops(pr0, cfg), cfg)
    pr0 = pr0[["date", "code", "strategies", "close", "atr", "entry", "ret", "label", "exit_days", "complete", "_relabeled", "_stop", "sector",
               "crisis", "mkt_dev75", "mkt_ret20"]].reset_index(drop=True)
    rows, chk = build_rows(cfg, pr0, store)
    marker("MO_ROWS", chk)
    # 同じ株価で計算し直した P が、シグナル表の P と違う行が 0.1% を超えたら、M の計算の土台が違うので止める（PLAN.md）
    if max(chk["entry_diff"], chk["close_diff"], chk["p_ret_diff"], chk["p_exit_diff"]) > 0.001 * chk["rows"]:
        raise SystemExit(f"株価の土台がシグナル表と合わない: {chk}")
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= pr0["date"].min()]
    cal19 = cal[cal >= pd.Timestamp(START)]
    close = backtest._closes(cfg, pr0["code"].unique())
    since = pr0["date"] >= cal19[0]
    if pr0.loc[since, "date"].min() != cal19[0]:
        log.warning("2019年の最初の営業日 %s に候補が無い（口座はその日から始める）", cal19[0].date())
    arr = {"P": (pr0["ret"].to_numpy("float64"), pr0["exit_days"].to_numpy("float64")),
           "P2": (rows["P2_ret"].to_numpy(), rows["P2_exit"].to_numpy()),
           **{f: (rows[f"{f}_ret"].to_numpy(), rows[f"{f}_exit"].to_numpy()) for f in FORMS[1:]}}
    lim = rows["limit_px"].to_numpy()
    files = {int(f.name[1:].split("_")[0]): f.parent for f in Path(mems).rglob("m*_main.npy")}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    res, months, bad = [], {}, 0
    for gi, g in enumerate(G):
        t0 = time.time()
        ids = g["members"]
        miss = [i for i in ids if i not in files]
        if miss:
            raise SystemExit(f"{g['id']}: 予測が無い {miss}")
        main = sum(np.load(files[i] / f"m{i}_main.npy") for i in ids) / len(ids)
        spec = {}
        for mf in sorted(files[ids[0]].glob(f"m{ids[0]}_spec_*_mask.npy")):
            k = mf.name[len(f"m{ids[0]}_spec_"):-len("_mask.npy")]
            mask = np.load(mf)
            if any(not np.array_equal(np.load(files[i] / f"m{i}_spec_{k}_mask.npy"), mask) for i in ids):
                raise SystemExit(f"専門モデル {k} の行がメンバーで違う")
            ps = [files[i] / f"m{i}_spec_{k}.npy" for i in ids]
            spec[k] = (mask, sum(np.load(f) for f in ps) / len(ids) if all(f.exists() for f in ps) else None)
        parts = pd.DataFrame(main, columns=E.PARTS, index=te.index)
        pr = pr0.assign(prob=E.score_from_parts(te, parts, spec), win_prob=parts["win"].to_numpy(),
                        agreement=parts.groupby(te["date"].to_numpy()).rank(pct=True).min(axis=1).to_numpy())
        days = day_table(pr, cfg)
        run = lambda f, c, cost: account(days, *arr[f], lim, close, c, cfg, cost)
        # 1) P が過去の結果（groups_3v10_130.jsonl の3本の組）と一致するか
        pf = run("P", cal, MAIN_COST)
        sp, w = _stats(pf), want[g["id"]]
        diff = max(abs(sp[k] - w[k]) for k in P_KEYS)
        ok = bool(diff <= 1e-9 and sp["trades"] == w["trades"] and sp["T"] == w["T"] and str(cal[-1].date()) == w["end"]
                  and fp["sha256"] == w["data"]["sha256"] and w["members"] == ids)
        p2 = _stats(run("P2", cal, MAIN_COST))
        line = dict(id=g["id"], p_match=ok, p_max_abs_diff=diff, trades=sp["trades"], trades_want=w["trades"],
                    p2_cagr_diff=p2["cagr"] - sp["cagr"], p2_trades=p2["trades"])
        if gi == 0 and not p_only:  # 口座の計算が本体の backtest.simulate と同じか（M の形・2019年からの口座でも）
            for f in FORMS:
                q = pr[since].assign(ret=arr[f][0][since], exit_days=arr[f][1][since])
                s = backtest.simulate(q, cal19, cfg, "ai")["equity"]
                a = run(f, cal19, MAIN_COST)["equity"].reindex(s.index)
                line[f"sim_same_{f}"] = bool(np.allclose(s, a, rtol=1e-12, atol=1e-6))
            ok = ok and all(line[f"sim_same_{f}"] for f in FORMS)
        marker("MO_CHECK", line)
        if not ok:
            bad += 1
            continue
        if p_only:
            continue
        r = dict(id=g["id"], members=ids, p_match=ok, start=str(cal19[0].date()), end=str(cal19[-1].date()), forms={})
        for f in FORMS:
            a = run(f, cal19, MAIN_COST)
            r["forms"][f] = dict(main=_stats(a), detail=_detail(f, a, rows), full=_stats(pf if f == "P" else run(f, cal, MAIN_COST)),
                                 **{f"cost{c:g}": _stats(run(f, cal19, c)) for c in REF_COSTS})
            months.setdefault(f, []).append(month_ratio(a["equity"]))
            if f == "P":
                x = rows.iloc[a["trades"]["pos"].to_numpy(int)]
            else:  # P が売買したのと同じシグナルでの、1回あたりの差（どちらも売りが決まったものだけ）
                k = x[f"{f}_exit"] < OPEN_END
                r["forms"][f]["same_signal_diff"] = float((x.loc[k, f"{f}_ret"] - x.loc[k, "P2_ret"]).mean())
        r["sec"] = time.time() - t0
        res.append(r)
        if smoke:
            log.info("%s: M1・M2 も最後まで動いた（%.0f秒）。成績は出さない", g["id"], r["sec"])
        else:
            marker("MO_GROUP", r)
    if bad:
        notice(f"P が過去の結果と一致しない組が {bad}/{len(G)}。止めます")
        raise SystemExit(1)
    notice(f"P は {len(G)}/{len(G)} 組で groups_3v10_130.jsonl と一致（{G[0]['id']}〜{G[-1]['id']}）")
    if not smoke and not p_only:
        (o / f"groups_{first}.json").write_text(json.dumps(dict(rows=chk, data=fp, groups=res), default=float, ensure_ascii=False))
        mon = months["P"][0].index
        np.savez(o / f"months_{first}.npz", ids=[r["id"] for r in res], months=[str(x) for x in mon],
                 **{f: np.array([s.reindex(mon).to_numpy() for s in months[f]]) for f in FORMS})


def cut_prices(price_dir: str, last: str) -> dict:
    """株価のファイルを last の日までに切る（PLAN.md の追記 2026-12-23）。last より後の分割で書き換わった過去の値は、分割の比で元に戻す。
    ファイルを上書きするので、ワークフローの中の写しにだけ使う（環境変数 MO_ALLOW_CUT=1 が無ければ動かない）。"""
    if os.environ.get("MO_ALLOW_CUT") != "1":
        raise SystemExit("株価のファイルを上書きするので、MO_ALLOW_CUT=1 のときだけ動かす")
    d, end = Path(price_dir), pd.Timestamp(last)
    tab = {f.stem: pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))}
    for t in tab.values():
        t.index = pd.to_datetime(t.index)
    sp = tab.get("splits", pd.DataFrame())
    late = sp[sp.index > end]
    ok = lambda v: (v >= 1 / MAX_SPLIT) & (v <= MAX_SPLIT) & (v != 1)
    fac = {c: float(v[ok(v)].prod()) for c, v in late.items() if ok(v).any()}
    odd = {c: v[(v > 0) & (v != 1) & ~ok(v)].tolist() for c, v in late.items() if ((v > 0) & (v != 1) & ~ok(v)).any()}
    info = dict(before_end=str(tab["close"].index.max().date()), late_splits=fac, ignored_splits=odd, rows={})
    for k, t in tab.items():
        t = t[t.index <= end].copy()
        for c, x in fac.items():
            if c in t.columns and k in ("open", "high", "low", "close", "dividends"):
                t[c] = (t[c].astype("float64") * x).astype(t[c].dtype)
            elif c in t.columns and k == "volume":
                t[c] = (t[c].astype("float64") / x).astype(t[c].dtype)
        t.to_parquet(d / f"{k}.parquet", compression="zstd")
        info["rows"][k] = len(t)
    info["end"] = str(pd.read_parquet(d / "close.parquet").index.max().date())
    if info["end"] != last:
        raise SystemExit(f"切った後の最後の日が {last} でない: {info}")
    return info


def cmd_diag(prep: str, last: str) -> None:
    """切る前の株価と、12/7 に作ったシグナル表の終値を銘柄ごとに比べる（P が一致しない原因の調べ。M は計算しない）。"""
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    d = Path(load_config()["data"]["price_dir"])
    pl = pd.read_parquet(Path(prep) / "pool.parquet", columns=["date", "code", "close"])
    c, sp = pd.read_parquet(d / "close.parquet"), pd.read_parquet(d / "splits.parquet")
    c.index, sp.index = pd.to_datetime(c.index), pd.to_datetime(sp.index)
    pl = pl[pl["date"].isin(c.index) & pl["code"].isin(c.columns)]
    now = c.ffill(limit=5).to_numpy("float64")[c.index.get_indexer(pl["date"]), c.columns.get_indexer(pl["code"])]
    x = pl.assign(ratio=pl["close"].to_numpy("float64") / now)
    x = x[~np.isclose(x["ratio"], 1, rtol=1e-6)]
    late = sp[sp.index > pd.Timestamp(last)]
    late = {k: {str(i.date()): float(v) for i, v in s[(s > 0) & (s != 1)].items()} for k, s in late.items() if ((s > 0) & (s != 1)).any()}
    codes = sorted(set(late) | set(x["code"].value_counts().index[:15]))
    marker("MO_DIAG", dict(rows=len(pl), diff_rows=len(x), late_splits=late,
                           diff_codes={k: dict(n=len(g), ratio_min=g["ratio"].min(), ratio_max=g["ratio"].max(), first=str(g["date"].min().date()),
                                               last=str(g["date"].max().date())) for k, g in x.groupby("code")},
                           closes={k: {str(i.date()): float(v) for i, v in c[k].loc["2026-12-03":].items()} for k in codes if k in c.columns}))


# ---------------------------------------------------------------- まとめ
def after_tax_paths(growth: np.ndarray, years: float) -> np.ndarray:
    """growth: (…, 年) の年ごとの倍率。backtest.after_tax と同じ税（年ごとに課税、損失は3年繰り越し、古い損失から使う）で、税引き後の年率。"""
    after = np.ones(growth.shape[:-1])
    carry = np.zeros(growth.shape[:-1] + (3,))  # 古い順に3年分
    for y in range(growth.shape[-1]):
        gain = after * (growth[..., y] - 1)
        after = after + gain
        left = np.maximum(gain, 0.0)
        for k in range(3):
            use = np.minimum(left, carry[..., k])
            carry[..., k] -= use
            left = left - use
        after = after - left * TAX
        carry = np.concatenate([carry[..., 1:], np.maximum(-gain, 0.0)[..., None]], axis=-1)
    return after ** (1 / years) - 1


def boot_diff(mon: dict, labels: list[str], years: float, n: int = N_BOOT, seed: int = BOOT_SEED, step: int = 100) -> dict:
    """月のまとまりで引き直した、税引き後の年率の差（100組の平均）の分布。引いた月は P・M・全部の組で同じ（同じ相場なので）。
    引いた月を元の暦の順の枠に入れ、暦の年ごとに税を計算する。"""
    yr = np.array([int(x[:4]) for x in labels])
    cuts = np.flatnonzero(np.r_[True, yr[1:] != yr[:-1]])
    M = len(labels)
    rng = np.random.default_rng(seed)
    logs = {f: np.log(m) for f, m in mon.items()}
    val = lambda f, idx: after_tax_paths(np.exp(np.add.reduceat(logs[f][:, idx], cuts, axis=-1)), years).mean(axis=0)
    out = {f: [] for f in mon if f != "P"}
    for s in range(0, n, step):
        idx = rng.integers(0, M, size=(min(step, n - s), M))
        p = val("P", idx)
        for f in out:
            out[f].append(val(f, idx) - p)
    return {f: np.concatenate(v) for f, v in out.items()}


def verdict(mean_diff: float, worst_dd: float, lo: float, hi: float) -> tuple[bool, str]:
    """PLAN.md の読み方そのまま。"""
    ok = bool(mean_diff >= PASS_DIFF and worst_dd <= PASS_DD)
    straddle = lo < PASS_DIFF < hi
    if ok:
        return ok, "再現できる" + ("（合格の線は満たすが決めきれない）" if straddle else "")
    why = "・".join(([] if mean_diff >= PASS_DIFF else ["年率の差が線に届かない"]) + ([] if worst_dd <= PASS_DD else ["最大下落が線を超える"]))
    return ok, f"再現できない（{why}" + ("。年率の差は決めきれない" if straddle else "") + "）"


def verdict_real(mean_diff: float, worst_dd: float, lo: float, hi: float) -> tuple[bool, str]:
    """PLAN.md の追記3 の読み方そのまま（線は §153 と同じ）。"""
    ok, _ = verdict(mean_diff, worst_dd, lo, hi)
    straddle = lo < PASS_DIFF < hi
    return ok, ("実際どおりにしても線を満たす" if ok else "実際どおりにすると線を割る") + ("（決めきれない）" if straddle else "")


def index_ref(cfg: dict, start: str, end: str, cal: pd.DatetimeIndex) -> dict:
    """同じ期間の S&P500（円・配当込み・信託報酬0.1%）。NISA＝税なし、課税口座＝最後に売って利益に 20.315%（§139 の date_sens.index_cagr と同じ）。"""
    from kabuscout import core
    ix = core.load_indices(cfg)
    if ix is None:
        return dict(error="指数の系列が無い")
    v = (ix["spx_tr"] * ix["usdjpy"]).dropna()
    c = cal[(cal >= start) & (cal <= end)]
    if v.empty or v.index.min() > c[0] or v.index.max() < c[-1] - pd.Timedelta(days=5):
        return dict(error=f"指数の系列（〜{v.index.max()}）が期間を覆っていない")
    g = (1 + core.index_returns_jpy(ix, c)["S&P500"].iloc[1:]).cumprod()
    years, tot = (c[-1] - c[0]).days / 365.25, float(g.iloc[-1])
    eq = np.r_[1.0, g.to_numpy()]
    return dict(start=str(c[0].date()), end=str(c[-1].date()), series_end=str(v.index.max().date()), nisa=tot ** (1 / years) - 1,
                taxable=(1 + (tot - 1) * (1 - (TAX if tot > 1 else 0))) ** (1 / years) - 1, max_dd=float((eq / np.maximum.accumulate(eq) - 1).min()))


def cmd_report(all_dir: str, out: str, prior: str) -> None:
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    fs = sorted(Path(all_dir).rglob("groups_*.json"), key=lambda f: int(f.stem.split("_")[1]))
    G = [g for f in fs for g in json.loads(f.read_text())["groups"]]
    if len({g["id"] for g in G}) != 100 or len(G) != 100 or not all(g["p_match"] for g in G):
        raise SystemExit(f"100組そろっていない（{len(G)}組）。判定しない")
    z = [np.load(Path(f).parent / f"months_{f.stem.split('_')[1]}.npz") for f in fs]
    labels = [str(x) for x in z[0]["months"]]
    mon = {f: np.vstack([x[f] for x in z]) for f in FORMS}
    start, end = G[0]["start"], G[0]["end"]
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    # 月ごとの倍率から作り直した税引き後の年率が、backtest.after_tax と同じか
    yr = np.array([int(x[:4]) for x in labels])
    cuts = np.flatnonzero(np.r_[True, yr[1:] != yr[:-1]])
    col = lambda f, a, b: np.array([np.nan if g["forms"][f][a].get(b) is None else g["forms"][f][a][b] for g in G], dtype="float64")
    err = max(float(np.abs(after_tax_paths(np.multiply.reduceat(mon[f], cuts, axis=-1), years) - col(f, "main", "after_tax")).max()) for f in FORMS)
    if err > 1e-9:
        raise SystemExit(f"税引き後の年率の作り直しが合わない（{err}）")
    # M1・M2 が §153 の結果と同じか（計算を足したことで、前の形が変わっていないか）
    old = {r["id"]: r for r in map(json.loads, Path(prior).read_text().splitlines())}
    same = max(abs(g["forms"][f]["main"][k] - old[g["id"]]["forms"][f]["main"][k]) for g in G for f in ("P", "M1", "M2") for k in ("after_tax", "max_dd"))
    if same > 1e-9:
        raise SystemExit(f"M1・M2 が §153 の結果と合わない（{same}）。判定しない")
    boot = boot_diff(mon, labels, years)
    res = dict(start=start, end=end, groups=len(G), months=len(labels), after_tax_check=err, prior_check=same, line=dict(diff=PASS_DIFF, dd=PASS_DD), forms={}, judge={})
    for f in FORMS:
        r = {}
        for a in ("main", "full", *(f"cost{c:g}" for c in REF_COSTS)):
            r[a] = {k: dict(mean=float(np.nanmean(col(f, a, k))), median=float(np.nanmedian(col(f, a, k))), min=float(np.nanmin(col(f, a, k))),
                            max=float(np.nanmax(col(f, a, k)))) for k in ("after_tax", "cagr", "max_dd", "trades", "win", "avg", "sharpe_annual", "t_stat", "T")}
        dt = [g["forms"][f]["detail"] for g in G]
        r["detail_sum"] = {k: (min if k.endswith("_min") else sum)(x[k] for x in dt) for k in dt[0]}
        res["forms"][f] = r
    for f in FORMS[1:]:
        d = col(f, "main", "after_tax") - col("P", "main", "after_tax")
        lo, hi = (float(x) for x in np.quantile(boot[f], [0.025, 0.975]))
        worst = float(-col(f, "main", "max_dd").min())
        ok, text = (verdict_real if f.endswith("R") else verdict)(float(d.mean()), worst, lo, hi)
        ref = {a: float((col(f, a, "after_tax") - col("P", a, "after_tax")).mean()) for a in ("full", *(f"cost{c:g}" for c in REF_COSTS))}
        res["judge"][f] = dict(ok=ok, text=text, mean_diff=float(d.mean()), ci=[lo, hi], boot_mean=float(boot[f].mean()),
                               boot_share_below_line=float((boot[f] < PASS_DIFF).mean()), worst_dd=worst, groups_worse=int((d < 0).sum()),
                               diff_min=float(d.min()), diff_max=float(d.max()), ref_diff=ref,
                               avg_diff=float((col(f, "main", "avg") - col("P", "main", "avg")).mean()),
                               same_signal_diff=float(np.mean([g["forms"][f]["same_signal_diff"] for g in G])))
    at = {f: col(f, "main", "after_tax") for f in FORMS}
    res["pairs"] = {f"{a}-{b}": dict(mean_diff=float((at[a] - at[b]).mean()), ci=[float(x) for x in np.quantile(boot[a] - boot[b], [0.025, 0.975])],
                                     groups_worse=int((at[a] < at[b]).sum())) for a, b in (("M2R", "M1R"), ("M2", "M1"), ("M1R", "M1"), ("M2R", "M2"))}
    cfg = load_config()
    proxy = cfg["universe"]["market_proxy"]
    cal = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index
    try:
        res["index"] = dict(main=index_ref(cfg, start, end, cal), full=index_ref(cfg, "2008-01-01", end, cal))
    except Exception as e:  # 参考の値なので、無くても判定は出す
        res["index"] = dict(error=str(e))
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "report.json").write_text(json.dumps(res, default=float, ensure_ascii=False, indent=1))
    marker("MO_REPORT", res)
    marker("MO_MONTHS", dict(months=labels, **{f: np.round(np.log(mon[f]).mean(axis=0), 6).tolist() for f in FORMS}))
    lines = [f"{start}〜{end}・100組・往復0.2%・税引き後（区間は月ごとの引き直し95%。100組は同じ相場なので独立な100回ではない）",
             f"P: 年率 {res['forms']['P']['main']['after_tax']['mean']:+.2%}、最大下落の最悪 {-res['forms']['P']['main']['max_dd']['min']:.1%}"]
    for f in FORMS[1:]:
        j = res["judge"][f]
        lines.append(f"{f}: {j['text']}。年率 {res['forms'][f]['main']['after_tax']['mean']:+.2%}、P との差 {j['mean_diff'] * 100:+.2f}pt"
                     f"（{j['ci'][0] * 100:+.2f}〜{j['ci'][1] * 100:+.2f}）、最大下落の最悪 {j['worst_dd']:.1%}")
    notice("\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write("\n".join(f"- {x}" for x in lines) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    if sys.argv[1] in ("groups", "smoke", "pcheck"):
        cmd_groups(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:9], smoke=sys.argv[1] == "smoke", p_only=sys.argv[1] == "pcheck")
    elif sys.argv[1] == "diag":
        cmd_diag(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "cut":
        marker("MO_CUT", cut_prices(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "report":
        cmd_report(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
