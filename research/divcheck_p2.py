"""夜間の自律実行 フェーズ2（検証 C）: 権利取り（dividend_runup）の損益計算で、配当がどう扱われているかを確かめる。
新しい戦略・パラメータは試さない（本番の strategy_params.json の条件と、採用済みの売買ルールのまま）。

  python research/divcheck_p2.py OUT

1. 株価が配当で調整されているか: 全銘柄の権利落ち日について、前日終値→権利落ち日終値の騰落と、配当利回り（配当÷前日終値）の関係。
   配当で調整されていない株価なら、権利落ち日に配当の分だけ下がる（傾き ≈ −1）。調整済みなら下がらない（傾き ≈ 0）。
   対照として、権利落ち日の前日の騰落も同じように測る。
2. 今の損益の式（kabuscout/learner.outcomes: ret = 決済値 ÷ 約定値 − 1）に配当を足しているか: コードを読んで確かめた結果をここに書く。
   足していない。配当は株価にも含まれていないので、二重計上は無く、保有中の権利落ちの分だけ損に数えている（推測ではなくコード）。
3. 3通り（台帳 kind="eval_variant"、N に数えない）:
   (i)   今の計算（配当なし）
   (ii)  (i) に、保有中に権利落ち日が来た取引の配当（1株あたり ÷ 約定値）を足す
   (iii) (ii) の配当から 20.315% の税を引く
   保有中 = 約定日（シグナルの翌営業日）の翌営業日から決済日までに権利落ち日がある（権利付き最終日＝権利落ち日の前営業日が約定日以降で、決済が権利落ち日以降なら受け取れる）。
4. 手計算の3例: 2019・2022・2025年それぞれで、保有中に権利落ち日がある最初の取引（日付順で最初。結果を見て選ばない）。
シグナル表は、今のコード（PR 63: 権利落ち日までの日数を JPX の営業日で数える）で作り直す。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAX = 0.20315
EXAMPLE_YEARS = (2019, 2022, 2025)


# 判定の線（結果を見る前に決めた。2026-12-08 夜間 フェーズ2）: 市場の動きを引いた騰落の、配当利回りへの傾き
#   −1.3〜−0.7 → 配当で調整されていない株価（権利落ち日に配当の分だけ下がる）、−0.3〜+0.3 → 調整済み、それ以外 → 判定できない
UNADJ_RANGE, ADJ_RANGE = (-1.3, -0.7), (-0.3, 0.3)


def slope_test(r: np.ndarray, y: np.ndarray) -> dict:
    """r = a + b·y の最小二乗。b と標準誤差、判定。"""
    n = len(r)
    if n < 3:
        return dict(n=n, slope=None, se=None, verdict="判定できない")
    X = np.column_stack([np.ones(n), y])
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    resid = r - X @ beta
    s2 = resid @ resid / (n - 2)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    b = float(beta[1])
    v = ("未調整" if UNADJ_RANGE[0] <= b <= UNADJ_RANGE[1] else "調整済み" if ADJ_RANGE[0] <= b <= ADJ_RANGE[1] else "判定できない")
    return dict(n=n, slope=b, se=se, intercept=float(beta[0]), verdict=v)


def adjust_check(store, proxy: str | None = None) -> dict:
    """全銘柄の権利落ち日（と対照の前日）の騰落を、配当利回りに回帰する。市場の動き（proxy の騰落）を引いてから。"""
    px = store.load(fields=["close"])["close"]
    dv = store.load_dividends()
    dv = dv.reindex(columns=[c for c in dv.columns if c in px.columns])
    cal = px.index
    mk = px[proxy].pct_change() if proxy and proxy in px.columns else pd.Series(0.0, index=cal)
    res = dict(market=proxy if proxy and proxy in px.columns else None, unadjusted_range=UNADJ_RANGE, adjusted_range=ADJ_RANGE)
    for name, shift in (("ex_day", 0), ("day_before_ex", 1)):
        rs, ys = [], []
        for code in dv.columns:
            s = dv[code].dropna()
            s = s[s > 0]
            if s.empty:
                continue
            c = px[code].to_numpy("float64")
            for d, amt in s.items():
                i = int(cal.searchsorted(d)) - shift  # 休場日などで暦に無ければ次の営業日
                if i < 1 or i >= len(cal):
                    continue
                p0, p1 = c[i - 1], c[i]
                if not (np.isfinite(p0) and np.isfinite(p1)) or p0 <= 0:
                    continue
                y = float(amt) / float(p0)
                m = mk.iloc[i]
                if 0 < y < 0.2 and np.isfinite(m):
                    rs.append(p1 / p0 - 1 - m)
                    ys.append(y)
        r, y = np.array(rs), np.array(ys)
        hi = y >= 0.02
        res[name] = dict(events=int(len(r)), mean_excess_ret=float(r.mean()) if len(r) else None,
                         mean_yield=float(y.mean()) if len(y) else None, fit=slope_test(r, y),
                         yield_ge_2pct=dict(events=int(hi.sum()), mean_excess_ret=float(r[hi].mean()) if hi.any() else None,
                                            mean_yield=float(y[hi].mean()) if hi.any() else None))
    return res


def attach_dividends(t: pd.DataFrame, closes: np.ndarray, cal: pd.DatetimeIndex, dv: pd.DataFrame):
    """保有中の権利落ち（暦 cal の番号で数える。暦に無い日の配当は次の営業日に寄せる）。
    t: gates_existing.outcomes の取引（ti = シグナルの日の番号、約定は ti+1、決済は ti+exit_days）、closes: 約定日から H 日分の終値。
    受け取れるのは、権利落ち日 e が ti+2 〜 ti+exit_days のとき（約定日 ti+1 が権利付き最終日 e−1 以前、決済が e 以降）。
    返す: 1取引の配当の合計（1株あたり）、毎日の時価の動きに足す分（H×n、配当 ÷ 前日終値）、権利落ち日のリスト。"""
    H = closes.shape[0]
    ti = t["ti"].to_numpy(np.int64)
    x = t["exit_days"].to_numpy(np.int64)
    entry = t["entry"].to_numpy("float64")
    div_amt = np.zeros(len(t))
    div_step = np.zeros((H, len(t)))
    ex_info = [None] * len(t)
    by_code = {}
    for code in dv.columns:
        s = dv[code].dropna()
        s = s[s > 0]
        if len(s):
            by_code[code] = (cal.searchsorted(pd.DatetimeIndex(s.index)), s.to_numpy("float64"))
    for j, code in enumerate(t["code"].to_numpy()):
        if code not in by_code:
            continue
        idx, amt = by_code[code]
        m = (idx >= ti[j] + 2) & (idx <= ti[j] + x[j])
        if not m.any():
            continue
        div_amt[j] = amt[m].sum()
        for e, a in zip(idx[m], amt[m]):
            k = int(e - ti[j])  # 何日目（1 = 約定日）。k >= 2
            prev = np.nan
            for kk in range(k - 2, -1, -1):  # 欠けていれば前の日の終値（ledger.trade_steps と同じ前詰め）
                if np.isfinite(closes[kk, j]) and closes[kk, j] > 0:
                    prev = closes[kk, j]
                    break
            prev = prev if np.isfinite(prev) else entry[j]
            div_step[k - 1, j] += a / prev
        ex_info[j] = [str(cal[e].date()) for e in idx[m]]
    return div_amt, div_step, ex_info


def main(out: str) -> None:
    import gates
    import gates_existing as ge
    from kabuscout import ledger, pool
    from kabuscout.config import load_config
    from kabuscout.data import PriceStore
    from kabuscout.db import connect
    from kabuscout.pipeline import params_path
    from kabuscout.strategies import apply_flags, load_params, plan_for

    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    th = gates.thresholds()
    store = PriceStore(cfg["data"]["price_dir"])
    con = connect(cfg["data"]["db_path"])
    res = dict(adjust_check=adjust_check(store, cfg["universe"]["market_proxy"]))
    print("adjust_check", json.dumps(res["adjust_check"]), flush=True)

    pl = pool.build_full(store, cfg, pd.read_sql("SELECT * FROM universe", con))
    params = load_params(params_path(cfg))
    lab = cfg["labeling"]
    stop = lab.get("stop_mode", "intraday")
    done = pl[pl["complete"]].reset_index(drop=True)
    flagged = apply_flags(done, params).reset_index(drop=True)
    rows = flagged[flagged["s_dividend_runup"] == 1].reset_index(drop=True)
    P = ge.Prices(store, sorted(done["code"].unique()))
    plan = plan_for(["dividend_runup"], lab)
    t, closes = ge.outcomes(rows, P, plan, stop)
    res["data_range"] = [str(done["date"].min().date()), str(done["date"].max().date())]
    res["plan"] = {k: plan[k] for k in ("tp_atr", "sl_atr", "horizon_days")}
    res["params"] = params["dividend_runup"]

    dv = store.load_dividends(codes=sorted(t["code"].unique()))
    div_amt, div_step, ex_info = attach_dividends(t, closes, P.cal, dv)
    entry = t["entry"].to_numpy("float64")
    t = t.assign(div=div_amt, div_ret=div_amt / entry)
    res["trades_with_ex_date"] = int((div_amt > 0).sum())
    res["share_with_ex_date"] = float((div_amt > 0).mean())

    cost = th["base_cost_roundtrip"]
    e_idx = P.cal.get_indexer(pd.DatetimeIndex(t["entry_date"]))
    base_steps = ledger.trade_steps(entry, closes, t["exit_days"].to_numpy("float64"), t["ret"].to_numpy("float64"), cost)
    variants = {}
    for name, f in (("i_current", 0.0), ("ii_with_dividend", 1.0), ("iii_dividend_after_tax", 1 - TAX)):
        ret = t["ret"].to_numpy("float64") + f * t["div_ret"].to_numpy("float64")
        steps = base_steps + f * np.where(np.isfinite(base_steps), div_step, 0.0)
        d = ledger.daily_from_steps(e_idx, steps, len(P.cal))
        st = ledger.series_stats(d)
        variants[name] = dict(trades=int(len(t)), mean_ret_gross=float(ret.mean()),
                              mean_ret_net_G3=float((ret - th["G3_cost_roundtrip"]).mean()),
                              mean_ret_net_base=float((ret - cost).mean()), **st)
        row = ledger.trial_row(f"dividend_runup:{name}", dict(params=params["dividend_runup"], plan=res["plan"], dividend_factor=f),
                               res["data_range"], len(t), st, verdict="eval_variant", source="overnight:p2", kind="eval_variant")
        ledger.append([row], cfg)
        variants[name]["ledger_id"] = row["id"]
    res["variants"] = variants
    # (i) が gates の作り方（gates._daily）と同じになることの確かめ
    c = gates.Candidate("dividend_runup", {}, t, closes, P.cal, lookahead={}, note="")
    s_i = ledger.series_stats(gates._daily(c, cost).to_numpy())
    res["check_i_equals_gates_daily"] = dict(gates=s_i, here=variants["i_current"]["t_stat"])

    # 手計算の例（選び方は結果を見る前に決めた規則: 2019・2022・2025年それぞれで、約定日・銘柄コードの順で最初の取引）
    raw = store.load(codes=sorted(t["code"].unique()), fields=["open", "close"], clean=False, drop_closed=False)
    by_code = {}
    for code in dv.columns:
        sd = dv[code].dropna()
        sd = sd[sd > 0]
        if len(sd):
            by_code[code] = sd
    # 全取引: 約定日より後の最初の権利落ち日と、決済日との関係
    nxt_gap = np.full(len(t), np.nan)
    for j, (code, ti_, x_) in enumerate(zip(t["code"].to_numpy(), t["ti"].to_numpy(np.int64), t["exit_days"].to_numpy(np.int64))):
        if code in by_code:
            idx = P.cal.searchsorted(pd.DatetimeIndex(by_code[code].index))
            after = idx[idx >= ti_ + 2]
            if len(after):
                nxt_gap[j] = after[0] - (ti_ + x_)  # 正 = 権利落ち日より前に決済（何営業日前か）
    ok = np.isfinite(nxt_gap)
    res["exit_vs_next_ex"] = dict(trades_with_next_ex=int(ok.sum()), exit_before_ex=int((nxt_gap[ok] > 0).sum()),
                                  exit_on_or_after_ex=int((nxt_gap[ok] <= 0).sum()),
                                  gap_days_quantiles={str(q): float(np.quantile(nxt_gap[ok], q)) for q in (0, 0.05, 0.5, 0.95, 1)} if ok.any() else None)

    def one(j):
        r = t.loc[j]
        code = r["code"]
        exit_date = P.cal[int(r["ti"]) + int(r["exit_days"])]
        cl, op = raw["close"][code], raw["open"][code]
        e = dict(code=code, signal_date=str(r["signal_date"].date()), days_to_ex_at_signal=float(rows.loc[int(r["row"]), "days_to_ex"]),
                 div_yield_at_signal=float(rows.loc[int(r["row"]), "div_yield"]),
                 entry_date=str(r["entry_date"].date()), open_on_entry_date=float(op.get(r["entry_date"], np.nan)), entry_used=float(r["entry"]),
                 exit_date=str(exit_date.date()), exit_days=int(r["exit_days"]), exit_price=float(r["entry"] * (1 + r["ret"])),
                 close_on_exit_date=float(cl.get(exit_date, np.nan)), ret_code=float(r["ret"]),
                 closes_while_held=[float(v) for v in closes[:int(r["exit_days"]), j]], dividend_received=float(r["div"]))
        if code in by_code:
            sd = by_code[code]
            fut = sd[sd.index > r["entry_date"]]
            if len(fut):
                exd, amt = fut.index[0], float(fut.iloc[0])
                before = cl[cl.index < exd].dropna()
                e["next_ex_date"] = dict(date=str(exd.date()), dividend_per_share=amt,
                                         close_day_before=float(before.iloc[-1]) if len(before) else None,
                                         date_day_before=str(before.index[-1].date()) if len(before) else None,
                                         close_ex_date=float(cl.get(exd, np.nan)))
        return e

    ex = []
    try:
        for yr in EXAMPLE_YEARS:
            cand = t[t["entry_date"].dt.year == yr].sort_values(["entry_date", "code"])
            if len(cand):
                ex.append(dict(rule=f"{yr}年の最初の取引", **one(cand.index[0])))
        for j in t.index[t["div"] > 0][:5]:
            ex.append(dict(rule="保有中に権利落ち日があった取引（全部、最大5件）", **one(j)))
    except Exception as e:  # 例の取り出しに失敗しても、3通りの数字は出す
        ex.append(dict(error=repr(e)))
    res["examples"] = ex
    (o / "p2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=gates._jsonable))
    t.to_csv(o / "p2_trades.csv.gz", index=False)
    print("=====P2_BEGIN=====")
    print(json.dumps(res, ensure_ascii=False, default=gates._jsonable))
    print("=====P2_END=====")


if __name__ == "__main__":
    os.environ.setdefault("KABUSCOUT_TRIALS", str(Path(sys.argv[1]) / "trials_eval_variant.jsonl"))
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
    main(sys.argv[1])
