"""過去でのペーパートレード（ウォークフォワード方式）。

「今のAIで過去を売買したら」をそのままやると、AIは答えを知っている期間で採点されてしまう。
そこで1年ずつ進めながら、「その年が始まる前までのデータだけで学習したAI」でその年を売買する。
これを何年分も繰り返すことで、何ヶ月も待たずに、実際に近い形で実力を確かめる。

比較のため、同じシグナルから「ランダムに選んだ場合」と「日経平均を持ち続けた場合」も計算する。

注意（ページにも表示する）:
- 戦略の条件そのものは過去データで調整しているので、その分は成績が良く見えやすい
- 銘柄は現在上場している銘柄のみ（倒産・上場廃止した銘柄が含まれない＝生存者バイアス）
- 売買単位はすべて100株として計算（2018年10月以前は1000株単位の銘柄も多く、当時は実際には買えなかった取引も含む）
- 資金・株数・現金・毎日の時価で資産を追う（最大下落は含み損込み）。株数の決め方は本番と同じ（risk.py）
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import learner, regimes
from .data import PriceStore
from .risk import order_shares, size_mult, sized

log = logging.getLogger(__name__)


def walk_forward(cfg: dict, ds: pd.DataFrame, start_year: int, features: list[str] | None = None,
                 params: dict | None = None, specialists: list[str] | None = None, order=None) -> pd.DataFrame:
    """1年ずつ、その年より前のデータだけで本番と同じAI（3つの学習目標）を作って判定する。
    返す ret / label / exit_days は、実際に使う売買ルール（戦略ごと）での結果。
    order: 学習の行の並べ方（learner.order_rows。None = 本番の既定 learner.ROW_ORDER）。"""
    H = learner.plan_horizon(cfg)
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    d = learner.order_rows(d[d["complete_plan"]], order)
    out = []
    for y in range(start_year, d["date"].dt.year.max() + 1):
        y0 = pd.Timestamp(f"{y}-01-01")
        train_dates = d.loc[d["date"] < y0, "date"].unique()
        if len(train_dates) < 500:
            continue
        purge = np.sort(train_dates)[-H]  # ラベル期間がテスト年にかからないように
        tr = d[d["date"] < purge]
        te = d[d["date"].dt.year == y]
        if te.empty:
            continue
        models = learner.fit_models(tr, cfg, params=params, features=features, specialists_=specialists)
        prob, sc = learner.predict(models, te)
        out.append(te.assign(prob=sc, win_prob=prob, agreement=learner.agreement(models, te)))
        log.info("  %d年: %d件で学習 → %d件を判定", y, len(tr), len(te))
    pr = pd.concat(out, ignore_index=True)
    return pr.assign(ret=pr["ret_plan"], label=pr["label_plan"], exit_days=pr["exit_plan"],
                     complete=pr["complete_plan"], _relabeled=1)


def apply_plans(preds: pd.DataFrame, cfg: dict, store=None) -> pd.DataFrame:
    """戦略ごとの売買ルールが採用されていれば、そのルールで各取引の結果（損益・保有日数）を計算し直す
    （過去ペーパートレードを本番と同じ売買ルールで行うため）。"""
    from .strategies import plan_for
    lab = cfg["labeling"]
    if not lab.get("per_strategy") or "_relabeled" in preds.columns:
        return preds
    plans = [plan_for(k.split(","), lab) for k in preds["strategies"]]
    key = [(p["tp_atr"], p["sl_atr"], p["horizon_days"]) for p in plans]
    preds = preds.assign(_plan=key)
    glob = (lab["tp_atr"], lab["sl_atr"], lab["horizon_days"])
    todo = preds[preds["_plan"] != glob]
    if todo.empty:
        return preds.drop(columns="_plan")
    st = store or PriceStore(cfg["data"]["price_dir"])
    px = st.load(codes=sorted(todo["code"].unique()))
    c = px["close"].ffill(limit=5)
    fac = st.split_factor(c.index, c.columns).to_numpy() if hasattr(st, "split_factor") else None
    o, h, l = (px[k].fillna(c) for k in ("open", "high", "low"))
    tix = {d: i for i, d in enumerate(c.index)}
    cix = {k: i for i, k in enumerate(c.columns)}
    arrs = [x.to_numpy("float32") for x in (o, h, l, c)]
    preds = preds.copy()
    # 新しい pandas は型の違う値の書き込みを拒否するので、書き込む列の型を先に揃える
    preds = preds.astype({"ret": "float64", "exit_days": "float64", "label": "float64", "complete": "bool"})
    for (kt, ks, hz), g in todo.groupby("_plan"):
        p = learner.forward_paths(*arrs, g["date"].map(tix).to_numpy(int), g["code"].map(cix).to_numpy(int), int(hz), fac=fac)
        r = learner.outcomes(p, g["atr"].to_numpy(float), kt, ks, int(hz), stop=lab.get("stop_mode", "intraday"))
        preds.loc[g.index, "ret"] = np.asarray(r["ret"], dtype="float64")
        preds.loc[g.index, "label"] = np.asarray(r["label"], dtype="float64")
        preds.loc[g.index, "exit_days"] = np.asarray(r["exit_days"], dtype="float64")
        preds.loc[g.index, "complete"] = np.asarray(r["complete"], dtype=bool)
    log.info("  戦略ごとの売買ルールで %d件の結果を計算し直しました", len(todo))
    return preds.drop(columns="_plan").assign(_relabeled=1)


BASE_START = "2019-01-01"  # 過去の検証を比べる基準の期間の始まり（売買単位の統一 2018-10-01 の後。ジャーナル 77）
COST_SCENARIOS = (0.002, 0.003, 0.005)  # 往復の取引コストの見積もり（楽観・標準・厳しめ。ジャーナル 78）


def gate_active(gate: dict | None, mkt_dev75: float, mkt_ret20: float, crisis: bool) -> bool:
    """地合いによる買い控えの条件に当てはまるか。"""
    if not gate:
        return False
    return ((gate.get("dev75") is not None and mkt_dev75 < gate["dev75"])
            or (gate.get("ret20") is not None and mkt_ret20 < gate["ret20"])
            or (gate.get("crisis") and crisis))


_CLOSE: dict = {}


def _closes(cfg: dict, codes, store=None) -> pd.DataFrame:
    """保有中の銘柄を毎日の終値で評価するための終値表（同じ銘柄の組み合わせなら使い回す）。"""
    key = (tuple(sorted(codes)), id(store))
    if _CLOSE.get("key") != key:
        c = (store or PriceStore(cfg["data"]["price_dir"])).load(fields=["close"], codes=list(key[0]))["close"]
        _CLOSE.update(key=key, close=c.ffill(limit=5))
    return _CLOSE["close"]


def with_stops(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """株数を決めるのに使う「損切までの値幅（円）」を各シグナルに付ける（その戦略の売買ルールの損切幅 × ATR）。"""
    from .strategies import plan_for
    if "_stop" in preds:
        return preds
    lab = cfg["labeling"]
    k = {s: plan_for(s.split(","), lab)["sl_atr"] for s in preds["strategies"].unique()}
    return preds.assign(_stop=preds["strategies"].map(k).astype(float) * preds["atr"])


def with_sectors(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """同じ業種の保有数の制限に使う業種（東証33業種、銘柄一覧の現在の分類）。"""
    if "sector" in preds:
        return preds
    import sqlite3
    with sqlite3.connect(str(cfg["data"]["db_path"])) as con:
        sec = dict(con.execute("SELECT code, sector33 FROM universe").fetchall())
    return preds.assign(sector=preds["code"].map(sec).fillna("?"))


def simulate(preds: pd.DataFrame, cal: pd.DatetimeIndex, cfg: dict, pick: str = "ai", seed: int = 0,
             gate: dict | None = "config", max_positions: int | None = None, picks_per_day: int | None = None,
             account: dict | None = None, store=None, cost: float | None = None) -> dict:
    """実際の口座と同じように、現金・株数（100株単位）・毎日の時価で資産を追う（最大下落も含み損込みで測る）。
    シグナル日の終値で株数を決めて注文し、翌営業日の寄付で約定、売買ルール（利確/損切/期限）で決済する。
    株数の決め方は risk.order_shares（本番のペーパートレードと同じ）。account で資金などを差し替えて比較できる。
    cost: 往復の取引コスト（既定は research.cost）。コストの見積もりを変えたときの比較に使う（ジャーナル 77・78）。"""
    pc, rc = cfg["paper_trading"], cfg["research"]
    acc = {**pc, **(account or {})}
    if "capital_jpy" not in (account or {}):  # コア（指数）を持つ設定なら、AIで運用するのは残りの資金
        from .core import ai_capital
        acc["capital_jpy"] = ai_capital(cfg)
    cap, half_cost = acc["capital_jpy"], (rc["cost"] if cost is None else cost) / 2
    maxp = max_positions or pc["max_positions"]
    per_day = picks_per_day or pc["picks_per_day"]
    scan = cfg["screening"]["top_n"]  # 1日に見る候補の数（本番の通知と同じ上位15銘柄）
    rng = np.random.default_rng(seed)
    if gate == "config":
        gate = pc.get("gate")
    preds = with_sectors(with_stops(preds, cfg), cfg)
    cal = cal[cal >= preds["date"].min()]
    close = _closes(cfg, preds["code"].unique(), store).reindex(cal).ffill(limit=5)
    cix = {k: j for j, k in enumerate(close.columns)}
    C = close.to_numpy("float64")
    by_date = {d: g for d, g in preds.groupby("date")}
    cash = float(cap)
    open_pos: list[dict] = []
    pending: list[dict] = []
    curve, trades, expo = [], [], []
    skipped = 0
    for i, d in enumerate(cal):
        # 1) 前日の注文を寄付で約定（寄付が想定より高く現金が足りなければ、買える単元まで減らす）
        for o in pending:
            if o.get("nofill"):  # 研究用: 上限付きの指値が約定しなかった（寄付が上限より高かった）
                continue
            px = o["entry"] * (1 + half_cost)
            n = min(o["shares"], int(cash / px // acc["lot_size"]) * acc["lot_size"])
            if n <= 0:
                continue
            cash -= n * px
            open_pos.append(dict(o, shares=n))
        pending = []
        # 2) 決済
        still = []
        for p in open_pos:
            if p["exit_i"] <= i:
                proceeds = p["shares"] * p["exit_px"] * (1 - half_cost)
                cost_in = p["shares"] * p["entry"] * (1 + half_cost)
                cash += proceeds
                trades.append((d, proceeds / cost_in - 1, proceeds - cost_in))
            else:
                still.append(p)
        open_pos = still
        # 3) 時価評価
        value = 0.0
        for p in open_pos:
            c = C[i, p["ci"]]
            value += p["shares"] * (c if np.isfinite(c) else p["entry"])
        eq = cash + value
        curve.append((d, eq))
        expo.append(value / eq if eq > 0 else 0.0)
        # 4) 新規の注文
        g = by_date.get(d)
        if g is None or i + 1 >= len(cal):
            continue
        n_new = min(maxp - len(open_pos), per_day)
        if g["crisis"].iloc[0] == 1:
            n_new = min(n_new, 1)  # 本番と同じく、危機局面では新規1銘柄まで
        if gate_active(gate, g["mkt_dev75"].iloc[0], g["mkt_ret20"].iloc[0], g["crisis"].iloc[0] == 1):
            n_new = min(n_new, gate["max_new"])
        if n_new <= 0:
            continue
        g = learner.order_by(g, "prob") if pick == "ai" else g.sample(frac=1, random_state=rng.integers(1e9))
        g = g.head(scan)
        if pick == "ai" and acc.get("consensus") and "agreement" in g:  # 合意モード: 上位の中で、3つのモデルが揃って高く評価した候補だけ（本番と同じ順）
            g = g[g["agreement"] >= acc["consensus"]]
        elif pick == "ai" and acc.get("weak_consensus") and "agreement" in g and g["mkt_dev75"].iloc[0] < 0:
            g = g[g["agreement"] >= acc["weak_consensus"]]  # 弱い相場（日経平均が75日線割れ）のときだけ合意モード
        held = {p["code"] for p in open_pos}
        cap_sec = acc.get("max_per_sector") if "sector" in g else None
        secs = [p.get("sector") for p in open_pos]
        avail = cash
        for _, r in g.iterrows():
            if n_new <= 0:
                break
            if r["code"] in held or r["code"] not in cix:
                continue
            if cap_sec and secs.count(r["sector"]) >= cap_sec:  # 同じ業種に偏らないように
                continue
            # 自信の度合いで買う量を変える: 研究用の _size 列か、口座の設定 size_by_agreement（比較用の口座 paper_conf と同じ計算）
            sz = float(r["_size"]) if "_size" in r and np.isfinite(r["_size"]) else size_mult(acc.get("size_by_agreement"), r.get("agreement"))
            n = order_shares(sized(acc, sz), eq, avail, float(r["close"]) * (1 + half_cost), float(r["_stop"]), eq / maxp * sz)
            if n <= 0:  # 単元（100株）で買えない値段・損失の上限で1単元も買えない
                skipped += 1
                continue
            entry = float(r["entry"])
            if cap_sec:
                secs.append(r["sector"])
            pending.append(dict(code=r["code"], ci=cix[r["code"]], shares=n, entry=entry, stop=float(r["_stop"]), sector=r.get("sector"),
                                exit_i=i + int(r["exit_days"]), exit_px=entry * (1 + float(r["ret"])),
                                nofill=bool(r["_nofill"]) if "_nofill" in r else False))
            held.add(r["code"])
            avail -= n * float(r["close"]) * (1 + half_cost)
            n_new -= 1
    eq = pd.Series(dict(curve))
    tr = pd.DataFrame(trades, columns=["date", "net", "pnl"])
    return dict(equity=eq, trades=tr, skipped=skipped, exposure=pd.Series(expo, index=eq.index))


def after_tax(eq: pd.Series, rate: float = 0.20315) -> float:
    """税引き後の年率の目安。年ごとの利益に課税（損失は確定申告をすれば3年まで繰り越せる）し、
    納めた税金の分は翌年以降の元手から減らして複利で計算する。"""
    if len(eq) < 2:
        return float("nan")
    after, carry = float(eq.iloc[0]), []  # carry: (年, 繰越損失の割合でなく金額)
    prev = float(eq.iloc[0])
    for y, g in eq.groupby(eq.index.year):
        r = float(g.iloc[-1]) / prev - 1
        prev = float(g.iloc[-1])
        gain = after * r
        after += gain
        carry = [(yy, a) for yy, a in carry if y - yy <= 3]
        if gain < 0:
            carry.append((y, -gain))
            continue
        for k, (yy, a) in enumerate(carry):
            use = min(gain, a)
            gain -= use
            carry[k] = (yy, a - use)
        carry = [(yy, a) for yy, a in carry if a > 0]
        after -= gain * rate
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return float((after / float(eq.iloc[0])) ** (1 / max(years, 1e-9)) - 1)


def _stats(eq: pd.Series, trades: pd.DataFrame | None = None, exposure: pd.Series | None = None) -> dict:
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    dd = (eq / eq.cummax() - 1).min()
    ends = eq.groupby(eq.index.year).last()
    yearly = ends / np.r_[eq.iloc[0], ends.to_numpy()[:-1]] - 1
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / max(years, 1e-9)) - 1)
    r = eq.pct_change().dropna()
    down = r[r < 0].std()
    out = dict(cagr=cagr, max_dd=float(dd),
               total=float(eq.iloc[-1] / eq.iloc[0] - 1), after_tax=after_tax(eq), worst_year=float(yearly.min()),
               # リスクあたりの成績（日次、無リスク金利は0とみなす）。Calmar = 年率 ÷ 最大下落の大きさ
               sharpe=float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 1 and r.std() > 0 else None,
               sortino=float(r.mean() / down * np.sqrt(252)) if len(r) > 1 and down > 0 else None,
               calmar=float(cagr / abs(dd)) if dd < 0 else None)
    if trades is not None and len(trades):
        pnl = trades["pnl"] if "pnl" in trades else pd.Series(dtype=float)
        gain, loss = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
        out.update(trades=int(len(trades)), win=float((trades["net"] > 0).mean()), avg=float(trades["net"].mean()),
                   per_year=float(len(trades) / max(years, 1e-9)), profit_factor=float(gain / loss) if loss > 0 else None)
    if exposure is not None and len(exposure):
        out["exposure"] = float(exposure.mean())
    return out


def period_stats(res: dict, start: str) -> dict:
    """simulate の結果のうち start 以降だけの成績（資産はその日を起点に測り直す）。"""
    eq, tr, ex = res["equity"], res["trades"], res.get("exposure")
    k = eq.index >= pd.Timestamp(start)
    return _stats(eq[k], tr[tr["date"] >= pd.Timestamp(start)], ex[ex.index >= pd.Timestamp(start)] if ex is not None else None)


def outlook(eq: pd.Series, n: int = 4000, seed: int = 0) -> dict:
    """実運用の見込みの幅: 週ごとの損益を13週（四半期）のまとまりで並べ替えて、1年後・3年後の分布を作る。
    過去の検証は実際より良く見えやすいので、年率を半分と仮定した「控えめ」も出す。"""
    w = eq.resample("W-FRI").last().dropna().pct_change().dropna().to_numpy()
    if len(w) < 60:
        return {}
    rng = np.random.default_rng(seed)
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / max(years, 1e-9)) - 1
    out = {}
    for label, r in (("tested", w), ("conservative", w - max(cagr, 0) / 2 / 52)):
        for yrs in (1, 3):
            res, dds = np.empty(n), np.empty(n)
            for k in range(n):
                idx = np.concatenate([np.arange(st, st + 13) for st in rng.integers(0, len(r) - 13, size=4 * yrs + 1)])[:52 * yrs]
                x = np.cumprod(1 + r[idx])
                res[k], dds[k] = x[-1] - 1, (x / np.maximum.accumulate(x) - 1).min()
            out[f"{label}_{yrs}y"] = dict(median=float(np.median(res)), p10=float(np.quantile(res, 0.1)),
                                         p90=float(np.quantile(res, 0.9)), loss=float((res < 0).mean()), dd20=float((dds <= -0.2).mean()))
    return out


SEED_FILE = "stop_seeds.json"  # 止める線の1段目に使う「複数の種の最悪の最大下落」（ジャーナル §117。12/8 からは提案用の risk.stop_lines_auto だけが読む。本番の線には使わない）
STOP_SEEDS = 7  # 乱数の種 42〜48。42 は本番の過去ペーパートレードと同じ種


def weekly_curve(s: pd.Series) -> list:
    """週（金曜）の最後の資産を整数に丸めた [[日付, 値], ...]（backtest.json の curve と同じ形）"""
    return [[d.strftime("%Y-%m-%d"), round(float(v))] for d, v in s.resample("W-FRI").last().dropna().items()]


def random_equity(preds: pd.DataFrame, cal: pd.DatetimeIndex, cfg: dict) -> pd.Series:
    """同じ候補から乱数で選ぶ口座を5回回した資産の平均（backtest.run の比べる相手）"""
    rnd = [simulate(preds, cal, cfg, "random", seed=s)["equity"] for s in range(5)]
    return pd.concat(rnd, axis=1).mean(axis=1)


def curve_check(curve: list, bt: dict, key: str = "ai") -> dict:
    """種42 の週の資産（key="random" ならランダム）が backtest.json の curve と同じか（§137）。終わりの日・週の数・最大の相対差"""
    a = pd.Series({d: float(v) for d, v in curve})
    b = pd.Series({d: float(v) for d, v in (bt.get("curve") or {}).get(key) or []})
    j = a.index.intersection(b.index)
    rel = float((a[j] / b[j] - 1).abs().max()) if len(j) else float("nan")
    same = bool(len(a) == len(b) == len(j) and len(j) > 0 and a.index[-1] == b.index[-1] and rel <= 1e-6)
    return dict(match=same, weeks=int(len(a)), weeks_backtest=int(len(b)), end=a.index[-1] if len(a) else None,
                end_backtest=bt.get("end"), max_rel_diff=rel)


def seed_drawdowns(cfg: dict, ds: pd.DataFrame, seeds: int = STOP_SEEDS) -> dict:
    """本番と同じ設定の過去ペーパートレードを、乱数の種だけ変えて回し、種ごとの最大下落と最悪の値を返す（§117）。
    1つの種は本番の過去ペーパートレード1回と同じ手間（クラウドで約18分）。結果は data/stop_seeds.json に保存する。"""
    from .pool import POOL_VERSION
    from .snapshot import log_fp
    log_fp(ds, "stop-seeds")  # 学習・判定に使うデータの指紋をログと台帳に（挙動は変えない）
    bc = cfg["backtest"]
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    rows, curves, rnd_curve = [], {}, None
    for k in range(seeds):
        p = dict(learner.model_params(cfg), random_state=42 + k)
        pr = walk_forward(cfg, ds, bc["start_year"], params=p)
        pr = with_sectors(with_stops(pr[pr["complete"]], cfg), cfg)
        cal = m.index[m.index >= pr["date"].min()]
        r = simulate(pr, cal, cfg, "ai")
        st, si = _stats(r["equity"], r["trades"]), period_stats(r, BASE_START)
        rows.append(dict(seed=42 + k, cagr=st["cagr"], max_dd=st["max_dd"], worst_year=st["worst_year"], trades=st["trades"],
                         since_cagr=si["cagr"], since_max_dd=si["max_dd"]))
        curves[str(42 + k)] = weekly_curve(r["equity"])  # §137: 見張り（upkeep.edge_report）の7本の判定に使う
        if rnd_curve is None:  # ランダムは AI の種によらない（prob を使わない）ので1回だけ。backtest.run と同じ5回の平均
            rnd_curve = weekly_curve(random_equity(pr, cal, cfg))
        log.info("  止める線の種 %d: 年率 %+.1f%%・最大下落 %.1f%%（2019年〜 %+.1f%%・%.1f%%）", 42 + k, st["cagr"] * 100,
                 st["max_dd"] * 100, si["cagr"] * 100, si["max_dd"] * 100)
        cal_end = str(cal[-1].date())
    check = None
    try:  # 種42 は本番の過去ペーパートレード（backtest.json）と同じ種・同じ道具なので、一致するはず
        bt = json.loads((cfg["data"]["db_path"].parent / "backtest.json").read_text())
        check = curve_check(curves.get("42") or [], bt)
        check["random_match"] = curve_check(rnd_curve or [], bt, "random")["match"]
        log.info("  種42 と backtest.json: %s", "一致" if check["match"] else f"不一致（{check}）")
    except Exception as e:
        log.warning("  種42 と backtest.json を比べられません: %s", e)
    out = dict(created=pd.Timestamp.now(tz="Asia/Tokyo").isoformat(timespec="seconds"), pool_version=POOL_VERSION,
               end=cal_end, seeds=rows, worst_dd=min(r["max_dd"] for r in rows), curves=curves, random=rnd_curve, check=check)
    (cfg["data"]["db_path"].parent / SEED_FILE).write_text(json.dumps(out, ensure_ascii=False, default=float))
    from .risk import write_proposal
    write_proposal(cfg)  # 自動計算の線は提案として別のファイルに（本番の線は config の固定値、12/8 ユーザーの決定）
    return out


def run(cfg: dict, ds: pd.DataFrame, preds: pd.DataFrame | None = None) -> dict:
    bc = cfg["backtest"]
    from .snapshot import log_fp
    log_fp(ds, "backtest")  # 学習・判定に使うデータの指紋をログと台帳に（挙動は変えない）
    if preds is None:
        preds = walk_forward(cfg, ds, bc["start_year"])
        preds = preds[preds["complete"]]
    preds = with_sectors(with_stops(preds, cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    cal = m.index[m.index >= preds["date"].min()]
    ai = simulate(preds, cal, cfg, "ai")
    rnd_eq = random_equity(preds, cal, cfg)
    index = m.reindex(cal).ffill() / m.reindex(cal).ffill().iloc[0] * cfg["paper_trading"]["capital_jpy"]

    eq = ai["equity"]
    years = []
    for y, g in eq.groupby(eq.index.year):
        prev = eq[eq.index.year < y]
        start = prev.iloc[-1] if len(prev) else eq.iloc[0]
        t = ai["trades"][ai["trades"]["date"].dt.year == y]
        tp = index[index.index.year == y]
        tprev = index[index.index.year < y]
        rp = rnd_eq[rnd_eq.index.year == y]
        rprev = rnd_eq[rnd_eq.index.year < y]
        crisis_days = preds.loc[preds["date"].dt.year == y].groupby("date")["crisis"].first()
        evs = sorted({e.name for e in regimes.EVENTS if e.kind == "crisis" and e.start[:4] <= str(y) <= e.end[:4]})
        years.append(dict(
            year=int(y), era=str(regimes.era_of([pd.Timestamp(f"{y}-06-30")])[0]),
            ai=float(g.iloc[-1] / start - 1),
            random=float(rp.iloc[-1] / (rprev.iloc[-1] if len(rprev) else rnd_eq.iloc[0]) - 1),
            index=float(tp.iloc[-1] / (tprev.iloc[-1] if len(tprev) else index.iloc[0]) - 1),
            trades=int(len(t)), win=float((t["net"] > 0).mean()) if len(t) else None,
            crisis_share=float(crisis_days.mean()) if len(crisis_days) else 0.0, events=evs))
    # 平常時/危機局面での1取引あたり成績（AIが選んだ取引）
    weekly = lambda s: [[d.strftime("%Y-%m-%d"), round(float(v))] for d, v in s.resample("W-FRI").last().dropna().items()]
    pc = cfg["paper_trading"]
    res = dict(
        start=str(cal[0].date()), end=str(cal[-1].date()), cost=cfg["research"]["cost"],
        account=dict(capital=pc["capital_jpy"], max_positions=pc["max_positions"], picks_per_day=pc["picks_per_day"],
                     risk_per_trade=pc.get("risk_per_trade"), lot_size=pc["lot_size"], skipped=ai["skipped"]),
        stats=dict(ai=_stats(eq, ai["trades"], ai["exposure"]), random=_stats(rnd_eq), index=_stats(index)),
        years=years, curve=dict(ai=weekly(eq), random=weekly(rnd_eq), index=weekly(index)),
        crisis_periods=[dict(name=e.name, start=e.start, end=e.end) for e in regimes.EVENTS if e.kind == "crisis"],
    )
    # 比べる基準の期間: 2018-10 に売買単位が100株に統一されるまでは1,000株単位の銘柄が多く、それ以前の検証は実際より良く見える（ジャーナル 77）
    res["since"] = dict(start=BASE_START, ai=period_stats(ai, BASE_START),
                        index=_stats(index[index.index >= pd.Timestamp(BASE_START)]))
    # 取引コストの見積もりを変えた場合（往復 0.1% 違うと年率が約4ポイント動く。実際の約定とのずれは fills.py で測る）
    res["costs"] = []
    for c in COST_SCENARIOS:
        r = ai if abs(c - cfg["research"]["cost"]) < 1e-12 else simulate(preds, cal, cfg, "ai", cost=c)
        res["costs"].append(dict(cost=c, all=_stats(r["equity"], r["trades"]), since=period_stats(r, BASE_START)))
    res["gate"] = cfg["paper_trading"].get("gate")
    res["outlook"] = outlook(eq)
    try:  # 参考: 資金の一部（設定が無ければ30%）を指数に固定し、残りをAIで運用した場合
        from . import core
        ix = core.load_indices(cfg)
        if ix is not None:
            sh = core.share(cfg) or 0.3
            R = core.index_returns_jpy(ix, eq.index)
            res["core"] = dict(share=sh, active=core.share(cfg) > 0, rows=[
                dict(name=k, stats=_stats(core.combined(eq, R[k], sh)), alone=_stats((1 + R[k]).cumprod())) for k in R])
    except Exception as e:
        log.warning("指数との組み合わせの計算に失敗: %s", e)
    from .health import expectation
    res["expect"] = expectation(ai["trades"])  # 実際のペーパートレードが想定どおりかの判定に使う（health.py）
    from .forward import reference
    res["forward_ref"] = reference(preds, ds)  # 全候補の順位の質の前向きの答え合わせで比べる、過去の週ごとの値（forward.py）
    (cfg["data"]["db_path"].parent / "backtest.json").write_text(json.dumps(res, ensure_ascii=False))
    from .risk import write_proposal
    write_proposal(cfg)  # 自動計算の線は提案として別のファイルに（本番の線は config の固定値、12/8 ユーザーの決定）
    res["_preds"], res["_cal"] = preds, cal
    log.info("過去ペーパートレード: 年率 %+.1f%%（ランダム %+.1f%% / 日経平均 %+.1f%%）最大下落 %.1f%%",
             res["stats"]["ai"]["cagr"] * 100, res["stats"]["random"]["cagr"] * 100,
             res["stats"]["index"]["cagr"] * 100, res["stats"]["ai"]["max_dd"] * 100)
    return res
