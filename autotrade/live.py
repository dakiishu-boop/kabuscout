"""毎日の自動運用（今は仮想の口座＝ペーパートレード。証券口座ができたら brokers/ の実口座に差し替える）。

kabuscout の毎日の実行（株価の更新）の後に動かす:
  1) 前回の続きの営業日から今日まで、1日ずつ: 分割の反映 → 前日の注文を寄付で約定 → 終値で評価
  2) 今日の引けのデータでAIの点数を付け、strategy.decide で翌営業日の寄付の注文を作る（バックテストと同じ関数）
  3) 安全装置（risk.RiskGuard）を通った注文だけを出す
  4) 状態（data/autotrade/state.json）・毎日の記録・レポートを保存し、設定があれば Discord に送る

AI は weekly に学び直す（train。全期間のデータで最終のモデルを作る）。モデルが無い・古いときは daily の中で学ぶ。
"""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data as D
from . import features as F
from . import model as M
from .blend import Sleeve, index_levels
from .broker import PaperBroker
from .risk import RiskGuard, RiskLimits
from .sim import _Row
from .strategy import Params, decide

log = logging.getLogger(__name__)
JST = timezone(timedelta(hours=9))
CONFIG = Path(__file__).with_name("config.yaml")
# 口座の状態ファイルの版。2（2026-11-28）: 株価が揃っていない最新日を使わない。
# 1 の口座は、深夜の実行で株価が3/3694銘柄しか届いていない日のデータで判断していた（候補が1銘柄だけになった）ので、
# 一度だけ作り直す（元のファイルは state_*.v1.json として残す）
STATE_VERSION = 2


def load_settings(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def state_dir(cfg: dict) -> Path:
    d = Path(cfg["data"]["db_path"]).parent / "autotrade"
    d.mkdir(parents=True, exist_ok=True)
    return d


def params_of(s: dict) -> Params:
    return Params(**s["strategy"])


# ---------------------------------------------------------------- model
def train(cfg: dict, s: dict, end: pd.Timestamp | None = None) -> dict:
    """全期間のデータで最終のモデルを作って保存する。end: この日までのデータだけを使う（株価が揃っていない最新日を除く）"""
    import joblib
    hs = s["model"]["horizons"]
    ds, _, _ = D.build(cfg, horizons=hs, end=end.strftime("%Y-%m-%d") if end is not None else None)
    feats = F.FEATURES
    bundle = dict(features=feats, horizons=hs, models={}, trained=datetime.now(JST).isoformat(timespec="seconds"),
                  data_through=str(ds["date"].max().date()))
    k = s["model"].get("sample_every", 3)
    for H in hs:
        tr = ds[ds["elig"]]
        # 学習に使う日を k 日おきに間引き、間引き方（0〜k−1日目から）を変えた k 個のモデルの平均にする（研究の s_ens と同じ）
        bundle["models"][H] = [m for off in range(k) for m in M.fit(tr, feats, f"y{H}", s["model"].get("params"),
                                                                      seeds=tuple(range(s["model"].get("seeds", 1))),
                                                                      sample_every=k, offset=off)]
        log.info("モデル H=%d を学習（%d行・%d個の平均）", H, int(tr[f"y{H}"].notna().sum()), len(bundle["models"][H]))
    joblib.dump(bundle, state_dir(cfg) / "model.joblib")
    return bundle


def load_model(cfg: dict, s: dict, max_age_days: int = 8, end: pd.Timestamp | None = None):
    import joblib
    p = state_dir(cfg) / "model.joblib"
    if p.exists():
        b = joblib.load(p)
        age = datetime.now(JST) - datetime.fromisoformat(b["trained"])
        if age.days < max_age_days and b["horizons"] == s["model"]["horizons"]:
            return b
        log.info("モデルが古い（%d日前）ので学び直します", age.days)
    return train(cfg, s, end)


def score(bundle: dict, rows: pd.DataFrame) -> pd.Series:
    """各 H のモデルの予測を、その日の中での順位にして平均する（研究の s_mix と同じ）。"""
    parts = []
    for H, models in bundle["models"].items():
        p = pd.Series(M.predict(models, rows, bundle["features"]), index=rows.index)
        parts.append(p.groupby(rows["date"]).rank(pct=True))
    return pd.concat(parts, axis=1).mean(axis=1)


# ---------------------------------------------------------------- daily
def _busdays_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """a の日から b の前の日までの東証の営業日の数（a が営業日なら、次の営業日との間は 1）。祝日・年末年始は数えない。"""
    from kabuscout.pipeline import is_trading_day
    return sum(is_trading_day(a.date() + timedelta(days=k)) for k in range((b.date() - a.date()).days))


def usable_end(cfg: dict) -> tuple[pd.Timestamp, str]:
    """使ってよいデータの最終日と、最新日を除いたときの注意書き。
    kabuscout の毎日の実行と同じ判定（kabuscout.pipeline._usable_date: 全銘柄の8割以上の株価が揃っている最新日）。
    GitHub の定時実行が深夜にずれると、Yahoo の最新日の足が数銘柄分しか無いことがある（2026-11-25 は 2/3694、11-27 は 3/3694）。"""
    from kabuscout.data import PriceStore
    from kabuscout.pipeline import _cutoff, _usable_date
    store = PriceStore(cfg["data"]["price_dir"])
    proxy = cfg["universe"]["market_proxy"]
    p_last = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index[-1]
    # 最新日は「どれかの銘柄に株価がある最後の日」（2026-11-27 は日経平均（^N225）に無く、3銘柄だけにあった）
    c = store.load(start=(p_last - pd.Timedelta(days=40)).strftime("%Y-%m-%d"), fields=["close"])["close"]
    cnt = c.notna().sum(axis=1)
    cnt = cnt[(cnt > 0) & (cnt.index <= _cutoff())]  # JST 15:40 前は当日の途中経過の足を使わない（kabuscout と同じ）
    last = cnt.index[-1]
    end = _usable_date(store, last)
    note = ""
    if end < last:
        note = (f"⚠️ {last.date()} の株価がまだ揃っていない（{int(cnt.iloc[-1])}/{int(cnt.max())}銘柄・Yahoo）ため、"
                f"{end.date()} までのデータで判断しました。{last.date()} の分は、揃ってから次の実行で処理します")
    return end, note


def daily(cfg: dict, s: dict, notify: bool = True, today: pd.Timestamp | None = None) -> dict:
    """本番の口座（state.json）と、比較用の口座（config の shadow_accounts。state_<名前>.json）を同じデータで1日進める。
    比較用の口座は売買の形だけが違い、AIの点数は共通。通知は本番の口座のレポートに比較用の口座の1行を足して送る。
    株価が揃っていない最新日は使わない（usable_end）。新しく処理した営業日が無い実行（同じ日の2回目など）は通知しない。"""
    end, note = usable_end(cfg)
    notices = [dict(kind="data", text=note.removeprefix("⚠️ "))] if note else []  # 通知のカード用（note と同じ中身）
    start = (end - pd.Timedelta(days=900)).strftime("%Y-%m-%d")  # 特徴量に1年強の履歴が要る（データの最終日から数える）
    ds, market, masks = D.build(cfg, horizons=(), start=start, end=end.strftime("%Y-%m-%d"))
    proxy = cfg["universe"]["market_proxy"]
    mk = masks["mkt"]
    # 判断する日（暦の最後の日）に日経平均の値が無い: 新規の買い注文だけ出さない（手仕舞い・損切りは通常どおり）。前の日の値では判断しない
    proxy_missing = bool(len(mk)) and not np.isfinite(float(mk.iloc[-1]))
    cache: dict = {"end": end, "proxy_missing": proxy_missing}
    if proxy_missing:
        pm = (f"⚠️ 日経平均（{proxy}）の {mk.index[-1].date()} の値がありません。新規の買い注文は出していません"
              f"（手仕舞い・損切りの注文は通常どおり）。前の日の値で埋めて判断はしていません")
        log.warning(pm)
        note = f"{note}\n{pm}" if note else pm
        notices.append(dict(kind="proxy", text=pm.removeprefix("⚠️ ")))
    for kind, t in (("alerts", _danger_problem(cfg, mk.index[-1]) if len(mk) else ""), ("unsent", _unsent(cfg))):
        if t:
            log.warning(t)
            note = f"{note}\n⚠️ {t}" if note else f"⚠️ {t}"
            notices.append(dict(kind=kind, text=t))
    rep = _account(cfg, s, params_of(s), "state.json", "report", ds, market, cache, today)
    rep["notices"] += notices
    rep["proxy_missing"] = proxy_missing
    if cache.get("late"):
        log.warning(cache["late"])
        note = f"{note}\n⏸ {cache['late']}" if note else f"⏸ {cache['late']}"
        rep["notices"].append(dict(kind="late", text=cache["late"]))
    if note:
        head, _, rest = rep["text"].partition("\n")
        rep["text"] = f"{head}\n{note}\n{rest}"
    for name, diff in (s.get("shadow_accounts") or {}).items():
        try:
            diff = dict(diff)
            risk = diff.pop("risk", None)  # 比較用の口座ごとの安全装置（無ければ本番と同じ）
            base = dict(s.get("risk", {}))
            if risk and "kill_drawdown" in risk and "review_drawdown" not in risk:
                base.pop("review_drawdown", None)  # 2段目だけ口座ごとに決めたら、1段目はそこから10ポイント浅い所（§113）
            s2 = {**s, "risk": {**base, **(risk or {})}}
            r = _account(cfg, s2, Params(**{**s["strategy"], **diff}), f"state_{name}.json", f"report_{name}", ds, market, cache, today)
            line = (f"比較用の口座「{name}」（{diff}）: 資産 {r['equity']:,.0f}円（{r['equity'] / s['account']['capital'] - 1:+.1%}）・"
                    f"保有 {len(r['positions'])}銘柄・翌朝の注文 {len(r['orders'])}件")
            rep["text"] += "\n" + line
            rep.setdefault("shadows", {})[name] = dict(equity=r["equity"], positions=r["positions"], orders=r["orders"],
                                                       since=r["since"], halted=r["halted"], dd_review=r["dd_review"],
                                                       notices=[n for n in r["notices"] if n["kind"] in ("index", "rebalance", "new", "moved")])
        except Exception as e:  # 比較用の口座が失敗しても本番の口座は止めない
            log.warning("比較用の口座 %s の処理に失敗: %s", name, e)
            rep.setdefault("shadow_failed", []).append(name)
    if cache.get("late") and not any(n["kind"] == "late" for n in rep["notices"]):  # 本番の口座の後で時間帯の外になった
        rep["notices"].append(dict(kind="late", text=f"比較用の口座: {cache['late']}"))
    sd = state_dir(cfg)
    rep["prev"] = _prev(sd / "report.json", rep["date"])  # 上書きする前に読む（カードの前日比）
    (sd / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (sd / "report.md").write_text(rep["text"])
    # 新しい営業日が来ないまま日が経った（データが揃わない日が続いている）ときは、毎回知らせる（黙って止まらないように）
    age = _busdays_between(end, today or pd.Timestamp(datetime.now(JST).date()))
    stale = age > s.get("risk", {}).get("data_max_age_days", 3)
    if stale:
        head, _, rest = rep["text"].partition("\n")
        rep["text"] = f"{head}\n⚠️ 使える最新の株価が {end.date()}（{age}営業日前）のまま。新しい営業日を処理できていません\n{rest}"
        rep["notices"].append(dict(kind="stale", text=f"使える最新の株価が {end.date()}（{age}営業日前）のまま。新しい営業日を処理できていません"))
    rep["stale"] = stale
    print(rep["text"])
    rep["late"] = bool(cache.get("late"))
    if notify and (rep.get("new_day") or stale or rep["late"]):
        _mark_unsent(cfg, rep["date"], send(cfg, rep))
    elif notify:
        log.info("新しく処理した営業日が無いので、通知は送りません（同じ日の2回目以降の実行）")
    return rep


def _prev(path: Path, date: str) -> dict | None:
    """前回の report.json の資産と日付。無い・読めない・同じ日（か後の日）なら None（前日比を出さない）。"""
    try:
        old = json.loads(path.read_text())
        d, eq = str(pd.Timestamp(old["date"]).date()), float(old["equity"])
        return dict(date=d, equity=eq) if d < date and np.isfinite(eq) else None
    except Exception:
        return None


def _account(cfg: dict, s: dict, p: Params, state_name: str, report_name: str, ds, market, cache: dict,
             today: pd.Timestamp | None) -> dict:
    sd = state_dir(cfg)
    st_path = sd / state_name
    cal = market.cal
    cix = {c: j for j, c in enumerate(market.codes)}
    st, made = json.loads(st_path.read_text()) if st_path.exists() else None, ""  # made: 口座を新しく作ったときの知らせ
    if st is not None and st.get("version", 1) < STATE_VERSION:
        old = st_path.with_name(st_path.stem + ".v1.json")
        st_path.replace(old)
        log.warning("口座 %s は前の版（株価が揃っていない日も使っていた）で作られたので作り直します（元のファイルは %s）",
                    state_name, old.name)
        st = None
    if st is not None:
        b = PaperBroker.from_dict(st["broker"])
        guard = RiskGuard(RiskLimits(**s.get("risk", {})), **st.get("guard", {}))
    else:
        st = dict(version=STATE_VERSION, last_date=None, since_reb=10 ** 6, equity=[], peak=s["account"]["capital"], log=[])
        b = PaperBroker(s["account"]["capital"], p.cost, p.lot)
        guard = RiskGuard(RiskLimits(**s.get("risk", {})))
        made = (f"口座の記録（{state_name}）が無いので、資金 {s['account']['capital']:,}円の新しい口座を作りました。"
                "新しい口座を足した日でなければ、前の記録が消えています（前の分は、非公開の控えの autotrade/ に残っています）")
        log.warning(made)
    last = pd.Timestamp(st["last_date"]) if st["last_date"] else cal[-2]
    todo = [i for i, d in enumerate(cal) if d > last]
    events, items = [], []  # items: events と同じ出来事を、文章ではなく値で持つ（通知のカード用。autotrade/card.py）
    # 指数の部分（AIと指数を組み合わせた口座だけ。autotrade/blend.py。過去の検証と同じ Sleeve を使う。毎日の運用では税はかけない）
    sleeve, lvl, index_note = None, None, ""
    if p.index_share > 0 or p.tax_ai > 0:  # 過去の検証（sim.run）と同じ条件で Sleeve を作る（税だけのときも）
        sleeve = Sleeve.from_dict(st["sleeve"]) if st.get("sleeve") else Sleeve(p.index_share, p.tax_ai)
        sleeve.share, sleeve.tax = p.index_share, p.tax_ai
    if p.index_share <= 0 and sleeve is not None:
        lvl = np.ones(len(cal))  # 指数を持たない口座は値段1（口数0）として税の計算だけに使う
    elif p.index_share > 0:
        lvl, src = _index_levels(cfg, cal, p.index_name, cache)
        if lvl is None:
            index_note = f"⚠️ 指数（{p.index_name}）のデータを取れませんでした。指数の部分は前回の値のまま"
        else:
            lag = (cal[-1] - pd.Timestamp(src[-1])).days if src[-1] == src[-1] else 999
            if lag > 5:  # 米国の終値は日本の翌営業日に入る。連休を見込んでも5日を超えたら古い
                index_note = f"⚠️ 指数（{p.index_name}）のデータが古い（{pd.Timestamp(src[-1]).date()} の値）。届けば口数から正しい値に追いつく"
    def idx_val(i):
        if sleeve is None:
            return 0.0
        if lvl is None or not lvl[i] == lvl[i]:
            return float(st.get("sleeve_value", 0.0))
        return sleeve.value(float(lvl[i]))
    if not todo:
        log.info("新しい営業日のデータがありません（最新 %s）", cal[-1].date())
    for i in todo:
        d = cal[i].strftime("%Y-%m-%d")
        if sleeve is not None and lvl is not None:  # 年の最初の営業日の寄付の前: 比率を戻す（同じ年に2回はしない）
            prev = _Row(market.close[i - 1], cix) if i > 0 else None
            n0 = len(sleeve.events)
            sleeve.new_year(cal[i].year, b, b.equity(prev) if prev is not None else b.cash(), float(lvl[i]), d)
            events += sleeve.events[n0:]
            items += [dict(date=d, kind="rebalance" if "指数の比率を戻す" in e else "tax", text=e.removeprefix(f"{d} ")) for e in sleeve.events[n0:]]
        sp = market.splits[i]
        ratios = {c: float(sp[cix[c]]) for c in {*b.positions(), *(o.code for o in b.open_orders())}
                  if c in cix and sp[cix[c]] == sp[cix[c]] and sp[cix[c]] not in (0, 1)}
        if ratios:
            b.apply_splits(ratios)
            events.append(f"{d} 分割・併合を反映: {ratios}")
            items.append(dict(date=d, kind="split", ratios=ratios))
        before = [replace(o) for o in b.open_orders()]
        fills = b.execute_open(d, _Row(market.open[i], cix))
        for it in _unfilled(before, fills, b, _Row(market.open[i], cix), d):  # 約定しなかった・減った注文も残す
            events.append(f"{d} {'買い' if it['side'] == 'buy' else '売り'} {it['code']} {it['shares']}株 {it['text']}")
            items.append(it)
        for f in fills:
            events.append(f"{d} 約定 {f.side} {f.code} {f.shares}株 @{f.raw_px:,.1f}" +
                          (f" 損益 {f.pnl:+,.0f}円（{f.net:+.1%}）{f.reason}" if f.side == "sell" else f" {f.reason}"))
            items.append(_fill_item(f, "fill"))
        if market.div is not None and b.positions():  # 権利落ち日の配当（税引き後。過去の検証の dividends=True と同じ）
            payers = [c for c in b.positions() if c in cix and market.div[i, cix[c]] > 0]
            got = b.add_dividends({c: float(market.div[i, cix[c]]) for c in b.positions() if c in cix})
            if got > 0:
                events.append(f"{d} 配当 {got:,.0f}円（税引き後）")
                items.append(dict(date=d, kind="dividend", yen=float(got), codes=payers))
        lc = st.setdefault("last_close", {})
        for c in list(b.positions()):
            v = market.close[i, cix[c]] if c in cix else float("nan")
            if v == v:
                lc[c] = float(v)
            elif c in lc:  # 6営業日以上値段が無い（上場廃止など）: 最後の終値で現金にする（バックテストと同じ）
                f = b.force_sell(d, c, lc.pop(c), "値段の途切れ（上場廃止など）")
                events.append(f"{d} {c} を最後の終値 {f.raw_px:,.1f} で現金化（値段の途切れ）")
                items.append(_fill_item(f, "cash_out"))
        eq = b.mark(_Row(market.close[i], cix)) + idx_val(i)
        st["equity"].append([d, round(eq)])
        st["peak"] = max(st["peak"], eq)
        st["since_reb"] += 1
        st["last_date"] = d
    # 翌営業日の注文（最新日の引けのデータで判断）
    orders, blocked, asked, moved = [], {}, [], []
    i = len(cal) - 1
    crow = _Row(market.close[i], cix)
    eq = b.equity(crow) + idx_val(i)
    if todo and todo[-1] == i:
        reb = st["since_reb"] >= p.rebalance_every
        rows = ds[ds["date"] == cal[i]]
        if reb and len(rows):
            if "scores" not in cache:  # AIの点数はすべての口座で共通（1日に1回だけ計算）
                bundle = load_model(cfg, s, end=cache.get("end"))
                cache["scores"] = dict(zip(rows["code"], score(bundle, rows)))
            scores = cache["scores"]
            elig = set(rows.loc[rows["elig"], "code"])
        else:
            scores, elig, reb = {c: 0.0 for c in b.positions()}, set(), False
        weak = bool(market.weak_ma.get(p.regime_ma, market.weak)[i]) if p.regime_ma else False
        no_proxy = bool(cache.get("proxy_missing"))
        if no_proxy:  # 日経平均が欠けた日: 地合いは分からないので減らさない（地合いの売りは出さない）
            weak = False
        danger = _danger(cfg)  # 監理・整理銘柄と上場廃止予定（kabuscout の毎日の実行が JPX から取って保存したもの）
        elig -= set(danger)
        orders = decide(b, scores, elig, crow, reb, weak, p,
                        _Row(market.turn20[i], cix) if market.turn20 is not None else None)
        if no_proxy:  # 新規の買いだけ外す。順位は普段どおり全部の候補の中で付ける（順位低下・損切の売りは通常どおり）
            orders = [o for o in orders if o.side != "buy"]
        have = {o.code for o in orders}
        from .broker import Order
        orders += [Order(c, "sell", ps.shares, crow.get(c) or ps.entry_px, danger[c]) for c, ps in b.positions().items()
                   if c in danger and c not in have]  # 持っている銘柄が上場廃止の恐れになったら翌朝売る
        asked = list(orders)  # 安全装置を通す前の注文（止めた注文の売り買いと株数をカードに書くため）
        now = today or pd.Timestamp(datetime.now(JST).date())
        age = _busdays_between(cal[i], now)
        prev = {o.code: _prev_close(market, i, cix[o.code]) for o in orders if o.code in cix}  # 今日の終値とくらべると差はいつも0になる
        orders, blocked = guard.check(orders, eq, st["peak"], prev, age)
        late = _late(cache) if orders else ""  # 出す注文があるときだけ、注文を出す直前にもう一度、時間帯を確かめる（kabuscout と同じ時間帯、§128）
        if late:
            blocked = {**blocked, **{o.code: "時間帯の外（注文の直前の確認）" for o in orders}}
            orders = []
        waiting = {(o.code, o.side) for o in b.open_orders()}  # 寄付の値段が無くて持ち越した売り。同じ売りを重ねて出さない
        new = [o for o in orders if (o.code, o.side) not in waiting]
        taken = {id(o) for o in b.submit(new)}
        for o in new:
            if id(o) not in taken:  # 分割・併合で100株単位でなくなった保有など
                blocked = {**blocked, o.code: f"{p.lot}株単位でないので出せない"}
        orders = [o for o in orders if o.code not in blocked]
        moved = [f"{o.code} の売りは出しましたが、{guard.moved(o, prev)}。本当の急落か、データの誤りかを見てください"
                 for o in orders if o.side == "sell" and guard.moved(o, prev)]
        if reb and age <= guard.limits.data_max_age_days and not no_proxy and not late:
            st["since_reb"] = 0  # 古いデータ・^N225 が欠けた日・時間帯の外で止めた日は入れ替えたことにしない（次の実行でもう一度判断する）
    else:
        orders = list(b.open_orders())  # 新しい営業日が無い: 前回に出した翌朝の注文がそのまま残っている
    st["broker"], st["guard"] = b.to_dict(), guard.to_dict()
    if sleeve is not None:
        st["sleeve"], st["sleeve_value"] = sleeve.to_dict(), idx_val(len(cal) - 1)
    st["log"] = (st.get("log", []) + events)[-500:]
    tmp = st_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    tmp.replace(st_path)
    rep = report(st, b, crow, orders, blocked, events, cal[i], s,
                 index=(p.index_name if p.index_share > 0 else "", idx_val(len(cal) - 1), index_note) if sleeve is not None else None,
                 items=items, asked=asked, days=len(todo), extra=[("new", made)] * bool(made) + [("moved", t) for t in moved])
    rep["new_day"] = bool(todo)
    (sd / f"{report_name}.md").write_text(rep["text"])
    return rep


def _fill_item(f, kind: str) -> dict:
    return dict(date=f.date, kind=kind, side=f.side, code=f.code, shares=f.shares, px=f.raw_px, pnl=f.pnl, net=f.net, reason=f.reason)


def _prev_close(market, i: int, j: int) -> float | None:
    """前の営業日の終値（今日の分割・併合は調整ずみ）。無ければ None。"""
    if i < 1:
        return None
    px, r = float(market.close[i - 1, j]), float(market.splits[i, j])
    px = px / r if r == r and r > 0 else px
    return px if np.isfinite(px) else None


def _unfilled(before, fills, b: PaperBroker, open_px, d: str) -> list[dict]:
    """寄付で約定しなかった・株数が減った注文。broker は黙って消す（買い）か持ち越す（売り）ので、ここで値として残す。"""
    got, left = {(f.code, f.side): f.shares for f in fills}, {(o.code, o.side) for o in b.open_orders()}
    out = []
    for o in before:
        n, px = got.get((o.code, o.side), 0), open_px.get(o.code)
        if o.side == "sell":
            text = "寄付の値段が無く、翌日に持ち越し" if (o.code, "sell") in left else ""
        elif n:
            text = f"現金が足りず {n}株に減らした" if n < o.shares else ""
        else:
            text = "現金が足りず取り消し" if px and px > 0 and np.isfinite(px) else "寄付の値段が無く取り消し"
        if text:
            out.append(dict(date=d, kind="unfilled", side=o.side, code=o.code, shares=o.shares, text=text))
    return out


def _late(cache: dict) -> str:
    """注文を出す直前の時間帯の確認。外なら理由（cache["late"] にも残す）、中なら ""。"""
    from kabuscout import pipeline
    ok, why = pipeline.order_window()
    if ok:
        return ""
    cache["late"] = why + "。注文を出す直前の確認で時間帯の外になったので、新しい注文は出していません（約定・時価評価は済み）"
    return cache["late"]


def report(st, b: PaperBroker, crow, orders, blocked, events, date, s, index=None, items=(), asked=(), days=1, extra=()) -> dict:
    eq = b.equity(crow) + (index[1] if index else 0.0)
    cap = s["account"]["capital"]
    names = _names(s)
    notices = []  # 注意の一覧（通知のカード用）。kind で並べ方を決める
    lines = [f"# 自動売買（ペーパートレード） {date.date()} 引け後",
             f"資産 {eq:,.0f}円（{eq / cap - 1:+.1%}）・現金 {b.cash():,.0f}円・最高値から {eq / st['peak'] - 1:+.1%}"]
    if index and index[0]:
        lines.append(f"うち指数（{index[0]}）{index[1]:,.0f}円・AIの部分 {eq - index[1]:,.0f}円")
        if index[2]:
            lines.append(index[2])
            notices.append(dict(kind="index", text=index[2].removeprefix("⚠️ ")))
    for kind, t in extra:
        lines.append(f"⚠️ {t}")
        notices.append(dict(kind=kind, text=t))
    lim = RiskLimits(**s.get("risk", {}))
    review = bool(st["peak"] > 0 and eq <= st["peak"] * (1 - lim.review))
    if st["guard"].get("halted"):
        t = f"新規の買いを停止中（2段目）: {st['guard']['halt_reason']}（人が戻すまで止まったまま。戻すときの注意は docs/AUTOTRADE.md の「安全装置」）"
        lines.append(f"⚠️ {t}")
        notices.append(dict(kind="halted", text=t))
    elif review:
        t = (f"最高値からの下落が、過去の検証の最悪（−{lim.review:.0%}）に達しました（1段目）。売買は続けたまま、見直す時期です。"
             f"−{lim.kill_drawdown:.0%} で新規の買いを止めます")
        lines.append(f"🟡 {t}")
        notices.append(dict(kind="review", text=t))
    lines.append("\n## 保有")
    for p in sorted(b.positions().values(), key=lambda x: x.code):
        c = crow.get(p.code) or p.entry_px
        lines.append(f"- {p.code} {names.get(p.code, '')} {p.shares}株 取得 {p.entry_px:,.1f} → {c:,.1f}（{c / p.entry_px - 1:+.1%}）{p.entry_date}〜")
    if not b.positions():
        lines.append("- なし")
    lines.append("\n## 翌営業日の寄付の成行注文")
    for o in orders:
        lines.append(f"- {'買い' if o.side == 'buy' else '売り'} {o.code} {names.get(o.code, '')} {o.shares}株（目安 {o.ref_px:,.1f}円・{o.reason}）")
    if not orders:
        lines.append("- なし")
    for code, why in blocked.items():
        lines.append(f"- 安全装置で止めた注文: {code} {why}")
    if events:
        lines.append("\n## 今回の処理")
        lines += [f"- {e}" for e in events[-20:]]
    lines.append("\n※ 仮想の口座の記録です。投資助言ではありません。")
    return dict(date=str(date.date()), equity=eq, cash=b.cash(), peak=st["peak"], halted=st["guard"].get("halted"), dd_review=review,
                positions=[dict(code=p.code, shares=p.shares, entry=p.entry_px) for p in b.positions().values()],
                orders=[dict(code=o.code, side=o.side, shares=o.shares, ref=o.ref_px, reason=o.reason) for o in orders],
                blocked=blocked, text="\n".join(lines), since=st["equity"][0][0] if st["equity"] else None,
                notices=notices + [dict(kind="rebalance", text=e["text"]) for e in items if e["kind"] == "rebalance"],
                card=_card_values(b, crow, blocked, names, cap, index, items, asked, days))


def _card_values(b: PaperBroker, crow, blocked, names, cap, index, items, asked, days) -> dict | None:
    """通知のカード（autotrade/card.py）だけが使う値。作れなくても運用は止めない（None なら今までの文章で送る）。"""
    try:
        want = {o.code: o for o in asked}
        codes = {*b.positions(), *(o.code for o in b.open_orders()), *want, *blocked, *(e["code"] for e in items if "code" in e),
                 *(c for e in items for c in (*e.get("codes", ()), *e.get("ratios", ())))}
        close = {c: crow.get(c) for c in b.positions()}
        return dict(capital=cap, days=days, events=list(items),
                    names={c: names[c] for c in sorted(codes) if names.get(c)},
                    close={c: float(v) for c, v in close.items() if v},
                    index=dict(name=index[0], value=float(index[1])) if index and index[0] else None,
                    blocked=[dict(code=c, name=names.get(c), reason=why, side=want[c].side if c in want else "",
                                  shares=want[c].shares if c in want else 0) for c, why in blocked.items()])
    except Exception as e:
        log.warning("通知のカードの値を作れませんでした（文章の形で送ります）: %r", e)
        return None


def _index_levels(cfg: dict, cal, name: str, cache: dict):
    """指数の値段（円）と元の米国の日付。kabuscout.core.load_indices（取れなければ前回の保存分）から。1日に1回だけ読む。"""
    if "ix" not in cache:
        try:
            from kabuscout import core
            cache["ix"] = core.load_indices(cfg)
        except Exception as e:
            log.warning("指数のデータを読めませんでした: %s", e)
            cache["ix"] = None
    if cache["ix"] is None:
        return None, None
    return index_levels(cache["ix"], cal, name)


def _danger(cfg: dict) -> dict[str, str]:
    p = Path(cfg["data"]["db_path"]).parent / "alerts.json"
    try:
        return json.loads(p.read_text())["codes"] if p.exists() else {}
    except Exception:
        return {}


def _danger_problem(cfg: dict, day: pd.Timestamp) -> str:
    """監理・整理銘柄の一覧が無い・読めない・古いときの説明（kabuscout.freshness と同じ線。休みの日数で誤報しないように、今日ではなく最新の営業日から数える）。"""
    from kabuscout.freshness import ALERTS_MAX_DAYS
    p = Path(cfg["data"]["db_path"]).parent / "alerts.json"
    tail = "。上場廃止のおそれがある銘柄を、買ってしまう・売りそびれることがあります"
    if not p.exists():
        return "監理・整理銘柄の一覧がありません" + tail
    try:
        d = json.loads(p.read_text())
        day0, _ = pd.Timestamp(d["date"]), d["codes"].items()
    except Exception as e:
        return f"監理・整理銘柄の一覧を読めません（{type(e).__name__}）" + tail
    return f"監理・整理銘柄の一覧が {day0.date()} のままです" + tail if (day - day0).days > ALERTS_MAX_DAYS else ""


def _unsent(cfg: dict) -> str:
    """前の通知が届かなかったときの知らせ（_mark_unsent が残したもの）。"""
    p = state_dir(cfg) / "unsent.txt"
    return f"{p.read_text().strip()} の分から、通知が届いていない回があるかもしれません（送るのに失敗した）" if p.exists() else ""


def _mark_unsent(cfg: dict, date: str, ok: bool) -> None:
    """通知を送れなかった最初の日を残し、次に送れたら消す。"""
    p = state_dir(cfg) / "unsent.txt"
    if ok:
        p.unlink(missing_ok=True)
    elif not p.exists():
        p.write_text(date)


def _names(s) -> dict:
    try:
        import sqlite3
        from kabuscout.config import load_config
        cfg = load_config(Path("config.yaml"))
        with sqlite3.connect(str(cfg["data"]["db_path"])) as con:
            return dict(con.execute("SELECT code, name FROM universe").fetchall())
    except Exception:
        return {}


def _cut(text: str, n: int) -> str:
    """n 字に入らないときは、切ったと分かるように書く。"""
    tail = "\n…（長いので、ここまで）"
    return text if len(text) <= n else text[:n - len(tail)] + tail


def send(cfg: dict, rep: dict) -> bool:
    """kabuscout と同じ Discord / ntfy の設定があれば送る（無ければ何もしない）。失敗しても止めず、False を返す。"""
    try:
        from kabuscout import notify
        n = cfg.get("notify", {})
        text = _cut(rep["text"], 3900)
        if n.get("discord_webhook"):
            _discord(n["discord_webhook"], rep, {"content": _cut(text, 1990)})
            log.info("Discord に送りました")
        if n.get("ntfy_topic"):
            notify.ntfy(n.get("ntfy_server", "https://ntfy.sh"), n["ntfy_topic"], "自動売買（ペーパー）", text)
        return True
    except Exception as e:
        log.warning("通知に失敗（運用は続けます）: %s", _why(e))
        return False


def _discord(webhook: str, rep: dict, plain: dict) -> None:
    """カードで送る。カードの値が無い（text だけの rep）・作れないときは文章（plain）で送る。
    Discord がカードを断った（HTTP 4xx）ときだけ、文章で1回送り直す。届いたか分からない失敗（時間切れ・5xx など）では送り直さない（二重に送らない）。"""
    import requests
    from kabuscout import notify
    payload = None
    if rep.get("card"):
        try:
            from . import card
            payload = card.payload(rep)
        except Exception as e:
            log.warning("通知のカードを作れませんでした（文章の形で送ります）: %r", e)
    if payload is None:
        notify.discord(webhook, plain)
        return
    try:
        notify.discord(webhook, payload)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else 0
        if not 400 <= code < 500 or code == 408:
            raise
        log.warning("Discord がカードを受け付けませんでした（HTTP %d）。文章の形で1回だけ送り直します", code)
        notify.discord(webhook, plain)


def _why(e: Exception) -> str:
    """ログに書く失敗の理由。requests の例外の文には Webhook の URL が入るので、種類と HTTP の番号だけにする。"""
    code = getattr(getattr(e, "response", None), "status_code", None)
    return type(e).__name__ + (f"（HTTP {code}）" if code else "")
