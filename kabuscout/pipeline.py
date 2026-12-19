"""日次パイプライン: データ更新 → 指標 → シグナル → 学習 → スコア → ペーパートレード → 通知。"""
from __future__ import annotations

import logging
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import json
import time

import jpholiday
import numpy as np
import pandas as pd
import yfinance as yf

from .data import PriceStore
from . import data, earnings, edinet, flows, jquants, learner, macro, notify, paper, pool, regimes, report, site, tdnet, tdnet_xbrl
from .db import connect
from .strategies import apply_flags, load_params, plan_for, reasons

log = logging.getLogger(__name__)
JST = ZoneInfo("Asia/Tokyo")


def _earnings_days(code: str, asof: pd.Timestamp) -> float:
    """次の決算発表までの日数（不明なら NaN）。"""
    try:
        cal = yf.Ticker(f"{code}.T").calendar or {}
        ds = cal.get("Earnings Date") or []
        fut = [pd.Timestamp(d) for d in ds if pd.Timestamp(d) >= asof.normalize()]
        return float((min(fut) - asof.normalize()).days) if fut else np.nan
    except Exception:
        return np.nan


def _cutoff() -> pd.Timestamp:
    """使ってよい最新日。JST 15:40 前は当日の途中経過の足を使わない。"""
    now = datetime.now(JST)
    today = pd.Timestamp(now.date())
    return today if now.time() >= dtime(15, 40) else today - pd.Timedelta(days=1)


def is_trading_day(d) -> bool:
    d = pd.Timestamp(d)
    return d.weekday() < 5 and not jpholiday.is_holiday(d.date()) and not (
        (d.month == 12 and d.day == 31) or (d.month == 1 and d.day <= 3))


def wait_for_close_data(cfg: dict) -> None:
    """引け直後の実行用。Yahoo の東証データは約20分遅れなので、15:55 まで待ち、
    さらに当日の足が取れるまで最大 cfg['schedule']['max_wait_min'] 分ほど待つ。"""
    sc = cfg.get("schedule", {})
    now = datetime.now(JST)
    if not sc.get("wait_for_data", True) or not is_trading_day(now) or not (dtime(15, 0) <= now.time() < dtime(18, 0)):
        return
    ready = now.replace(hour=15, minute=55, second=0, microsecond=0)
    if now < ready:
        log.info("引け後データの確定待ち: %s まで %d 秒", ready.strftime("%H:%M"), (ready - now).seconds)
        time.sleep((ready - now).seconds)
    deadline = time.time() + 60 * sc.get("max_wait_min", 45)
    # 指数ETFと主力株の両方で当日の足が出ているかを確認
    probe = [data.ticker(cfg["universe"]["market_proxy"]), "7203.T", "8306.T", "6758.T", "9984.T"]
    today = datetime.now(JST).strftime("%Y-%m-%d")
    while time.time() < deadline:
        try:
            df = yf.download(probe, period="5d", progress=False, auto_adjust=False, group_by="ticker")
            closes = df.xs("Close", axis=1, level=1)
            if len(closes) and closes.index[-1].strftime("%Y-%m-%d") == today and closes.iloc[-1].notna().all():
                return
        except Exception as e:
            log.warning("確認失敗: %s", e)
        log.info("当日の株価がまだ出ていないので5分待ちます")
        time.sleep(300)
    log.warning("当日の株価が確認できないまま実行します")


def _usable_date(store, cutoff: pd.Timestamp) -> pd.Timestamp:
    """全銘柄の8割以上の株価が揃っている最新日。Yahoo 側の更新途中や不具合で
    一部の銘柄しか当日の足が無いときに、古い値で判定してしまうのを防ぐ。"""
    c = store.load(start=(cutoff - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                   end=cutoff.strftime("%Y-%m-%d"), fields=["close"])["close"]
    cnt = c.notna().sum(axis=1)
    ok = cnt[cnt >= 0.8 * cnt.max()]
    if ok.index[-1] != cnt.index[-1]:
        log.warning("%s は株価が揃っていない（%d/%d銘柄）ため、%s のデータで判定します",
                    cnt.index[-1].date(), cnt.iloc[-1], int(cnt.max()), ok.index[-1].date())
    return ok.index[-1]


def missing_on(store, codes: list[str], day: pd.Timestamp, min_turnover: float | None = None,
               lookback: int = 5, show: int = 20) -> dict:
    """day に株価が無いが、直前の lookback 営業日のどこかには株価があった銘柄（＝その日だけ欠けた銘柄）を数える。
    8割の線（_usable_date）を越えた日でも、欠けた銘柄は指標の計算で前の終値・出来高0に埋まり、
    「動かなかった」ものとして判定に入る。判定は変えずに、数だけを通知と status.json に出す（ジャーナル §116、§108 の T-09）。
    min_turnover: 直前の20日の平均売買代金がこれ以上の銘柄（＝判定の対象になりうる銘柄）の内訳も数える。"""
    day = pd.Timestamp(day).normalize()
    p = store.load(start=(day - pd.Timedelta(days=45)).strftime("%Y-%m-%d"), end=day.strftime("%Y-%m-%d"),
                   codes=list(codes), fields=["close", "volume"])
    c = p["close"]
    if c.empty or day not in c.index:
        return dict(day=day.strftime("%Y-%m-%d"), have=0, expected=0, missing=0, codes=[])
    prior = c[c.index < day].tail(lookback)
    now = c.loc[day].notna()
    alive = prior.notna().any() | now
    miss = alive & ~now
    out = dict(day=day.strftime("%Y-%m-%d"), have=int(now.sum()), expected=int(alive.sum()), missing=int(miss.sum()),
               codes=sorted(miss.index[miss])[:show])
    if min_turnover is not None and len(prior):
        tv = (c * p["volume"]).loc[c.index < day].tail(20).mean()
        big = (tv >= min_turnover).reindex(miss.index, fill_value=False)
        out.update(target_expected=int((alive & big).sum()), target_missing=int((miss & big).sum()),
                   target_codes=sorted(miss.index[miss & big])[:show])
    return out


def expected_day(cutoff: pd.Timestamp) -> pd.Timestamp:
    """cutoff 以前で一番近い営業日（その日の株価が揃っているはずの日）。"""
    d = pd.Timestamp(cutoff).normalize()
    while not is_trading_day(d):
        d -= pd.Timedelta(days=1)
    return d


PROBE = ["7203", "8306", "6758", "9984"]  # wait_for_close_data と同じ主力株（＋指数ETF）


def _probe_has(cfg: dict, want: pd.Timestamp) -> tuple[bool, str]:
    """主力株5本だけを軽く取って、want の日の足が今の Yahoo にあるか。結果の説明も返す（原因を後で調べるため）。"""
    tick = [data.ticker(cfg["universe"]["market_proxy"])] + [data.ticker(c) for c in PROBE]
    try:
        df = yf.download(tick, period="5d", progress=False, auto_adjust=False, group_by="ticker")
        c = df.xs("Close", axis=1, level=1)
        row = c.loc[c.index.normalize() == want]
        n = int(row.notna().sum(axis=1).max()) if len(row) else 0
        return n == len(tick), f"確認用 {len(tick)} 本のうち {n} 本に {want.date()} の足（最新 {c.index[-1].date() if len(c) else '無し'}）"
    except Exception as e:
        return False, f"確認用の取得に失敗: {e}"


def _refetch_if_incomplete(store, codes: list[str], cfg: dict, cutoff: pd.Timestamp, update=None, probe=None) -> bool:
    """最新の営業日の株価が揃っていなければ、主力株だけで今の Yahoo にその日の足があるかを確かめ、あれば1回だけ取り直す。
    Yahoo は夜中（米国の市場が開いている時間）に前の日の足をほぼ全銘柄で返さないことがあり、何時間も続く
    （2026-11-25・27 は 3.5 時間ほど 2〜5 銘柄だけ）。待って取り直しても無駄なので、無いときは取り直さずに次の起動に回す（ジャーナル §100）。
    揃ったら True。"""
    update, probe = update or data.update_prices, probe or _probe_has
    want = expected_day(cutoff)
    if _usable_date(store, cutoff) >= want:
        return True
    c = store.load(start=want.strftime("%Y-%m-%d"), end=want.strftime("%Y-%m-%d"), fields=["close"])["close"]
    have = sorted(c.columns[c.notna().any()]) if len(c) else []
    ok, why = probe(cfg, want)
    log.warning("%s の株価が揃っていない（%d 銘柄だけ: %s）。%s", want.date(), len(have), ", ".join(have[:10]), why)
    if ok:
        log.info("確認用の主力株には足があるので、全銘柄を1回だけ取り直します")
        update(store, codes, cfg)
        if _usable_date(store, cutoff) >= want:
            return True
    log.warning("%s の株価が揃わないまま続けます（この日の分は次の起動で処理します）", want.date())
    return False


PROXY_FINAL_AT = dtime(7, 30)  # 指数（^N225）が欠けた日の最後の判定: 翌日のこの時刻（JST）より後の起動（時間帯の終わり 8:45 まで）
# 注文を出す処理（口座を進める・翌朝の注文を作る）を動かしてよい時間帯（JST、§128）。取引日は 15:40（_cutoff と同じ。これより前は
# 前の営業日の分を処理することになる）から翌 8:45（寄り付きの 15 分前）まで。休日・週末は終日（次の寄り付きは次の取引日）。
# GitHub の予備の定時実行は数時間〜半日遅れて動くことがある（12/1〜12/8 に 8:17〜9:00 に始まった定時実行は0回、13時間遅れもあった）
ORDER_WINDOW_START, ORDER_WINDOW_END = dtime(15, 40), dtime(8, 45)


def order_window(now: datetime | None = None) -> tuple[bool, str]:
    """今の起動で注文を出す処理をしてよいか。(よいか, よくないときの理由) を返す。
    取引日の 8:45〜15:40 JST の起動は、前の営業日の分の注文をその日の寄り付きの後に作ることになるので止める（§128）。"""
    now = now or datetime.now(JST)
    if now.tzinfo is not None:
        now = now.astimezone(JST)
    if is_trading_day(now.date()) and ORDER_WINDOW_END <= now.time() < ORDER_WINDOW_START:
        return False, f"{now:%Y-%m-%d %H:%M} JST は、注文を出してよい時間帯（取引日の 15:40〜翌 8:45、休日は終日）の外です"
    return True, ""


START_STOP = "。起動の時点で時間帯の外なので、株価の更新・口座の処理・注文をせずに終了しました（GitHub の定時実行が遅れて動いたときの安全装置）"
LATE_STOP = ("。起動は時間帯の中でしたが、注文を出す直前の確認で時間帯の外になったので、口座の処理・注文をせずに終了しました"
             "（この日の分は処理していない扱い。新規の注文はなし）")


class _Skip(Exception):
    """時間帯の外で口座を飛ばすときの印（失敗ではない）。"""


def orders_allowed(cfg: dict, con, data_date: str, notify_on: bool) -> bool:
    """注文を出す直前の確認（§128、起動の時の確認とは別にもう一度）。時間帯の外なら runs を late にし、ログと通知を出して False。"""
    ok, why = order_window()
    if ok:
        return True
    why += LATE_STOP
    log.warning(why)
    if notify_on:
        notify.send_text(cfg, "⏸ KabuScout 注文の直前で時間帯の外", why)
    con.execute("UPDATE runs SET finished=?, status=?, message=? WHERE data_date=?",
                (datetime.now().isoformat(timespec="seconds"), "late", why, data_date))
    con.commit()
    return False


def final_attempt(day, now: datetime | None = None) -> bool:
    """day の分の判定が最後の機会か。翌日の 7:30 JST より後の起動（時間帯の終わりの 8:45 まで）を最後とする。
    夕方〜夜中の起動は、指数が欠けていれば新規の買いを見送ったまま次の起動に回す（§126）。
    翌朝の起動があるとは限らない（決まった時刻の再確認の起動には頼らない、§128）。無ければその日は no_proxy のまま、新規の買いなしで終わる。"""
    now = now or datetime.now(JST)
    return now.replace(tzinfo=None) >= datetime.combine(pd.Timestamp(day).date() + pd.Timedelta(days=1), PROXY_FINAL_AT)


def proxy_outcome(proxy_ok: bool, final: bool, prev_status: str | None) -> dict:
    """指数（^N225）の有無から、その実行の扱いを決める（§126、ユーザーの決定 2026-12-08）。
    - buy: 新規の買いの判定をするか（指数が無ければしない。手仕舞い・損切りはいつも動かす）
    - status: runs に書く状態。no_proxy なら「その日の分はまだ」と数え、同じ日の分を時間帯の中の後の起動がもう一度確かめる
    - notify: 通知するか（指数が欠けた最初の起動と最後の起動は必ず。その間の起動はログだけ）"""
    if proxy_ok:
        return dict(buy=True, status="ok", notify=True, note="")
    if final:
        return dict(buy=False, status="ok", notify=True,
                    note="日経平均（^N225）の値が翌朝まで取れなかったため、この日は新規の買いなし（手仕舞い・損切りは実行済み）")
    return dict(buy=False, status="no_proxy", notify=prev_status != "no_proxy",
                note="日経平均（^N225）の値がまだ無いため、新規の買いの判定を見送りました（手仕舞い・損切りは実行済み）。"
                     "翌朝 8:45 までに次の起動があれば、そこでもう一度確かめます（届かなければこの日は新規の買いなし）")


def no_model_outcome(usable: bool, streak: int, final: bool, prev_status: str | None) -> dict | None:
    """明らかな壊れで使えるモデルが無い日の扱い（大樹の決定 2026-12-19 の (C)）。使えるなら None。
    ^N225 が欠けた日（proxy_outcome）と同じ仕組み: 新規の買いだけ見送り、手仕舞い・損切りは動かす。
    最後の機会（翌朝 7:30 より後）でなければ status=no_model で「その日の分はまだ」とし、後の起動がもう一度学び直して確かめる。
    2回続けて壊れたら、通知の先頭に「人の手で直す必要あり」と出す。"""
    if usable or streak <= 0:
        return None
    head = "⛔ 人の手で直す必要あり: " if streak >= 2 else ""
    note = (f"{head}新しい AI のモデルが壊れていて使えず（{streak} 回続けて）、残せる前のモデルも無いため、"
            "新規の買いを見送りました（手仕舞い・損切りは実行済み）。次の起動ですぐ学び直します")
    title = "⛔ KabuScout 人の手で直す必要あり（AI のモデルが続けて壊れた）" if streak >= 2 else "⛔ KabuScout AI のモデルが壊れたので新規の買いを見送り"
    return dict(status="ok" if final else "no_model", notify=streak >= 2 or prev_status != "no_model", note=note, title=title)


MORNING_BEFORE = dtime(15, 30)  # これより前の起動で、前の日（以前）の分を処理する起動＝朝の予備（daily.yml の check と同じ 15:30）


def retrain_decision(has_model: bool, last_tried: str | None, days: pd.DatetimeIndex, data_date: str, every: int,
                     forced: bool = False, now: datetime | None = None) -> tuple[bool, str]:
    """(学び直すか, 見送る理由)。大樹の決定 2026-12-18（§146）:
    - 数えるのは「最後に学び直しを試した日」（歯止めで採用しなかった日も含む）から。負けや歯止めで毎回学び直さない。
    - 朝の予備の起動（15:30 JST より前の起動で、前の日の分を処理するもの）では、学び直しの日でも学び直さず、注文を優先して次の起動に回す。
    - モデルが無いとき・--retrain のときは、いつも学び直す。週末の研究の学び直しはこの関数を通らない（今までどおり必ず）。"""
    if forced or not has_model:
        return True, ""
    since = int((days > pd.Timestamp(last_tried)).sum()) if last_tried else every
    if since < every:
        return False, ""
    now = now or datetime.now(JST)
    if now.tzinfo is not None:
        now = now.astimezone(JST)
    if now.time() < MORNING_BEFORE and now.date() > pd.Timestamp(data_date).date():
        when = f"最後に試した {last_tried} から {since} 営業日" if last_tried else "前の学び直しでモデルが壊れていた"
        return False, (f"学び直しの日（{when}）ですが、朝の予備の起動"
                       f"（{now:%m-%d %H:%M} JST、{data_date} の分）なので学び直さず、注文を優先します。学び直しは次の起動に回します")
    return True, ""


def _train(con, cfg: dict, ds: pd.DataFrame, data_end: str, notify_on: bool) -> dict | None:
    """learner.train を呼び、歯止めで採用しなかったときはログと通知の先頭に出す（§146）。"""
    b = learner.train(con, cfg, ds, data_end)
    out = learner.LAST_OUTCOME
    if out and out.get("unusable"):  # 通知は run_daily の no_model_outcome がまとめて出す（研究の学び直しのときはここで出す）
        log.warning("⛔ 新しいモデルが壊れていて使えず、残せる前のモデルもありません: %s", out.get("reason"))
    elif out and out.get("broken") and not out.get("adopted", True):
        msg = f"新しいモデルが壊れていたので採用せず、前のモデルを残しました。理由: {out.get('reason')}。次の起動ですぐ学び直します"
        if learner.broken_streak(con) >= 2:
            msg = "⛔ 人の手で直す必要あり（続けて壊れた）: " + msg
        log.warning("⚠️ %s", msg)
        if notify_on:
            notify.send_text(cfg, "⚠️ KabuScout 新しいモデルが壊れていたので採用せず", msg)
        return b
    if out and out.get("warning"):  # 現役を残せない日（初回・特徴量の構成が変わった）に歯止めに当たったが採用した
        log.warning("⚠️ %s", out["warning"])
        if notify_on:
            notify.send_text(cfg, "⚠️ KabuScout 歯止めに当たったが新しいモデルを採用", out["warning"])
    if out and not out.get("adopted", True):
        msg = (f"新しいモデルを採用せず、現役のモデルを残しました。理由: {out.get('reason')}。"
               f"試した日 {data_end} から数えて、{cfg['learning']['retrain_every_days']} 営業日後に学び直します")
        log.warning("⚠️ %s", msg)
        if notify_on:
            notify.send_text(cfg, "⚠️ KabuScout 歯止め: 新しいモデルを採用せず", msg)
    return b


def params_path(cfg: dict):
    return cfg["data"]["db_path"].parent / "strategy_params.json"


def dataset(cfg: dict, pl: pd.DataFrame) -> pd.DataFrame:
    """シグナル表に現在の戦略パラメータを当てはめた学習データ（label / ret は共通の短期ルールでの結果）。
    実際に使う戦略ごとの売買ルールでの結果は、学習のときに learner.with_plan_outcomes で付ける（ジャーナル ラウンド8）。"""
    return apply_flags(pl, load_params(params_path(cfg)))


def store_of(cfg: dict) -> data.PriceStore:
    return data.PriceStore(cfg["data"]["price_dir"])


def run_daily(cfg: dict, force: bool = False, retrain: bool = False, notify_on: bool = True,
              collect: bool = True) -> dict | None:
    ok, why = order_window()
    if not ok:  # 時間帯の外の起動: 何もせずに終える（ログと通知だけ、§128）
        why += START_STOP
        log.warning(why)
        if notify_on:
            notify.send_text(cfg, "⏸ KabuScout 時間帯の外の起動", why)
        return None
    con = connect(cfg["data"]["db_path"])
    wait_for_close_data(cfg)
    uni = data.refresh_universe(con, cfg)
    names = dict(zip(uni["code"], uni["name"]))
    store = store_of(cfg)
    proxy = cfg["universe"]["market_proxy"]
    data.update_prices(store, uni["code"].tolist() + [proxy], cfg)
    _drop_legacy_prices(con)
    try:  # 海外市場・為替（数秒）。その日の候補の「追い風/向かい風」に使うので、スクリーニングの前に更新
        macro.update(cfg)
    except Exception as e:
        log.warning("海外市場・為替の更新に失敗（前回の値で続行）: %s", e)

    _refetch_if_incomplete(store, uni["code"].tolist() + [proxy], cfg, _cutoff())
    cutoff = _usable_date(store, _cutoff())
    data_date = cutoff.strftime("%Y-%m-%d")
    done = con.execute("SELECT status FROM runs WHERE data_date=?", (data_date,)).fetchone()
    if done and done[0] == "ok" and not force:
        log.info("%s は処理済み（休場日か二重実行）。--force で再実行できます", data_date)
        return None
    # 指数（^N225）がその日に無いと、地合い・日経平均に対する強さ・危機の判定が作れない。前の日の値で黙って判定せず、
    # 新規の買いだけを見送る（手仕舞い・損切りは指数を使わないので動かす）。指数だけもう1回取り直してから決める（§126）
    proxy_ok = data.proxy_has(store, cutoff, proxy)
    if not proxy_ok:
        log.warning("%s の日経平均（%s）の終値がありません。指数だけ取り直します", data_date, proxy)
        try:
            data.update_prices(store, [proxy], cfg)
        except Exception as e:
            log.warning("日経平均の取り直しに失敗: %s", e)
        proxy_ok = data.proxy_has(store, cutoff, proxy)
    po = proxy_outcome(proxy_ok, final_attempt(cutoff), done[0] if done else None)
    if not po["buy"]:
        log.warning("%s: %s", data_date, po["note"])
    try:  # 比較用の口座「修正好反応」だけが使う、前の営業日の夕方〜今日の場中の業績修正の題名（本番の適時開示の表には書かない）
        from . import revnet
        if revnet.load(cfg) is not None:
            log.info("直近の業績修正の題名 %d件（比較用の口座だけが使う）", revnet.fetch_recent(cfg, cutoff - pd.Timedelta(days=4)))
    except Exception as e:
        log.warning("直近の業績修正の題名の取得に失敗（本番は続行）: %s", e)
    try:  # その日の場中と前の営業日の夕方以降の適時開示を、スクリーニングの前に取る（過去の検証と同じ日に使うため、§109）
        log.info("直近の適時開示: %d件を追加", tdnet.update_recent(cfg))
    except Exception as e:
        log.warning("直近の適時開示の取得に失敗（前回までの分で続行）: %s", e)
    try:  # 8割の線は越えたが、その日だけ株価が欠けた銘柄の数（判定は変えない。通知と status.json に出す、§116）
        cov = missing_on(store, uni["code"].tolist(), cutoff, cfg["universe"]["min_turnover_jpy"])
        if cov["missing"]:
            log.warning("%s に株価が欠けた銘柄: %d/%d（売買代金の基準を満たす銘柄では %d）: %s", data_date, cov["missing"],
                        cov["expected"], cov.get("target_missing", 0), ", ".join(cov["codes"]))
    except Exception as e:
        log.warning("株価が欠けた銘柄の数の確認に失敗（本番は続行）: %s", e)
        cov = None
    log.info("指標とシグナルを計算中…（データ日付 %s）", data_date)
    ind, pl = pool.refresh(store, cfg, uni, cutoff)
    ds = dataset(cfg, pl)
    from .snapshot import log_fp
    log_fp(ds, "daily")  # データの指紋（data_cutoff・data_rows・data_sha256）をログに（挙動は変えない）
    in_uni = ind["close"].columns.isin(uni["code"])
    n_scanned = int(((ind["turnover"].iloc[-1] >= cfg["universe"]["min_turnover_jpy"])
                     & (ind["close"].iloc[-1] >= cfg["universe"]["min_price"]) & in_uni).sum())
    last = ind["close"].index[-1]
    data_date = last.strftime("%Y-%m-%d")
    con.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?)",
                (data_date, datetime.now().isoformat(timespec="seconds"), None, "running", None))
    con.commit()

    # ---- 学習（一定営業日ごと、またはモデル未作成時）。数えるのは「最後に学び直しを試した日」から（歯止めで採用しなかった日も含む、§146）
    bundle = learner.load_active(con, cfg)
    # 明らかな壊れで採用しなかった直後は、試した日から数えず次の起動ですぐ学び直す（大樹の決定 2026-12-19、朝の予備の規則はそのまま）
    do, why = retrain_decision(bundle is not None, None if learner.broken_streak(con) > 0 else learner.last_tried(con),
                               ind["close"].index, data_date,
                               cfg["learning"]["retrain_every_days"], retrain)
    if why:
        log.warning("%s", why)
        if notify_on:
            notify.send_text(cfg, "⏭ KabuScout 学び直しは次の起動へ", why)
    if do:
        log.info("再学習中…（学習データ %d 件）", int(ds["complete"].sum()))
        bundle = _train(con, cfg, ds, data_date, notify_on) or bundle
    nm = no_model_outcome(learner.usable(bundle, cfg), learner.broken_streak(con), final_attempt(cutoff),
                          done[0] if done else None)
    if nm:  # 使えるモデルが無い（壊れ、大樹の決定 2026-12-19 の (C)）: ^N225 が欠けた日と同じく、新規の買いだけ見送る
        bundle = None  # 古い特徴量のモデルでは点を付けない（並びはルールの点だけ。買いは見送るので注文には使わない）
        log.warning("%s: %s", data_date, nm["note"])  # 通知は、その日のレポートの先頭に理由を出す（^N225 が欠けた日と同じ）
        po = dict(buy=False, status=nm["status"], notify=po["notify"] or nm["notify"],
                  note=nm["note"] + (f"／{po['note']}" if po["note"] else ""))
    weights = learner.load_strategy_weights(con)

    # ---- 今日の候補
    today = ds[ds["date"] == last].copy()
    from . import alerts
    danger = alerts.load(cfg, pd.Timestamp.today())  # 監理・整理銘柄と上場廃止予定は買わない（生存者バイアスの穴を本番で塞ぐ）
    excluded = set(danger or {})  # 比較用の口座（修正好反応）も同じ銘柄を除く
    if danger and today["code"].isin(danger).any():
        log.info("上場廃止のおそれがある銘柄を候補から除外: %s", ", ".join(f"{c}（{danger[c]}）" for c in today["code"] if c in danger))
        today = today[~today["code"].isin(danger)]
    try:  # 買収の発表があって株価が買付価格に張り付いている銘柄も買わない（過去ペーパートレードに出てこない本番だけの穴、§75）
        buyout = tdnet.pending_buyouts(tdnet.load(cfg), pd.Timestamp.today().normalize())
        excluded |= set(buyout)
        if buyout and today["code"].isin(buyout).any():
            log.info("買収の発表がある銘柄を候補から除外: %s", ", ".join(f"{c}（{buyout[c]}）" for c in today["code"] if c in buyout))
            today = today[~today["code"].isin(buyout)]
    except Exception as e:
        log.warning("買収の発表の確認に失敗（除外せずに続行）: %s", e)
    scored = learner.score(today, bundle, weights)
    try:  # その日の全候補の予測を残す（追記だけ）。影の候補も同じ候補に点を付けて並べる（本番の判断には使わない）
        from . import forward, shadow
        if po["buy"]:  # 指数が無い日は判定していないので残さない（後の起動で判定したときに残す）
            forward.save(cfg, scored, data_date, shadow.score(scored, shadow.ensure(cfg, ds, data_date, train=False)))
    except Exception as e:
        log.warning("全候補の記録に失敗（本番は続行）: %s", e)
    top = scored.head(cfg["screening"]["top_n"]).copy()
    top["name"] = top["code"].map(names).fillna("")
    top["sector"] = top["code"].map(dict(zip(uni["code"], uni["sector33"]))).fillna("?")
    top["reasons"] = [reasons(r, r["strategies"].split(",")) for _, r in top.iterrows()]
    plans = [plan_for(k.split(","), cfg["labeling"]) for k in top["strategies"]]
    top["tp_atr"] = [p["tp_atr"] for p in plans]
    top["sl_atr"] = [p["sl_atr"] for p in plans]
    top["horizon"] = [p["horizon_days"] for p in plans]
    top["tp"] = top["close"] + top["tp_atr"] * top["atr"]
    top["sl"] = top["close"] - top["sl_atr"] * top["atr"]
    n_e = cfg["screening"]["earnings_check_n"]
    top["earnings_days"] = [(_earnings_days(c, last) if i < n_e else np.nan) for i, c in enumerate(top["code"])]
    top["rank"] = range(1, len(top) + 1)
    snap = flows.snapshot(cfg)
    for col in ("margin_ratio", "buy_pct", "sell_pct", "buy_pct_chg5", "short_total", "lending_fee"):
        top[col] = top["code"].map(snap[col]) if col in snap else np.nan
    if po["buy"]:
        _store_live(con, top, data_date)
    _label_live(con, ds, cfg, store)
    buy = top if po["buy"] else top.iloc[0:0]  # 新規の買いの候補（指数が無い日は空: 約定待ちの約定・手仕舞い・損切りだけ動く）

    if not orders_allowed(cfg, con, data_date, notify_on):  # 注文を出す直前にもう一度（処理に時間がかかって 8:45 を過ぎたとき）
        return None
    event = regimes.event_of([last])[0]
    crisis = bool(event) or float(ind["stress"].iloc[-1].iloc[0]) > 0.5
    regime = dict(crisis=crisis, event=event or ("市場の急変を自動検知" if crisis else ""))
    pt = paper.step(con, cfg, ind, buy, last, crisis=crisis) if cfg["paper_trading"]["enabled"] else None
    late_skipped: list[str] = []

    def still_open(name: str) -> bool:
        """本番の口座の後の口座（指数の部分・比較用の口座）も、それぞれ注文の直前に時間帯を確かめる。外なら飛ばしてログに残す。"""
        ok, why = order_window()
        if not ok:
            log.warning("%s: %s。この口座はこの実行では進めません", name, why)
            late_skipped.append(name)
        return ok
    if pt is not None:
        from . import core, health
        pt["health"] = health.check(con, cfg)
        if still_open("指数の部分"):
            pt["core"] = core.step(cfg, last)  # 資金の一部を指数に固定する設定のとき（既定はなし）
        try:  # 比較用の口座（決算好反応の入れ替え）。同じ候補を見て、口座全体のルールの違いだけを前向きに比べる（本番の判断には使わない。ジャーナル 64）
            if not still_open("比較用の口座 paper_swap"):
                raise _Skip
            first = paper.start_from(con, "paper", "paper_swap")
            sw = paper.step(con, cfg, ind, buy, last, crisis=crisis, acct="paper_swap", swap=True)
            sw["events"] = first + sw["events"]
            sw["swaps"] = con.execute("SELECT COUNT(*) FROM paper_swap_positions WHERE reason LIKE '入れ替え%'").fetchone()[0]
            pt["swap"] = sw
        except _Skip:
            pass
        except Exception as e:
            log.warning("比較用の口座の更新に失敗（本番は続行）: %s", e)
        try:  # 比較用の口座その2（合意が高い候補を多めに買う）。倍率は shadow.yaml に事前登録したものだけを使う（本番の判断には使わない。ジャーナル 82・83）
            from . import shadow
            tiers = shadow.account("paper_conf").get("size_by_agreement")
            if tiers and still_open("比較用の口座 paper_conf"):
                first = paper.start_from(con, "paper", "paper_conf")
                cf = paper.step(con, cfg, ind, buy, last, crisis=crisis, acct="paper_conf", sizing=tiers)
                cf["events"] = first + cf["events"]
                cf["sized"] = con.execute("SELECT COUNT(*) FROM paper_conf_positions WHERE size IS NOT NULL AND size!=1 "
                                          "AND status IN ('pending','open','closed')").fetchone()[0]
                pt["conf"] = cf
        except Exception as e:
            log.warning("比較用の口座（自信で買う量を変える）の更新に失敗（本番は続行）: %s", e)
        try:  # 比較用の口座その3（修正好反応の網を足したAI）。過去の題名がそろい、比較用のAIができてから始める（本番の判断には使わない。ジャーナル 84・85）
            if still_open("比較用の口座 revnet"):
                pt.update(_rev_account(cfg, con, ind, pl, last, excluded, bundle, weights, names, uni, crisis, buy=po["buy"]))
        except Exception as e:
            log.warning("比較用の口座（修正好反応）の更新に失敗（本番は続行）: %s", e)
    rep = report.build(cfg, con, ind, top, len(today), n_scanned, bundle, weights, pt, data_date, regime)
    rep["coverage"] = cov
    rep["proxy_note"] = po["note"]
    if late_skipped:  # 時間帯の終わり（8:45）を途中で過ぎた: 本番の口座は進めたが、後の口座を飛ばした
        msg = "8:45 を過ぎたので、次の口座はこの実行で進めていません: " + "・".join(late_skipped)
        rep["proxy_note"] = f"{rep['proxy_note']}\n{msg}" if rep["proxy_note"] else msg
    try:  # 取得に失敗しても実行は成功扱いになるデータ（適時開示など）の遅れを、通知の先頭で知らせる
        from . import freshness
        rep["stale"] = freshness.check(cfg, ind["close"].index)
    except Exception as e:
        log.warning("データの鮮度の確認に失敗（本番は続行）: %s", e)
    try:  # 全候補の順位の質の答え合わせ（影の候補の比較・特徴量の食い違いも）
        from . import forward, shadow
        rep["forward"] = forward.evaluate(cfg, ds)
        rep["forward"]["settled"] = shadow.settle(cfg, rep["forward"])
    except Exception as e:
        log.warning("全候補の答え合わせに失敗（本番は続行）: %s", e)
    con.execute("INSERT OR REPLACE INTO summaries VALUES (?,?)", (data_date, json.dumps(rep, ensure_ascii=False, default=float)))
    con.commit()
    md = report.to_markdown(rep)
    (cfg["data"]["report_dir"] / f"{data_date}.md").write_text(md + "\n")
    site.build(con, cfg)
    sent = notify.send(cfg, rep) if notify_on and po["notify"] else []
    con.execute("UPDATE runs SET finished=?, status=?, message=? WHERE data_date=?",
                (datetime.now().isoformat(timespec="seconds"), po["status"],
                 f"{len(today)} signals; sent={sent}" + (f"; {po['note']}" if po["note"] else ""), data_date))
    con.commit()
    log.info("完了: %s 候補 %d 件（通知: %s）", data_date, len(today), ",".join(sent) or "なし")
    print("\n" + md)
    try:  # 対象を広げたとき（売買代金5,000万〜1億円）の候補にも点を付けて記録だけする（学習・売買・通知には使わない。約2分なので通知の後）
        from . import forward
        if po["buy"]:
            forward.record_wide(cfg, store, uni, today, bundle, weights, last)
    except Exception as e:
        log.warning("対象を広げたときの候補の記録に失敗（本番は続行）: %s", e)
    if collect:
        collect_extra(cfg, uni)
    return dict(date=data_date, top=top, n_signals=len(today))


def run_research(cfg: dict, research: bool = True, trials=None, budget_min=None, notify_on=True, collect: bool = True,
                 part: str = "main") -> None:
    """週末用: 研究ループ → （条件が変わったら）再学習 → 過去ペーパートレード → Webページ → 通知。
    part="main"（土曜）: データ収集・戦略の条件・売買ルール・AIのモデル設定・再学習・過去ペーパートレード・地合いなど。
    part="ai"（日曜）: AIの特徴量と専門モデルの研究（GitHub の6時間の上限に収めるため土曜と分けた。ジャーナル 52）。"""
    from . import backtest, research as rs
    con = connect(cfg["data"]["db_path"])
    if research and collect and part == "main":  # 週末は時間に余裕があるので、追加データの初回の大量取得をここで進める
        uni = data.refresh_universe(con, cfg)
        data.update_prices(store_of(cfg), uni["code"].tolist() + [cfg["universe"]["market_proxy"]], cfg)
        macro.update(cfg)
        for name, fn in (("決算情報", lambda: earnings.update(cfg, uni["code"].tolist(), max_minutes=60)),
                         ("適時開示", lambda: tdnet.update(cfg, max_minutes=120)),
                         ("業績修正の題名の過去分", lambda: tdnet.backfill_revisions(cfg, max_minutes=60)),
                         ("財務データ", lambda: edinet.update(cfg, max_minutes=60)),  # 研究ループの時間（約3時間）と合わせて制限時間内に収める
                         ("J-Quants 決算サマリ", lambda: jquants.update_fins(cfg, max_minutes=60))):
            try:
                fn()
            except Exception as e:
                log.warning("%sの更新に失敗: %s", name, e)
        pool.refresh(store_of(cfg), cfg, uni, _usable_date(store_of(cfg), _cutoff()))
    pl = pool.load(cfg)
    if pl is None:  # 定義が変わった（新しいデータ列など）ときは作り直す
        pl = pool.build_full(store_of(cfg), cfg, data.refresh_universe(con, cfg))
    summary = rs.run(con, cfg, trials=trials, budget_min=budget_min) if research and part == "main" else None
    if summary:
        # 研究で採用された条件・売買ルールをこの後の再学習と過去ペーパートレードに反映するため、設定を読み直す
        from .config import load_config
        cfg = load_config()
    if summary and summary.get("plan_changed"):
        # 共通の売買ルールが変わったら、新しいルールで25年分のラベルを付け直す
        log.info("売買ルールを更新: %s → シグナル表を作り直します", summary["plan"]["candidate"])
        pl = pool.build_full(store_of(cfg), cfg, data.refresh_universe(con, cfg))
    ds = dataset(cfg, pl)
    ms = fs = sp = None
    if research:  # AIのモデル設定（正則化の強さ）の研究。勝った設定の過去ペーパートレードの予測をそのまま使う
        proxy = cfg["universe"]["market_proxy"]
        cal = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index
        if part == "ai":
            return _research_ai(cfg, con, ds, pl, cal, notify_on)
        ms = rs.model_search(con, cfg, ds, cal)
        ms.pop("_row")
        if ms["adopted"]:
            from .config import load_config
            cfg = load_config()
    if research:  # 週1回は必ず再学習（対決はせず毎回採用。歯止めは train の中、§146）
        log.info("再学習中…" + ("（戦略の条件が更新されたため）" if summary and summary["changed"] else ""))
        _train(con, cfg, ds, pl["date"].max().strftime("%Y-%m-%d"), notify_on)
    bt = backtest.run(cfg, ds, preds=ms["_preds"] if ms else None)
    if research:  # 地合いによる買い控え（過去ペーパートレードの予測をそのまま使って比較）
        g = rs.gate_search(con, cfg, bt["_preds"], bt["_cal"])
        pf = rs.portfolio_search(con, cfg, bt["_preds"], bt["_cal"])
        wc = rs.weak_consensus_search(con, cfg, bt["_preds"], bt["_cal"])
        rj = cfg["data"]["db_path"].parent / "research.json"
        if rj.exists():
            j = json.loads(rj.read_text())
            j["gate"], j["portfolio"], j["weak_consensus"] = g, pf, wc
            j["model"] = {k: v for k, v in (ms or {}).items() if k != "_preds"} or None
            rj.write_text(json.dumps(j, ensure_ascii=False, default=float))
        if summary is not None:
            summary["gate"], summary["portfolio"], summary["weak_consensus"] = g, pf, wc
            summary["model"] = {k: v for k, v in (ms or {}).items() if k != "_preds"} or None
        if g["adopted"] or pf["adopted"] or wc["adopted"]:
            from .config import load_config
            cfg = load_config()
            bt = backtest.run(cfg, ds, preds=bt["_preds"])
    site.build(con, cfg)
    if notify_on:
        notify.send_research(cfg, summary, bt)


def run_stop_seeds(cfg: dict, notify_on: bool = True) -> dict:
    """止める線の1段目を、本番と同じ設定の過去ペーパートレードの複数の種の最悪で決める（§117）。
    シグナル表の版が変わると結果は使われなくなる（risk.stop_lines）ので、そのときに手動で回し直す。"""
    from . import backtest
    from .risk import stop_lines
    con = connect(cfg["data"]["db_path"])
    pl = pool.load(cfg)
    if pl is None:
        pl = pool.build_full(store_of(cfg), cfg, data.refresh_universe(con, cfg))
    res = backtest.seed_drawdowns(cfg, dataset(cfg, pl))
    review, stop = stop_lines(cfg)
    site.build(con, cfg)
    if notify_on:
        lines = [f"種 {r['seed']}: 年率 {r['cagr']:+.1%}・最大下落 {r['max_dd']:.1%}" for r in res["seeds"]]
        notify.send_text(cfg, "🛑 KabuScout 止める線（複数の種の最悪）",
                         "\n".join(lines) + f"\n→ 1段目（見直す）{review:.1%}・2段目（止める）{stop:.1%}")
    return res


def _research_ai(cfg: dict, con, ds: pd.DataFrame, pl: pd.DataFrame, cal: pd.DatetimeIndex, notify_on: bool) -> None:
    """日曜: AIの特徴量と専門モデルを、現行と同じ安全装置で判定する。採用があれば再学習・過去ペーパートレードもやり直す。"""
    from . import backtest, research as rs
    from .config import load_config
    row = rs._wf_row(cfg, ds, cal)
    fs = rs.feature_search(con, cfg, ds, cal, row)
    if fs["adopted"]:
        cfg = load_config()
    sp = rs.specialist_search(con, cfg, ds, cal, fs.pop("_row"))
    fs.pop("_preds")
    preds = sp.pop("_preds")
    if sp["adopted"]:
        cfg = load_config()
    if fs["adopted"] or sp["adopted"]:
        _train(con, cfg, ds, pl["date"].max().strftime("%Y-%m-%d"), notify_on)
        backtest.run(cfg, ds, preds=preds)
    rj = cfg["data"]["db_path"].parent / "research.json"
    if rj.exists():
        j = json.loads(rj.read_text())
        j["features"], j["specialists"] = fs, sp
        rj.write_text(json.dumps(j, ensure_ascii=False, default=float))
    site.build(con, cfg)
    if notify_on:
        lines = [f"{'✅' if r['adopted'] else '👥' if r.get('shadowed') else '・'} **{name}**（{r['trials']}通り／累計{r['cum_trials']}）: {r['reason']}"
                 for name, r in (("AIの特徴量", fs), ("専門モデル", sp)) if r.get("trials")]
        notify.send_text(cfg, "🔬 KabuScout 日曜の研究（AIの特徴量・専門モデル）", "\n".join(lines) or "判定する候補はありませんでした")


def collect_extra(cfg: dict, uni: pd.DataFrame) -> None:
    """通知の後に、翌日以降に使う追加データを集める（初回の大量取得で通知が遅れないように）。"""
    lim = cfg.get("earnings", {}).get("max_minutes", 30)
    for name, fn in (("決算情報", lambda: earnings.update(cfg, uni["code"].tolist(), max_minutes=lim)),
                     ("需給データ", lambda: flows.collect(cfg)),
                     ("適時開示", lambda: tdnet.update(cfg, max_minutes=lim)),
                     ("業績修正の題名の過去分", lambda: tdnet.backfill_revisions(cfg, max_minutes=lim)),  # 比較用の口座（修正好反応）のため。そろったら何もしない
                     ("財務データ", lambda: edinet.update(cfg, max_minutes=20)),
                     ("J-Quants 決算サマリ", lambda: jquants.update_fins(cfg, max_minutes=20)),
                     ("決算短信の数値（TDnet XBRL）", lambda: tdnet_xbrl.update(cfg, days=30, max_minutes=20))):
        try:
            fn()
        except Exception as e:
            log.warning("%sの更新に失敗: %s", name, e)


def _drop_legacy_prices(con) -> None:
    """旧バージョン（SQLite に株価を保存していた頃）のテーブルを空にして容量を空ける。"""
    if con.execute("SELECT 1 FROM prices LIMIT 1").fetchone():
        con.execute("DELETE FROM prices")
        con.commit()
        con.execute("VACUUM")


def _store_live(con, top: pd.DataFrame, data_date: str) -> None:
    con.execute("DELETE FROM signals WHERE date=?", (data_date,))
    for _, r in top.iterrows():
        con.execute(
            "INSERT INTO signals(date,code,name,strategies,rule_score,prob,final_score,rank,model_version,"
            "close,atr,tp,sl,reasons,earnings,exp_ret) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (data_date, r["code"], r["name"], r["strategies"], float(r["rule_score"]),
             None if pd.isna(r["prob"]) else float(r["prob"]), float(r["final_score"]), int(r["rank"]),
             r["model_version"], float(r["close"]), float(r["atr"]), float(r["tp"]), float(r["sl"]),
             r["reasons"], None if pd.isna(r["earnings_days"]) else int(r["earnings_days"]),
             None if pd.isna(r.get("exp_ret", np.nan)) else float(r["exp_ret"])))
    con.commit()


def _label_live(con, ds: pd.DataFrame, cfg: dict | None = None, store=None) -> None:
    """過去に通知した候補の答え合わせ。label・ret は共通ルール（10日・+2ATR/−1ATR、コスト前）での結果で、+2ATR先着率の当たり具合の確認用。
    cfg があれば、実際の売買ルール（戦略ごとの利確・損切・保有日数）での結果も label_plan・ret_plan（コスト前）・exit_plan に残す（ジャーナル §89）。"""
    pend = pd.read_sql("SELECT date, code FROM signals WHERE labeled=0", con)
    if not pend.empty:
        d = ds[ds["complete"]].assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d"))
        m = pend.merge(d[["date", "code", "label", "ret", "exit_days"]], on=["date", "code"])
        con.executemany("UPDATE signals SET label=?, ret=?, exit_days=?, labeled=1 WHERE date=? AND code=?",
                        [(int(r.label), float(r.ret), int(r.exit_days), r.date, r.code) for r in m.itertuples()])
        con.commit()
    if cfg is None:
        return
    try:  # 表示用の記録だけ。失敗しても本番は続ける
        pend = pd.read_sql("SELECT date, code FROM signals WHERE COALESCE(labeled_plan, 0)=0", con)
        if pend.empty:
            return
        cols = ["date", "code", "strategies", "atr", "ret", "label", "exit_days", "complete"]
        d = ds[cols].assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).merge(pend, on=["date", "code"])
        if d.empty:
            return
        d = learner.with_plan_outcomes(d.assign(date=pd.to_datetime(d["date"])).reset_index(drop=True), cfg, store)
        d = d[d["complete_plan"]]
        con.executemany("UPDATE signals SET label_plan=?, ret_plan=?, exit_plan=?, labeled_plan=1 WHERE date=? AND code=?",
                        [(int(r.label_plan), float(r.ret_plan), int(r.exit_plan), r.date.strftime("%Y-%m-%d"), r.code)
                         for r in d.itertuples()])
        con.commit()
    except Exception as e:
        log.warning("実際の売買ルールでの答え合わせに失敗（本番は続行）: %s", e)


def _rev_account(cfg: dict, con, ind: dict, pl: pd.DataFrame, last: pd.Timestamp, excluded: set, bundle, weights: dict,
                 names: dict, uni: pd.DataFrame, crisis: bool, buy: bool = True) -> dict:
    """比較用の口座その3「修正好反応」（kabuscout/revnet.py）。修正好反応の網と印を足したAIの上位を、本番と同じルールで買う。
    返す値は通知に足す分（{"rev": 口座のまとめ} か、準備中の {"rev_wait": 説明}）。"""
    from . import revnet, shadow
    if not shadow.account(revnet.ACCT):
        return {}
    rb = revnet.load(cfg)
    if rb is None:
        done, total = tdnet.backfill_progress(cfg)
        why = (f"業績修正の過去の題名を取得中 {done:,}/{total:,}日" if not tdnet.revisions_ready(cfg)
               else "比較用のAIの学習待ち（毎日の実行の後に別の仕事で学習）")
        return {"rev_wait": f"修正好反応の口座: 準備中（{why}）"}
    c = revnet.cfg_for(cfg)
    sc = revnet.picks(cfg, pl, load_params(params_path(cfg)), last, excluded, rb, bundle, weights)
    top = sc.head(cfg["screening"]["top_n"]).copy()
    top["name"] = top["code"].map(names).fillna("")
    top["sector"] = top["code"].map(dict(zip(uni["code"], uni["sector33"]))).fillna("?")
    plans = [plan_for(k.split(","), c["labeling"]) for k in top["strategies"]]
    for col, key in (("tp_atr", "tp_atr"), ("sl_atr", "sl_atr"), ("horizon", "horizon_days")):
        top[col] = [p[key] for p in plans]
    first = paper.start_from(con, "paper", revnet.ACCT)
    rv = paper.step(con, c, ind, top if buy else top.iloc[0:0], last, crisis=crisis, acct=revnet.ACCT)
    rv["events"] = first + rv["events"]
    rv["diff_orders"] = con.execute(  # 本番の口座に無い注文（同じ日・同じ銘柄の注文が本番に無いもの）
        f"SELECT COUNT(*) FROM {revnet.ACCT}_positions r WHERE r.status IN ('pending','open','closed') AND NOT EXISTS "
        "(SELECT 1 FROM paper_positions p WHERE p.code=r.code AND p.signal_date=r.signal_date)").fetchone()[0]
    rv["rev_today"] = int((top.head(cfg["paper_trading"].get("picks_per_day", 2))[revnet.FLAG] == 1).sum()) if revnet.FLAG in top else 0
    return {"rev": rv}
