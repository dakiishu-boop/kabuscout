"""§167 の「ゆっくり持つ AI」（2026-12-26 からの呼び名は「カメ」）の前向きの記録（ペーパー）。判定した最終版（research/slow_167.py の FINAL）を、これからの株価で試す。

  python research/slow_book.py decide --out out                             # 点数を付けて、その晩の一覧を1つ書き出す（クラウドで約6分）
  python research/slow_book.py report --book research/slow_book --out out   # 一覧と株価から口座を計算し直し、今夜の注文と成績を出す（約1分）
  python research/slow_book.py due --book research/slow_book                # 今夜することがあるか（ワークフロー用）
  python research/slow_book.py due --book research/slow_book --night 2027-01-25    # 作りそこねた入れ替えの晩を、後から作れるか
  python research/slow_book.py div --book research/slow_book --end 2026-12-23    # その晩の一覧の銘柄の、配当利回りを書き出す（最初の一覧には列が無いので）

決まり（docs/JOURNAL.md §167「前向きの記録」）:
- 一覧は、決めた晩のものを後から書き換えない（1つの晩に1ファイル）。口座は、一覧と株価から毎回計算し直す。
- 入れ替えは最初の晩から20営業日ごと。1晩目に売り、2晩目に「1晩目の一覧のまま」買う（どちらも翌朝の寄付）。
- 口座は、判定と同じ種ごとの7つと、人が使う「平均」（7つのモデルの日ごとの順位の平均）の8つ。
- S株の成行の買いは「株数 × 値幅の上限の値段」で余力が押さえられるので、入り切らない注文は次の晩に回す（RULE.reserve。判定の計算との違いはこれだけで、過去の計算では年 −0.3pt）。
- 本番の口座・通知・キャッシュには触れない（読むだけ）。注文は出さない。
"""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import slow_167 as S  # noqa: E402

log = logging.getLogger("slow_book")
SEEDS = tuple(range(7))      # 判定と同じ種
AVG = "平均"
RULE = replace(S.FINAL.rule, reserve=True)
BUY_NIGHTS = 4               # 買いの注文が続くことのある晩の数（入れ替えの晩の次の晩から。余力の押さえで、残りを後に回すため）
PAST_DAYS = 900              # 口座の計算で読む、最初の一覧より前の株価の日数（暦日）。分割の日の配当の単位の誤りは、前の2年の配当と比べないと直せない
LINE_DIFF, LINE_DD = -0.14, -0.36   # 見直しの線（先に決めた。JOURNAL §167「前向きの記録の決まり」）: 12か月で等金額との差、最大下落
KEEP_ROWS = 300              # 一覧に残す深さ。持ち続ける幅（240）と、新しく買うときに見る深さ（100）より広く


# ---------------------------------------------------------------- その晩の一覧
def last_full_day(seen: np.ndarray, share: float = 0.97) -> int:
    """株価が揃っている最後の日の番号（直近20日で一番多い日の 97% 以上の銘柄に終値がある日）。"""
    n = seen.sum(axis=1)
    want = share * n[-20:].max()
    return int(np.nonzero(n >= want)[0][-1])


def do_not_buy(cfg: dict, day: pd.Timestamp) -> dict[str, str]:
    """新しく買わない銘柄（本番と同じ）: 監理・整理銘柄と上場廃止予定、買収（TOB・MBO）の発表があった銘柄。
    ファイルがあるのに読めないときは、除外なしで続けずに失敗で止まる（コードを固定したので、保存データの形が変わると読めなくなることがある）。"""
    out: dict[str, str] = {}
    from kabuscout import tdnet
    p = Path(cfg["data"]["db_path"]).parent / "alerts.json"
    if p.exists():
        out.update(json.loads(p.read_text())["codes"])
    else:
        log.warning("監理・整理銘柄の一覧がありません（除外なしで続けます）")
    td = tdnet.load(cfg)
    if td is None:
        log.warning("買収の発表の一覧がありません（除外なしで続けます）")
    else:
        out.update(tdnet.pending_buyouts(td, day))
    return out


def names(cfg: dict) -> dict[str, str]:
    import sqlite3
    try:
        with sqlite3.connect(str(cfg["data"]["db_path"])) as con:
            return dict(con.execute("SELECT code, name FROM universe").fetchall())
    except Exception:
        return {}


def order_of(p: np.ndarray) -> np.ndarray:
    """点数 → 並び（0 が一番上。点数なしは −1）。"""
    ok = np.isfinite(p)
    out = np.full(len(p), -1)
    k = np.nonzero(ok)[0]
    out[k[np.argsort(-p[k], kind="stable")]] = np.arange(len(k))
    return out


def shortlist(scores: dict[str, np.ndarray], elig: np.ndarray, codes: np.ndarray, rows: int = KEEP_ROWS) -> pd.DataFrame:
    """どれかの口座で、買ってよい銘柄の中の順位が rows 位以内の銘柄だけを残す（点数はどの口座でも並びの番号に直す）。"""
    o = {k: order_of(p) for k, p in scores.items()}
    keep = np.zeros(len(codes), bool)
    for x in o.values():
        q = np.sort(x[elig & (x >= 0)])
        if len(q):
            keep |= (x >= 0) & (x <= q[min(rows, len(q)) - 1])       # 買ってよい銘柄の rows 番目より上にいる、持てるだけの銘柄も残す
    t = pd.DataFrame({"code": codes, "elig": elig.astype(int), **o})[keep]
    return t.sort_values(AVG if AVG in t else list(o)[0]).reset_index(drop=True)


def yields(m: S.Mkt, i: int, codes) -> np.ndarray:
    """i 日目の晩に見えている、直近250営業日の配当 ÷ 終値（%）。特徴量 div_yield と同じ作り方。成績がこの列に年4pt ほど頼っている（§167 の確かめ9）ので、
    一覧に残して、後から直されていないかを見る（dividend_check）。割合なので、後の株式分割では変わらない。"""
    at = pd.Index(m.codes).get_indexer(codes)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = 100 * m.div[max(i - 249, 0):i + 1].sum(axis=0) / m.c[i]
    return np.where(at >= 0, y[at], np.nan).round(4)


def decide(cfg: dict, end: str | None = None, seeds=SEEDS, since: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """最後の日（株価が揃っている日）の引け後の一覧と、その情報を返す。since（最初の一覧の日）からの、対象の等金額の月ごとの騰落も入れる（見直しの線のため）。"""
    H, W = S.FINAL.kinds[0][1], S.FINAL.smooth
    d, m = S.build(cfg, horizons=(H,), end=end, fund=S.uses_fund(S.FINAL))
    i, elig = last_full_day(m.seen), S.elig_wide(d, m)
    a = max(i - 3 * W, 0)                                          # 点数のならしに要る日だけ（60営業日前から）
    day, one = m.cal[i], replace(S.FINAL, smooth=0)
    lab = {k: S.label(d, *k, m.sector) for k in S.FINAL.kinds}
    raw = [S.score(d, m, one, s, m.cal[a].year, day.year, lab)[a:i + 1].copy() for s in seeds]
    sc = {f"s{s}": S.smooth(p, W)[-1] for s, p in zip(seeds, raw)}
    sc[AVG] = S.smooth(S.rank_mean(raw), W)[-1]
    bad = do_not_buy(cfg, day)
    ok = elig[i] & ~np.isin(m.codes, list(bad))
    t = shortlist(sc, ok, m.codes)
    nm, px = names(cfg), dict(zip(m.codes, m.c[i] * m.fac[i]))
    t.insert(1, "name", [nm.get(c, "") for c in t["code"]])
    t.insert(2, "close", [round(float(px[c]), 1) for c in t["code"]])
    t.insert(3, "div", yields(m, i, t["code"]))
    info = dict(day=str(day.date()), last_price=str(m.cal[-1].date()), stocks=int(np.isfinite(sc[AVG]).sum()), can_buy=int(ok.sum()),
                skipped={c: w for c, w in bad.items() if c in set(m.codes[elig[i]])}, spec=asdict(S.FINAL),
                fixes=[x for x in S._plain(d["fixes"]) if x[2] >= str(m.cal[max(i - 60, 0)].date())])
    info["code"] = os.environ.get("CODE_COMMIT", "?")                # 固定した本番のコード（slow_book_code.sh）
    if since is not None and since < day:
        info["ew"] = [[k, round(v, 6)] for k, v in S._ser(S.ew_monthly(m, elig, str(since.date()), str(day.date())))]
    return t, info


def write_list(t: pd.DataFrame, info: dict, folder: Path) -> Path:
    """1つの晩に1ファイル。同じ晩の一覧がもうあれば、書き換えずに止める。"""
    p = Path(folder) / f"{info['day']}.csv"
    if p.exists():
        raise FileExistsError(f"{p.name} はもうあります。決めた晩の一覧は書き換えません")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# " + json.dumps(info, ensure_ascii=False) + "\n" + t.to_csv(index=False), encoding="utf-8")
    return p


def read_lists(folder: Path) -> dict[pd.Timestamp, tuple[pd.DataFrame, dict]]:
    out = {}
    for p in sorted(Path(folder).glob("20??-??-??.csv")):
        head, body = p.read_text(encoding="utf-8").split("\n", 1)
        import io
        t, side = pd.read_csv(io.StringIO(body), dtype={"code": str}), p.with_name(f"div_{p.name}")
        if "div" not in t and side.exists():                       # 最初の一覧には配当利回りの列が無い。同じデータから後で取り出した値を、別のファイルに置いてある
            t = t.merge(pd.read_csv(side, dtype={"code": str}, comment="#"), on="code", how="left")
        out[pd.Timestamp(p.stem)] = (t, json.loads(head.lstrip("# ")))
    return out


# ---------------------------------------------------------------- 口座（一覧と株価から毎回計算し直す）
def market(cfg: dict, start: str, end: str | None = None) -> S.Mkt:
    """口座の計算に要る値段の表だけを作る（学習表は作らない）。値は slow_167.build の Mkt と同じ。"""
    from autotrade import data as AD
    px, _, fac, div, _ = S.load_prices(cfg, start, end)
    o, h, l, c, v = (px[k] for k in ("open", "high", "low", "close", "volume"))
    return S.Mkt(cal=c.index, codes=np.array(c.columns), o=o.to_numpy("float64"), c=c.ffill().to_numpy("float64"), seen=c.notna().to_numpy(),
                 fac=fac.to_numpy("float64"), div=(div.fillna(0).to_numpy("float64") if div is not None else np.zeros(c.shape)),
                 can=((v > 0) & (h > l) & o.notna()).to_numpy(), turn20=np.full(c.shape, np.nan),
                 sector=AD.sectors(cfg).reindex(c.columns).fillna("?").to_numpy())


def add_days(m: S.Mkt, n: int = 2) -> S.Mkt:
    """最後の日の後に、「前の終値で寄る仮の営業日」を n 日足す。今夜（1日目の約定）と明日の夜（2日目の約定）の注文を読み取るため。"""
    last, seen = m.c[-1], m.seen[-20:].any(axis=0)
    rep = lambda a, row: np.vstack([a, np.repeat(row[None], n, axis=0)])  # noqa: E731
    days = pd.bdate_range(m.cal[-1] + pd.Timedelta(days=1), periods=n)
    return S.Mkt(cal=m.cal.append(days), codes=m.codes, o=rep(m.o, last), c=rep(m.c, last), seen=rep(m.seen, seen), fac=rep(m.fac, m.fac[-1]),
                 div=rep(m.div, np.zeros_like(last)), can=rep(m.can, seen & np.isfinite(last)), turn20=rep(m.turn20, m.turn20[-1]), sector=m.sector)


def matrices(m: S.Mkt, lists: dict, col: str, every: int) -> tuple[np.ndarray, np.ndarray]:
    """一覧を「日 × 銘柄」の点数と、買ってよい印に直す。次の日からの晩（買いを決める晩と、残りを注文する晩）には、入れ替えの晩の一覧をそのまま使う。"""
    sc, ok = np.full(m.c.shape, np.nan, "float32"), np.zeros(m.c.shape, bool)
    at = pd.Index(m.codes)
    i0 = int(m.cal.searchsorted(min(lists)))
    for day, (t, _) in lists.items():
        i, j = int(m.cal.searchsorted(day)), at.get_indexer(t["code"])
        if i >= len(m.cal) or m.cal[i] != day or (i - i0) % every:  # 合わない一覧を黙って飛ばさない
            raise ValueError(f"{day.date()} の一覧は、最初の晩から{every}営業日ごとの日ではありません（株価の暦と合いません）")
        o = t[col].to_numpy()
        k = (j >= 0) & (o >= 0)
        for q in range(i, i + 1 + BUY_NIGHTS):
            if q < len(m.cal):
                sc[q, j[k]], ok[q, j[k]] = -o[k], t["elig"].to_numpy()[k] == 1
    return sc, ok


def replay(m: S.Mkt, lists: dict, col: str, rule: S.Rule = None) -> dict:
    """最初の一覧の晩から最後の株価の日までの口座と、今夜・明日の夜の注文。"""
    rule = rule or RULE
    start = str(min(lists).date())
    x = add_days(m)
    n = len(m.cal)
    res = S.simulate(x, *matrices(x, lists, col, rule.every), rule, start, str(x.cal[-1].date()))
    eq = res["eq"].iloc[:-2]                                       # 仮の2日は成績に入れない
    tr, held = res["trades"], res["open"]
    sell = {q: [(m.codes[t.j], t.u / x.fac[q, t.j]) for t in tr[tr["i1"] == q].itertuples()] for q in (n, n + 1)}
    buy = {q: [(m.codes[j], p[0] / x.fac[q, j]) for j, p in held.items() if p[2] == q] for q in (n, n + 1)}
    now = {m.codes[j]: p[0] / x.fac[n - 1, j] for j, p in held.items() if p[2] < n} | {m.codes[t.j]: t.u / x.fac[n - 1, t.j] for t in tr[(tr["i1"] >= n) & (tr["i0"] < n)].itertuples()}
    return dict(eq=eq, sell=sell[n], buy=buy[n], sell2=sell[n + 1], buy2=buy[n + 1], held=now, trades=tr[tr["i1"] < n], bought=res["bought"])


def now_jst() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)


def night_of(now: pd.Timestamp) -> pd.Timestamp:
    """どの日の晩か。場が閉まる 15:30 より前は、前の日の晩として数える（夜中や朝に遅れて動いたとき。本番の数え方と同じ）。"""
    return (now - pd.Timedelta(hours=15, minutes=30)).normalize()


def next_decision(first: pd.Timestamp, day: pd.Timestamp, every: int) -> tuple[bool, pd.Timestamp]:
    """day が入れ替えの晩か（最初の晩から every 営業日ごと）と、次の入れ替えの晩。土日・祝日・年末年始を除く（本番と同じ暦）。"""
    from kabuscout.pipeline import is_trading_day
    k, d, last = 0, pd.Timestamp(first), pd.Timestamp(day)
    while d < last:
        d += pd.Timedelta(days=1)
        k += is_trading_day(d)
    today = k % every == 0 and (d == pd.Timestamp(first) or is_trading_day(d))
    left, n = every - k % every, d
    while left:
        n += pd.Timedelta(days=1)
        left -= is_trading_day(n)
    return today, n


def decision_nights(first: pd.Timestamp, before: pd.Timestamp, every: int) -> list[pd.Timestamp]:
    """最初の晩から、before より前までの、入れ替えの晩の全部（一覧があるかは見ない）。"""
    out, d = [], pd.Timestamp(first)
    while d < before:
        out.append(d)
        d = next_decision(d, d, every)[1]
    return out


def missed_nights(lists, tonight: pd.Timestamp, every: int) -> list[pd.Timestamp]:
    """一覧が無いまま過ぎた入れ替えの晩。tonight（今の晩）はまだ作れるので入れない。"""
    return [d for d in decision_nights(min(lists), tonight, every) if d not in lists]


def pick_night(lists, night: str, now: pd.Timestamp, every: int) -> pd.Timestamp:
    """手動で指定された晩を確かめて返す。作れるのは、もう来ている入れ替えの晩で、一覧がまだ無いものだけ。"""
    try:
        day = pd.Timestamp(pd.to_datetime(night.strip(), format="%Y-%m-%d"))
    except ValueError:
        raise SystemExit(f"晩は 2027-01-25 の形で指定してください（{night}）")
    if not lists or day < min(lists) or not next_decision(min(lists), day, every)[0]:
        raise SystemExit(f"{day.date()} は入れ替えの晩ではありません。一覧は作りません")
    if day in lists:
        raise SystemExit(f"{day.date()} の一覧はもうあります。決めた晩の一覧は書き換えません")
    if day > night_of(now):
        raise SystemExit(f"{day.date()} の晩はまだ来ていません")
    return day


def made_late(day: pd.Timestamp, now: pd.Timestamp) -> bool:
    """次の営業日の 9:00（一覧どおりに買うはずだった寄付）より後に作ったか。"""
    from kabuscout.pipeline import is_trading_day
    n = pd.Timestamp(day) + pd.Timedelta(days=1)
    while not is_trading_day(n):
        n += pd.Timedelta(days=1)
    return now > n + pd.Timedelta(hours=9)


def warnings_on_top(lists: dict, tonight: pd.Timestamp, every: int) -> list[str]:
    """表の一番上に出すこと: 一覧が無いまま過ぎた入れ替えの晩と、後から作った一覧。"""
    L = [f"**警告: 入れ替えの晩 {d.date()} の一覧がありません。** この回の入れ替えは、下の口座に入っていません。GitHub の Actions の slow-book を手動で起動し、"
         f"night に {d.date()} を入れると、後から作れます（「後から作成」の印が付きます）。" for d in missed_nights(lists, tonight, every)]
    L += [f"**後から作成: {d.date()} の晩の一覧は、{i.get('made_at', '?')} に作りました。** 下の口座は、その晩に注文したものとして計算しています。"
          "「前の晩の注文どおりに買えたか」の確かめには数えません。監理・整理銘柄の一覧と配当の値は、作った時点のものです。" for d, (_, i) in lists.items() if i.get("late")]
    return [x for line in L for x in (line, "")]


def work_tonight(lists, day: pd.Timestamp, every: int) -> str:
    """その晩にすること: decide=一覧を作る（入れ替えの晩） / report=表だけ作り直す（入れ替えの晩の次からの4晩と、週の最後の営業日） / none=何もしない。
    4晩は、一覧を作れなかった入れ替えの晩からも数える（次の晩に、表の一番上に警告を出すため）。"""
    from kabuscout.pipeline import is_trading_day
    if not lists:
        return "decide"
    if day < min(lists) or not is_trading_day(day):
        return "none"
    if next_decision(min(lists), day, every)[0]:
        return "none" if day in lists else "decide"
    k, before, newest = 0, day, decision_nights(min(lists), day, every)[-1]      # k: 一番新しい入れ替えの晩から何営業日目か
    while before > newest and k <= BUY_NIGHTS:
        k += is_trading_day(before)
        before -= pd.Timedelta(days=1)
    after = day + pd.Timedelta(days=1)
    while not is_trading_day(after):
        after += pd.Timedelta(days=1)
    return "report" if 1 <= k <= BUY_NIGHTS or after.isocalendar()[:2] != day.isocalendar()[:2] else "none"


def shares(n: float) -> str:
    """注文の出し方。S株は1回に1〜99株までなので、100株以上は「通常の注文（100株単位）＋S株」に分けて書く。"""
    n = int(round(n))
    if n < 100:
        return f"{n:,}"
    return f"{n:,}（通常 {n // 100 * 100:,}" + (f"＋S株 {n % 100}）" if n % 100 else "）")


def held(n: float, close: float) -> float:
    """S株の成行の買いで押さえられる余力: 株数 × 翌日の値幅の上限の値段（約定すると差額は戻る）。"""
    return n * (close + float(S.limit_width(close)))


def by_hand(t: pd.DataFrame, rule: S.Rule, col: str = AVG, top: int = 30) -> list[str]:
    """自分の口座で回す人のための一覧（ペーパーの口座と持ち高がずれていても使える）: 新しく買う候補と、持ち続けてよい銘柄。
    今は新しく買えない銘柄（売買代金が減ったなど）を持っているときだけ、240位の境目の数銘柄がペーパーの口座とずれることがある。"""
    ok = t[(t[col] >= 0) & (t["elig"] == 1)].sort_values(col).reset_index(drop=True)
    one = rule.capital / rule.n
    edge = ok[col].iloc[min(rule.keep, len(ok)) - 1]                  # 買ってよい銘柄の 240 番目。今は新しく買えない銘柄も、これより上なら持ち続けてよい
    keep = t[(t[col] >= 0) & (t[col] <= edge)].sort_values(col)["code"]
    L = ["**自分の口座で回すとき**: 持っている銘柄のうち、下の「持ち続けてよい銘柄」に無いものを売る（1晩目）。空いた数だけ、候補の上から、まだ持っていないものを買う（2晩目）。",
         "S株の成行の買いは、約定するまで「注文に要る余力」の分だけ余力が押さえられる。入り切らない注文は、約定した後の次の晩に出す。", "",
         f"新しく買う候補（上から{top}。元手 {rule.capital / 1e4:,.0f}万円なら1銘柄 {one:,.0f}円、その半分なら {one / 2:,.0f}円。1株も買えない銘柄は飛ばして次へ）", "",
         f"| 順 | コード | 銘柄 | 終値 | 株数（{one:,.0f}円） | 注文に要る余力 | 株数（{one / 2:,.0f}円） | 注文に要る余力 |", "|---|---|---|---|---|---|---|---|"]
    cell = lambda yen, px: f"{shares(yen // px)} | {held(yen // px, px):,.0f}円" if yen >= px else "0 | —"  # noqa: E731
    L += [f"| {i + 1} | {r.code} | {r.name_} | {r.close:,.0f}円 | {cell(one, r.close)} | {cell(one / 2, r.close)} |"
          for i, r in enumerate(ok.rename(columns={"name": "name_"}).head(top).itertuples())]
    return L + ["", f"持ち続けてよい銘柄（{rule.keep}位以内、上から順）: " + " ".join(keep), ""]


def since_start(cfg: dict, cal: pd.DatetimeIndex) -> list[str]:
    """同じ期間の、買って持つだけの相手（円建て・配当込み）。取れなければ、取れなかったと書く。"""
    from research import etf_hold as H

    def high():
        raw = H.fetch(H.HIGH, str((cal[0] - pd.Timedelta(days=30)).date()), str((cal[-1] + pd.Timedelta(days=1)).date()))
        return {"高配当 ETF 4本の平均（1489・1577・1651・1478、配当込み）": H.average(raw, cal)}
    L = []
    for name, f in (("S&P500・TOPIX", lambda: S.indices(cfg, cal)), ("高配当 ETF 4本の平均", high)):
        try:
            L += [f"| {k} | — | {v.iloc[-1] / v.iloc[0] - 1:+.2%} | {(v / v.cummax() - 1).min():.1%} | — | — |" for k, v in f().items()]
        except Exception as e:
            log.warning("%s が取れません: %s", name, type(e).__name__)
            L.append(f"| {name} | — | 取れませんでした | — | — | — |")
    return L


def review(eq: pd.Series, ew: list | None) -> str:
    """先に決めた見直しの線に当たっているか。等金額との差は、まるごと終わった月だけで、最初の12か月を足す（始めた月は途中からなので入れない）。"""
    dd = float((eq / eq.cummax() - 1).min())
    txt = f"見直しの線（「{AVG}」の口座）: 最大下落 {dd:.1%}（{LINE_DD:.0%} を超えたら知らせる" + ("、**超えました。ユーザーに知らせる**）" if dd < LINE_DD else "）")
    if ew:
        base = pd.Series({pd.Period(k[:7], "M"): v for k, v in ew}).iloc[:-1]       # 最後の月は一覧の晩までの途中なので入れない
        q = (S.monthly(eq).iloc[1:] - base).dropna().iloc[:12]
        if len(q):
            x = float(q.sum())
            txt += f"、対象の等金額との差 {100 * x:+.1f}pt（{q.index[0]}〜{q.index[-1]} の{len(q)}か月。12か月で {100 * LINE_DIFF:.0f}pt より悪ければ止めて調べる" + (
                "、**線より悪い。止めて調べる**）" if len(q) >= 12 and x < LINE_DIFF else "）")
    return txt


def dividend_check(m: S.Mkt, lists: dict, rel: float = 0.01) -> list[str]:
    """一覧の晩に見えていた配当利回りと、今のデータで作り直した値が 1% 以上違う銘柄（§167 の確かめ9 の読み方2）。"""
    L = []
    for day, (t, _) in lists.items():
        i = int(m.cal.searchsorted(day))
        if "div" not in t or i >= len(m.cal):
            continue
        a, b = t["div"].to_numpy(float), yields(m, i, t["code"])
        bad = np.nonzero(np.abs(np.nan_to_num(a) - np.nan_to_num(b)) > rel * np.maximum(np.abs(np.nan_to_num(a)), np.abs(np.nan_to_num(b))) + 1e-3)[0]
        some = "、".join(f"{t['code'].iloc[k]} {a[k]:.2f}%→{b[k]:.2f}%" for k in bad[:15])
        L.append(f"配当の値の点検: {day.date()} の晩の一覧 {len(t)}件のうち、配当利回りが後から 1% 以上変わったもの {len(bad)}件" + (f"（{some}{' ほか' if len(bad) > 15 else ''}）" if len(bad) else ""))
    return L


def report(cfg: dict, folder: Path, end: str | None = None, tonight: pd.Timestamp | None = None) -> str:
    lists = read_lists(folder)
    if not lists:
        raise SystemExit("一覧が1つもありません")
    first, every = min(lists), RULE.every
    m = market(cfg, str((first - pd.Timedelta(days=PAST_DAYS)).date()), end)
    cols = [f"s{s}" for s in SEEDS] + [AVG]
    gone = sorted({c for t, _ in lists.values() for c in t["code"]} - set(m.codes))
    R = {c: replay(m, lists, c) for c in cols}
    a, nm, px = R[AVG], names(cfg), dict(zip(m.codes, m.c[-1] * m.fac[-1]))
    day = m.cal[-1]
    tonight = tonight if tonight is not None else pd.Timestamp(end) if end else night_of(now_jst())
    L = warnings_on_top(lists, tonight, every)
    L += [f"## カメ（ゆっくり持つ AI、§167）の前向きの記録（ペーパー、元手100万円）　株価 {day.date()} まで",
         f"最初の晩 {first.date()}、一覧 {len(lists)}回、次の入れ替えの晩 {next_decision(first, day, every)[1].date()}（その次の晩に買う）", ""]
    if gone:                                                       # 上場廃止の銘柄の列は保存データに残る。消えるのは、保存データを一から作り直したときだけ
        L += [f"**注意: 一覧にあるのに株価のデータに無い銘柄が {len(gone)}件あります（{' '.join(gone[:20])}）。この銘柄を買った分が計算から消えるので、下の口座の数字は正しくありません。**", ""]

    def table(title, rows, buy):
        if not rows:
            return
        L.extend([f"**{title}**（{len(rows)}件" + (f"、合計 約{sum(n * px[c] for c, n in rows) / 1e4:.1f}万円、注文に要る余力 約{sum(held(n, px[c]) for c, n in rows) / 1e4:.1f}万円）" if buy else "）"), "",
                  "| コード | 銘柄 | 株数 | 終値 | 金額 |", "|---|---|---|---|---|"])
        L.extend(f"| {c} | {nm.get(c, '')} | {shares(n)} | {px[c]:,.0f}円 | {n * px[c]:,.0f}円 |" for c, n in rows)
        L.append("")
    table("今夜の売り（翌朝の寄付）", a["sell"], False)
    table("今夜の買い（翌朝の寄付）", a["buy"], True)
    table("明日の夜の買い（見込み。株数は明日の終値で決め直す。今夜の余力に入り切らない分も、ここに回る）", a["buy2"], True)
    if not (a["sell"] or a["buy"] or a["buy2"]):
        L.extend(["今夜の注文はありません。", ""])
    L.extend(["| 口座 | 資産 | 始めてから | 最大下落 | 持っている数 | 終わった取引 |", "|---|---|---|---|---|---|"])
    for c in [AVG] + cols[:-1]:
        q = R[c]
        e = q["eq"]
        L.append(f"| {c} | {e.iloc[-1]:,.0f}円 | {e.iloc[-1] / e.iloc[0] - 1:+.2%} | {(e / e.cummax() - 1).min():.1%} | {len(q['held'])} | {len(q['trades'])} |")
    if len(e) > 1:
        L.extend(since_start(cfg, e.index))
    newest = max(lists)
    L.extend(["", review(a["eq"], lists[newest][1].get("ew")), "", *dividend_check(m, lists)])
    if (day - newest).days <= 6:                                   # 一覧ができてから1週間だけ載せる（古い一覧で売買しないように）
        L.extend(["", f"### {newest.date()} の晩の一覧" + ("（後から作成）" if lists[newest][1].get("late") else ""), *by_hand(lists[newest][0], RULE)])
    L.extend(["", "※ 記録だけです。注文は出しません。過去の成績は将来を約束しません。往復0.2%のコストを引いています。"])
    return "\n".join(L)


def main(argv=None) -> int:
    import argparse

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["decide", "report", "due", "div"])
    p.add_argument("--book", default=str(ROOT / "research" / "slow_book"))
    p.add_argument("--out", default="out")
    p.add_argument("--end", default=None)
    p.add_argument("--night", default="", help="due: 作りそこねた入れ替えの晩（例 2027-01-25）。空なら今夜")
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    a = p.parse_args(argv)
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    if a.cmd == "due":                                              # 今夜の仕事（重い計算の前に見る）。GitHub Actions の出力の形で書く
        ls = read_lists(Path(a.book))
        if a.night.strip():                                         # 手動の指定。作れない晩なら、ここで失敗で止まる
            print(f"work=decide\nday={pick_night(ls, a.night, now_jst(), RULE.every).date()}")
            return 0
        day = pd.Timestamp(a.end) if a.end else night_of(now_jst())
        print(f"work={work_tonight(ls, day, RULE.every)}\nday={day.date()}")
        return 0
    if a.cmd == "div":
        day = pd.Timestamp(a.end)
        m = market(cfg, str((day - pd.Timedelta(days=PAST_DAYS)).date()), a.end)
        if m.cal[-1] != day:
            raise SystemExit(f"{a.end} の株価がありません（{m.cal[-1].date()} まで）")
        t = read_lists(Path(a.book))[day][0][["code"]]
        print(f"=====SLOWDIV {a.end}=====\n" + t.assign(div=yields(m, len(m.cal) - 1, t["code"])).to_csv(index=False) + "=====END=====")
        return 0
    if a.cmd == "decide":
        t, info = decide(cfg, a.end, since=min(read_lists(Path(a.book)), default=None))
        if a.end and info["day"] != str(pd.Timestamp(a.end).date()):
            raise SystemExit(f"{a.end} の株価がまだ揃っていません（揃っているのは {info['day']} まで）。一覧は作りません")
        now = now_jst()
        info.update(made_at=now.strftime("%Y-%m-%d %H:%M JST"), late=made_late(pd.Timestamp(info["day"]), now), commit=os.environ.get("GITHUB_SHA", "?"), data=os.environ.get("CACHE_KEY", "?"))
        f = write_list(t, info, Path(a.out))
        print(f"=====SLOWBOOK {f.name}=====\n{f.read_text(encoding='utf-8')}=====END=====")
        return 0
    txt = report(cfg, Path(a.book), a.end)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "slow_book.md").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
