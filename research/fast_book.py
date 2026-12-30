"""§168 の版2（短期の AI × S株。2026-12-26 からの呼び名は「フクロウ」）の、毎晩の一覧と前向きの記録（ペーパー）。形は research/short_168.py の V2。

  python research/fast_book.py due --book book                      # 今夜することがあるか（ワークフロー用）
  python research/fast_book.py decide --out book --end 2026-12-25   # その晩の一覧を1つ書き出す
  python research/fast_book.py report --book book --out out         # 一覧と株価から口座を計算し直し、今夜の注文と成績を出す
  （--form v3 で、版3 の候補の控え。report には版2 の一覧のフォルダを --peer で渡す。注文には使わない。§172）

決まり（PR 104 のブランチ claude/fervent-planck-tap3hg の docs/JOURNAL.md §168。ここの §172 も同じブランチの節。main の JOURNAL に同じ番号の節があっても、別の話）:
- 一覧は毎晩1つ。決めた晩のものを後から書き換えない（1つの晩に1ファイル）。口座は、一覧と株価から毎回計算し直す。
- 口座は、種の組ごとの7つと、人が使う「平均」（7組の日ごとの順位の平均）の8つ。一覧の無い晩は、注文を出さない晩として数える。
- 夜に注文し、翌朝の寄付で約定する（S株の 14:00〜翌7:00 の注文）。空いた枠の買いは、売れた日の晩の一覧で決める。
- 本番の口座・通知・キャッシュには触れない（読むだけ）。注文は出さない。
"""
from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import short_168 as V  # noqa: E402
from research import slow_167 as S  # noqa: E402
from research import slow_book as B  # noqa: E402

log = logging.getLogger("fast_book")
AVG = B.AVG
COLS = [f"s{k}" for k in V.SETS] + [AVG]
V3 = replace(V.V2, label="front")                 # 版3 の候補（§172）: 学ぶ答えだけを「1〜5営業日後の騰落の平均の残り」に変える。2026-12-25 に固定した。変えない
LATE = {"v2": pd.Timedelta(hours=6), "v3": pd.Timedelta(hours=6, minutes=45)}      # この時刻より後に始まった回では作らない（計算に約30分、注文は 7:00 まで。版3 の候補は、研究用の時間帯の確認に合わせる）
WAIT = 5                                          # 買収の発表から何営業日たったら、持っている銘柄を売りに出すか
KEEP_ROWS = 200                                   # 一覧に残す深さ（買ってよい銘柄の中の順位）。持ち続ける幅（50位）より広く


# ---------------------------------------------------------------- 買収の発表があった銘柄（手で回す人のための一覧だけに使う。ペーパーの口座と点数は変えない）
def bought_out(cfg: dict, cal: pd.DatetimeIndex, i: int) -> dict[str, str]:
    """持っていたら、順位に関係なく売る銘柄 → {コード: 理由}。いま続いている買収の話（tdnet.pending_buyouts）のうち、最初の発表から WAIT 営業日たったもの。
    値幅の上限があるので、買付の値段まで上がり切るのに何日かかかる。発表のすぐ後は入れない。上場廃止が決まる（整理銘柄になる）と、
    SBI の S株では売れなくなるので、その前に売る（PR 104 のブランチの JOURNAL §176）。"""
    from kabuscout import tdnet
    td, day = tdnet.load(cfg), cal[i]
    now = tdnet.pending_buyouts(td, day)
    if not now:
        return {}
    ev = td[td["code"].isin(list(now)) & (td["pubdate"] >= day - pd.Timedelta(days=365)) & (td["pubdate"] <= day + pd.Timedelta(days=1))]
    end = ev[ev["events"].str.contains("tob_end")].groupby("code")["pubdate"].max()
    st = ev[ev["events"].str.contains("tob_target")]
    st = st[~(st["pubdate"] <= pd.to_datetime(st["code"].map(end)))].sort_values("pubdate")     # 不成立・撤回で終わった前の話は数えない
    new = ~(st.groupby("code")["pubdate"].diff() <= pd.Timedelta(days=180))                     # 前の発表から半年より空いたら、別の話として数え直す
    first, last = (x.groupby("code")["pubdate"].max() for x in (st[new], st))                   # 日数は、いまの話の最初の発表から数える。理由には、いちばん新しい発表の日を書く
    return {c: f"買収の発表 {last[c].month}/{last[c].day}" for c, d in first.items() if i + 1 - int(cal.searchsorted(d.normalize(), side="right")) >= WAIT}


# ---------------------------------------------------------------- その晩の一覧
def decide(cfg: dict, end: str | None = None, f: V.Form | None = None) -> tuple[pd.DataFrame, dict]:
    """最後の日（株価が揃っている日）の引け後の一覧と、その情報。点数の作り方は short_168.ref_set の版2 と同じ。"""
    f = f or V.V2
    d, m = S.build(cfg, horizons=sorted({V.H, *f.horizons}), end=end, events=True, fund=False)
    i, cols = B.last_full_day(m.seen), [c for c in d["names"] if c not in V.DROP]
    q, day = V.widen(d, m, f.horizons) if f.low else d, m.cal[i]
    raw = [x[i:i + 1].copy() for x in V.form_scores(q, m, f, list(V.SETS), day.year, day.year, cols)]
    sc = {f"s{k}": x[0] for k, x in zip(V.SETS, raw)}
    sc[AVG] = S.rank_mean(raw)[0]
    elig, bad = S.elig_wide(q, m)[i], B.do_not_buy(cfg, day)
    ok = elig & ~np.isin(m.codes, list(bad))
    t = B.shortlist(sc, ok, m.codes, KEEP_ROWS)
    at, nm = pd.Index(m.codes).get_indexer(t["code"]), B.names(cfg)
    t.insert(1, "name", [nm.get(c, "") for c in t["code"]])
    t.insert(2, "small", (~(m.turn20[i, at] >= V.SMALL)).astype(int))              # 売買代金1億円未満（コストを上乗せする）。株価と売買代金の数字は、公開の一覧に残さない
    info = dict(day=str(day.date()), last_price=str(m.cal[-1].date()), stocks=int(np.isfinite(sc[AVG]).sum()), can_buy=int(ok.sum()), cols=len(cols),
                skipped={c: w for c, w in bad.items() if c in set(m.codes[elig])},
                sell={c: w for c, w in {**delisting(bad), **bought_out(cfg, m.cal, i)}.items() if c in set(t["code"])}, form=repr(f))
    return t, info


# ---------------------------------------------------------------- 口座（一覧と株価から毎回計算し直す）
def matrices(m: S.Mkt, lists: dict, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一覧を「日 × 銘柄」の点数・買ってよい印・売買代金（小さい銘柄かどうかだけが分かる仮の値）に直す。一覧の無い晩は点数が無いので、注文も出ない。"""
    sc, ok, tv = np.full(m.c.shape, np.nan, "float32"), np.zeros(m.c.shape, bool), np.full(m.c.shape, np.nan)
    at = pd.Index(m.codes)
    for day, (t, _) in lists.items():
        i, j = int(m.cal.searchsorted(day)), at.get_indexer(t["code"])
        if i >= len(m.cal) or m.cal[i] != day:
            raise ValueError(f"{day.date()} の一覧の日が、株価の暦にありません")
        o = t[col].to_numpy()
        k = (j >= 0) & (o >= 0)
        sc[i, j[k]], ok[i, j[k]], tv[i, j[k]] = -o[k], t["elig"].to_numpy()[k] == 1, np.where(t["small"].to_numpy()[k] == 1, 0.0, 2 * V.SMALL)
    return sc, ok, pd.DataFrame(tv).ffill().to_numpy()             # 持っているうちに一覧から外れた銘柄は、最後に載っていた晩の印のまま


def replay(m: S.Mkt, lists: dict, col: str, rule: V.Rule | None = None) -> dict:
    """最初の一覧の晩から最後の株価の日までの口座と、今夜の注文（最後の株価の日の一覧があるときだけ）。"""
    x, n = B.add_days(m, 1), len(m.cal)
    sc, ok, tv = matrices(x, lists, col)
    res = V.simulate(replace(x, turn20=tv), sc, ok, rule or V.V2.five, str(min(lists).date()), str(x.cal[-1].date()))
    tr, pos = res["trades"], res["open"]
    real = lambda u, j: u / x.fac[n - 1, j]  # noqa: E731
    return dict(eq=res["eq"].iloc[:-1], trades=tr[tr["i1"] < n],
                sell=[(m.codes[t.j], real(t.u, t.j)) for t in tr[tr["i1"] == n].itertuples()], buy=[(m.codes[j], real(p[0], j)) for j, p in pos.items() if p[2] == n],
                held={m.codes[j]: real(p[0], j) for j, p in pos.items() if p[2] < n} | {m.codes[t.j]: real(t.u, t.j) for t in tr[(tr["i1"] == n) & (tr["i0"] < n)].itertuples()})


def form_of(name: str) -> V.Form:
    return {"v2": V.V2, "v3": V3}[name]


def read_form(folder: Path, f: V.Form) -> dict:
    """形 f の一覧だけを読む。ほかの形の一覧が混ざっていたら止める（まちがった一覧で注文を出さないため）。"""
    lists = B.read_lists(folder)
    bad = [d for d, (_, i) in lists.items() if i.get("form", repr(f)) != repr(f)]
    if bad:
        raise SystemExit(f"{folder}: 別の形の一覧が混ざっています（{min(bad).date()} など {len(bad)}回）")
    return lists


def too_late(now: pd.Timestamp, form: str = "v2") -> bool:
    """取引のある日の朝おそくから 15:30 まで。このときに「昨夜の一覧」を作っても、寄付の注文に間に合わない（GitHub の定時実行は何時間も遅れることがある）。"""
    from kabuscout.pipeline import is_trading_day
    return LATE[form] <= now - now.normalize() < pd.Timedelta(hours=15, minutes=30) and is_trading_day(now.normalize())


def due(lists, day: pd.Timestamp) -> str:
    """その晩にすること: decide=一覧を作る / none=何もしない（休みの日と、もう一覧のある晩）。"""
    from kabuscout.pipeline import is_trading_day
    return "decide" if is_trading_day(day) and day not in lists else "none"


def delisting(bad: dict[str, str]) -> dict[str, str]:
    """持っていたら、その晩から売る銘柄 → {コード: 理由}。東証の監理・整理銘柄と上場廃止予定（B.do_not_buy の一覧）のうち、買収の発表が無いもの。
    買収なら買付の値段で落ち着くので WAIT だけ待つ（bought_out）。それ以外は待つ理由が無い。整理銘柄になると、SBI の S株では売れなくなる。"""
    return {c: "上場廃止のおそれ" for c, w in bad.items() if not w.startswith("買収の発表")}


def by_hand(t: pd.DataFrame, px: dict[str, float], r: V.Rule, col: str = AVG, out: dict[str, str] = {}) -> list[str]:
    """自分の口座で回す人のための一覧（ペーパーの口座と持ち高が違っていても使える）。px: その晩の終値。out: 順位に関係なく売る銘柄と、その理由（「持ち続けてよい銘柄」から抜く）。"""
    ok = t[(t[col] >= 0) & (t["elig"] == 1)].sort_values(col).reset_index(drop=True)
    keep = t[(t[col] >= 0) & (t[col] <= ok[col].iloc[min(r.keep, len(ok)) - 1])].sort_values(col)["code"]
    gone, keep = [c for c in keep if c in out], [c for c in keep if c not in out]
    one = r.capital / r.n
    L = [f"**自分の口座で回すとき**（{r.n}銘柄。注文は翌朝 7:00 まで）",
         "1. 持っている銘柄のうち、下の「持ち続けてよい銘柄」に無いものを売る。",
         f"2. 空いている枠（{r.n} − 今持っている数。今夜売りに出した銘柄は、まだ持っている方に数える）の数だけ、候補の上から、まだ持っていないものを買う。{r.depth}位までに無ければ、その枠は休む。",
         "3. 今朝売れた代金が買付余力に入っているかを、注文の前に見る。足りない分は次の晩に回す。", "",
         f"新しく買う候補（元手 {r.capital / 1e4:,.0f}万円なら1銘柄 {one:,.0f}円、その半分なら {one / 2:,.0f}円）",
         f"| 順 | コード | 銘柄 | 終値 | 株数（{one:,.0f}円） | 要る余力 | 株数（{one / 2:,.0f}円） | 要る余力 |", "|---|---|---|---|---|---|---|---|"]
    cell = lambda yen, px: f"{B.shares(yen // px)} | {B.held(yen // px, px):,.0f}円" if yen >= px else "0 | —"  # noqa: E731
    L += [f"| {i + 1} | {w.code} | {w.name_}{'（小さい）' if w.small else ''} | {px[w.code]:,.0f}円 | {cell(one, px[w.code])} | {cell(one / 2, px[w.code])} |"
          for i, w in enumerate(ok.rename(columns={"name": "name_"}).head(r.depth).itertuples())]
    return L + ["", "（小さい）= 1日の売買代金が1億円未満。100株以上をふつうの成行で出すと、自分の注文で値段が動くことがある。", "", f"持ち続けてよい銘柄（{r.keep}位以内、上から順）: " + " ".join(keep), "",
                *(["※ 順位に関係なく売る銘柄（持っていたら）: " + " ".join(f"{c}（{out[c]}）" for c in gone), ""] if gone else [])]


def report(cfg: dict, folder: Path, end: str | None = None) -> str:
    lists, r = read_form(folder, V.V2), V.V2.five
    if not lists:
        raise SystemExit("一覧が1つもありません")
    first, newest = min(lists), max(lists)
    m = B.market(cfg, str((first - pd.Timedelta(days=B.PAST_DAYS)).date()), end)
    R, day = {c: replay(m, lists, c) for c in COLS}, m.cal[-1]
    a, nm, px = R[AVG], B.names(cfg), dict(zip(m.codes, m.c[-1] * m.fac[-1]))
    nights = [x for x in m.cal if first <= x <= day]
    L = [f"## フクロウ（短期の AI の版2、§168）の前向きの記録（ペーパー、元手{r.capital / 1e4:,.0f}万円）　株価 {day.date()} まで",
         f"最初の晩 {first.date()}、一覧 {len(lists)}回、一覧の無い晩 {sum(x not in lists for x in nights)}回", ""]
    if newest != day:
        L += [f"**注意: {day.date()} の晩の一覧がまだありません（一番新しい一覧は {newest.date()}）。古い一覧で注文しないこと。**", ""]
    for title, rows, buy in (("今夜の売り（翌朝の寄付）", a["sell"], False), ("今夜の買い（翌朝の寄付）", a["buy"], True)):
        if rows:
            L += [f"**{title}**（{len(rows)}件）", "| コード | 銘柄 | 株数 | 終値 | 金額 |" + (" 要る余力 |" if buy else ""), "|---|---|---|---|---|" + ("---|" if buy else "")]
            L += [f"| {c} | {nm.get(c, '')} | {B.shares(k)} | {px[c]:,.0f}円 | {k * px[c]:,.0f}円 |" + (f" {B.held(k, px[c]):,.0f}円 |" if buy else "") for c, k in rows] + [""]
    if not (a["sell"] or a["buy"]):
        L += ["今夜の注文はありません（ペーパーの口座）。", ""]
    L += ["| 口座 | 資産 | 始めてから | 最大下落 | 持っている数 | 終わった取引 |", "|---|---|---|---|---|---|"]
    for c in [AVG] + COLS[:-1]:
        e = R[c]["eq"]
        L.append(f"| {c} | {e.iloc[-1]:,.0f}円 | {e.iloc[-1] / e.iloc[0] - 1:+.2%} | {(e / e.cummax() - 1).min():.1%} | {len(R[c]['held'])} | {len(R[c]['trades'])} |")
    if len(a["eq"]) > 1:
        L += B.since_start(cfg, a["eq"].index)
    if newest == day:
        L += ["", f"### {newest.date()} の晩の一覧", *by_hand(lists[newest][0], px, r, out=lists[newest][1].get("sell", {}))]
    return "\n".join(L + ["", "※ 記録だけです。注文は出しません。過去の成績は将来を約束しません。往復0.1%（売買代金1億円未満の銘柄は0.3%）のコストを引いています。"])


def top(t: pd.DataFrame, k: int, col: str = AVG) -> set[str]:
    """買ってよい銘柄の、上から k 銘柄。"""
    return set(t[(t["elig"] == 1) & (t[col] >= 0)].nsmallest(k, col)["code"])


def report_next(cfg: dict, folder: Path, peer: Path, end: str | None = None) -> str:
    """版3 の候補の控え（§172）。版2 との重なりと注文の数だけを見る。注文に使う表は出さない。どちらを使うかも、ここでは決めない。"""
    mine, base = read_form(folder, V3), read_form(peer, V.V2)
    if not mine:
        raise SystemExit("版3 の候補の一覧が1つもありません")
    both, first = sorted(set(mine) & set(base)), min(mine)
    L = ["**候補の控えです。この一覧で注文しないでください。** 注文に使うのは fast-book ブランチ（フクロウ＝版2）の一覧だけです。", "",
         "## 版3 の候補（§172）の控え（ペーパー）", f"最初の晩 {first.date()}、一覧 {len(mine)}回、版2 の一覧もある晩 {len(both)}回", ""]
    if both:
        m = B.market(cfg, str((both[0] - pd.Timedelta(days=B.PAST_DAYS)).date()), end)
        R = [replay(m, {d: x[d] for d in both}, AVG, f.five) for x, f in ((base, V.V2), (mine, V3))]
        same = {k: np.mean([len(top(base[d][0], k) & top(mine[d][0], k)) for d in both]) for k in (5, 25)}
        L += [f"両方の一覧がある晩だけで、同じ日に始めてくらべる（株価 {m.cal[-1].date()} まで、元手{V3.five.capital / 1e4:,.0f}万円）。", "",
              "| | 版2 | 版3 の候補 |", "|---|---|---|",
              "| 約定した注文 | " + " | ".join(f"{2 * len(x['trades']) + len(x['held'])}件" for x in R) + " |",
              "| 資産 | " + " | ".join(f"{x['eq'].iloc[-1]:,.0f}円" for x in R) + " |", "",
              f"選ぶ銘柄の重なり（毎晩の平均）: 上位5のうち {same[5]:.1f}、上位25のうち {same[25]:.1f}"]
    return "\n".join(L + ["", "※ この控えで、版2 と版3 の候補のどちらを使うかは決めません（日本だけの記録で見分けるには約27年以上かかる計算。PR 104 のブランチの docs/JOURNAL.md §172）。記録だけです。注文は出しません。"])


def notice(t: pd.DataFrame, day: pd.Timestamp, url: str, col: str = AVG) -> tuple[str, str]:
    """一覧ができたときの短い知らせ。持っている銘柄はここでは分からないので、注文の中身は注文票のページで出す。"""
    from kabuscout.pipeline import is_trading_day
    due_ = day + pd.Timedelta(days=1)
    while not is_trading_day(due_):
        due_ += pd.Timedelta(days=1)
    say = lambda d: f"{d.month}/{d.day}（{'月火水木金土日'[d.weekday()]}）"  # noqa: E731
    ok = t[(t[col] >= 0) & (t["elig"] == 1)].sort_values(col).head(5)
    return f"🦉 フクロウの一覧ができました　{say(day)}の晩", "\n".join([
        f"注文は {say(due_)} の**朝7:00 まで**。過ぎたら、その日は出しません。",
        f"今夜の注文を見る: {url}",
        "上の5つ: " + "、".join(f"{c} {n}" for c, n in zip(ok["code"], ok["name"])),
        "持っている銘柄がどれも50位以内なら、注文が無い晩もあります。"])


def main(argv=None) -> int:
    import argparse
    import os

    from kabuscout.config import load_config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["due", "decide", "report", "notify"])
    p.add_argument("--form", choices=list(LATE), default="v2", help="v2 = 版2（注文に使う一覧）、v3 = 版3 の候補の控え（§172）")
    p.add_argument("--book", default="book")
    p.add_argument("--peer", default="peer", help="--form v3 の report で使う、版2 の一覧のフォルダ")
    p.add_argument("--out", default="out")
    p.add_argument("--end", default=None)
    p.add_argument("--data", default=None, help="data フォルダ（手元の試し用）")
    a = p.parse_args(argv)
    if a.cmd == "due":
        now = pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)
        day, late = (pd.Timestamp(a.end), False) if a.end else (B.night_of(now), too_late(now, a.form))
        if late:
            log.warning("%s に始まったので、%s の晩の一覧は作りません（寄付の注文に間に合わない）", now.strftime("%H:%M"), day.date())
        from kabuscout.pipeline import is_trading_day
        yes = lambda d: "yes" if is_trading_day(d) else "no"  # noqa: E731
        print(f"work={'none' if late else due(B.read_lists(Path(a.book)), day)}\nday={day.date()}\nopen={yes(day)}\ntoday_open={yes(now.normalize())}")
        return 0
    cfg = load_config()
    if a.data:
        cfg["data"]["price_dir"], cfg["data"]["db_path"] = Path(a.data) / "prices", Path(a.data) / "kabuscout.db"
    if a.cmd == "decide":
        t, info = decide(cfg, a.end, form_of(a.form))
        if a.end and info["day"] != str(pd.Timestamp(a.end).date()):
            raise SystemExit(f"{a.end} の株価がまだ揃っていません（揃っているのは {info['day']} まで）。一覧は作りません")
        info.update(made_at=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M JST"), commit=os.environ.get("GITHUB_SHA", "?"), data=os.environ.get("CACHE_KEY", "?"))
        f = B.write_list(t, info, Path(a.out))
        print(f"=====FASTBOOK {f.name}=====\n{f.read_text(encoding='utf-8')}=====END=====")
        return 0
    if a.cmd == "notify":  # Discord と ntfy（設定してある方）へ。送れなくても一覧には関係しない
        from kabuscout import notify
        lists, day = B.read_lists(Path(a.book)), pd.Timestamp(a.end)
        if day not in lists:
            raise SystemExit(f"{day.date()} の晩の一覧がありません。知らせは送りません")
        print("知らせを送った先:", "・".join(notify.send_text(cfg, *notice(lists[day][0], day, cfg["site"]["url"]))) or "なし")
        return 0
    txt = report(cfg, Path(a.book), a.end) if a.form == "v2" else report_next(cfg, Path(a.book), Path(a.peer), a.end)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "fast_book.md").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
