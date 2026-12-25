"""§167 の「本番のデータの弱点」の段0・段1（読むだけ。本番・キャッシュ・台帳・通知には触れない。成績は出さない）。

  python research/data_weak_167.py list                 # 段0: 直す配当と株価の一覧（§167 の64件・4銘柄の数え直し、8銘柄の配当の今の状態）
  python research/data_weak_167.py surprise             # 段0: 「予想との差」が、その晩にどう見えていたか（件数と割合だけ）
  python research/data_weak_167.py rank                 # 段1: 今のモデルのまま、その晩の値と今の値で点を付け直したときの入れ替わり
  python research/data_weak_167.py merge --log log.txt --steps steps.csv --out all.csv    # 一覧と、3倍以上の段差の一覧を1つの表にする（手元で）

list は research/slow_167.py（PR 104）の repair_prices・repair_dividends を使う。公開のログには、直す一覧と、件数・割合だけを出す（銘柄ごとの「予想との差」は出さない）。

結果を見る前に決めたこと（2026-12-24）:
- 配当の誤り: 会社の開示の1株配当（J-Quants・決算短信の XBRL）を、権利落ち日より後（同じ日を含む）の分割の比率で割った額が正しい額。
  保存データの値が正しい額より大きく、その倍率が分割の比率（1つか、続けて起きた分の積）と 3% 以内で合うときだけ「誤り」。2% 以内で正しい額と合えば「正しい」。どちらでもなければ「合わない」と数えて、直さない。
- 開示は、その期の実績 → 次の年の開示に載った前の年の実績 → 予想 の順に使う。予想しか無いものは、そう書く。
- 分割の後に出た開示と予想は、分割後の単位に書き直されていることがある（正しい12円・開示も12円・5分割だと、2.4円に直してしまう）。だから、その値だけでは「誤り」としない。
  前後それぞれ4回までの配当（保存データの値 = 分割の後の単位。同じ判定で誤りとみたものは除く）とも比べ、直した額が前後のどれかと 1.6倍以内で、しかも今の値より前後に近いときだけ「直す」。
  近さは |ln(額 ÷ 前後の配当)| の一番小さいもの。同じ近さ・離れている・前後の配当が無いものは「迷う」に入れ、理由を書く。1.6倍は見本の repair_dividends と同じ幅。
  その期の実績が分割の前に出ていれば、書き直しは起こらないので、前後とは比べない。
- 逆に、今の値が分割前の単位のままで、開示だけが書き直されていることもある（今の値60円・開示12円・5分割）。分割の後に出た開示か予想で、今の値 ÷ 開示の額が分割の比率と 3% 以内で合うものは「書き直し」とし、
  開示の額そのものを直した値の候補にして「迷う」に入れる（自動では直さない）。
- 開示を1つずつ読んで確かめたものは CONFIRMED に書き、前後との比べより優先する。
- 段差の一覧の「掃除の後にも残る」: clean_panel を通した終値で、同じ足から始まる3倍以上・3分の1以下の段差が残るか。残らないものは「掃除で消える」とし、またぐ行を除く対象にしない。
- 開示の無い古い配当は repair_dividends の決まりに従う。開示と食い違うときは開示を取る。
- 株価: 分割の記録（比率 1.9倍以上・0.53倍以下）の前後8営業日に、同じ向き・同じ比率（12% 以内）の段差が残っているものを「直す」。1.2〜1.9倍の分割は、本当の値動きと区別しにくいので「迷う」に入れるだけ。
- 「1営業日後の質」の数え方: 1つの決算を1回と数える。その晩の最初の記録（scored と scored_wide）と、保存データの今の値を、使い始めの日が同じ決算どうしで比べる。
  今の値があるのに記録で空なら「欠け」、1pt 以上違えば「違い」。
- 段1の入れ替わりの数は「少なくともこれだけ」と読む（その晩に条件から外れた銘柄は記録に無い）。
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WATCH = ["8766", "8343", "5805", "8360", "8361", "8388", "8551", "9956"]    # 1月末から「権利取り」に誤って入るおそれのある8銘柄
MUST = [("8011", "2026-08-28"), ("4616", "2026-11-27")]                     # repair_dividends が見落とすと分かっているもの
START = "2002-01-01"
SAME, HIT, NEAR = 0.02, 0.03, 8
COLS = ["種類", "銘柄", "日", "今の値", "直した値", "比", "掃除の後にも残る", "根拠", "扱いの案"]
SIDE, WIDE, JUMP = 4, float(np.log(1.6)), 3.0
# 会社の開示を読んで、分割の前の単位と確かめた配当（銘柄・基準日の月）
CONFIRMED = {("4616", "2026-11"): "会社の開示で確認（2026-08-31: 11/30 基準・1株を3株、期末配当は「株式分割前の株式数を基準に実施」。2026-10-15: 45円→150円に増額、単位の変更の記載なし）"}
Q_END = {"FirstQuarterMember": 9, "SecondQuarterMember": 6, "ThirdQuarterMember": 3, "YearEndMember": 0}    # 期末から何か月前か
_num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731


def month_end(d, back: int = 0) -> pd.Series:
    return pd.to_datetime(d) - pd.DateOffset(months=back) + pd.offsets.MonthEnd(0)


# ---------------------------------------------------------------- 会社の開示の1株配当
def disclosed(fins: pd.DataFrame | None, facts: pd.DataFrame | None) -> pd.DataFrame:
    """銘柄・基準日（月末）ごとの、開示された1株配当。kind: 実績／前の年の実績／予想。1つの基準日に1行（実績を優先。実績は最も早い開示、予想は最も新しい開示）。"""
    parts = []
    if fins is not None and len(fins):
        f = fins.assign(code=fins["Code"].astype(str).str[:4], disc=pd.to_datetime(fins["DiscDate"], errors="coerce"),
                        fy=pd.to_datetime(fins["CurFYEn"], errors="coerce")).dropna(subset=["disc", "fy"])
        for col, back, kind, years in (("Div1Q", 9, "実績", 0), ("Div2Q", 6, "実績", 0), ("Div3Q", 3, "実績", 0), ("DivFY", 0, "実績", 0),
                                       ("FDiv1Q", 9, "予想", 0), ("FDiv2Q", 6, "予想", 0), ("FDiv3Q", 3, "予想", 0), ("FDivFY", 0, "予想", 0),
                                       ("NxFDiv2Q", 6, "予想", 1), ("NxFDivFY", 0, "予想", 1)):
            if col in f:
                fy = f["fy"] + pd.DateOffset(years=years)
                parts.append(pd.DataFrame({"code": f["code"], "rec": month_end(fy, back), "dps": _num(f[col]), "disc": f["disc"], "kind": kind}))
    if facts is not None and len(facts):
        x = facts[(facts["element"] == "DividendPerShare") & ~facts["context"].str.contains("PreviousMember|LowerMember|UpperMember")]
        ym = x["title"].astype(str).str.normalize("NFKC").str.extract(r"(\d{4})年\s*(\d{1,2})月期")
        x = x.assign(y=_num(ym[0]), m=_num(ym[1]), q=x["context"].str.extract(r"_(\w+?QuarterMember|YearEndMember)_")[0]).dropna(subset=["y", "m", "q"])
        year = x["context"].str.extract(r"^(Prior|Current|Next)Year")[0].map({"Prior": -1, "Current": 0, "Next": 1})
        for q, back in Q_END.items():
            for dy in (-1, 0, 1):
                g = x[(x["q"] == q) & (year == dy)]
                if g.empty:
                    continue
                fy = pd.to_datetime(dict(year=g["y"].astype(int) + dy, month=g["m"].astype(int), day=1))
                kind = np.where(g["context"].str.contains("Forecast"), "予想", "前の年の実績" if dy < 0 else "実績")
                parts.append(pd.DataFrame({"code": g["code"].astype(str), "rec": month_end(fy, back), "dps": _num(g["value"]),
                                           "disc": pd.to_datetime(g["pubdate"]), "kind": kind}))
    if not parts:
        return pd.DataFrame(columns=["code", "rec", "dps", "disc", "kind"])
    d = pd.concat(parts, ignore_index=True)
    d = d[d["dps"] > 0]
    d["o"] = d["kind"].map({"実績": 0, "前の年の実績": 1, "予想": 2})
    d["t"] = np.where(d["kind"] == "予想", -1, 1) * d["disc"].astype("datetime64[ns]").astype("int64")
    return d.sort_values(["code", "rec", "o", "t"]).drop_duplicates(["code", "rec"]).drop(columns=["o", "t"]).reset_index(drop=True)


def check_dividend(x: float, dps: float, ratios: list[float]) -> tuple[str, float, float]:
    """(正しい／誤り／合わない, 正しい額, 倍率)。ratios: 権利落ち日以後（同じ日を含む）の分割の比率を日付順に。"""
    right = dps / float(np.prod(ratios)) if ratios else dps
    r = x / right
    if abs(r - 1) <= SAME:
        return "正しい", right, r
    return ("誤り" if is_split(r, ratios) else "合わない"), right, r


def is_split(r: float, ratios: list[float]) -> bool:
    """倍率 r が、分割の比率（1つか、続けて起きた分の積）と合うか。"""
    runs = {float(np.prod(ratios[a:b])) for a in range(len(ratios)) for b in range(a + 1, len(ratios) + 1)}
    return r > 1.1 and any(abs(r / k - 1) <= HIT for k in runs if k > 1.1)


def split_list(splits: pd.DataFrame, code: str) -> pd.Series:
    if code not in splits:
        return pd.Series(dtype=float)
    s = splits[code]
    return s[(s > 0) & (s != 1)].astype(float).sort_index()


def dividend_rows(div: pd.DataFrame, splits: pd.DataFrame, disc: pd.DataFrame) -> pd.DataFrame:
    """開示と照らせる配当の1回ごとの判定。note: 「誤り」のうち、直さずに迷うに回す理由（空なら直す）。権利落ち日は基準日の1〜数営業日前なので、基準日の15日前から当日まで（20日締めの会社も入るように）のものを組にする。"""
    rows, cols = [], ["code", "ex", "x", "right", "r", "status", "kind", "later", "ok"]
    for code, g in disc.groupby("code"):
        if code not in div:
            continue
        s = div[code]
        s = s[s > 0]
        sp = split_list(splits, code)
        for rec, dps, kind, when in g[["rec", "dps", "kind", "disc"]].itertuples(index=False):
            near = s[(s.index <= rec) & (s.index >= rec - pd.Timedelta(days=15))]
            if len(near) != 1:
                continue
            t, x = near.index[0], float(near.iloc[0])
            aft = sp[sp.index >= t]
            st, right, r = check_dividend(x, float(dps), list(aft))
            later = kind == "予想" or bool((aft.index <= when).any())          # 分割の後に出た開示（書き直されているかもしれない）
            if st == "合わない" and later and is_split(x / float(dps), list(aft)):
                st, right, r = "書き直し", float(dps), x / float(dps)
            rows.append((code, t, x, right, r, st, kind, later, CONFIRMED.get((code, f"{rec:%Y-%m}"), "")))
    out = pd.DataFrame(rows, columns=cols)
    out["note"] = ""
    wrong = {(c, t) for c, t, st in out[["code", "ex", "status"]].itertuples(index=False) if st in ("誤り", "書き直し")}
    for i, a in out[(out["status"] == "誤り") & out["later"].astype(bool) & (out["ok"] == "")].iterrows():
        s = div[a["code"]]
        s = s[s > 0]
        s = s[[t == a["ex"] or (a["code"], t) not in wrong for t in s.index]]
        n = s.index.get_loc(a["ex"])
        out.loc[i, "note"] = near_neighbours(a["x"], a["right"], np.r_[s.iloc[max(0, n - SIDE):n], s.iloc[n + 1:n + 1 + SIDE]])
    return out


def near_neighbours(x: float, right: float, others: np.ndarray) -> str:
    """直した額の方が前後の配当に近ければ空文字、そうでなければ迷う理由。"""
    if not len(others):
        return "前後の配当が無く、比べられない"
    a, b = (float(np.abs(np.log(v / others)).min()) for v in (right, x))
    if a >= b - 1e-9:
        return f"今の値の方が前後の配当に近いか同じ（{np.exp(b):.2f}倍、直すと {np.exp(a):.2f}倍）"
    return "" if a <= WIDE else f"直しても前後の配当から {np.exp(a):.2f}倍離れている"


# ---------------------------------------------------------------- 株価: 分割が記録されているのに段差が残っているもの
def price_steps(close: pd.DataFrame, splits: pd.DataFrame, lo: float = 1.2) -> pd.DataFrame:
    rows = []
    for code in splits.columns.intersection(close.columns):
        c = close[code]
        c = c[c > 0]
        for d, k in split_list(splits, code).items():
            size = max(k, 1 / k)
            if size < lo or len(c) < 2:
                continue
            i = int(c.index.searchsorted(d))
            best = None
            for t in range(max(1, i - NEAR), min(len(c), i + NEAR + 1)):
                r = float(c.iloc[t] / c.iloc[t - 1])
                err = abs(r * k - 1)
                if err < 0.12 and (best is None or err < best[0]):
                    best = (err, t, r)
            if best:
                _, t, r = best
                rows.append((code, c.index[t - 1], c.index[t], float(c.iloc[t - 1]), float(c.iloc[t]), r, float(k), d, size >= 1.9))
    return pd.DataFrame(rows, columns=["code", "d0", "d1", "c0", "c1", "r", "k", "split", "sure"])


def build_list(checked: pd.DataFrame, ruled: list, steps: pd.DataFrame) -> pd.DataFrame:
    """直す一覧。checked: dividend_rows、ruled: repair_dividends の一覧（銘柄・日・前の額・後の額）。"""
    out, known = [], {(c, t): (st, y, kd) for c, t, y, st, kd in checked[["code", "ex", "right", "status", "kind"]].itertuples(index=False)}
    rule = {(c, t): (x, y) for c, t, x, y in ruled}
    for a in checked[checked["status"] == "誤り"].itertuples(index=False):
        why = f"開示の{a.kind}" + ("（分割の後か予想）" if a.later else "") + ("＋見本の決まり" if (a.code, a.ex) in rule else "")
        out.append(("配当", a.code, a.ex, a.x, a.right, a.r, "", "。".join(w for w in (why, a.ok, a.note) if w), "迷う" if a.note else "直す"))
    for a in checked[checked["status"] == "書き直し"].itertuples(index=False):
        out.append(("配当", a.code, a.ex, a.x, a.right, a.r, "", f"開示の{a.kind}が書き直し後の単位とみられる" + ("＋見本の決まり" if (a.code, a.ex) in rule else ""), "迷う"))
    for (c, t), (x, y) in rule.items():
        st, right, kd = known.get((c, t), (None, None, None))
        if st in ("誤り", "書き直し"):
            continue
        if st == "正しい":
            out.append(("配当", c, t, x, x, 1.0, "", f"見本の決まりでは誤り、開示の{kd}とは一致", "直さない"))
        elif st == "合わない":
            out.append(("配当", c, t, x, y, x / y, "", f"見本の決まり。開示の{kd}（{right:.4g}）とは合わない", "迷う"))
        else:
            out.append(("配当", c, t, x, y, x / y, "", "見本の決まり（開示なし）", "直す"))
    for s in steps.itertuples(index=False):
        out.append(("株価", s.code, s.d1, s.c0, s.c0 * s.r, 1 / s.r, "", f"{s.split:%Y-%m-%d} の分割 {s.k:g} が、{s.d0:%Y-%m-%d} までの株価に入っていない",
                    "直す" if s.sure else "迷う"))
    o = pd.DataFrame(out, columns=COLS).sort_values(["種類", "日", "銘柄"]).reset_index(drop=True)
    o["日"] = pd.to_datetime(o["日"]).dt.strftime("%Y-%m-%d")
    return o


def jumps(c: pd.DataFrame) -> pd.DataFrame:
    """値のある前の足との比が3倍以上・3分の1以下の足（株式併合の調べの道具と同じ数え方）。"""
    rows = []
    for k in c.columns:
        x = c[k]
        x = x[x > 0]
        r = x.to_numpy()[1:] / x.to_numpy()[:-1]
        rows += [(k, x.index[j], x.index[j + 1], float(x.iloc[j]), float(x.iloc[j + 1]), float(r[j])) for j in np.flatnonzero((r >= JUMP) | (r <= 1 / JUMP))]
    return pd.DataFrame(rows, columns=["code", "d0", "d1", "c0", "c1", "r"])


def after_clean(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """生の終値の段差ごとに、掃除した終値にも段差が残るか（left）。掃除は段差の後の数日を消すので、段差の前の足から始まる段差を探す。"""
    a, b = jumps(raw), jumps(clean)
    have = set(zip(b["code"], b["d0"]))
    return a.assign(left=[(c, d) in have for c, d in zip(a["code"], a["d0"])])


def cmd_list(cfg: dict) -> None:
    from research import slow_167 as S
    from kabuscout import jquants, tdnet_xbrl
    from kabuscout.data import PriceStore
    store = PriceStore(cfg["data"]["price_dir"])
    splits, div = store._raw("splits"), store.load_dividends()
    close = store.load(fields=["close"], drop_closed=True)["close"]
    print(f"保存データの最後の日: {close.index[-1]:%Y-%m-%d}、{close.shape[1]}銘柄")
    disc = disclosed(jquants.load_fins(cfg), tdnet_xbrl.load(cfg))
    checked = dividend_rows(div, splits, disc)
    print("開示と照らせた配当:", len(checked), checked.groupby(["kind", "status"]).size().to_dict())

    ruled, plain = [], S.repair_dividends
    def keep(dv, f, *a, **k):  # 見本の決まりが直した一覧を、そのまま受け取る
        done = plain(dv, f, *a, **k)
        ruled.extend(done)
        return done
    S.repair_dividends = keep
    try:
        _, _, fac, _, fixes = S.load_prices(cfg, START, None)
    finally:
        S.repair_dividends = plain
    rule = [(fac.columns[j], fac.index[t], x, y) for j, t, _, x, y in ruled]
    cont = [f for f in fixes if f[4] == "続く"]
    known = [f for f in cont if any(abs(k * f[3] - 1) < 0.12 and abs((d - f[2]).days) <= 14 for d, k in split_list(splits, f[0]).items())]
    print(f"数え直し: 見本の決まりが直す配当 {len(rule)}件（§167 は64件）、株価の直し {len(fixes)}件（§167 は360件）")
    print(f"  うち分割の記録があるのに段差が残る株価 {len(known)}件・{len({f[0] for f in known})}銘柄（§167 は4銘柄）", [(f[0], f"{f[2]:%Y-%m-%d}", round(f[3], 4)) for f in known])

    out = build_list(checked, rule, price_steps(close, splits))
    print("一覧の件数:", out.groupby(["種類", "扱いの案"]).size().to_dict())
    print("8銘柄と、見落としと分かっている2件の、今の状態:")
    for c, ex in [(c, None) for c in WATCH] + MUST:
        s = div[c][div[c] > 0] if c in div else pd.Series(dtype=float)
        t = (s.index[-1] if len(s) else None) if ex is None else pd.Timestamp(ex)
        q = checked[(checked["code"] == c) & (checked["ex"] == t)] if ex is None else checked[(checked["code"] == c) & ((checked["ex"] - t).abs() <= pd.Timedelta(days=5))]
        if q.empty:
            print(" ", c, "照らせる開示か配当が無い。最後の配当:", [(f"{d:%Y-%m-%d}", round(float(v), 3)) for d, v in s.tail(3).items()])
        for a in q.itertuples(index=False):
            print(" ", c, f"{a.ex:%Y-%m-%d}", a.status + (f"（迷う: {a.note}）" if a.note else ""), "今の値", round(a.x, 3), "正しい額", round(a.right, 3), "根拠", a.kind)
    stocks = [c for c in close.columns if not c.startswith("^")]
    left = after_clean(close[stocks], store.load(codes=stocks)["close"])
    print(f"3倍以上の段差: 生の終値 {len(left)}件（12/24 は428件）、掃除の後にも残る {int(left['left'].sum())}件（指示担当の確認は124件）")
    print("#####CSV")
    print(out.to_csv(index=False, float_format="%.6g"), end="")
    print("#####END")
    print("#####LEFT")
    print(left.to_csv(index=False, float_format="%.6g"), end="")
    print("#####LEFTEND")


# ---------------------------------------------------------------- 予想との差
def first_records(folder: Path) -> pd.DataFrame:
    """その日の最初の実行の記録だけ。"""
    fs = sorted(folder.glob("*.parquet"))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_parquet(p) for p in fs], ignore_index=True)
    d["date"], d["code"] = pd.to_datetime(d["date"]), d["code"].astype(str)
    return d[d["run_at"] == d.groupby("date")["run_at"].transform("min")].reset_index(drop=True)


def now_values(cfg: dict, start: str = "2026-04-01") -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """今の保存データから作る「予想との差」と「使い始めからの日数」（pool と同じ作り方）。"""
    from kabuscout import data, earnings, events, tdnet
    p = data.PriceStore(cfg["data"]["price_dir"]).load(start=start)
    c = p["close"]
    w = earnings.wide_features(earnings.combine(earnings.load(cfg), events.earnings_dates(tdnet.load(cfg))), c, p["volume"],
                               data.market_series(c[data.MARKET_PROXY]))
    return w["earn_surprise"], w["earn_age"], c.index


def attach(rec: pd.DataFrame, surp: pd.DataFrame, age: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """記録の行に、今の値（now）と、使い始めの日が今も同じか（same）を付ける。"""
    i, j = cal.get_indexer(rec["date"]), surp.columns.get_indexer(rec["code"])
    ok = (i >= 0) & (j >= 0)
    get = lambda w: np.where(ok, w.to_numpy()[i, j], np.nan)  # noqa: E731
    na = get(age)
    a = rec["earn_age"].to_numpy("float64")
    start = np.where(ok & np.isfinite(a), i - np.nan_to_num(a), -1).astype(int)
    return rec.assign(now=get(surp), same=ok & (na == a), start=start)


def seen(rec: pd.DataFrame, k: int) -> dict:
    """使い始めの k 営業日後の晩に、どう見えていたか。1つの決算（銘柄・使い始めの日）を1回と数える。"""
    g = rec[(rec["earn_age"] == k) & rec["same"] & rec["now"].notna()].drop_duplicates(["code", "start"])
    miss = g["earn_surprise"].isna()
    v = g[~miss]
    d = (v["earn_surprise"] - v["now"]).abs()
    return dict(晩=k, 決算=len(g), 欠け=int(miss.sum()), 見えた=len(v), 違い=int((d >= 1).sum()), 符号が逆=int((v["earn_surprise"] * v["now"] < 0).sum()))


def cmd_surprise(cfg: dict) -> None:
    base = cfg["data"]["db_path"].parent
    r = pd.concat([first_records(base / "scored"), first_records(base / "scored_wide")], ignore_index=True)
    r = r.drop_duplicates(["date", "code"])          # 同じ晩に両方にある行は scored を使う
    a = attach(r, *now_values(cfg))
    has = a["earn_age"].notna()
    print(f"記録 {a['date'].nunique()}晩・{len(a)}行。決算のある行 {int(has.sum())}、うち使い始めの日が今と違う行 {int((has & ~a['same']).sum())}（比べから外す）")
    pct = lambda n, m: f"{n / m:.1%}" if m else "-"  # noqa: E731
    for k in (0, 1, 2, 3, 5):
        s = seen(a, k)
        print(s, "欠け", pct(s["欠け"], s["決算"]), "違い", pct(s["違い"], s["見えた"]))
    e = a[a["same"] & a["now"].notna() & (a["earn_age"] == 0)].drop_duplicates(["code", "start"])
    if len(e) >= 8:
        q = e["now"].abs().quantile([0.25, 0.5, 0.75]).round(1).tolist()
        print("形3 のくじの境目（予想との差の大きさの4等分）:", q)
        for n, (lo, hi) in enumerate(zip([-1] + q, q + [np.inf])):
            for k in (0, 1, 5):
                print(" 大きさ", n + 1, seen(a[(a["now"].abs() > lo) & (a["now"].abs() <= hi)], k))


def with_now(d: pd.DataFrame, surp_min: float) -> pd.DataFrame:
    """使い始めの日が同じ行の「予想との差」を今の値にし、「決算好反応」の印も付け直す。どの戦略にも当たらなくなった行は落とす。"""
    x = d.copy()
    x.loc[x["same"], "earn_surprise"] = x.loc[x["same"], "now"].astype(x["earn_surprise"].dtype)
    off = (x["s_earnings_drift"] == 1) & (x["earn_surprise"] < surp_min)
    x.loc[off, "s_earnings_drift"] = 0
    x.loc[off, "n_strat"] = x.loc[off, "n_strat"] - 1
    x.loc[off, "strategies"] = x.loc[off, "strategies"].map(lambda s: re.sub(r"(^|,)\s*earnings_drift(?=,|$)", "", str(s)).strip(", "))
    return x[x["n_strat"] > 0]


def swaps(a: pd.DataFrame, b: pd.DataFrame, n: int) -> int:
    """a の上位 n のうち、b の上位 n に入らない数。"""
    return len(set(a["code"].head(n)) - set(b["code"].head(n)))


def cmd_rank(cfg: dict) -> None:
    from kabuscout import learner, strategies
    from kabuscout.pipeline import params_path
    con = sqlite3.connect(f"file:{cfg['data']['db_path']}?mode=ro", uri=True)
    bundle, weights = learner.load_active(con, cfg), learner.load_strategy_weights(con)
    if bundle is None:
        raise SystemExit("本番のモデルが読めないので止めます")
    surp_min = strategies.load_params(params_path(cfg))["earnings_drift"]["surp"]
    r = first_records(cfg["data"]["db_path"].parent / "scored")
    a = attach(r, *now_values(cfg))
    print("モデル", bundle["version"], "決算好反応の線", surp_min, f"{a['date'].nunique()}晩・{len(a)}行")
    tot = dict(晩=0, 値が変わった行=0, 落ちた行=0, 上位2=0, 上位15=0, 上位2が変わった晩=0, 上位15が変わった晩=0)
    for _, g in a.groupby("date"):
        n = with_now(g, surp_min)
        x, y = learner.score(g, bundle, weights), learner.score(n, bundle, weights)
        s2, s15 = swaps(x, y, 2), swaps(x, y, 15)
        chg = g["same"] & ~((g["now"] == g["earn_surprise"]) | (g["now"].isna() & g["earn_surprise"].isna())) & ~((g["now"] - g["earn_surprise"]).abs() < 0.01)
        for k, v in zip(tot, (1, int(chg.sum()), len(g) - len(n), s2, s15, int(s2 > 0), int(s15 > 0))):
            tot[k] += v
    print("少なくともこれだけ（その晩に条件から外れた銘柄は記録に無い）:", tot, f"上位2 は {2 * tot['晩']}件、上位15 は {15 * tot['晩']}件のうち")


# ---------------------------------------------------------------- 1つの表
def merge(ours: pd.DataFrame, steps: pd.DataFrame, left: pd.DataFrame) -> pd.DataFrame:
    """3倍以上の段差の一覧（株式併合の調べ）を足して1つにする。同じ銘柄・同じ日の段差が両方にあるときは、株価を直せる方（こちらの一覧）を残す。
    left: after_clean の結果。steps の後に新しく見つかった段差も足す。"""
    day = lambda x: pd.to_datetime(x).dt.strftime("%Y-%m-%d")  # noqa: E731
    text = lambda x: x.map(lambda v: "" if pd.isna(v) else str(v))  # noqa: E731
    s = pd.DataFrame({"銘柄": steps["銘柄"].astype(str), "日": day(steps["段差の日"]), "今の値": steps["前の終値"], "後": steps["段差の日の終値"], "比": steps["比"],
                      "split": text(steps["近くの分割の記録"]), "real": text(steps["本物とみたもの(推測)"])})
    f = pd.DataFrame({"銘柄": left["code"].astype(str), "日": day(left["d1"]), "今の値": left["c0"], "後": left["c1"], "比": left["r"], "split": "", "real": ""})
    keep = dict(zip(zip(f["銘柄"], f["日"]), left["left"].astype(bool)))
    old = set(zip(s["銘柄"], s["日"]))
    s = pd.concat([s, f[[k not in old for k in zip(f["銘柄"], f["日"])]]], ignore_index=True)
    state = [keep.get(k) for k in zip(s["銘柄"], s["日"])]
    s["種類"], s["直した値"] = "3倍以上の段差", np.nan
    s["掃除の後にも残る"] = [{True: "残る", False: "残らない", None: "今のデータに段差が無い"}[k] for k in state]
    s["根拠"] = [f"段差の日の終値 {c:g}" + (f"。近くの分割の記録 {p}" if p else "") + (f"。本物とみたもの: {r}" if r else "") for c, p, r in zip(s["後"], s["split"], s["real"])]
    s["扱いの案"] = ["今のデータに段差が無い" if k is None else "掃除で消える" if not k else "残す（本物とみたもの）" if r else "またぐ行を除く（線は 17 の担当が決める）"
                 for k, r in zip(state, s["real"])]
    o = ours.assign(銘柄=ours["銘柄"].astype(str))
    fixed = o[(o["種類"] == "株価") & (o["扱いの案"] == "直す")]
    s = s[~pd.MultiIndex.from_frame(s[["銘柄", "日"]]).isin(pd.MultiIndex.from_frame(fixed[["銘柄", "日"]]))]
    return pd.concat([o, s], ignore_index=True)[COLS]


def from_log(text: str, name: str = "CSV", end: str = "END", code: str = "銘柄") -> pd.DataFrame:
    """Actions のログ（行頭に時刻が付く）から一覧を取り出す。"""
    import io
    lines = [re.sub(r"^.*?\d{4}-\d\d-\d\dT[\d:.]+Z ", "", x) for x in text.splitlines()]
    a = max(i for i, x in enumerate(lines) if x.strip() == "#####" + name)
    b = next(i for i in range(a, len(lines)) if lines[i].strip() == "#####" + end)
    return pd.read_csv(io.StringIO("\n".join(lines[a + 1:b])), dtype={code: str})


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "surprise", "rank", "merge"])
    for k in ("--log", "--steps", "--out"):
        ap.add_argument(k)
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        log = Path(a.log).read_text()
        o = merge(from_log(log), pd.read_csv(a.steps, dtype={"銘柄": str}), from_log(log, "LEFT", "LEFTEND", "code"))
        o.to_csv(a.out, index=False, encoding="utf-8-sig")
        print(json.dumps({f"{k[0]}・{k[1]}": int(v) for k, v in o.groupby(["種類", "扱いの案"]).size().items()}, ensure_ascii=False))
        return 0
    from kabuscout.config import load_config
    {"list": cmd_list, "surprise": cmd_surprise, "rank": cmd_rank}[a.cmd](load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
