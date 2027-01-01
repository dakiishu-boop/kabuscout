"""§173: 海外の株で、版2 に1か所だけ手を入れた3つの形を、1回ずつくらべる（日本の株は使わない）。

形・合格の線・結果の後にすることは docs/JOURNAL.md の §173 に、計算の前に書いた。データと版2 の点数は world_170.py が作ったものを、そのまま使う。
株価や銘柄ごとの点数はリポジトリに置かない。3つの形がそろった国が6か国に満たなければ、数字を1つも出さずに止まる。

使い方: python research/world_next.py feats --cc uk --dir D ／ train --cc uk --dir D --job exdiv:0 ／ read --cc uk --dir D --out O ／ judge --out O"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import short_168 as V  # noqa: E402
from research import slow_167 as S  # noqa: E402
from research import world_170 as W  # noqa: E402
from research import world_ideas as I  # noqa: E402

LINES = {"exdiv": 2.7, "recent": 2.9, "peer": 3.0}           # 海外を使う 2回目・3回目・4回目（まとめの t）
NEW = 1.0                                                    # 2019〜26年だけの t
NAMES = {"exdiv": "権利日と配当", "recent": "新しい年を重く（半減期8年）", "peer": "似た動きの仲間"}
FEATS = {"exdiv": ["days_to_ex", "ex_extra"], "peer": ["peer1", "peer5"], "same": ["zero1", "zero2"]}
FAR, KNOWN, LAST, MIN = 84, 60, 4, 2                         # 日数の上限（暦の日）・配当の額が決まるのを待つ営業日・平均する回数と、その下限
HALF, YEAR = 8, 245                                          # 半減期（年）・1年の営業日


def day_rank(v: np.ndarray, ii: np.ndarray) -> np.ndarray:
    return pd.Series(v).groupby(ii).rank(pct=True).to_numpy("float32")


# ---------------------------------------------------------------- 権利日と配当
def exdiv_features(d: dict, m) -> np.ndarray:
    """行 × 2本。days_to_ex: 1年前の権利落ち日の365日後までの暦の日数 ÷ 84（84日より先は空欄）。使うのは281日より前の権利落ち日だけ。
    ex_extra: 過去の権利落ち日の「寄付の下げ − 配当 − 権利落ちしない銘柄の中央値」の直近4回の平均の、その日の中の順位。
    配当の額は権利落ちの後で決まる国があるので、60営業日たった回だけを使う。"""
    ii, jj = d["ii"].astype(int), d["jj"].astype(int)
    T, N = m.c.shape
    day, ex = m.cal.to_numpy().astype("datetime64[D]").astype(int), m.div > 0
    pc = np.vstack([np.full((1, N), np.nan), np.where(m.seen, m.c, np.nan)[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = pd.DataFrame(np.where(m.can, m.o, np.nan) / pc - 1).replace([np.inf, -np.inf], np.nan).to_numpy()
        calm = pd.DataFrame(np.where(ex, np.nan, gap)).median(axis=1).to_numpy()
        more = np.clip(-(gap - calm[:, None]) - m.div / pc, -0.1, 0.1)
    left, extra = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for j in range(N):
        e = np.nonzero(ex[:, j])[0]
        if not len(e):
            continue
        nxt = day[e] + 365
        k = np.searchsorted(nxt, day)                         # その日から後で、最初の見込みの日
        g = k < len(nxt)
        x = nxt[k[g]] - day[g]
        left[g, j] = np.where(x <= FAR, x / FAR, np.nan)
        e = e[np.isfinite(more[e, j])]
        for n in range(MIN - 1, len(e)):
            stop = e[n + 1] + KNOWN if n + 1 < len(e) else T
            extra[e[n] + KNOWN:stop, j] = more[e[max(0, n + 1 - LAST):n + 1], j].mean()
    return np.column_stack([left[ii, jj].astype("float32"), day_rank(extra[ii, jj], ii)])


# ---------------------------------------------------------------- 似た動きの仲間
def peer_features(d: dict, m, top: int = 30, share: float = 0.03, least: int = 10, win: int = 250, need: float = 0.9) -> np.ndarray:
    """行 × 2本: 仲間の過去1日・5日の騰落の平均の、その日の中の順位（仲間がいなければ空欄）。
    仲間は、四半期の最初の営業日の晩に、その晩までの win 日の値動きの相関が高い順に選ぶ（なれる銘柄の share、least〜top 銘柄）。暦の日付で決めるので、データの始まりを変えても同じになる。
    なれるのは、その晩に表に行がある銘柄（売買代金の下限を満たす銘柄）だけ。騰落は、その日の両端1%で切ってから平均する。"""
    ii, jj = d["ii"].astype(int), d["jj"].astype(int)
    T, N = m.c.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log(m.c)                                      # 最後の値で埋めた終値（値の無い日の騰落は 0）
    r1, r5 = np.full((T, N), np.nan, "float32"), np.full((T, N), np.nan, "float32")
    r1[1:], r5[5:] = lc[1:] - lc[:-1], lc[5:] - lc[:-5]
    cut = np.searchsorted(ii, np.arange(T + 1))               # 行は日付の順に並んでいる
    out, quarter = np.full((len(ii), 2), np.nan, "float32"), (m.cal.year * 4 + m.cal.quarter).to_numpy()

    def clip(a):
        g = np.isfinite(a)
        if g.sum() < 50:
            return np.full_like(a, np.nan)
        lo, hi = np.quantile(a[g], [0.01, 0.99])
        return np.clip(np.where(g, a, 0.0), lo, hi)           # 値の無い仲間は 0（動かなかったと見る）

    mates, idx = None, None
    for t in range(win, T):
        if quarter[t] != quarter[t - 1]:
            w = r1[t - win + 1:t + 1]
            ok = (m.seen[t - win + 1:t + 1].mean(axis=0) >= need) & (np.isfinite(w).mean(axis=0) >= need)
            uni = np.zeros(N, bool)
            uni[jj[cut[t]:cut[t + 1]]] = True
            idx, mate = np.nonzero(ok)[0], np.nonzero(ok & uni)[0]
            n = int(np.clip(round(share * len(mate)), least, top))
            if len(mate) <= 5 * least:                        # 銘柄が50以下の晩は作らない
                mates = None
                continue
            z = np.nan_to_num(np.where(np.abs(w) > 0.6, np.nan, w)[:, ok]).astype("float32")
            z -= z.mean(axis=1, keepdims=True)                # その日の全体の動きを抜く
            z = (z - z.mean(axis=0)) / (z.std(axis=0) + 1e-9)
            at = np.full(N, -1)
            at[idx] = np.arange(len(idx))
            q = at[mate]
            c = z.T @ z[:, q] / win
            c[q, np.arange(len(q))] = -9                      # 自分は仲間に入れない
            mates = mate[np.argpartition(-c, n, axis=1)[:, :n]]
        if mates is None or cut[t] == cut[t + 1]:
            continue
        row = np.full(N, -1)
        row[idx] = np.arange(len(idx))
        s = slice(cut[t], cut[t + 1])
        k = row[jj[s]]
        g = k >= 0
        for col, a in enumerate((r1[t], r5[t])):
            v, x = clip(a), np.full(len(k), np.nan)
            x[g] = v[mates[k[g]]].mean(axis=1)
            out[s, col] = pd.Series(x).rank(pct=True).to_numpy("float32")
    return out


def features(form: str, d: dict, m) -> np.ndarray:
    return dict(exdiv=exdiv_features, peer=peer_features, same=lambda d, m: np.zeros((len(d["ii"]), 2), "float32"))[form](d, m)


# ---------------------------------------------------------------- 学ぶ
def weight(ii: np.ndarray, purge: int, half: float | None) -> np.ndarray | None:
    """学ぶ行の重み: 締めの日から half 年で半分（平均1）。half が無ければ None（版2 と同じ学び方）。"""
    if not half:
        return None
    w = 0.5 ** ((purge - 1 - ii.astype(float)) / (YEAR * half))
    return w / w.mean()


def walk(d: dict, m, y: np.ndarray, seed: int, half: float | None = None) -> np.ndarray:
    """slow_167.walk_forward（版2 の学び方）の写し。違うのは、行に重みを付けられることだけ。"""
    from autotrade.model import make_model
    ii, years, every = d["ii"], m.cal.year.to_numpy(), V.B.EVERY
    out = np.full(len(ii), np.nan, dtype="float32")
    for yr in range(W.Y0, W.Y1 + 1):
        first = int(np.searchsorted(m.cal, pd.Timestamp(f"{yr}-01-01")))
        if first >= len(m.cal) or first < 500:
            continue
        purge = first - (W.H + 2)
        tr = (ii < purge) & d["elig"] & np.isfinite(y) & (ii % every == seed % every)
        te = years[ii] == yr
        if te.any():
            out[te] = make_model(None, seed).fit(d["X"][tr], y[tr], sample_weight=weight(ii[tr], purge, half)).predict(d["X"][te])
    return out


def save(f: Path, x: np.ndarray) -> None:
    np.save(f.with_name("tmp_" + f.name), x)
    f.with_name("tmp_" + f.name).rename(f)


def feats(cc: str, d: Path) -> str:
    """足す特徴量を作って置く（成績は計算しない）。返すのは、値のある行の割合。"""
    _, w, m, _, _ = W.load(cc, d)
    L = []
    for form in ("exdiv", "peer"):
        f = d / f"{cc}_{form}_X.npy"
        if not f.exists():
            save(f, features(form, w, m))
        x, late = np.load(f), m.cal.year.to_numpy()[w["ii"]] >= W.Y0
        L += [f"{n} {np.isfinite(x[late, k]).mean():.0%}" for k, n in enumerate(FEATS[form])]
    return f"{cc}: 値のある行（{W.Y0}年から） " + "・".join(L)


def train(cc: str, d: Path, form: str, seed: int) -> None:
    f = d / f"{cc}_{form}_{seed}.npy"
    if f.exists():
        return
    t0 = time.time()
    _, w, m, lab, _ = W.load(cc, d)
    if form == "same":                                        # 確かめ: 何も足さなければ、版2 の点数と1つも違わない
        w = V.add_features(w, FEATS[form], features(form, w, m))
    elif form in FEATS:
        w = V.add_features(w, FEATS[form], np.load(d / f"{cc}_{form}_X.npy"))
    save(f, walk(w, m, lab["v2"], seed, HALF if form == "recent" else None))
    print(f"{datetime.now(ZoneInfo('Asia/Tokyo')):%H:%M:%S} {cc} {form} {seed}: {time.time() - t0:.0f}秒", flush=True)


# ---------------------------------------------------------------- くらべる
def compare(cc: str, d: Path, workers: int = 4) -> dict:
    """版2 と3つの形を、同じ口座・同じ日で計算する。数字は書き出すだけで、印刷しない。"""
    c = W.CC[cc]
    _, w, m, _, _ = W.load(cc, d)
    V.SMALL = W.narrow(c)
    el = S.elig_wide(w, m)
    ew = S.ew_monthly(m, el, W.F0, W.F1)
    out = dict(cc=cc, name=c.name, month={}, sums={})
    for form in ("v2", *LINES):
        sc = S.to_wide(w, I.score(cc, d, form), m)
        e = V.edge_daily(w, m, sc, el, W.F0, W.F1)
        out["month"][f"{form}_edge"] = W.ser(e.groupby(e.index.to_period("M")).mean())
        for name, r in zip(("25", "5"), W.rules("v2", c)):
            t = V.accounts(m, [sc], el, r, W.F0, W.F1, ew, workers=workers)
            mo = V.month_mean(t)
            mo.index = pd.PeriodIndex(mo.index, freq="M")
            out["month"][f"{form}_acc{name}"] = W.ser(mo)
            out["sums"][f"{form}_{name}"] = {k: round(float(t[k].mean()), 5) for k in ("after_tax", "dd", "turnover")}
    return out


def view(r: dict, form: str) -> dict:
    """world_ideas.judge が読む形（a = 版2、b = 案）。"""
    pick = lambda q: {f"{t}_{k.split('_', 1)[1]}": v for t, f in (("a", "v2"), ("b", form)) for k, v in q.items() if k.split("_", 1)[0] == f}  # noqa: E731
    return dict(cc=r["cc"], name=r["name"], month=pick(r["month"]), sums=pick(r["sums"]))


def judge(rs: list[dict], form: str, key: str = "acc25") -> dict:
    """数え方は §171 の追加2 と同じ（world_ideas.judge）。線は §173。"""
    j = I.judge([view(r, form) for r in rs], key)
    ok = j["n"] >= I.LEAST and j["t"] >= LINES[form] and len(j["pos"]) >= I.SHARE * j["n"] - 1e-9 and all(x >= 0 for x in j["halves"].values()) and j["t_new"] >= NEW
    return {**j, "ok": bool(ok)}


def text(rs: list[dict]) -> str:
    if len(rs) < I.LEAST:
        raise SystemExit(f"{len(rs)}か国しかそろっていない（{I.LEAST}か国以上で1回だけ読む）。数字は出さない")
    L = [f"### 3つの形と版2 の差（{len(rs)}か国、種の組は1つ。米国は 2019年以降だけ）",
         "| 形 | 25銘柄の口座の差（年） | t（線） | プラスの国 | 2010〜18年 | 2019〜26年（t、線 1.0） | 選ぶ力の差（t） | 5銘柄の口座の差（t） | 回転の差（年） | 判定 |", "|---|---|---|---|---|---|---|---|---|---|"]
    js = {f: {k: judge(rs, f, k) for k in ("acc25", "edge", "acc5")} for f in LINES}
    for f, line in LINES.items():
        a, e, b = (js[f][k] for k in ("acc25", "edge", "acc5"))
        turn = np.mean([r["sums"][f"{f}_25"]["turnover"] - r["sums"]["v2_25"]["turnover"] for r in rs])
        L.append(f"| {NAMES[f]} | {100 * a['mean']:+.2f}pt | {a['t']:.2f}（{line}） | {len(a['pos'])}/{a['n']} | {100 * a['halves']['2010〜18']:+.2f}pt | {100 * a['halves']['2019〜26']:+.2f}pt（{a['t_new']:.2f}） | "
                 f"{100 * e['mean']:+.3f}%（{e['t']:.2f}） | {100 * b['mean']:+.2f}pt（{b['t']:.2f}） | {turn:+.1f}倍 | **{'合格' if a['ok'] else '不採用'}** |")
    L += ["", "国ごとの 25銘柄の口座の差（年、pt）", "| 国 | " + " | ".join(NAMES.values()) + " |", "|---|" + "---|" * len(LINES)]
    L += [f"| {r['name']} | " + " | ".join(f"{100 * js[f]['acc25']['each'][r['cc']]:+.1f}" for f in LINES) + " |" for r in rs]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["feats", "train", "read", "judge"])
    ap.add_argument("--cc")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--job", help="形:種（例 exdiv:0）")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.what == "feats":
        print(feats(a.cc, a.dir), flush=True)
        return 0
    if a.what == "train":
        form, seed = a.job.split(":")
        train(a.cc, a.dir, form, int(seed))
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "read":
        (a.out / f"{a.cc}.json").write_text(json.dumps(compare(a.cc, a.dir, a.workers), ensure_ascii=False))
        print(f"{a.cc}: 書いた（成績は、そろってから judge で1回だけ見る）")
        return 0
    done = a.out / "result.md"
    if not done.exists():                                     # 読むのは1回だけ。2回目からは、最初に読んだ結果をそのまま出す
        rs = {q["cc"]: q for q in (json.loads(f.read_text()) for f in a.out.glob("*.json"))}
        done.write_text(text([rs[c] for c in W.CC if c in rs]) + f"\n\n読んだ時刻: {datetime.now(ZoneInfo('Asia/Tokyo')):%Y-%m-%d %H:%M} JST\n")
    print(done.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
