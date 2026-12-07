"""ジャーナル §123: Claude で読んだ開示の中身（決算短信・修正の理由）で、発表の後の値動きが続くか。

使い方（Mac で。データは Mac だけにある）:
    python research/drift_123.py --data /path/to/kabuscout/data --px /path/to/px [--horizon 15]
--px には open.parquet・close.parquet（列=銘柄コード、行=日付。2026-09〜）を置く。
判定の基準は JOURNAL §123（結果を見る前に commit 済み）。
"""
import argparse
import glob
import json

import numpy as np
import pandas as pd

T_NEED = 2.58  # 5つの仮説のボンフェローニ（両側 0.05/5）
CLIP = 0.5
SPLIT = pd.Timestamp("2026-10-30")  # 前半 10/13〜10/29・後半 10/30〜11/06


def load(data, name):
    fs = [f for f in glob.glob(f"{data}/{name}/*.parquet") if "done" not in f]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def trading_days(close):
    # 休場日の行（ほとんどの銘柄に値が無い日）を外す
    ok = close.notna().mean(axis=1) > 0.5
    return close.index[ok]


def attach(df, op, cl, days, horizon):
    days = pd.DatetimeIndex(days)
    out = []
    for r in df.itertuples():
        code = str(r.code)[:4]
        if code not in cl.columns:
            continue
        pub = pd.Timestamp(r.pubdate)
        d0 = pub.normalize()
        late = pub.hour * 60 + pub.minute >= 15 * 60 + 30
        i = days.searchsorted(d0, side="right" if late else "left")  # 反応日 R の位置
        if i < 1 or i + horizon >= len(days):
            continue
        R, Rm1, Rp1, Rh = days[i], days[i - 1], days[i + 1], days[i + horizon]
        react = cl.loc[R] / cl.loc[Rm1] - 1
        drift = cl.loc[Rh] / op.loc[Rp1] - 1
        rx, dx = react.get(code), drift.get(code)
        if pd.isna(rx) or pd.isna(dx):
            continue
        out.append(dict(r._asdict(), R=R, react=rx - react.mean(), drift=dx - drift.mean()))
    o = pd.DataFrame(out)
    o["react"] = o["react"].clip(-CLIP, CLIP)
    o["drift"] = o["drift"].clip(-CLIP, CLIP)
    o["code4"] = o["code"].astype(str).str[:4]
    return o.drop_duplicates(["code4", "R"])


def ols_cluster(y, X, g):
    """OLS と、群（R の日）でクラスターした標準誤差（小標本の補正つき）。"""
    X = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    groups = pd.unique(g)
    for k in groups:
        m = g == k
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G, n, p = len(groups), len(y), X.shape[1]
    c = G / (G - 1) * (n - 1) / (n - p) if G > 1 else 1.0
    V = c * XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.diag(V)), G


def test(df, a_mask, b_mask):
    d = df[a_mask | b_mask].copy()
    if not a_mask[d.index].any() or not b_mask[d.index].any():
        return None
    y = d["drift"].to_numpy()
    X = np.column_stack([a_mask[d.index].astype(float).to_numpy(), d["react"].to_numpy()])
    b, se, G = ols_cluster(y, X, d["R"].to_numpy())
    res = dict(n_a=int(a_mask.sum()), n_b=int(b_mask.sum()), mean_a=float(df.loc[a_mask, "drift"].mean()),
               mean_b=float(df.loc[b_mask, "drift"].mean()), diff=float(b[1]), t=float(b[1] / se[1]) if se[1] > 0 else float("nan"),
               clusters=int(G))
    halves = {}
    for name, hm in (("前半", d["pubdate"] < SPLIT), ("後半", d["pubdate"] >= SPLIT)):
        dd = d[hm]
        a, bb = dd[a_mask[dd.index]], dd[b_mask[dd.index]]
        halves[name] = float(a["drift"].mean() - bb["drift"].mean()) if len(a) and len(bb) else None
    res["halves"] = halves
    hv = [v for v in halves.values() if v is not None]
    res["same_sign"] = len(hv) == 2 and np.sign(hv[0]) == np.sign(hv[1]) == np.sign(res["diff"])
    res["pass"] = bool(abs(res["t"]) >= T_NEED and res["same_sign"])
    return res


def hypotheses(q, r):
    return {
        "Q1 短信: 上方修正 − 下方修正": (q, q["guidance_change"] == "raised", q["guidance_change"] == "lowered"),
        "Q2 短信: 新しい還元あり − なし": (q, q["new_return"] == True, q["new_return"] == False),  # noqa: E712
        "Q3 短信: 書きぶり良い − 悪い": (q, q["outlook_tone"] == "positive", q["outlook_tone"] == "negative"),
        "R1 修正: 上方の続く理由 − 一度きり・混在": (r, (r["fy_direction"] == "up") & (r["persistence"] == "recurring"),
                                       (r["fy_direction"] == "up") & r["persistence"].isin(["one_off", "mixed"])),
        "R2 修正: 上方 − 下方": (r, r["fy_direction"] == "up", r["fy_direction"] == "down"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--px", required=True)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--out")
    a = ap.parse_args()
    op, cl = pd.read_parquet(f"{a.px}/open.parquet"), pd.read_parquet(f"{a.px}/close.parquet")
    days = trading_days(cl)
    op, cl = op.loc[days], cl.loc[days]
    q = attach(load(a.data, "tdnet_quals"), op, cl, days, a.horizon).reset_index(drop=True)
    r = attach(load(a.data, "tdnet_reasons"), op, cl, days, a.horizon).reset_index(drop=True)
    print(f"株価 {days[0].date()}〜{days[-1].date()}（{len(days)}取引日）・期間 R+1 始値 → R+{a.horizon} 終値")
    print(f"短信 {len(q)}件・修正 {len(r)}件（測れた分）")
    out = {}
    for name, (df, ma, mb) in hypotheses(q, r).items():
        res = test(df, ma, mb)
        sub = df[df["react"] >= 0.03]
        ref = test(sub.reset_index(drop=True), ma[sub.index].reset_index(drop=True), mb[sub.index].reset_index(drop=True)) if len(sub) else None
        out[name] = dict(main=res, ref_react3=ref)
        if res:
            print(f"{name}: 件数 {res['n_a']}/{res['n_b']}・平均 {res['mean_a']:+.2%}/{res['mean_b']:+.2%}・差（反応を調整）{res['diff']:+.2%}"
                  f" t={res['t']:+.2f}（{res['clusters']}日）・前半 {res['halves']['前半']}・後半 {res['halves']['後半']} → {'見込みあり' if res['pass'] else '証拠なし'}")
        if ref:
            print(f"   参考 反応+3%以上: 件数 {ref['n_a']}/{ref['n_b']}・差 {ref['diff']:+.2%} t={ref['t']:+.2f}")
    print(f"全体: 短信の15日超過 平均 {q['drift'].mean():+.2%}・修正 {r['drift'].mean():+.2%}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
