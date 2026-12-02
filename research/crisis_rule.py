"""検証: 特例モード（市場の急変の自動判定 regimes.market_stress）の基準の見直し（ユーザーの依頼、ジャーナル §106・§107）。

今の自動判定（日経平均）: 20日の荒さ（年率）> 30% ／ 荒さ > 過去250日の荒さの中央値 m の2倍 ／ 120日高値から −15% 以下、のどれか。
2026年は荒さの中央値そのものが約30%で、「30%」の線がほぼ平常の水準になり、特例の日が52%になった（§106）。

比べる4つ（事前に決めた。数字は調整しない。出来事カレンダー regimes.EVENTS はどれも同じ）:
  now = 今のまま
  A   = 固定の30%の線をやめる:      荒さ > 2m                         ／ −15%
  B   = 荒い年は線を上げる:          荒さ > max(30%, 1.5m) ／ 荒さ > 2m ／ −15%
  C   = 一番ゆるい（下落の線も下げる）: 荒さ > 2m                         ／ −20%

変わるのはシグナル表の crisis 列だけ（AI の入力の特徴量には stress も crisis も入っていない）。crisis は
  1) 学習の重み（危機の日は 0.3 倍）  2) 口座で特例の日の新規の買いを1銘柄まで（backtest.simulate・本番の paper.py）
に効く。ここでは両方を一緒に測る（年ごとの学び直し＋口座）。補助として、学び直さずに 2) だけを替えたものも出す。

使い方（リポジトリの直下で）:
  .venv/bin/python research/crisis_rule.py --flags-only   # 数秒: 各案の特例の日の割合だけ（成績は見ない）
  .venv/bin/python research/crisis_rule.py --seeds 0,1    # 4つ × 種2つの学び直し（1回10分前後）と口座
結果: data/research_cache/result_crisis_rule.md / .json（ジャーナルに貼れる形）
本番には触らない（_lab.py と同じ。data/research_cache/ にだけ書く）。
"""
from __future__ import annotations

import argparse

import _lab as lab
import numpy as np
import pandas as pd

from kabuscout import backtest
from kabuscout.config import load_config
from kabuscout.pipeline import store_of
from kabuscout.regimes import event_of, market_stress

ARMS = {
    "now": "今のまま（荒さ>30% ／ >2m ／ −15%）",
    "A": "案A 固定の30%をやめる（荒さ>2m ／ −15%）",
    "B": "案B 荒い年は線を上げる（荒さ>max(30%,1.5m) ／ >2m ／ −15%）",
    "C": "案C 一番ゆるい（荒さ>2m ／ −20%）",
}
POOL = "earn_base"          # 本番と同じ作り方のシグナル表（research/earn_timing.py の base、2026-11-14 作成）
WINDOWS = [("2026年3/4〜8/25（30%の線だけで長く特例）", "2026-03-04", "2026-08-25"),
           ("2026年10/15〜（最近の荒れ）", "2026-10-15", "2026-12-31")]


def stress(m: pd.Series, arm: str) -> pd.Series:
    """日経平均の終値から、各案の自動判定（True = 特例）。"""
    r = m.pct_change()
    vol = r.rolling(20, min_periods=15).std() * np.sqrt(250)
    med = vol.rolling(250, min_periods=120).median()
    dd = m / m.rolling(120, min_periods=60).max() - 1
    rel2 = vol > 2 * med
    if arm == "now":
        s = (vol > 0.30) | rel2 | (dd <= -0.15)
    elif arm == "A":
        s = rel2 | (dd <= -0.15)
    elif arm == "B":
        s = (vol > np.maximum(0.30, 1.5 * med)) | rel2 | (dd <= -0.15)
    elif arm == "C":
        s = rel2 | (dd <= -0.20)
    else:
        raise ValueError(arm)
    return s.fillna(False)


def crisis_by_date(m: pd.Series, dates: pd.DatetimeIndex, arm: str) -> pd.Series:
    """シグナル表の日付ごとの crisis（出来事カレンダー or 自動判定）。日経平均の無い日は前の日の判定を引き継ぐ。"""
    s = stress(m, arm).astype(float).reindex(dates).ffill().fillna(0).astype(bool)
    ev = pd.Series(event_of(dates) != "", index=dates)
    return (ev | s).astype("int8")


def flag_table(m: pd.Series) -> str:
    assert stress(m, "now").equals(market_stress(m).astype(bool)), "now が本番の market_stress と一致しない"
    ev = pd.Series(event_of(m.index) != "", index=m.index)
    df = pd.DataFrame({k: stress(m, k) | ev for k in ARMS}).loc["2008":]
    by = df.groupby(df.index.year).mean()
    L = ["| 年 | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for y, row in by.iterrows():
        L.append(f"| {y} | " + " | ".join(f"{row[k]:.0%}" for k in ARMS) + " |")
    allp = df.loc[:"2025"].mean()
    L.append("| 2008〜2025 | " + " | ".join(f"{allp[k]:.0%}" for k in ARMS) + " |")
    last = df.index[-1]
    L.append(f"| {last.date()} の判定 | " + " | ".join("特例" if df.loc[last, k] else "平常" for k in ARMS) + " |")
    return "\n".join(L)


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def account(cfg: dict, pr: pd.DataFrame, cal: pd.DatetimeIndex) -> dict:
    sim = backtest.simulate(pr, cal[cal >= pr["date"].min()], cfg, "ai")
    eq = sim["equity"]
    ends = eq.groupby(eq.index.year).last()
    yearly = pd.Series(ends.to_numpy() / np.r_[eq.iloc[0], ends.to_numpy()[:-1]] - 1, index=ends.index)
    return dict(eq=eq, yearly=yearly, stats=backtest._stats(eq, sim["trades"], sim["exposure"]))


def window(eq: pd.Series, a, b) -> float:
    x = eq[(eq.index >= pd.Timestamp(a)) & (eq.index <= pd.Timestamp(b))]
    before = eq[eq.index < pd.Timestamp(a)]
    return float(x.iloc[-1] / before.iloc[-1] - 1) if len(x) and len(before) else float("nan")


def judge(base: list[dict], arm: list[dict], vault_start) -> dict:
    """事前に決めた線（§107）で、案を「採用の提案／同等／悪化」に分ける。
    口座は種だけで数ポイント動くので（§80）、最大下落・最悪の年・金庫の「悪化」は、種ごとに見て全部の種で線を越えたときだけ数える。"""
    per = [(a["yearly"] - b["yearly"]).loc[2008:2025].dropna() for a, b in zip(arm, base)]
    avg = pd.concat(per, axis=1).mean(axis=1)
    mean, t = float(avg.mean()), _t(avg)
    seeds_pos = all(float(d.mean()) > 0 for d in per)
    d_dd_s = [a["stats"]["max_dd"] - b["stats"]["max_dd"] for a, b in zip(arm, base)]          # マイナス = 悪化（下落が深い）
    d_worst_s = [a["stats"]["worst_year"] - b["stats"]["worst_year"] for a, b in zip(arm, base)]
    vb_s = [window(b["eq"], vault_start, "2026-12-31") for b in base]
    va_s = [window(a["eq"], vault_start, "2026-12-31") for a in arm]
    breach = dict(dd=all(x < -0.02 for x in d_dd_s), worst=all(x < -0.02 for x in d_worst_s),
                  vault=all(va < vb - 0.01 for va, vb in zip(va_s, vb_s)))
    ok_risk = not any(breach.values())
    if mean > 0 and t >= 2.5 and seeds_pos and ok_risk:
        verdict = "採用の提案"
    elif t > -2.5 and ok_risk:
        verdict = "同等（成績では区別できない）"
    else:
        verdict = "悪化（不採用）"
    return dict(mean=mean, t=t, pos=float((avg > 0).mean()), years=int(len(avg)), seeds_pos=seeds_pos,
                per_seed=[dict(mean=float(d.mean()), t=_t(d)) for d in per], d_dd=float(np.mean(d_dd_s)),
                d_worst=float(np.mean(d_worst_s)), d_dd_s=d_dd_s, d_worst_s=d_worst_s,
                vault_base=float(np.mean(vb_s)), vault_arm=float(np.mean(va_s)), breach=breach, verdict=verdict,
                yearly={int(k): float(v) for k, v in avg.items()})


def day_groups(pr: pd.DataFrame, cmap: dict, cost: float) -> dict:
    """記述だけ（判定には使わない）: 今のAIのその日の上位2の1回あたりの手取りを、日の種類ごとに。t は年ごとの平均から。"""
    top = pr.sort_values(["date", "prob"], ascending=[True, False]).groupby("date").head(2)
    f = {k: top["date"].map(cmap[k]).fillna(0).astype(bool) for k in ARMS}
    groups = {
        "今だけ特例（30%の線だけで特例の日）": f["now"] & ~f["A"],
        "今は特例・案Cは平常": f["now"] & ~f["C"],
        "どの案でも特例": f["now"] & f["A"] & f["B"] & f["C"],
        "どの案でも平常": ~(f["now"] | f["A"] | f["B"] | f["C"]),
    }
    out = {}
    for name, msk in groups.items():
        x = top[msk.to_numpy()]
        if x.empty:
            out[name] = dict(n=0)
            continue
        net = x["ret"] - cost
        by = net.groupby(x["date"].dt.year).mean()
        out[name] = dict(n=int(len(x)), days=int(x["date"].nunique()), mean=float(net.mean()), win=float((net > 0).mean()),
                         years=int(by.size), t=_t(by))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags-only", action="store_true")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--rebuild", action="store_true")
    # 2026-12-02: 1回目は下の確かめで止まった。調べた結果、コードや設定の変化ではなく、crisis 列を計算し直したときの
    # 0.17% の行（主に2008年より前の休日まわり）の重みの違いだけで、AI の点数（相関 0.95）と年率（+3.5ポイント）が動いたため（§107）。
    # 元の crisis 列なら今のコードで 11/14 の予測と完全に一致する（2010年で確かめた）。原因が分かったので、2回目はこの引数で続ける
    ap.add_argument("--drift-checked", action="store_true")
    a = ap.parse_args()
    lab.setup_logging()
    cfg = load_config()
    store = store_of(cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = store.load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    flags = flag_table(m)
    print(flags)
    if a.flags_only:
        return
    seeds = [int(s) for s in a.seeds.split(",")]
    cal = lab.calendar(cfg, store)
    pl = lab.build_pool(cfg, store, lab.universe(cfg), POOL)
    dates = pd.DatetimeIndex(sorted(pl["date"].unique()))
    cmap = {k: crisis_by_date(m, dates, k) for k in ARMS}
    sy = cfg["backtest"]["start_year"]
    # 置き換え（placebo）: 11/14 に同じシグナル表・同じ基準で作った予測（earn_timing の base）。今の基準との差は2日だけなので、
    # 学び直した now との差は「作り直しのぶれ・コードの変化」の大きさを示す。now の種0がこれと大きく違えば止める
    placebo = [account(cfg, pd.read_parquet(lab.cache_dir(cfg) / f"preds_{POOL}_s{s}_{sy}.parquet"), cal) for s in seeds]
    preds: dict[str, list[pd.DataFrame]] = {}
    runs: dict[str, list[dict]] = {}
    for k in ARMS:
        pl["crisis"] = pl["date"].map(cmap[k]).astype("int8")
        ds = lab.dataset(cfg, pl)
        preds[k] = []
        runs[k] = []
        for i, s in enumerate(seeds):
            lab.log.info("AI %s・種%d: 年ごとの学び直し（1回10分前後）", k, s)
            pr = lab.predictions(cfg, ds, f"crisis_{k}", s, sy, a.rebuild)
            r = account(cfg, pr, cal)
            r["cand"] = lab.candidates(pr, cfg["research"]["cost"])
            st = r["stats"]
            lab.log.info("  %s 種%d: 年率 %+.1f%%・最大下落 %.1f%%・最悪の年 %+.1f%%", k, s,
                         st["cagr"] * 100, st["max_dd"] * 100, st["worst_year"] * 100)
            if k == "now":
                ps = placebo[i]["stats"]
                lab.log.info("  （11/14 の予測: 年率 %+.1f%%・最大下落 %.1f%%・最悪の年 %+.1f%%）",
                             ps["cagr"] * 100, ps["max_dd"] * 100, ps["worst_year"] * 100)
                if not a.drift_checked and (abs(st["cagr"] - ps["cagr"]) > 0.03 or abs(st["max_dd"] - ps["max_dd"]) > 0.05):
                    raise SystemExit("今の基準の学び直しが 11/14 の予測と大きく違う（コードか設定が変わった）。比べる前に原因を調べる")
            preds[k].append(pr)
            runs[k].append(r)
        del ds
    pdates = pd.Series(sorted(preds["now"][0]["date"].unique()))
    vault_start = pdates.iloc[-120]
    # 補助: 学び直さず、今のAIの予測のまま crisis（＝特例の日の新規1銘柄まで）だけを替える
    trade_only = {k: [account(cfg, pr.assign(crisis=pr["date"].map(cmap[k]).fillna(0).astype("int8")), cal) for pr in preds["now"]]
                  for k in ARMS}
    for a_, b_ in zip(trade_only["now"], runs["now"]):  # 今の基準で替えても同じになること（計算の確かめ）
        assert abs(a_["stats"]["cagr"] - b_["stats"]["cagr"]) < 1e-9, "trade_only の now が学び直しの now と一致しない"
    groups = [day_groups(pr, cmap, cfg["research"]["cost"]) for pr in preds["now"]]

    L = ["## 特例モードの基準の見直し（research/crisis_rule.py）", "",
         f"シグナル表 {POOL}（〜{dates[-1].date()}）、年ごとの学び直し {sy}年〜、種 {seeds}。金庫 = 予測の最後の120営業日（{vault_start.date()}〜）。", "",
         "### 特例の日の割合（出来事カレンダーを含む）", "", flags, "",
         "### 学び直し＋口座（本番と同じ）", "",
         "| 案 | 年率（種ごと） | 最大下落 | 最悪の年 | 金庫の増減 | 上位2の1回平均 | 順位相関 | 取引/年 |", "|---|---|---|---|---|---|---|---|"]
    j = lambda rs, f: " / ".join(f(r) for r in rs)
    for k, rs in runs.items():
        L.append("| " + " | ".join([ARMS[k],
                                    j(rs, lambda r: "{:+.1%}".format(r["stats"]["cagr"])),
                                    j(rs, lambda r: "{:.1%}".format(r["stats"]["max_dd"])),
                                    j(rs, lambda r: "{:+.1%}".format(r["stats"]["worst_year"])),
                                    j(rs, lambda r: "{:+.1%}".format(window(r["eq"], vault_start, "2026-12-31"))),
                                    j(rs, lambda r: "{:+.2%}".format(r["cand"]["top2"])),
                                    j(rs, lambda r: "{:.3f}".format(r["cand"]["ic"])),
                                    j(rs, lambda r: "{:.0f}".format(r["stats"].get("per_year", float("nan"))))]) + " |")
    L.append("")
    verdicts = {}
    for k in list(ARMS)[1:] + ["placebo"]:
        v = judge(runs["now"], placebo if k == "placebo" else runs[k], vault_start)
        verdicts[k] = v
        label = "置き換え（11/14 の同じ基準の予測。ぶれの大きさ）" if k == "placebo" else ARMS[k]
        seeds_txt = "・".join(f"種{s} {p['mean']:+.1%}（t={p['t']:+.2f}）" for s, p in zip(seeds, v["per_seed"]))
        br = "・".join(n for n, b in v["breach"].items() if b) or "なし"
        L.append(f"- **{label}**: 年ごとの差（2008〜2025・種の平均）{v['mean']:+.2%}/年（t={v['t']:+.2f}、プラスの年 {v['pos']:.0%}）。{seeds_txt}。"
                 f"最大下落 {v['d_dd']:+.1%}・最悪の年 {v['d_worst']:+.1%}（今との差、プラスが良い。種ごと "
                 f"{'/'.join(f'{x:+.1%}' for x in v['d_dd_s'])}・{'/'.join(f'{x:+.1%}' for x in v['d_worst_s'])}）。"
                 f"金庫 {v['vault_base']:+.1%} → {v['vault_arm']:+.1%}。全部の種で線を越えた悪化: {br}。**判定: {v['verdict']}**")
    L += ["", "### 記述だけ（判定には使わない）: 今のAIのその日の上位2の1回あたりの手取り（コスト後）、日の種類ごと", "",
          "| 日の種類 | 種 | 日数 | 件数 | 1回の手取り | 勝率 | t（年ごと） |", "|---|---|---|---|---|---|---|"]
    for s, g in zip(seeds, groups):
        for name, x in g.items():
            if not x.get("n"):
                L.append(f"| {name} | {s} | 0 | 0 | | | |")
                continue
            L.append(f"| {name} | {s} | {x['days']} | {x['n']} | {x['mean']:+.2%} | {x['win']:.0%} | {x['t']:+.2f}（{x['years']}年） |")
    L += ["", "### 2026年の荒れた期間の口座の増減（学び直し＋口座、種の平均）", "",
          "| 期間 | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for name, s, e in WINDOWS:
        L.append(f"| {name} | " + " | ".join("{:+.1%}".format(np.mean([window(r["eq"], s, e) for r in runs[k]])) for k in ARMS) + " |")
    L += ["", "### 補助: 学び直さず「特例の日の新規1銘柄まで」だけを替えた場合（今のAIの予測、種の平均）", "",
          "| 案 | 年率 | 最大下落 | 最悪の年 | 金庫の増減 |", "|---|---|---|---|---|"]
    for k, rs in trade_only.items():
        f = lambda key: float(np.mean([r["stats"][key] for r in rs]))
        L.append(f"| {ARMS[k]} | {f('cagr'):+.1%} | {f('max_dd'):.1%} | {f('worst_year'):+.1%} | "
                 f"{np.mean([window(r['eq'], vault_start, '2026-12-31') for r in rs]):+.1%} |")
    L.append("- 読み方: 口座の年率は種だけで ±3〜4ポイント動く（§80）。上位2の1回平均と順位相関が動いていなければ、年率の差は経路のぶれ")
    text = "\n".join(L)
    obj = dict(seeds=seeds, vault_start=str(vault_start.date()), verdicts=verdicts, day_groups=groups,
               placebo=[dict(stats=r["stats"], yearly=r["yearly"]) for r in placebo],
               runs={k: [dict(stats=r["stats"], yearly=r["yearly"], cand=r["cand"]) for r in rs] for k, rs in runs.items()},
               trade_only={k: [dict(stats=r["stats"], yearly=r["yearly"]) for r in rs] for k, rs in trade_only.items()})
    p = lab.save_result(cfg, "crisis_rule", obj, text)
    print(text)
    lab.log.info("結果: %s", p)


if __name__ == "__main__":
    main()
