"""§155: 前向きの早期警報の読み直し（§140 で決めた見方）の計算。研究だけで、本番のファイルには書かない。

週の値は本番の forward.py の関数をそのまま呼んで作り、同じキャッシュの forward.json の週の値と一致するかを確かめる。
特例モードの日は、本番がその日に記録した crisis（regimes.crisis_flag: 出来事カレンダー または 日経平均の自動判定）で決める。

  python research/early_warning_155.py check OUT   # 計算の確かめ（12/14週の値は出さない）と、過去の特例の時期の値
  python research/early_warning_155.py judge OUT   # 12/14週まで出そろった後だけ。出そろっていなければ止まる
読み方は docs/JOURNAL.md §155（結果を見る前に commit）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kabuscout import forward, regimes  # noqa: E402

WEEKS = ["2026-11-16/2026-11-22", "2026-11-23/2026-11-29", "2026-11-30/2026-12-06", "2026-12-07/2026-12-13",
         "2026-12-14/2026-12-20"]   # 後半5週（§140）
LINE = 0.058        # §140 で決めた線（過去の6週平均の下位10%）
MIN_DAYS = 10       # 特例の日・そうでない日のどちらかがこの日数未満なら「分けて判断できない」（結果の期間 10営業日と同じ）
MIN_WINDOWS = 20    # 過去の「特例だけの連続5週」がこの数未満なら、過去とは比べられない
LIVE_FROM = "2026-10-26"   # この週から後は前向きの記録と重なるので、過去の比較に入れない


def live_days(cfg: dict, ds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(出そろった日ごとの順位相関と特例の印, 記録した全日の表)。計算は forward.evaluate と同じ順。"""
    logged = forward.load(cfg)
    res = forward.with_outcomes(cfg, logged, ds)
    rc = forward.matured(res, ds, int(cfg["labeling"]["horizon_days"])).dropna(subset=["ret_common"])
    m = forward.daily_metrics(rc, "ai_score", "ret_common")
    g = logged.groupby("date")
    if (g["crisis"].nunique() != 1).any():
        raise SystemExit("同じ日の記録の中で特例の印が割れています")
    days = pd.DataFrame(dict(crisis=g["crisis"].first().astype(int), stress=g["stress"].first(), n=g.size()))
    days["recomputed"] = regimes.crisis_flag(pd.Series(days.index), pd.Series(days["stress"].to_numpy() > 0.5)).astype(int)
    now = ds.groupby("date")["crisis"].first()
    days["now"] = now.reindex(days.index)   # 今の表の印（後から指数が直ると変わりうる。食い違いは報告するが、記録した印を使う）
    days["matured"] = days.index.isin(rc["date"].unique())
    days["week"] = [str(p) for p in days.index.to_period("W")]
    m["crisis"] = days["crisis"].reindex(m.index)
    return m, days


def compare(m: pd.DataFrame, series: list) -> list[dict]:
    """こちらの週の値と forward.json の週の値（小数4桁・5桁に丸めたもの）を比べる。"""
    w = forward.weekly(m[["ic", "uplift"]])
    mine = {str(k): (round(float(a), 4), round(float(b), 5)) for k, a, b in w.itertuples()}
    prod = {k: (a, b) for k, a, b in series}
    return [dict(week=k, mine=mine.get(k), prod=prod.get(k), same=mine.get(k) == prod.get(k)) for k in sorted(set(mine) | set(prod))]


def complete(days: pd.DataFrame, week: str) -> bool:
    d = days[days["week"] == week]
    return bool(len(d)) and bool(d["matured"].all()) and d.index.max() >= pd.Timestamp(week.split("/")[1]) - pd.Timedelta(days=2)


def past(ref: dict, ds: pd.DataFrame) -> dict:
    """過去の検証（forward_ref.common の週の値）を、週の全日が特例／平常／混じりに分ける。"""
    c = ds[ds["complete"]].groupby("date").agg(n=("code", "size"), crisis=("crisis", "first"))
    c = c[c["n"] >= 20]
    share = c.groupby([str(p) for p in c.index.to_period("W")])["crisis"].mean()
    w = pd.DataFrame(dict(week=ref["weeks"], ic=ref["ic"]))
    w = w[w["week"] < LIVE_FROM].reset_index(drop=True)
    w["share"] = w["week"].map(share)
    kind = {"crisis": w["share"] == 1, "normal": w["share"] == 0, "mixed": (w["share"] > 0) & (w["share"] < 1)}
    out = dict(weeks=len(w), unknown=int(w["share"].isna().sum()), last=w["week"].iloc[-1])
    k = len(WEEKS)
    for name, f in kind.items():
        x = w.loc[f, "ic"]
        r = dict(weeks=len(x), mean=float(x.mean()), sd=float(x.std()), positive=float((x > 0).mean()))
        if name != "mixed":
            on = f.to_numpy()
            idx = [i for i in range(len(w) - k + 1) if on[i:i + k].all()]
            win = np.array([w["ic"].to_numpy()[i:i + k].mean() for i in idx])
            r.update(windows=len(win), episodes=int(sum(1 for j, i in enumerate(idx) if j == 0 or i != idx[j - 1] + 1)),
                     episode_starts=[w["week"][i] for j, i in enumerate(idx) if j == 0 or i != idx[j - 1] + 1])
            if len(win):
                r.update(low10=float(np.quantile(win, 0.10)), median=float(np.median(win)), high90=float(np.quantile(win, 0.90)),
                         window_means=[round(float(v), 6) for v in win])
        out[name] = r
    return out


def split(m: pd.DataFrame, weeks: list[str] = WEEKS) -> dict:
    """後半5週を特例の日とそうでない日に分ける。どちらかが MIN_DAYS 日未満なら分けて判断しない。"""
    x = m[[str(p) in weeks for p in m.index.to_period("W")]]
    out = dict(crisis_days=int((x["crisis"] == 1).sum()), normal_days=int((x["crisis"] == 0).sum()))
    out["can_split"] = min(out["crisis_days"], out["normal_days"]) >= MIN_DAYS
    if out["can_split"]:
        for name, v in (("crisis", 1), ("normal", 0)):
            out[f"{name}_ic"] = float(forward.weekly(x.loc[x["crisis"] == v, ["ic", "uplift"]])["ic"].mean())
    return out


def verdict(series: list, m: pd.DataFrame, ref: dict) -> dict:
    ic = {k: a for k, a, _ in series}
    mean = float(np.mean([ic[w] for w in WEEKS]))
    out = dict(weeks={w: ic[w] for w in WEEKS}, mean=mean, below=mean < LINE)
    if not out["below"]:
        return dict(out, reading="見守る")
    out.update(reading="落ちている疑い（AI が壊れた証拠とは扱わない）", split=split(m))
    s = out["split"]
    if s["can_split"]:
        lo_c, lo_n = s["crisis_ic"] < LINE, s["normal_ic"] < LINE
        s["reading"] = ("特例の日だけ低い" if lo_c and not lo_n else "平常の日も低い" if lo_n else "どちらも線より上（分け方で変わる）")
    else:
        s["reading"] = "分けて判断できない"
    c = ref["crisis"]
    if c["windows"] < MIN_WINDOWS:
        out["past"] = dict(reading="過去の特例の時期とは比べられない")
    else:
        p = float((np.array(c["window_means"]) < mean).mean())
        out["past"] = dict(percentile=p, reading="過去の特例の時期と比べても低い" if p < 0.10 else "過去の特例の時期にもあった低さ")
    return out


def main(mode: str, outdir: str) -> None:
    from kabuscout import pool
    from kabuscout.config import load_config
    from kabuscout.pipeline import dataset
    cfg = load_config()
    base = cfg["data"]["db_path"].parent
    pl = pool.load(cfg)
    if pl is None:
        raise SystemExit("シグナル表が無い、または定義が違うので止めます（作り直しはしない）")
    ds = dataset(cfg, pl.sort_values(["date", "code"]).reset_index(drop=True))
    fw = json.loads((base / "forward.json").read_text())
    m, days = live_days(cfg, ds)
    ready = all(complete(days, w) for w in WEEKS)
    if mode == "judge" and not ready:
        raise SystemExit(f"まだ出そろっていません（matured_days {fw['matured_days']}、最後の日 {days.index[days['matured']].max().date()}）")
    cmp = compare(m, fw["ai"]["series"])
    hide = set() if mode == "judge" else {w for w in WEEKS[-1:] if not complete(days, w)}
    out = dict(mode=mode, ready=ready, forward_at=fw["at"], matured_days=fw["matured_days"], matured_days_mine=int(days["matured"].sum()),
               last_matured=str(days.index[days["matured"]].max().date()), all_same=all(c["same"] for c in cmp),
               compare=[dict(week=c["week"], same=c["same"], hidden=True) if c["week"] in hide else c for c in cmp],
               days_by_week=[dict(week=k, logged=len(g), matured=int(g["matured"].sum()), crisis=int(g["crisis"].sum()),
                                  normal=int((g["crisis"] == 0).sum())) for k, g in days.groupby("week")],
               crisis_mismatch=[str(d.date()) for d in days.index[(days["crisis"] != days["recomputed"]) |
                                                                  (days["now"].notna() & (days["crisis"] != days["now"]))]])
    if mode == "check":
        out["past"] = past(json.loads((base / "backtest.json").read_text())["forward_ref"]["common"], ds)
    elif out["all_same"]:
        ref = json.loads((ROOT / "research" / "early_warning_155_past.json").read_text())   # check のときに固定した過去の値
        out["verdict"] = verdict(fw["ai"]["series"], m, ref)
    else:
        out["verdict"] = "週の値が forward.json と一致しないので判定しない"
    Path(outdir).mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, indent=1, default=float)
    (Path(outdir) / f"early_warning_{mode}.json").write_text(text)
    print("=====EW155=====\n" + text + "\n=====END=====")
    if not out["all_same"]:
        raise SystemExit("週の値が forward.json と一致しません")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
