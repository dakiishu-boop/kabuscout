"""AI の日付への敏感さ（ジャーナル §115、spec: docs/superpowers/specs/2026-12-06-ai-date-sensitivity-criteria-design.md）。

本番と同じ形（3つの種の平均・2019年に100万円で開始）の過去ペーパートレードを、
「ふつうの取引日を102日外す」×「種の組」の格子で揺らし、
「S&P500 を持つだけに勝つか」「最大下落が2段目の線を超えないか」の答えが変わらないかを判定する。

本番には触らない。作ったものは data/research_cache/date_sens/ の下にだけ置く。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

# 結果はいつもメインの作業フォルダの data/ に置く（git の worktree から動かしても、再起動しても消えない場所）
HOME = ROOT.parents[2] if ROOT.parent.name == "worktrees" else ROOT
OUT = HOME / "data/research_cache/date_sens"
SNAP = OUT / "snap"
FIX_MERGED = "2026-12-06T08:39:00+09:00"  # 休場日の修正（§111、PR #44）がマージされた時刻
STOP_MARGIN = 0.10  # §113: 2段目 = 過去の最悪の最大下落 + 10ポイント


def write_json(path: Path, obj: dict) -> None:
    """一時ファイルに書いてから名前を変える（途中で止まっても書きかけが残らない）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def fingerprint(snap: Path) -> str:
    """データの写しの指紋（§111 の fp.py と同じ材料）。forecast.parquet は除く: シグナル表を作るたびに
    決算データから作り直される中間のファイルで、作り直しで指紋が変わってしまうため（§115、最後の見直し）。"""
    d = snap / "data"
    files = sorted(list((d / "prices").glob("*.parquet")) + [p for p in d.glob("*.parquet") if p.name not in ("pool.parquet", "forecast.parquet")]
                   + [p for p in (d / "edinet").rglob("*") if p.is_file()] + [p for p in (d / "jquants").rglob("*") if p.is_file()]
                   + [d / "strategy_params.json", snap / "config.yaml"])
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(snap)).encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    with sqlite3.connect(f"file:{d / 'kabuscout.db'}?mode=ro", uri=True) as con:
        u = pd.read_sql("SELECT code, sector33 FROM universe ORDER BY code", con)
    h.update(pd.util.hash_pandas_object(u, index=False).values.tobytes())
    return h.hexdigest()[:16]


def stop_line(backtest_json: Path, created: str, fixed_after: str = FIX_MERGED) -> dict:
    """2段目の線（§113）。created は backtest.json が作られた時刻（バックアップの、そのファイルを最後に変えた commit の時刻）。
    休場日の修正より前に作られたものなら止める（spec §4: 修正後に作り直した値だけを使う）。"""
    if pd.Timestamp(created) < pd.Timestamp(fixed_after):
        raise SystemExit(f"backtest.json は {created} 作成で、休場日の修正（{fixed_after}）より前です。作り直してから始めてください")
    bt = json.loads(Path(backtest_json).read_text())
    review = -float(bt["stats"]["ai"]["max_dd"])
    return dict(line=review + STOP_MARGIN, review=review, created=created, data_end=bt.get("end"))


def add_frozen(path: Path, key: str, value) -> dict:
    """固定値に新しい欄を足す。ある欄は変えない（線などを結果のあとで動かさない）。"""
    cur = json.loads(Path(path).read_text())
    if key in cur and cur[key] != value:
        raise ValueError(f"{key} はもう固定されています（{cur[key]}）")
    cur[key] = value
    write_json(Path(path), cur)
    return cur


def freeze(path: Path, values: dict) -> dict:
    """始める日の固定値を書く。既にあれば読むだけ（結果を見たあとで線を動かさない）。"""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    write_json(path, values)
    return values


# ---------------------------------------------------------------- 外す日
def pick_days(index: pd.DatetimeIndex, closed: pd.DatetimeIndex, n: int = 102, seed: int = 2000) -> pd.DatetimeIndex:
    """ふつうの取引日（本番の休場日と、いちばん新しい日を除く）から n 日を選ぶ。
    年ごとの数は、その年のふつうの日の数に比例させ、最大剰余で丸める（spec §5、ユーザーが選んだ案A）。"""
    import numpy as np
    index = pd.DatetimeIndex(index).sort_values()
    normal = index[~index.isin(closed) & (index < index.max())]
    cnt = pd.Series(normal.year).value_counts().sort_index()
    q = cnt * n / cnt.sum()
    k = np.floor(q).astype(int)
    rem = (q - k).sort_values(ascending=False, kind="stable")
    k[rem.index[: n - int(k.sum())]] += 1
    rng = np.random.default_rng(seed)
    pick = []
    for y, m in k.items():
        if m:
            pick += list(rng.choice(normal[normal.year == y], size=int(m), replace=False))
    return pd.DatetimeIndex(sorted(pick))


class patch_closed_days:
    """その間だけ PriceStore.closed_days が「本番の休場日 ∪ extra」を返す（§111 の台本は置き換えていたので、足す形に直した）。"""

    def __init__(self, extra: pd.DatetimeIndex):
        self.extra = pd.DatetimeIndex(extra)

    def __enter__(self):
        from kabuscout import data
        self._orig = orig = data.PriceStore.closed_days
        extra = self.extra
        data.PriceStore.closed_days = lambda store: orig(store).union(extra)
        return self

    def __exit__(self, *exc):
        from kabuscout import data
        data.PriceStore.closed_days = self._orig
        return False


# ---------------------------------------------------------------- 種ごとの予測と、3つの種の平均
PARTS = ("win", "ret", "rank")


def year_parts(tr: pd.DataFrame, te: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """1年分: 種 seed のモデル（random_state = 42 + seed）で、te の行ごとの3つのモデルの生の予測を返す。
    本番の fit_models(seeds=3) は、種 k のモデルを random_state = 42 + k で作るので、種0〜2の値を平均すると本番と同じになる。
    採用済みの専門モデル（specialists）も同じ種で作り、sp_{名前}_{win,ret,rank} として付ける。"""
    from kabuscout import learner
    params = dict(learner.model_params(cfg), random_state=42 + seed)
    p = learner._parts(learner.fit_models(tr, cfg, params=params, specialists_=[]), te)
    out = te.assign(**{f"p_{k}": p[k].to_numpy() for k in PARTS})
    for name in learner.specialists(cfg):
        sub = tr[tr[f"s_{name}"] == 1] if f"s_{name}" in tr else tr.iloc[:0]
        if len(sub) >= learner.SPECIALIST_MIN:
            sp = learner._parts(learner.fit_models(sub, cfg, params=params, specialists_=[]), te)
            out = out.assign(**{f"sp_{name}_{k}": sp[k].to_numpy() for k in PARTS})
    return out


class _Fixed:
    """保存した予測を返すだけのモデル（learner.predict をそのまま通すため）。"""

    def __init__(self, values: pd.Series):
        self.v = values

    def predict(self, X):
        return self.v.loc[X.index].to_numpy()

    def predict_proba(self, X):
        import numpy as np
        p = self.predict(X)
        return np.c_[1 - p, p]


def _stub(df: pd.DataFrame, prefix: str) -> dict:
    return dict(win=_Fixed(df[f"{prefix}win"]), ret=_Fixed(df[f"{prefix}ret"]), rank=_Fixed(df[f"{prefix}rank"]), features=[])


def ensemble(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """種ごとの生の予測を、本番の learner.predict / agreement に通して3つの種の平均にする。"""
    from kabuscout import learner
    base = parts[0].reset_index(drop=True)
    for p in parts[1:]:
        if len(p) != len(base) or not (p["date"].to_numpy() == base["date"].to_numpy()).all() \
                or not (p["code"].to_numpy() == base["code"].to_numpy()).all():
            raise ValueError("種ごとの予測の行が揃っていません")
    ps = [p.reset_index(drop=True) for p in parts]
    models = dict(members=[_stub(p, "p_") for p in ps], features=[])
    names = sorted({c[3:-4] for c in base.columns if c.startswith("sp_") and c.endswith("_win")})
    if names:
        models["spec"] = {n: dict(members=[_stub(p, f"sp_{n}_") for p in ps], features=[]) for n in names}
    win, sc = learner.predict(models, base)
    drop = [c for c in base.columns if c.startswith(("p_", "sp_"))]
    return base.drop(columns=drop).assign(prob=sc, win_prob=win, agreement=learner.agreement(models, base))


# ---------------------------------------------------------------- 口座と指数
def index_end(ix: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.Timestamp:
    """指数で測れる最後の日本の営業日: 米国の最後の終値が反映される最初の日（core.index_returns_jpy の対応のさせ方）。"""
    last = (ix["spx_tr"] * ix["usdjpy"]).dropna().index.max()
    after = cal[cal > last]
    return after[0] if len(after) else cal[-1]


def index_cagr(ix: pd.DataFrame, cal: pd.DatetimeIndex, start, end, tax: float | None) -> float:
    """S&P500（円・配当込み・信託報酬0.1%、core.index_returns_jpy と同じ）を start から end まで持った年率。
    tax があれば、最後にまとめて売って利益に課税する。系列が期間を覆っていなければ止める（0で埋めない）。"""
    from kabuscout import core
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    v = (ix["spx_tr"] * ix["usdjpy"]).dropna()
    if v.empty or v.index.min() > start or end > index_end(ix, cal):
        raise ValueError(f"指数の系列（{v.index.min()}〜{v.index.max()}）が期間 {start.date()}〜{end.date()} を覆っていません")
    cal = cal[(cal >= start) & (cal <= end)]
    r = core.index_returns_jpy(ix, cal)["S&P500"].iloc[1:]
    g = float((1 + r).prod())
    if tax is not None and g > 1:
        g = 1 + (g - 1) * (1 - tax)
    years = (cal[-1] - cal[0]).days / 365.25
    return g ** (1 / years) - 1


def seed_parts(cfg: dict, ds: pd.DataFrame, seed: int, start_year: int = 2019) -> pd.DataFrame:
    """年ごとの学び直し（backtest.walk_forward と同じ区切り方）で、種 seed の生の予測を start_year から集める。
    返す行は walk_forward と同じく結果が確定したもの（complete）で、ret / label / exit_days は売買ルールでの結果。"""
    import numpy as np
    from kabuscout import learner
    H = learner.plan_horizon(cfg)
    d = learner.with_plan_outcomes(ds[ds["complete"]], cfg)
    d = d[d["complete_plan"]].sort_values("date").reset_index(drop=True)
    out = []
    for y in range(start_year, d["date"].dt.year.max() + 1):
        y0 = pd.Timestamp(f"{y}-01-01")
        train_dates = d.loc[d["date"] < y0, "date"].unique()
        if len(train_dates) < 500:
            continue
        purge = np.sort(train_dates)[-H]
        te = d[d["date"].dt.year == y]
        if te.empty:
            continue
        out.append(year_parts(d[d["date"] < purge], te, cfg, seed))
    pr = pd.concat(out, ignore_index=True)
    pr = pr.assign(ret=pr["ret_plan"], label=pr["label_plan"], exit_days=pr["exit_plan"], complete=pr["complete_plan"])
    pr = pr[pr["complete"]]
    import _lab
    from kabuscout import strategies
    keep = [c for c in dict.fromkeys(_lab.KEEP + list(strategies.FLAG_COLS) + ["earn_early", "earn_age"]) if c in pr.columns
            and c not in ("prob", "win_prob", "agreement")]
    return pr[keep + [c for c in pr.columns if c.startswith(("p_", "sp_"))]].reset_index(drop=True)


def account_2019(cfg: dict, preds: pd.DataFrame, cal: pd.DatetimeIndex, start: str = "2019-01-01") -> dict:
    """2019年の最初の営業日に100万円（本番の config）で始めた口座（2008年開始の口座の切り出しではない。§108）。"""
    from kabuscout import backtest
    p = preds[preds["date"] >= pd.Timestamp(start)]
    backtest._CLOSE.clear()  # 終値の表の使い回しは銘柄の組で決まり、外す日の違いを見ないので、毎回読み直す
    sim = backtest.simulate(p, cal, cfg, "ai")
    eq = sim["equity"]
    st = backtest._stats(eq, sim["trades"], sim["exposure"])
    ends = eq.groupby(eq.index.year).last()
    import numpy as np
    yearly = ends.to_numpy() / np.r_[eq.iloc[0], ends.to_numpy()[:-1]] - 1
    return dict(after_tax=st["after_tax"], cagr=st["cagr"], max_dd=st["max_dd"], trades=st.get("trades"),
                start=str(eq.index[0].date()), end=str(eq.index[-1].date()),
                yearly={int(y): float(v) for y, v in zip(ends.index, yearly)})


# ---------------------------------------------------------------- 判定（spec §4、結果を見る前に決めたとおり）
def _anova(df: pd.DataFrame, col: str) -> dict:
    """外す日の組 × 種の組（1組1回）の2元配置で、分散を「外す日」「種」「残り」に分ける。欠けのある外す日の組は除く。"""
    import numpy as np
    w = df.pivot_table(index="j", columns="g", values=col).dropna()
    a, b = w.shape
    if a < 2 or b < 2:
        return {}
    m = w.to_numpy()
    gm, rm, cm = m.mean(), m.mean(axis=1), m.mean(axis=0)
    ms_day = b * ((rm - gm) ** 2).sum() / (a - 1)
    ms_grp = a * ((cm - gm) ** 2).sum() / (b - 1)
    ms_res = ((m - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((a - 1) * (b - 1))
    v_day, v_grp, v_res = max((ms_day - ms_res) / b, 0.0), max((ms_grp - ms_res) / a, 0.0), ms_res
    return dict(var_day=v_day, var_seedgroup=v_grp, var_resid=v_res,
                rho=v_day / (v_day + v_res) if v_day + v_res > 0 else float("nan"), n_day=a, n_group=b)


def judge(results: list[dict], line: float, n_stage: int, base: list[dict] | None = None, fp_ref: str | None = None) -> dict:
    """n_stage=50: 全部同じ答え・z_gap ≥ 3・z_dd ≥ 3 なら pass_early、それ以外は continue。
    n_stage=100: 両方の問いで多数派が95回以上なら pass、それ以外は fail。指紋が途中で変わった回は数えない。"""
    import numpy as np
    if len(results) < n_stage:  # 1回だけ見る決まりなので、格子が揃う前は判定しない
        return dict(verdict="incomplete", n=len(results), n_stage=n_stage)
    df = pd.DataFrame(results)
    bad = df["fp"] != df["fp_end"]
    if fp_ref is not None:
        bad |= df["fp"] != fp_ref
    df = df[~bad].reset_index(drop=True)
    n = len(df)
    beats, within = int(df["beats"].sum()), int(df["within"].sum())
    maj_b, maj_w = max(beats, n - beats), max(within, n - within)
    gap, dd = df["gap"], -df["max_dd"]
    z_gap = abs(gap.mean()) / gap.std(ddof=1) if gap.std(ddof=1) > 0 else float("inf")
    z_dd = (line - dd.mean()) / dd.std(ddof=1) if dd.std(ddof=1) > 0 else float("inf")
    if n_stage == 50:
        ok = n == n_stage and maj_b == n and maj_w == n and z_gap >= 3 and z_dd >= 3
        verdict = "pass_early" if ok else "continue"
    else:
        verdict = "pass" if maj_b >= 95 and maj_w >= 95 else "fail"
    q = lambda s, p: float(np.quantile(s, p))
    out = dict(verdict=verdict, n=n, excluded_fp=int(bad.sum()), n_stage=n_stage, line=line,
               beats=beats, within=within, answer_beats=beats * 2 > n, answer_within=within * 2 > n,
               gap_mean=float(gap.mean()), gap_sd=float(gap.std(ddof=1)), gap_p05=q(gap, 0.05), gap_p95=q(gap, 0.95),
               dd_mean=float(dd.mean()), dd_sd=float(dd.std(ddof=1)), dd_p95=q(dd, 0.95), dd_room=float(line - dd.mean()),
               z_gap=float(z_gap), z_dd=float(z_dd), anova_gap=_anova(df, "gap"), anova_dd=_anova(df.assign(dd=dd), "dd"))
    if base:
        b = pd.DataFrame(base).set_index("g")
        per = df.groupby("g")["gap"].mean()
        out["base"] = dict(gap_mean=float(b["gap"].mean()), dd_mean=float(-b["max_dd"].mean()),
                           shift_gap=float((per - b["gap"].reindex(per.index)).mean()),
                           shift_after_tax=float((df.groupby("g")["after_tax"].mean() - b["after_tax"]).mean()) if "after_tax" in df else None,
                           pct_of_base_gap=float((gap < b["gap"].mean()).mean()))
    return out


def report(j: dict) -> str:
    if j["verdict"] == "incomplete":
        return f"- まだ揃っていません（{j['n']}/{j['n_stage']}回）。判定しない"
    L = [f"- 判定: **{j['verdict']}**（{j['n']}回、指紋が変わって外した回 {j['excluded_fp']}）",
         f"- 指数に勝つ: {j['beats']}/{j['n']}（答え: {'勝つ' if j['answer_beats'] else '負ける'}）。2段目（{j['line']:.2%}）を超えない: {j['within']}/{j['n']}",
         f"- 指数との差（税引き後、年率）: 平均 {j['gap_mean']:+.2%}・σ {j['gap_sd']:.2%}・5%点 {j['gap_p05']:+.2%}・95%点 {j['gap_p95']:+.2%}・z {j['z_gap']:.1f}",
         f"- 最大下落: 平均 {j['dd_mean']:.2%}・σ {j['dd_sd']:.2%}・95%点 {j['dd_p95']:.2%}・2段目までの距離 {j['dd_room']:.2%}・z {j['z_dd']:.1f}"]
    for k, lab in (("anova_gap", "指数との差"), ("anova_dd", "最大下落")):
        a = j.get(k) or {}
        if a:
            L.append(f"- 分散の分け方（{lab}）: 外す日 {a['var_day'] ** .5:.2%}・種の組 {a['var_seedgroup'] ** .5:.2%}・残り {a['var_resid'] ** .5:.2%}（σ で表示）・ρ {a['rho']:.2f}")
    if j.get("base"):
        b = j["base"]
        L.append(f"- 基準（外す日なし）: 指数との差 {b['gap_mean']:+.2%}・最大下落 {b['dd_mean']:.2%}。外したときの平均のずれ {b['shift_gap']:+.2%}（同じ種の組どうし）。"
                 f"外した回のうち基準より下の割合 {b['pct_of_base_gap']:.0%}")
    return "\n".join(L)


def judge_files(out: Path = OUT) -> dict:
    """ある分だけ集めて判定する（外す日の組が10組以下なら50回の段、それより多ければ100回の段）。"""
    res = [json.loads(p.read_text()) for p in sorted(out.glob("r_j*_g*.json"))]
    base = [json.loads(p.read_text()) for p in sorted(out.glob("r_base_g*.json"))]
    fr = json.loads((out / "frozen.json").read_text())
    n_day = len({r["j"] for r in res})
    j = judge(res, fr["line"], 50 if n_day <= 10 else 100, base or None, fp_ref=fr.get("fp_data"))
    if j["verdict"] == "incomplete":
        return j
    write_json(out / f"judge_{j['n_stage']}.json", j)
    return j


# ---------------------------------------------------------------- 格子を回す（止まっても続きから）
GROUPS = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14)]
TAX = 0.20315


def _tag(j: int | None) -> str:
    return "base" if j is None else f"j{j}"


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def run_dayset(j: int | None, seeds=range(15), groups=GROUPS, out: Path = OUT, snap: Path = SNAP) -> list[Path]:
    """外す日の組 j（None は外さない基準）を回す。種ごとの予測と組ごとの結果を保存し、済んだものは飛ばす。"""
    import time
    tag = _tag(j)
    res = [out / f"r_{tag}_g{g}.json" for g in range(len(groups))]
    if all(p.exists() for p in res):
        return res
    import _lab
    import kabuscout.config as C
    from kabuscout import data
    C.ROOT = snap
    cfg = C.load_config(snap / "config.yaml")
    frozen = json.loads((out / "frozen.json").read_text())
    c = pd.read_parquet(snap / "data/prices/close.parquet")
    c.index = pd.to_datetime(c.index)
    picks = pd.DatetimeIndex([]) if j is None else pick_days(c.index, data.closed_days(c), 102, 2000 + j)
    del c
    ix = pd.read_parquet(snap / "data/core_indices.parquet")
    ix.index = pd.to_datetime(ix.index)
    fp0 = fingerprint(snap)
    name = f"ds_{tag}"
    with patch_closed_days(picks):
        store = data.PriceStore(cfg["data"]["price_dir"])
        cal = _lab.calendar(cfg, store)
        cal = cal[cal <= index_end(ix, cal)]  # 口座と指数を同じ最後の日で終える（指数の取得が株価より遅れている分）
        pl = _lab.build_pool(cfg, store, _lab.universe(cfg), name)
        n_rows = len(pl)
        ds = _lab.dataset(cfg, pl)
        del pl
        for s in seeds:
            p = out / f"parts_{tag}_s{s}.parquet"
            if not p.exists():
                t0 = time.time()
                _write_parquet(seed_parts(cfg, ds, s), p)
                _lab.log.info("%s 種%d: %.1f分", tag, s, (time.time() - t0) / 60)
        del ds
        for g, grp in enumerate(groups):
            if res[g].exists():
                continue
            pr = ensemble([pd.read_parquet(out / f"parts_{tag}_s{s}.parquet") for s in grp])
            a = account_2019(cfg, pr, cal)
            s0, e0 = pd.Timestamp(a["start"]), pd.Timestamp(a["end"])
            idx_t, idx_n = index_cagr(ix, cal, s0, e0, TAX), index_cagr(ix, cal, s0, e0, None)
            write_json(res[g], dict(
                j=j, g=g, seeds=list(grp), days=[d.strftime("%Y-%m-%d") for d in picks], fp=fp0, fp_end=fingerprint(snap),
                pool_rows=n_rows, line=frozen["line"], **{k: a[k] for k in ("after_tax", "cagr", "max_dd", "start", "end", "trades", "yearly")},
                idx_taxed=idx_t, idx_nisa=idx_n, gap=a["after_tax"] - idx_t, gap_nisa=a["after_tax"] - idx_n,
                beats=bool(a["after_tax"] > idx_t), within=bool(-a["max_dd"] < frozen["line"])))
            _lab.log.info("%s 組%d: 税引き後 %+.1f%%・S&P500 %+.1f%%・最大下落 %.1f%%", tag, g, a["after_tax"] * 100, idx_t * 100, a["max_dd"] * 100)
    if all(p.exists() for p in res):  # 容量のため、済んだ組のシグナル表と種ごとの予測は消す
        for p in [cfg["data"]["db_path"].parent / "research_cache" / f"pool_{name}.parquet"] + [out / f"parts_{tag}_s{s}.parquet" for s in seeds]:
            p.unlink(missing_ok=True)
    return res


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--from", dest="lo", type=int, default=0)
    r.add_argument("--to", dest="hi", type=int, default=9)
    r.add_argument("--base", action="store_true")
    r.add_argument("--seeds", type=int, default=15)
    sub.add_parser("judge")
    a = ap.parse_args(argv)
    import _lab
    _lab.setup_logging()
    if a.cmd == "run":
        if a.base:
            run_dayset(None, seeds=range(a.seeds))
        for j in range(a.lo, a.hi + 1):
            run_dayset(j, seeds=range(a.seeds))
    elif a.cmd == "judge":
        print(report(judge_files()))


if __name__ == "__main__":
    main()
