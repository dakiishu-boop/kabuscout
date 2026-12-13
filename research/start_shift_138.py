"""口座を始める日をずらしても答えが変わらないか（ジャーナル §138、§121 の spec §9 の2つ目）。

§121・§124 と同じ写し（data/research_cache/date_sens/snap）と、§124 で保存した種 0・1・2 の予測
（data/research_cache/exec_124/parts_s*.parquet、外す日なし）を使い、AI の予測はそのままで、
口座を始める日だけを変えて回す。本番には触らない。結果は data/research_cache/start_shift_138/ にだけ置く。

  python research/start_shift_138.py base   # 2019-01 開始が §121 の基準（税引き後 +5.35%・取引 866回）と一致するかの確かめ
  python research/start_shift_138.py run    # 事前に決めた12の開始日（2019年の各月の最初の営業日）と参考の開始日
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

import date_sens as DS  # noqa: E402

# git の worktree がどこにあっても、メインの作業フォルダの data/ を使う（date_sens の自動の判定は .claude/worktrees の下だけ）
MAIN = Path("/Users/enomotodaiki/claude株学習")
DS.HOME = MAIN
DS.OUT = MAIN / "data/research_cache/date_sens"
DS.SNAP = DS.OUT / "snap"
PARTS = MAIN / "data/research_cache/exec_124"
OUT = MAIN / "data/research_cache/start_shift_138"
SEEDS = (0, 1, 2)
LINE = 0.38874247886864755  # 今の本番の2段目（§117・§121 のユーザーの選択 2026-12-07）
REF_YEARS = range(2020, 2024)  # 参考（判定に使わない）: 2020〜2023年の各年1月・7月の最初の営業日


def _setup():
    import _lab
    import kabuscout.config as C
    from kabuscout import data
    C.ROOT = DS.SNAP
    cfg = C.load_config(DS.SNAP / "config.yaml")
    ix = pd.read_parquet(DS.SNAP / "data/core_indices.parquet")
    ix.index = pd.to_datetime(ix.index)
    with DS.patch_closed_days(pd.DatetimeIndex([])):
        store = data.PriceStore(cfg["data"]["price_dir"])
        cal = _lab.calendar(cfg, store)
    cal = cal[cal <= DS.index_end(ix, cal)]
    preds = DS.ensemble([pd.read_parquet(PARTS / f"parts_s{s}.parquet") for s in SEEDS])
    return cfg, ix, cal, preds


def first_days(cal: pd.DatetimeIndex, months) -> list[pd.Timestamp]:
    out = []
    for y, m in months:
        d = cal[(cal.year == y) & (cal.month == m)]
        if len(d):
            out.append(d[0])
    return out


def one(cfg, ix, cal, preds, start: pd.Timestamp) -> dict:
    with DS.patch_closed_days(pd.DatetimeIndex([])):
        a = DS.account_2019(cfg, preds, cal, start=str(start.date()))
    s0, e0 = pd.Timestamp(a["start"]), pd.Timestamp(a["end"])
    idx_t, idx_n = DS.index_cagr(ix, cal, s0, e0, DS.TAX), DS.index_cagr(ix, cal, s0, e0, None)
    return dict(start=a["start"], end=a["end"], after_tax=a["after_tax"], cagr=a["cagr"], max_dd=a["max_dd"], trades=a["trades"],
                idx_taxed=idx_t, idx_nisa=idx_n, gap=a["after_tax"] - idx_t, gap_nisa=a["after_tax"] - idx_n,
                beats=bool(a["after_tax"] > idx_t), within=bool(-a["max_dd"] < LINE))


def base() -> dict:
    cfg, ix, cal, preds = _setup()
    r = one(cfg, ix, cal, preds, pd.Timestamp("2019-01-01"))
    ref = json.loads((DS.OUT / "r_base_g0.json").read_text())
    r["match"] = abs(r["after_tax"] - ref["after_tax"]) < 1e-6 and r["trades"] == ref["trades"]
    r["ref_after_tax"], r["ref_trades"] = ref["after_tax"], ref["trades"]
    OUT.mkdir(parents=True, exist_ok=True)
    DS.write_json(OUT / "base_check.json", r)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return r


def judge(rows: list[dict]) -> dict:
    """事前に決めた判定（§138）: 12の開始日で、2つの答えがすべて同じなら「揺れない」。"""
    b = [r["beats"] for r in rows]
    w = [r["within"] for r in rows]
    g = pd.Series([r["gap"] for r in rows])
    d = pd.Series([r["max_dd"] for r in rows])
    return dict(n=len(rows), beats=sum(b), within=sum(w),
                verdict="揺れない" if len(set(b)) == 1 and len(set(w)) == 1 else "揺れる",
                gap_min=float(g.min()), gap_max=float(g.max()), gap_mean=float(g.mean()),
                dd_worst=float(d.min()), dd_best=float(d.max()), dd_mean=float(d.mean()))


def run() -> dict:
    chk = json.loads((OUT / "base_check.json").read_text())
    if not chk.get("match"):
        raise SystemExit("2019-01 開始が §121 の基準と一致していないので回さない（base_check.json）")
    cfg, ix, cal, preds = _setup()
    main_starts = first_days(cal, [(2019, m) for m in range(1, 13)])
    ref_starts = first_days(cal, [(y, m) for y in REF_YEARS for m in (1, 7)])
    rows = [one(cfg, ix, cal, preds, s) for s in main_starts]
    refs = [one(cfg, ix, cal, preds, s) for s in ref_starts]
    res = dict(line=LINE, seeds=list(SEEDS), main=rows, judge=judge(rows), reference=refs, reference_judge=judge(refs))
    DS.write_json(OUT / "result.json", res)
    for r in rows + [None] + refs:
        if r is None:
            print("---- 参考（判定に使わない）")
            continue
        print(f"{r['start']}: 税引き後 {r['after_tax']:+.1%}・S&P500 {r['idx_taxed']:+.1%}・差 {r['gap']*100:+.1f}pt・最大下落 {r['max_dd']:.1%}・取引 {r['trades']}")
    print("判定:", res["judge"])
    print("参考:", res["reference_judge"])
    return res


if __name__ == "__main__":
    import _lab
    _lab.setup_logging()
    {"base": base, "run": run}[sys.argv[1]]()
