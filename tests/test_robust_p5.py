"""夜間 フェーズ5・6 の集計の部品（research/robust_p5.py）。"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import robust_p5 as rp  # noqa: E402


def test_series_stats_matches_hand_calc():
    idx = pd.bdate_range("2020-01-01", periods=8)
    eq = pd.Series([100, 100, 110, 99, 108.9, 108.9, 119.79, 119.79], index=idx, dtype=float)
    s = rp.series_stats(eq)
    d = np.array([0.1, -0.1, 0.1, 0.0, 0.1])  # 最初と最後の動きの無い日を除く
    sr = d.mean() / d.std(ddof=1)
    assert s["T"] == 5 and math.isclose(s["t_stat"], sr * math.sqrt(5)) and math.isclose(s["sharpe_annual"], sr * math.sqrt(252))
    assert math.isclose(s["max_dd"], 99 / 110 - 1)
    h = d[int(math.floor(5 * 0.7)):]  # 最後の30%（gates の G4 と同じ切り方）
    assert math.isclose(s["last30_sharpe_annual"], h.mean() / h.std(ddof=1) * math.sqrt(252))


def test_dist_and_depth_rank():
    x = list(range(1, 21))
    d = rp.dist(x)
    assert d["min"] == 1 and d["max"] == 20 and d["median"] == 10.5
    assert rp.depth_rank([0.2, 0.25, 0.3, 0.35], 0.289) == 0.5
    assert rp.depth_rank([0.2, 0.289, 0.3, 0.35], 0.289) == 0.375


def test_aggregate_marks_incomplete_and_fails_uncomputable(cfg, tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(rp, "_cfg", lambda: cfg)
    monkeypatch.setenv("KABUSCOUT_TRIALS", str(tmp_path / "empty.jsonl"))
    D = tmp_path / "all"
    (D / "p5-prep").mkdir(parents=True)
    fp = dict(rows=10, sha256="abc", last_date="2026-12-07")
    json.dump(dict(dataset=fp, truncation={"x": dict(ok=True)}, truncation_ok=True), open(D / "p5-prep" / "prep.json", "w"))
    idx = pd.bdate_range("2019-01-01", periods=600)
    rng = np.random.default_rng(0)
    for s, o in ((42, 1), (43, 1)):
        d = D / f"p5-run-{s}-{o}"
        d.mkdir()
        eq = pd.Series(1e6 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(idx))), index=idx, name="equity")
        eq.to_csv(d / f"equity_s{s}_o{o}.csv")
        pd.DataFrame(dict(date=idx[:150], net=rng.normal(0.003, 0.05, 150), pnl=0.0)).to_csv(d / f"trades_s{s}_o{o}.csv", index=False)
        st = rp.series_stats(eq)
        json.dump(dict(seed=s, order=o, cagr=0.1, max_dd=st["max_dd"], **{k: v for k, v in st.items() if k != "max_dd"},
                       data=dict(dataset=fp)), open(d / f"stats_s{s}_o{o}.json", "w"))
    out = tmp_path / "p56.json"
    rp.aggregate(str(D), str(out))
    r = json.loads(out.read_text())
    assert r["runs"] == 2 and r["incomplete"] is True and len(r["missing"]) == 28 and r["all_runs_same_data"] is True
    g = r["gates"]
    assert g["V"] is None and g["median_verdict"]["G7"] == "FAIL"  # V が無い → 計算できない → 中央値でも FAIL
    assert g["median_verdict"]["G1"] == "PASS" and g["median_verdict"]["G2"] == "PASS"
    assert set(g["pass_rate"]) == {"G1", "G2", "G3", "G4", "G5", "G6", "G7"}
