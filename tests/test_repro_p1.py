"""夜間 フェーズ1 の突き合わせ（research/repro_p1.compare）。作り物の成果物で確かめる。"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import repro_p1 as rp  # noqa: E402


def _write(d: Path, v: str, s: int, cagr, eq, preds, trades):
    o = d / f"p1-{v}-{s}"
    o.mkdir(parents=True)
    json.dump(dict(cagr=cagr, max_dd=-0.2, trades=len(trades), sharpe=1.0, worst_year=-0.1, preds_hash="h", pool_rows=1, end="2026-12-04"),
              open(o / f"stats_{v}_{s}.json", "w"))
    pd.Series(eq, index=pd.bdate_range("2020-01-01", periods=len(eq)), name="equity").to_csv(o / f"equity_{v}_{s}.csv")
    pd.DataFrame(preds, columns=["date", "code", "prob"]).to_csv(o / f"preds_{v}_{s}.csv.gz", index=False)
    pd.DataFrame(trades, columns=["date", "net", "pnl"]).to_csv(o / f"trades_{v}_{s}.csv", index=False)


def test_compare_finds_first_difference(tmp_path):
    (tmp_path / "p1-pools").mkdir()
    json.dump(dict(created="x", pool_version=1, seeds=[dict(seed=42, cagr=0.1, max_dd=-0.2, trades=2, worst_year=-0.1)]),
              open(tmp_path / "p1-pools" / "stop_seeds.json", "w"))
    pr = [("2020-01-01", "1001", 0.5), ("2020-01-02", "1001", 0.6)]
    tr = [("2020-01-03", 0.01, 1.0), ("2020-01-06", 0.02, 2.0)]
    _write(tmp_path, "cached_old", 42, 0.1, [1, 1.1, 1.2], pr, tr)
    _write(tmp_path, "fresh_new", 42, 0.1, [1, 1.1, 1.3], [pr[0], ("2020-01-02", "1001", 0.7), ("2020-01-03", "1002", 0.1)], [tr[0], ("2020-01-06", 0.03, 3.0)])
    r = rp.compare(str(tmp_path))["seeds"][42]
    assert r["runs"]["cached_old"]["equal_to_ref"] is True and r["runs"]["fresh_old"] is None
    d = r["detail"]["cached_old_vs_fresh_new"]
    assert d["equity_days_differ"] == 1 and d["equity_first_differ"] == "2020-01-03"
    assert d["preds_differ"] == 1 and d["preds_first_differ"] == "2020-01-02"
    assert d["trades_only_a"] == 1 and d["trades_first_differ"] == "2020-01-06"
    assert d["preds_only_b"] == 1 and d["preds_only_examples"] == [("2020-01-03", "1002", "right_only")]
