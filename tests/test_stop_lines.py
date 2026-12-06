"""止める線の2段（ジャーナル §113）。"""
import json
from pathlib import Path

from autotrade.risk import RiskLimits
from kabuscout.risk import stop_lines


def _cfg(tmp_path: Path, max_dd):
    if max_dd is not None:
        (tmp_path / "backtest.json").write_text(json.dumps({"stats": {"ai": {"max_dd": max_dd}}}))
    return {"data": {"db_path": tmp_path / "kabuscout.db"}, "paper_trading": {}}


def test_kabuscout_lines_follow_backtest_worst(tmp_path):
    review, stop = stop_lines(_cfg(tmp_path, -0.368))
    assert abs(review - 0.368) < 1e-9 and abs(stop - 0.468) < 1e-9


def test_kabuscout_lines_fallback_without_backtest(tmp_path):
    review, stop = stop_lines(_cfg(tmp_path, None))
    assert abs(review - 0.35) < 1e-9 and abs(stop - 0.45) < 1e-9


def test_autotrade_review_defaults_to_kill_minus_10pt():
    assert abs(RiskLimits(kill_drawdown=0.65).review - 0.55) < 1e-9
    assert abs(RiskLimits(kill_drawdown=0.58, review_drawdown=0.479).review - 0.479) < 1e-9
