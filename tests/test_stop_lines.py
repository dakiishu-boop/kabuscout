"""止める線の2段（ジャーナル §113）。12/8 から本番の線は config の固定値（tests/test_stop_lines_fixed.py）。
ここは自動計算（提案用の stop_lines_auto）の中身が以前と同じことを確かめる。"""
import json
from pathlib import Path

from autotrade.risk import RiskLimits
from kabuscout.risk import stop_lines_auto as stop_lines  # 以前の stop_lines の計算そのもの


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


def _seeds(tmp_path: Path, worst, version=None):
    from kabuscout.pool import POOL_VERSION
    (tmp_path / "stop_seeds.json").write_text(json.dumps({"pool_version": POOL_VERSION if version is None else version,
                                                         "worst_dd": worst}))


def test_kabuscout_lines_use_worst_seed_when_deeper(tmp_path):
    cfg = _cfg(tmp_path, -0.222)
    _seeds(tmp_path, -0.30)
    review, stop = stop_lines(cfg)
    assert abs(review - 0.30) < 1e-9 and abs(stop - 0.40) < 1e-9


def test_kabuscout_lines_keep_backtest_when_deeper_than_seeds(tmp_path):
    cfg = _cfg(tmp_path, -0.368)
    _seeds(tmp_path, -0.30)
    assert abs(stop_lines(cfg)[0] - 0.368) < 1e-9


def test_kabuscout_lines_ignore_seeds_from_old_pool(tmp_path):
    cfg = _cfg(tmp_path, -0.222)
    _seeds(tmp_path, -0.30, version=-1)
    assert abs(stop_lines(cfg)[0] - 0.222) < 1e-9
