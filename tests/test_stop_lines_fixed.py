"""止める線の固定（ユーザーの決定 2026-12-08）: 本番の線は config の固定値。自動計算の値は提案のファイルに書くだけ。"""
import copy
import json

from kabuscout import risk
from kabuscout.config import load_config
from kabuscout.pool import POOL_VERSION


def _cfg(tmp_path, fixed=True):
    cfg = copy.deepcopy(load_config())
    cfg["data"]["db_path"] = tmp_path / "kabuscout.db"
    if not fixed:
        cfg["paper_trading"].pop("stop_lines_fixed", None)
    return cfg


def _write(tmp_path, bt_dd, seeds_dd):
    (tmp_path / "backtest.json").write_text(json.dumps({"stats": {"ai": {"max_dd": bt_dd}}}))
    (tmp_path / "stop_seeds.json").write_text(json.dumps({"pool_version": POOL_VERSION, "worst_dd": seeds_dd}))


def test_fixed_equals_what_production_used_on_20261208(tmp_path):
    """12/8 の本番のファイル（バックアップ 37da134 の backtest.json・stop_seeds.json）の値で、自動計算と固定値が完全に同じ。"""
    _write(tmp_path, -0.22155369501374433, -0.28874247886864757)
    assert risk.stop_lines_auto(_cfg(tmp_path)) == risk.stop_lines(_cfg(tmp_path))
    assert round(risk.stop_lines(_cfg(tmp_path))[0], 3) == 0.289 and round(risk.stop_lines(_cfg(tmp_path))[1], 3) == 0.389


def test_new_results_do_not_move_production_lines_and_go_to_proposal(tmp_path):
    cfg = _cfg(tmp_path)
    before = risk.stop_lines(cfg)
    _write(tmp_path, -0.3059, -0.3296)  # 並び固定の後に深くなった、という想定の値
    out = risk.write_proposal(cfg)
    assert risk.stop_lines(cfg) == before
    p = json.loads((tmp_path / risk.PROPOSAL_FILE).read_text())
    assert abs(p["proposal"]["review"] - 0.3296) < 1e-12 and abs(p["proposal"]["stop"] - 0.4296) < 1e-12
    assert p["production"]["review"] == before[0] and p["fixed"] is True
    assert out == p


def test_without_fixed_values_production_lines_stop_instead_of_reading_results(tmp_path):
    """固定値が無いときに計算結果へ戻らない（本番の線は人が承認した PR だけで決まる）。提案は書ける。"""
    import pytest
    _write(tmp_path, -0.3059, -0.25)
    cfg = _cfg(tmp_path, fixed=False)
    with pytest.raises(ValueError):
        risk.stop_lines(cfg)
    assert risk.stop_lines_auto(cfg) == (0.3059, 0.3059 + risk.STOP_MARGIN)
    assert risk.write_proposal(cfg)["production"] == {"review": None, "stop": None}
