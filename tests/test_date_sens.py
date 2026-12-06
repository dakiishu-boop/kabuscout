"""research/date_sens.py（AI の日付への敏感さ、ジャーナル §115）の部品。作り物のデータだけで確かめる。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import date_sens as dsn  # noqa: E402


def _bt(p: Path, max_dd: float) -> Path:
    p.write_text(json.dumps({"start": "2008-01-04", "end": "2026-12-04", "stats": {"ai": {"max_dd": max_dd}}}))
    return p


def test_stop_line_adds_ten_points(tmp_path):
    r = dsn.stop_line(_bt(tmp_path / "backtest.json", -0.286), created="2026-12-07T16:10:00+09:00")
    assert r["review"] == pytest.approx(0.286)
    assert r["line"] == pytest.approx(0.386)
    assert r["data_end"] == "2026-12-04"
    assert r["created"] == "2026-12-07T16:10:00+09:00"


def test_stop_line_refuses_pre_fix(tmp_path):
    with pytest.raises(SystemExit):
        dsn.stop_line(_bt(tmp_path / "backtest.json", -0.286), created="2026-12-03T16:10:00+09:00")


def test_freeze_does_not_overwrite(tmp_path):
    out = tmp_path / "frozen.json"
    a = dsn.freeze(out, dict(line=0.386, fp="aaa"))
    b = dsn.freeze(out, dict(line=0.50, fp="bbb"))
    assert a["line"] == b["line"] == pytest.approx(0.386)
    assert json.loads(out.read_text())["fp"] == "aaa"
