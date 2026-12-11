"""本番の経路と検証の経路の特徴量の一致テスト（本物のデータ、ユーザーの決定 2026-12-08）。
research/parity_q4.py run が書き出した parity_long.parquet がある所（lab）だけで走る:
  KABUSCOUT_PARITY_FILE=out/pr63/parity_long.parquet python -m pytest -q tests/test_parity_live.py

既知の不一致（KNOWN_MISMATCH）: breadth25・sector_mom20・rs_sector20 は、PR 63 の前の main から同じ日・同じ値で
ずれていることを確かめた前からある違い（lab-q4）。§127（PR 66）で銘柄の選び方の先読みを直した後も、6,033 日中 45 日で
小さく残る（breadth25 最大 0.0021、lab-pall）。残りの原因は data.clean_panel の外れ値の判定（前後1週間の中央値）が
窓の端で違うこと（検証の経路は先の日を見る）。両方の経路で clean_panel を止めると 45 日とも一致した（lab-pdiag、2026-12-09）。
ユーザーの決定 2026-12-09: この印を付けたまま PR 66 をマージし、clean_panel を後ろ向きの窓にそろえる修正は別の PR。消さずにここに残し、
「この 3 列以外は完全に一致」と「この 3 列はまだずれている（直ったら知らせる）」の両方を確かめる。

2026-12-12: PR 70（§129、clean_panel を後ろ向き7本に）で lab-pall（run 48314060443、60 区画・6,033 日）の 3 列のずれが 0 になったので、
ユーザーの決定（2026-12-09）どおり印を外した。今は 3 列も含めて一致を確かめる。"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import parity_q4 as pq  # noqa: E402

KNOWN_MISMATCH: tuple[str, ...] = ()  # 外した（§129、PR 70）。前は pq.KNOWN の 3 列
THREE = tuple(pq.KNOWN)
FILE = os.environ.get("KABUSCOUT_PARITY_FILE")
pytestmark = pytest.mark.skipif(not FILE, reason="本物のデータの書き出しがある所（lab）だけ")


@pytest.fixture(scope="module")
def mism():
    return pq._mismatch(pd.read_parquet(FILE))


def test_all_columns_equal_except_known(mism):
    other = mism[~mism["col"].isin(KNOWN_MISMATCH)]
    assert other.empty, other.groupby("col").size().to_dict()


def test_days_to_ex_equal_around_holidays(mism):
    assert (mism["col"] == "days_to_ex").sum() == 0


@pytest.mark.parametrize("col", THREE)
def test_three_columns_now_equal(col, mism):
    """前の既知の不一致（breadth25・sector_mom20・rs_sector20）は、PR 70 の後は一致する。"""
    m = mism[mism["col"] == col]
    assert m.empty, m.head().to_dict("records")
