"""信用残の PDF の読み方の確かめ（作り物の行だけ。通信しない）。"""
import pytest

from research import margin_check as M

HEAD = "13010 JP3257200000 株数 Shs. "


@pytest.mark.parametrize("name,row,old", [
    ("減った", "9,500 ▲ 300 0.1% 162,600 ▲ 1,200 1.3% ", True),
    ("増えた（1〜2桁で始まる数字）", "9,500 ▲ 300 0.1% 162,600 1,200 1.3% ", False),
    ("変わらない", "9,500 ▲ 300 0.1% 162,600 0 1.3% ", False),
])
def test_rows_that_did_not_fall_are_lost_today(name, row, old):
    """今の読み方は、前日比が ▲ でない行を落とす。直した読み方は、どれも同じ値で読む。"""
    assert bool(len(M.rows(M.join_old(HEAD + row)))) == old, name
    r = M.rows(M.join_new(HEAD + row))
    assert list(r.loc["13010", ["sell", "dsell", "buy"]]) == [9500, -300, 162600], name


@pytest.mark.parametrize("cut", ["38,3 00", "38,30 0"])
def test_split_numbers_are_still_joined(cut):
    r = M.rows(M.join_new(HEAD + f"{cut} ▲ 300 0.1% 162,600 12,300 1.3% "))
    assert r.loc["13010", "sell"] == 38300 and r.loc["13010", "dbuy"] == 12300
