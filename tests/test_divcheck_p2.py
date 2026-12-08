"""夜間 フェーズ2: 保有中の権利落ちの数え方（research/divcheck_p2.attach_dividends）。作り物のデータで確かめる。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import divcheck_p2 as dc  # noqa: E402


def test_attach_dividends_window_and_step():
    cal = pd.bdate_range("2024-01-01", periods=30)
    # 取引: シグナル ti=5、約定 6、決済 ti+3=8（3日目）
    t = pd.DataFrame(dict(ti=[5, 5, 5, 5], exit_days=[3, 3, 3, 1], entry=[100.0, 100.0, 100.0, 100.0],
                          code=["a", "b", "c", "d"]))
    closes = np.array([[101.0, 101.0, 101.0, 101.0], [102.0, 102.0, 102.0, 102.0], [99.0, 99.0, 99.0, 99.0]])
    dv = pd.DataFrame(index=cal[[6, 7, 9]], columns=["a", "b", "c", "d"], dtype=float)
    dv.loc[cal[7], "a"] = 5.0   # 2日目（約定の翌営業日）= 受け取れる
    dv.loc[cal[6], "b"] = 5.0   # 約定日が権利落ち日 = 権利付き最終日に持っていない → 受け取れない
    dv.loc[cal[9], "c"] = 5.0   # 決済の後 → 受け取れない
    dv.loc[cal[7], "d"] = 5.0   # 約定日に決済（exit_days=1）→ 受け取れない
    amt, step, info = dc.attach_dividends(t, closes, cal, dv)
    assert list(amt) == [5.0, 0.0, 0.0, 0.0]
    assert np.isclose(step[1, 0], 5.0 / 101.0) and step[:, 1:].sum() == 0 and step[0, 0] == 0 and step[2, 0] == 0
    assert info[0] == [str(cal[7].date())]


def test_attach_dividends_on_exit_day_and_holiday_shift():
    cal = pd.bdate_range("2024-01-01", periods=30).delete(8)  # 暦から1日抜く（休場日）
    t = pd.DataFrame(dict(ti=[5], exit_days=[3], entry=[100.0], code=["a"]))
    closes = np.array([[100.0], [100.0], [100.0]])
    hol = pd.bdate_range("2024-01-01", periods=30)[8]  # 暦に無い日 → 次の営業日（cal[8]）= 決済日
    dv = pd.DataFrame({"a": [2.0]}, index=[hol])
    amt, step, _ = dc.attach_dividends(t, closes, cal, dv)
    assert amt[0] == 2.0 and np.isclose(step[2, 0], 0.02)


class _St:
    def __init__(self, close, div):
        self.c, self.d = close, div

    def load(self, fields=None, **kw):
        return {"close": self.c}

    def load_dividends(self, **kw):
        return self.d


def _panel(adjusted: bool, seed=0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2020-01-01", periods=400)
    codes = [str(1000 + k) for k in range(60)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(cal), len(codes))), axis=0)), index=cal, columns=codes)
    div = pd.DataFrame(np.nan, index=cal, columns=codes)
    for j, c in enumerate(codes):
        for i in (100 + j, 300 + j % 50):
            y = 0.005 + 0.04 * rng.random()
            amt = y * close.iloc[i - 1, j]
            div.iloc[i, j] = amt
            if not adjusted:  # 権利落ち日から先を配当の分だけ下げる
                close.iloc[i:, j] -= amt
    close["^N"] = 100.0
    return close, div


def test_adjust_check_tells_unadjusted_from_adjusted():
    u = dc.adjust_check(_St(*_panel(False)), "^N")
    a = dc.adjust_check(_St(*_panel(True)), "^N")
    assert u["ex_day"]["fit"]["verdict"] == "未調整" and abs(u["ex_day"]["fit"]["slope"] + 1) < 0.2
    assert a["ex_day"]["fit"]["verdict"] == "調整済み"
    assert u["day_before_ex"]["fit"]["verdict"] == "調整済み"  # 前日は下がらない（対照）
