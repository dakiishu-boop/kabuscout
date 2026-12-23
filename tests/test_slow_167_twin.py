"""§167 の口座の計算（slow_167.simulate）を、決まりの文章だけから別の書き方で作り直して、毎日の資産が同じになるかを確かめる。

違い: 元のコードは「分割調整後の単位」で持つが、こちらは実際の株数と実際の株価で計算し、分割の日には株数の方を増やす。順位・注文・余力は普通の繰り返しで書く。
本物の株価でも確かめた（ゆっくり持つ AI の形は2019〜2026年の2口座、短期の AI × S株の形は2025〜2026年の10口座。どれも1円も違わない。JOURNAL §167 の確かめ4）。
"""
import math

import numpy as np
import pandas as pd
import pytest

from research import short_167 as B
from research import slow_167 as S
from tests.test_slow_167 import _market


def twin(m, score, elig, start, end, n_hold, every, keep, depth, cost, reserve, offset=0, capital=1_000_000):
    """手で回す人と同じ順番: 朝（分割・配当・売り・買い）→ 引け（資産）→ 夜（入れ替えの晩なら売りを決め、売りがあれば次の晩に買いを決める）。"""
    price_open, price, div = m.o * m.fac, m.c * m.fac, m.div * m.fac
    days = [k for k, d in enumerate(m.cal) if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    cash, have, sell, buy, gone, buy_night, nights, out = float(capital), {}, [], [], {}, None, 0, []
    for z, k in enumerate(days):
        for j in have:
            have[j] *= m.fac[k - 1, j] / m.fac[k, j]                    # 分割の日は株数が増える
        cash += sum(u * div[k, j] for j, u in have.items() if div[k, j] > 0)
        for j in [x for x in sell if m.can[k, x]]:
            cash += have.pop(j) * price_open[k, j] * (1 - cost / 2)
            sell.remove(j)                                              # 寄らなかった売りは、次の朝も出す
        for j, u in buy:
            p = price_open[k, j] * (1 + cost / 2)
            if m.can[k, j] and p > 0 and j not in have:                 # 寄らなかった買いは取り消し
                u = min(u * m.fac[k - 1, j] / m.fac[k, j], math.floor(cash / p + 1e-9))
                if u > 0:
                    cash, have[j] = cash - u * p, u
        buy = []
        for j in list(have):
            gone[j] = 0 if m.seen[k, j] else gone.get(j, 0) + 1
            if gone[j] >= 6:                                            # 6営業日値段が無ければ、最後の値段で現金にする
                cash += have.pop(j) * price[k, j] * (1 - cost / 2)
                sell = [x for x in sell if x != j]
        total = cash + sum(u * price[k, j] for j, u in have.items())
        out.append(total)
        if z == len(days) - 1:
            break
        names = [j for j in range(len(m.codes)) if np.isfinite(score[k, j]) and (elig[k, j] or j in have)]
        order = sorted(names, key=lambda j: (-float(score[k, j]), not elig[k, j], j))
        if names and z >= offset and (z - offset) % every == 0:
            place = {j: r for r, j in enumerate(order, 1)}
            sell += [j for j in have if place.get(j, 10 ** 9) > keep and j not in sell]
            buy_night, nights = (z + 1 if sell else z), 4
        if buy_night != z:
            continue
        nights, free, room, later = nights - 1, n_hold - len(have), cash, False
        budget = min(total / n_hold, cash / free) if free > 0 else 0.0
        for j in order[:depth]:
            if free <= 0:
                break
            if j in have or not elig[k, j] or not m.seen[k, j]:
                continue
            p = price[k, j]
            u = math.floor(min(budget, room) / (p * (1 + cost / 2)) + 1e-9)
            need = p + float(S.limit_width(p)) if reserve else p * (1 + cost / 2)      # 余力は、値幅の上限の値段で押さえられる
            if reserve and u * need > room:
                if buy:
                    later = True
                    break
                u = math.floor(room / need + 1e-9)
            if u > 0:
                buy.append((j, u))
                room, free = room - u * need, free - 1
        buy_night = z + 1 if later and nights > 0 else None
    return pd.Series(out, index=m.cal[days])


FORMS = {"ゆっくり": S.Rule(n=8, every=20, keep=20, depth=15, cost=0.002), "短期": S.replace(B.FORMS[B.MAIN], keep=12, depth=10)}


@pytest.mark.parametrize("name", list(FORMS))
@pytest.mark.parametrize("reserve", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_account_equals_an_independent_rewrite(name, reserve, seed):
    _, _, m, score, elig = _market(T=300, seed=seed, splits=True)
    rng = np.random.default_rng(100 + seed)
    m.can[rng.random(m.can.shape) < 0.03] = False                       # 寄らない日
    m.div[rng.random(m.div.shape) < 0.004] = 5.0                        # 配当の日
    m.seen[200:, :4] = m.can[200:, :4] = False                          # 途中で値段が無くなる銘柄
    r = S.replace(FORMS[name], reserve=reserve, offset=seed)
    start, end = str(m.cal[20].date()), str(m.cal[-1].date())
    a = S.simulate(m, score, elig, r, start, end)
    b = twin(m, score, elig, start, end, r.n, r.every, r.keep, r.depth, r.cost, reserve, r.offset)
    assert len(a["trades"]) > 20
    np.testing.assert_allclose(b.to_numpy(), a["eq"].to_numpy(), rtol=0, atol=1e-4)     # 100万円の口座で、毎日 0.01銭以内
