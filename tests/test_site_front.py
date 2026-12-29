"""Web ページのトップはフクロウ（版2）の注文票、前の AI の画面は old.html。"""
import json
import re
import shutil
import subprocess

import pytest

from kabuscout import db, site

FRONT = site.FRONT.read_text()


def test_build_writes_both_pages_and_the_status(cfg, tmp_path):
    con = db.connect(cfg["data"]["db_path"])
    path = site.build(con, cfg, tmp_path)
    assert path == tmp_path / "index.html" and path.read_text() == FRONT
    old = (tmp_path / "old.html").read_text()
    assert "/*__DATA__*/null" not in old and 'data-tab="today"' in old and 'href="./"' in old
    assert "data_date" in json.loads((tmp_path / "status.json").read_text())  # daily の予備の起動が読む
    assert (tmp_path / ".nojekyll").exists()


def test_front_reads_the_list_of_the_nightly_job():
    assert "raw.githubusercontent.com/dakiishu-boop/kabuscout/fast-book/README.md" in FRONT
    src = (site.ROOT / "research" / "fast_book.py").read_text()
    for key in ("新しく買う候補", "持ち続けてよい銘柄（", "の晩の一覧", "（小さい）", "一覧がまだありません", "一覧の無い晩"):  # 注文票が一覧の文から探す言葉
        assert key in FRONT and key in src, key


def test_front_holidays_match_the_exchange_calendar():
    import pandas as pd
    from kabuscout.pipeline import is_trading_day
    got = re.search(r"HOL=new Set\('([^']+)'", FRONT).group(1).split(" ")
    days = pd.date_range("2026-12-28", "2028-01-10")
    assert got == [d.strftime("%Y-%m-%d") for d in days if d.weekday() < 5 and not is_trading_day(d)]


def test_front_price_limits_match_the_simulation():
    from research.slow_167 import limit_width
    lim = json.loads(re.search(r"const LIM=(\[\[.*?\]\]);", FRONT).group(1))
    lo = 1
    for hi, w in lim:
        assert limit_width(float(lo)) == w and limit_width(float(hi - 1)) == w, (lo, hi, w)
        lo = hi


@pytest.mark.skipif(shutil.which("node") is None, reason="node が無い")
def test_front_value_and_cash_estimates():
    """時価（株数 × 最後に分かった終値）と現金の目安の計算を、画面の文字からそのまま取り出して動かす。
    材料が1つでも足りないときは null（画面は、手で入れるように聞く）"""
    def cut(a, b):
        i = FRONT.index(a)
        return FRONT[i:FRONT.index(b, i) + len(b)]
    code = cut("const LIM=", ";\n") + cut("const width=", ";\n") + "".join(cut(f"function {f}(", e) for f, e in (("worth", "\n}\n"), ("settle", "\n}\n"), ("jumped", "}\n")))
    code += """
const px={A:[367,'2026-12-29'],B:[1940,'2026-12-25']},q={A:54,B:10},buy=(code,n,px)=>({side:'買',code,n,px}),sell=(code,n)=>({side:'売',code,n});
console.log(JSON.stringify([
  worth(['A','B'],q,px,{}).v,worth([],{},{},{}).v,worth(['A','C'],{A:54},px,{}),worth(['A','C'],{A:54,C:3},px,{}).v,worth(['A','B'],q,px,{B:[1,2]}).v,
  settle(21929,[buy('C',8,2044)],px),settle(21929,[buy('A',8)],px),settle(1000,[sell('B',10)],px),settle(0,[sell('A',100),sell('A',46)],px),settle(1000,[],px),
  settle(1000,[sell('B',null)],px),settle(1000,[sell('C',5)],px),settle(1000,[buy('C',8,2044)],px),
  jumped(500,250,1),jumped(500,250,2),jumped(120,1200,1),jumped(500,400,1),jumped(367,447,1),jumped(500,320,2)]));
"""
    got = json.loads(subprocess.run(["node", "-"], input=code, capture_output=True, text=True, check=True, timeout=30).stdout)
    assert got[:5] == [54 * 367 + 19400, 0, {"v": None, "miss": ["C"]}, None, None]          # 株数・終値が無い、分割の疑いがある → 出さない
    assert got[5:10] == [21929 - 8 * 2044, 21929 - 8 * 367, 1000 + 19400, 146 * 367, 1000]
    assert got[10:13] == [None, None, None]                                                   # 株数が分からない・終値が無い・0 より小さくなる → 出さない
    assert got[13:] == [True, True, True, False, False, False]                                # 値幅の上限で届くなら、分割とは言わない
