"""Web ページのトップはフクロウ（版2）の注文票、前の AI の画面は old.html。"""
import json
import re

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
