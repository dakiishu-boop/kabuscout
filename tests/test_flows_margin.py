"""信用残（JPX の日々の PDF）の読み取りと貯め方（作り物の行だけ。通信しない）。ジャーナル §172。"""
import pandas as pd
import pytest

from kabuscout import flows

HEAD = "13010 JP3257200000 株数 Shs. "


def _one(row, head=HEAD):
    d = flows.parse_margin_text(head + row)
    assert len(d) == 1
    return d.iloc[0]


@pytest.mark.parametrize("change", ["▲ 1,200", "1,200", "12,300", "0"])
@pytest.mark.parametrize("sell_change", ["▲ 300", "300", "0"])
def test_reads_rows_that_fell_rose_or_did_not_change(change, sell_change):
    """前の読み方は、前日比に ▲ が付かない行（増えた・変わらない）を落としていた。"""
    r = _one(f"9,500 {sell_change} 0.1% 162,600 {change} 1.3% ")
    assert (r["code"], r["sell"], r["buy"]) == ("1301", 9500, 162600)
    assert r["sell_pct"] == pytest.approx(0.001) and r["buy_pct"] == pytest.approx(0.013)


@pytest.mark.parametrize("cut", ["38,3 00", "38,30 0"])
def test_split_numbers_are_joined(cut):
    r = _one(f"{cut} ▲ 300 0.1% 162,600 12,300 1.3% ")
    assert (r["sell"], r["buy"]) == (38300, 162600)
    r = _one(f"9,500 0 0.1% {cut} {cut} 1.3% ")   # 買残と、その前日比が割れた行
    assert (r["sell"], r["buy"]) == (9500, 38300)


def test_reads_codes_with_a_letter():
    """2024年からの英字入りのコード（130A など）。"""
    r = _one("9,500 0 0.1% 162,600 1,200 1.3% ", head="130A0 JP3257200000 株数 Shs. ")
    assert (r["code"], r["buy"]) == ("130A", 162600)


def test_text_without_rows_gives_an_empty_table():
    d = flows.parse_margin_text("銘柄別信用取引残高")
    assert d.empty and "code" in d.columns


def _day(date, n, buy):
    return pd.DataFrame(dict(code=[f"{1000 + i}" for i in range(n)], sell=1.0, buy=float(buy), sell_pct=0.0, buy_pct=0.0, date=pd.Timestamp(date)))


@pytest.fixture
def site(cfg, monkeypatch):
    """JPX のページの代わり: pdfs = {日付: 読める銘柄数}。読みに行った日を asked に残す。"""
    pdfs, asked = {}, []

    class R:
        def __init__(self, url):
            self.content = url.rsplit("/", 1)[-1][:8]

    def parse(day):
        asked.append(day)
        return _day(day, pdfs[day], 200).drop(columns="date")
    monkeypatch.setattr(flows, "_links", lambda page, pattern: [f"/x/{d}_mtall.pdf" for d in sorted(pdfs)])
    monkeypatch.setattr(flows.requests, "get", lambda url, timeout: R(url))
    monkeypatch.setattr(flows, "parse_margin_pdf", parse)
    path = flows._dir(cfg) / "margin.parquet"
    return pdfs, asked, path


def test_short_day_is_read_again_and_replaced(cfg, site):
    pdfs, asked, path = site
    pd.concat([_day("2026-12-16", 855, 100), _day("2026-12-22", 899, 100), _day("2026-12-23", 3559, 100)]).to_parquet(path)
    pdfs.update({"20261222": 3560, "20261223": 3559, "20261224": 3561})
    assert flows.collect_margin(cfg) == 2
    assert asked == ["20261222", "20261224"]             # 足りている日は取り直さない
    m = pd.read_parquet(path)
    assert m.groupby(m["date"].dt.strftime("%m%d")).size().to_dict() == {"1216": 855, "1222": 3560, "1223": 3559, "1224": 3561}
    assert not m.duplicated(["date", "code"]).any()
    assert set(m.loc[m["date"] == "2026-12-22", "buy"]) == {200}   # 古い行は残らない
    assert set(m.loc[m["date"] == "2026-12-16", "buy"]) == {100}   # PDF が無い日はそのまま
    asked.clear()
    assert flows.collect_margin(cfg) == 0 and asked == []          # 次の夜は何もしない


def test_too_few_rows_do_not_replace_what_is_saved(cfg, site):
    pdfs, _, path = site
    _day("2026-12-22", 899, 100).to_parquet(path)
    pdfs.update({"20261222": 2999, "20261224": 2999})
    assert flows.collect_margin(cfg) == 0
    m = pd.read_parquet(path)
    assert len(m) == 899 and set(m["buy"]) == {100}


def test_first_time_without_a_saved_file(cfg, site):
    pdfs, _, path = site
    pdfs["20261224"] = 3000
    assert flows.collect_margin(cfg) == 1
    assert len(pd.read_parquet(path)) == 3000
