"""JPX の銘柄別信用残の PDF（flows.py が毎晩貯めているもの）を、今の読み方と、直した読み方で読み比べる。件数だけを出す（銘柄ごとの値は出さない）。

疑い: flows.parse_margin_pdf の「割れた数字をつなぐ」1行が、割れていない隣の列の数字までつないでしまい、
前日比が ▲（減った）でない行 = 増えた・変わらない行を落としている。
確かめ方: (1) PDF にある銘柄の数と、読めた行の数 (2) 前日比の向きごとの行の数 (3) 直した読み方で、今日の残高 − 前の日の残高 = 書いてある前日比 になるか。"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kabuscout import flows  # noqa: E402

CODE = re.compile(r"(\d[0-9A-Z]{3}[0-9A-Z])\s+JP[0-9A-Z]{10}")


def join_old(t: str) -> str:
    return re.sub(r"(?<=\d) (?=\d{1,2}[,\s%])", "", t)


def join_new(t: str) -> str:
    """コンマの後ろが3桁に足りないときだけ、続きの数字をつなぐ（38,3 00 → 38,300、38,30 0 → 38,300）。"""
    return re.sub(r"(?<=,\d) (?=\d{2}(?!\d))|(?<=,\d\d) (?=\d(?!\d))", "", t)


def rows(text: str) -> pd.DataFrame:
    out = []
    for m in flows.ROW.finditer(text):
        c, s, a, ds, sp, b, z, db, bp = m.groups()
        n = flows._num
        out.append(dict(code=c, sell=n(s), dsell=(-1 if a else 1) * n(ds), buy=n(b), dbuy=(-1 if z else 1) * n(db)))
    return pd.DataFrame(out, columns=["code", "sell", "dsell", "buy", "dbuy"]).drop_duplicates("code").set_index("code")


def signs(d: pd.DataFrame, col: str) -> str:
    return f"増 {int((d[col] > 0).sum())}・同じ {int((d[col] == 0).sum())}・減 {int((d[col] < 0).sum())}"


def shapes(text: str, got: set[str], top: int = 8) -> list[tuple[str, int]]:
    """直した読み方でも読めない銘柄の、行の形（数字は全部 9 に置き換える。値も名前も出さない）。"""
    from collections import Counter
    c: Counter = Counter()
    for m in CODE.finditer(text):
        if m.group(1) not in got:
            c[re.sub(r"[^\d,.%▲\-－−*A-Za-z\s]+", "あ", re.sub(r"\d+", "9", re.sub(r"(?:9,)+", "9,", text[m.end():m.end() + 70]))).replace("\n", "⏎")[:60]] += 1
    return c.most_common(top)


def main() -> int:
    import requests
    from pypdf import PdfReader
    prev = None
    for href in flows._links(flows.MARGIN_PAGE, r"_mtall\.pdf"):
        day = re.search(r"(\d{8})_mtall", href).group(1)
        raw = requests.get(flows.BASE + href, timeout=60).content
        text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
        a, b = rows(join_old(text)), rows(join_new(text))
        both = a.index.intersection(b.index)
        same = float((a.loc[both] == b.loc[both]).all(axis=1).mean()) if len(both) else float("nan")
        print(f"{day}: PDF の銘柄 {len(set(CODE.findall(text)))} ／ 今の読み方 {len(a)}（買残 {signs(a, 'dbuy')}） ／ 直した読み方 {len(b)}（買残 {signs(b, 'dbuy')}、売残 {signs(b, 'dsell')}） ／ 両方で読めた行の値が同じ {same:.1%}")
        if prev is not None:
            k = b.index.intersection(prev.index)
            for c in ("buy", "sell"):
                ok = (b.loc[k, c] - prev.loc[k, c]) == b.loc[k, "d" + c]
                print(f"    前の日との引き算が、書いてある前日比と合う（{'買残' if c == 'buy' else '売残'}）: {ok.mean():.1%}（{len(k)}銘柄）")
        prev = b
    print("最後の日の、直した読み方でも読めない銘柄の行の形:", len(set(CODE.findall(text)) - set(b.index)))
    for q, n in shapes(join_new(text), set(b.index)):
        print(f"    {n}件: {q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
