"""一時的な確かめ（読むだけ・件数だけ・何も保存しない）: 直した flows.py を実物の PDF とキャッシュの写しに当てる。"""
import io, re, sys, shutil, tempfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kabuscout import flows, tdnet
import requests
from pypdf import PdfReader

data = Path("data")
print("== tdnet")
for p in sorted(data.glob("tdnet*")):
    if p.is_file(): print(f"  {p.name}: {p.stat().st_size:,} B")
t = pd.read_parquet(data / "tdnet.parquet"); print(f"  {len(t):,} 行 {t.pubdate.min()} 〜 {t.pubdate.max()}")
print("  data の下:", sorted(x.name for x in data.iterdir()))

CODE = re.compile(r"(\d[0-9A-Z]{3}[0-9A-Z])\s+JP[0-9A-Z]{10}\s+(株数|口数|金額)?\s*(Shs|Val|Units)?")
raw, prev = {}, None
for href in flows._links(flows.MARGIN_PAGE, r"_mtall\.pdf"):
    d = re.search(r"(\d{8})_mtall", href).group(1)
    raw[href] = requests.get(flows.BASE + href, timeout=60).content
    text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw[href])).pages)
    r = flows.parse_margin_text(text)
    rows = {}
    n = flows._num
    for m in flows.ROW.finditer(flows.SPLIT.sub("", text)):
        c, s, a, ds, sp, b, z, db, bp = m.groups()
        rows.setdefault(c, (n(s), (-1 if a else 1) * n(ds), n(b), (-1 if z else 1) * n(db)))
    kinds = {}
    allc = {}
    for m in CODE.finditer(text): allc[m.group(1)] = m.group(3)
    for c, k in allc.items():
        key = ("読めた" if c in rows else "読めない", k, "英字" if re.search("[A-Z]", c) else "数字")
        kinds[key] = kinds.get(key, 0) + 1
    print(f"== {d}: {len(r)} 銘柄（英字 {r.code.str.contains('[A-Z]').sum()}、末尾0以外の5桁コード {sum(not c.endswith('0') for c in rows)}）内訳 {kinds}")
    if prev:
        for nm, pick in (("全部", lambda c: True), ("英字", lambda c: bool(re.search('[A-Z]', c)))):
            k = [c for c in rows if c in prev and pick(c)]
            print(f"   {nm} {len(k)}銘柄: 売残の引き算が合う {sum(rows[c][0]-prev[c][0]==rows[c][1] for c in k)}・買残 {sum(rows[c][2]-prev[c][2]==rows[c][3] for c in k)}")
    prev = rows

print("== collect_margin（キャッシュの写しに当てる）")
import logging; logging.basicConfig(level=logging.INFO, format="%(message)s")
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "flows").mkdir()
    dst = Path(tmp) / "flows" / "margin.parquet"
    shutil.copy(data / "flows" / "margin.parquet", dst)
    cfg = {"data": {"db_path": Path(tmp) / "kabuscout.db"}}
    before = pd.read_parquet(dst)
    print("戻り値", flows.collect_margin(cfg)); a = pd.read_parquet(dst)
    print("変わった日:", {str(k.date()): (int((before.date == k).sum()), int((a.date == k).sum())) for k in sorted(a.date.unique()) if (before.date == k).sum() != (a.date == k).sum()})
    print("重複", int(a.duplicated(["date", "code"]).sum()), "行", len(before), "→", len(a), "大きさ", dst.stat().st_size)
    last = a.date.max(); m = a[a.date == last].merge(before[before.date == last], on="code")
    print("前から読めた行の値が同じ:", int(((m.sell_x == m.sell_y) & (m.buy_x == m.buy_y)).sum()), "/", len(m))
    print("もう一度:", flows.collect_margin(cfg)); s = flows.snapshot(cfg); print("snapshot", s.shape, s.index.is_unique, s.dtypes.to_dict())
