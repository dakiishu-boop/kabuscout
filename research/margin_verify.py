"""一時的な確かめ2（読むだけ・件数と形だけ）: 読めない銘柄に株数の行があるか、値が違う1銘柄は優先株か。"""
import io, re, sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kabuscout import flows
import requests
from pypdf import PdfReader

href = max(flows._links(flows.MARGIN_PAGE, r"_mtall\.pdf"))
d = re.search(r"(\d{8})_mtall", href).group(1)
raw = requests.get(flows.BASE + href, timeout=60).content
text = flows.SPLIT.sub("", "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages))
rows = [m.group(1) for m in flows.ROW.finditer(text)]
got = set(rows)
kind, shape = {}, Counter()
C = re.compile(r"(\d[0-9A-Z]{3}[0-9A-Z])\s+JP[0-9A-Z]{10}\s+(\S+)\s*(\S+)")
for m in C.finditer(text):
    kind.setdefault(m.group(1), set()).add(m.group(3)[:4])
    if m.group(1) not in got and m.group(3).startswith("Shs"):
        shape[re.sub(r"\d+", "9", text[m.end():m.end() + 60]).replace("\n", "|")[:45]] += 1
print("== start", d, "読めた", len(got))
print("読めた銘柄の行の種類", Counter(tuple(sorted(kind.get(c, ()))) for c in got))
print("読めない銘柄の行の種類", Counter(tuple(sorted(v)) for c, v in kind.items() if c not in got))
print("読めない銘柄の Shs の行の形", shape.most_common(8))
pref = [c for c in rows if not c.endswith("0")]
print("末尾0以外:", len(pref), "普通株の行が先:", sum(c[:4] + "0" in rows and rows.index(c[:4] + "0") < rows.index(c) for c in pref), "普通株の行が無い:", sum(c[:4] + "0" not in rows for c in pref))
b = pd.read_parquet("data/flows/margin.parquet"); b = b[b.date == pd.Timestamp(d)]
m = flows.parse_margin_text(text).merge(b, on="code"); x = m[(m.sell_x != m.sell_y) | (m.buy_x != m.buy_y)]
print("値が違う銘柄", len(x), "うち優先株がある普通株", sum(any(p[:4] == c for p in pref) for c in x.code))
print("== end")
