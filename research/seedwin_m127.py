"""§134: 2024-12〜2025-11 の12か月の弱さは「種42だけ」か「その時期全体」か（読み方は §134、計算の前に commit）。

使い方: python research/seedwin_m127.py <成果物を展開したフォルダ> [out.json]
  （ワークフロー lab_seedwin.yml が Actions の中で m127-after-run-* を runs/ に落として呼ぶ）
  フォルダの中の equity_*.csv（lab-m127 after、run 48002434385 の m127-after-run-{種}-{並び}）を全部読む。
  並びが 1〜5 の30回を判定に使い、stable の7回は参考として並べるだけ。
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

TARGET = ("2024-12-01", "2025-11-30")
CAL2025 = ("2025-01-01", "2025-12-31")


def ret_between(eq: pd.Series, a: str, b: str) -> float:
    """a の前日まで（a より前の最後の値）から b まで（b 以前の最後の値）のリターン"""
    s = eq[eq.index < pd.Timestamp(a)]
    e = eq[eq.index <= pd.Timestamp(b)]
    return float(e.iloc[-1] / s.iloc[-1] - 1)


def rolling12(eq: pd.Series) -> pd.Series:
    """各営業日 t について、t の365日前以前の最後の値から t までのリターン（1営業日ずつずらした12か月の窓）"""
    eq = eq.dropna()
    first = eq.index[0] + pd.Timedelta(days=365)
    out = {}
    for t in eq.index[eq.index >= first]:
        base = eq[eq.index <= t - pd.Timedelta(days=365)]
        out[t] = eq.loc[t] / base.iloc[-1] - 1
    return pd.Series(out, dtype="float64")


def main(root: str, out: str | None = None) -> dict:
    rows = []
    for f in sorted(Path(root).rglob("equity_*.csv")):
        m = re.search(r"equity_s(\d+)_o(\w+)\.csv$", f.name)
        seed, order = (m.group(1), m.group(2)) if m else ("?", "?")
        eq = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0].astype("float64")
        r12 = rolling12(eq)
        tgt = ret_between(eq, *TARGET)
        pct = float((r12 < tgt).mean())
        rows.append(dict(seed=seed, order=order, file=str(f.relative_to(root)), start=str(eq.index[0].date()), end=str(eq.index[-1].date()),
                         ret_target=tgt, ret_2025=ret_between(eq, *CAL2025), percentile=pct, n_windows=int(len(r12)),
                         bottom10=bool(pct < 0.10), median12=float(r12.median())))
    main30 = [r for r in rows if r["order"] != "stable"]
    stable = [r for r in rows if r["order"] == "stable"]
    want30 = {(str(s), str(o)) for s in range(42, 48) for o in range(1, 6)}
    want7 = {(str(s), "stable") for s in range(42, 49)}
    got = {(r["seed"], r["order"]) for r in rows}
    missing = sorted(want30 - got) + sorted(want7 - got)
    k = sum(r["bottom10"] for r in main30)
    n = len(main30)
    if missing or n != 30 or len(stable) != 7:
        verdict = "欠けあり（判定しない）"
    else:
        verdict = ("その時期の弱さ（種42だけではない）" if k >= 20 else
                   "主に種42の道筋の運" if k <= 10 else "区別できない")
    res = dict(target=TARGET, files=len(rows), n=n, n_stable=len(stable), missing=[f"s{a}_o{b}" for a, b in missing],
               bottom10_count=k, verdict=verdict, stable_bottom10=sum(r["bottom10"] for r in stable), rows=rows)
    if out:
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    key = lambda r: (r["order"] == "stable", int(r["seed"]) if r["seed"].isdigit() else 0, r["order"])
    for r in sorted(rows, key=key):
        print("SEEDWIN " + json.dumps(r, ensure_ascii=False))
    summary = dict(files=len(rows), n=n, n_stable=len(stable), missing=res["missing"], bottom10_count=k, verdict=verdict,
                   stable_bottom10=res["stable_bottom10"],
                   pct={f"s{r['seed']}_o{r['order']}": round(r["percentile"], 3) for r in sorted(rows, key=key)})
    print("SEEDWIN_SUMMARY " + json.dumps(summary, ensure_ascii=False))
    print(f"30回のうち 2024-12〜2025-11 が下位10%: {k}/{n} → {verdict}")
    for r in sorted(rows, key=key):
        print(f"  種{r['seed']} 並び{r['order']}: 12か月 {r['ret_target']:+.1%}（下から {r['percentile']:.0%}、窓{r['n_windows']}・中央値 {r['median12']:+.1%}）"
              f" 2025年 {r['ret_2025']:+.1%}")
    short = dict(k=k, n=n, stable=len(stable), missing=len(missing), verdict=verdict, pct=summary["pct"])
    Path(out or "seedwin.json").with_name("notice.txt").write_text(json.dumps(short, ensure_ascii=False, separators=(",", ":")))
    return res

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
