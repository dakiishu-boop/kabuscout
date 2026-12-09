"""§134: 2024-12〜2025-11 の12か月の弱さは「種42だけ」か「その時期全体」か（読み方は §134、計算の前に commit）。

使い方: python research/edge_period/check.py <成果物を展開したフォルダ> [out.json]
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
        m = re.search(r"run-(\d+)-(\w+)", str(f)) or re.search(r"equity_.*?(\d+).*?(stable|\d)", f.name)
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
    k = sum(r["bottom10"] for r in main30)
    n = len(main30)
    verdict = ("判定しない（30回そろっていない）" if n != 30 else
               "その時期の弱さ（種42だけではない）" if k >= 20 else
               "主に種42の道筋の運" if k <= 10 else "区別できない")
    res = dict(target=TARGET, n=n, bottom10_count=k, verdict=verdict,
               stable_bottom10=sum(r["bottom10"] for r in stable), rows=rows)
    if out:
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"30回のうち 2024-12〜2025-11 が下位10%: {k}/{n} → {verdict}")
    for r in sorted(rows, key=lambda r: (r["order"] == "stable", int(r["seed"]) if r["seed"].isdigit() else 0, r["order"])):
        print(f"  種{r['seed']} 並び{r['order']}: 12か月 {r['ret_target']:+.1%}（下から {r['percentile']:.0%}、窓{r['n_windows']}・中央値 {r['median12']:+.1%}）"
              f" 2025年 {r['ret_2025']:+.1%}")
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
