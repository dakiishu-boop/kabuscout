"""autotrade の Discord 通知のカード（embeds）を、レポート（live.daily の rep）の値から組み立てる。表示だけで、売買・口座の計算はしない。

色と書き方は kabuscout.report.discord_payload に合わせる。上限（1通の合計 6,000字・説明 4,096字）を超えそうなときは、
保有・約定・比較を短くして「ほか N 件」と書く。注意と明日の朝の注文は、ほかを全部削っても入らないとき以外は省かない。
"""
from __future__ import annotations

import re
from datetime import date

WEEKDAYS = "月火水木金土日"
RED, YELLOW, GREEN = 0xD62728, 0xF0AD4E, 0x2CA02C  # kabuscout のペーパー口座のカードと同じ色
FOOTER = "仮想の口座の記録です。投資助言ではありません。"
MAX_TOTAL, MAX_DESC = 5900, 4000  # Discord の上限は 6,000 と 4,096。少し余裕を持たせる
SEP = "　"
ACCOUNTS = {  # 比較用の口座（autotrade/config.yaml の shadow_accounts）の日本語の名前。無い名前はそのまま出す
    "frozen": "弱い相場で半分に減らす", "weak5": "弱い相場でも減らさない", "daily": "毎日入れ替え",
    "blend_sp500": "S&P500と半々", "blend_acwi": "全世界株と半々",
    "index_sp500": "S&P500だけ", "index_acwi": "全世界株だけ",
}
NOTICE_ORDER = ["new", "halted", "review", "stale", "data", "proxy", "late", "alerts", "moved", "unsent", "index", "rebalance"]  # 注意を並べる順（止めた注文は最後）


# ---------------------------------------------------------------- 書き方
def size(s: str) -> int:
    """文字数。絵文字を2と数える（Discord の数え方が Python の len より多くても上限を超えないように、多い方で数える）。"""
    return len(s.encode("utf-16-le")) // 2


def _esc(s) -> str:
    return re.sub(r"([\\*_`~|])", r"\\\1", str(s))


def _pct(x: float) -> str:
    s = f"{x:+.1%}"
    return "0.0%" if s in ("+0.0%", "-0.0%") else s


def _yen(x: float) -> str:
    return "0円" if round(x) == 0 else f"{x:+,.0f}円"


def _md(d: str, base: str = "") -> str:
    """月/日。base と年が違うときは年も付ける。"""
    x = date.fromisoformat(d)
    return f"{x.month}/{x.day}" if not base or d[:4] == base[:4] else f"{x.year}/{x.month}/{x.day}"


def _stock(code: str, name) -> str:
    return f"{code} {_esc(name) if name else '（銘柄名なし）'}"


def _side(side: str) -> str:
    return "買い" if side == "buy" else "売り"


def fit(lines: list[str], budget: int) -> str:
    """budget 字に入るだけ並べ、入らない分は「ほか N 件」と書く。"""
    text = "\n".join(lines)
    if size(text) <= budget:
        return text
    for k in range(len(lines) - 1, -1, -1):
        text = "\n".join([*lines[:k], f"ほか {len(lines) - k} 件"])
        if size(text) <= budget:
            break
    return text


def share(needs: list[int], total: int) -> list[int]:
    """total 字を分ける。短いものには要るだけ渡し、残りを長いもので等分する。"""
    out, left = [0] * len(needs), total
    order = sorted(range(len(needs)), key=lambda i: needs[i])
    for n, i in enumerate(order):
        out[i] = max(0, min(needs[i], MAX_DESC, left // (len(order) - n)))
        left -= out[i]
    return out


# ---------------------------------------------------------------- 中身
def _notices(rep: dict) -> list[str]:
    ns = [dict(n) for n in rep["notices"]]
    shared: dict[tuple, list[str]] = {}  # 比較用の口座の知らせ。同じ文は1行にまとめ、どの口座かを書く
    for name, sh in (rep.get("shadows") or {}).items():
        for n in sh.get("notices") or []:
            shared.setdefault((n["kind"], n["text"]), []).append(ACCOUNTS.get(name, name))
    ns += [dict(kind=k, text=f"比較用の口座（{'、'.join(who)}）: {t}") for (k, t), who in shared.items()]
    rank = {k: i for i, k in enumerate(NOTICE_ORDER)}
    ns.sort(key=lambda n: rank.get(n["kind"], len(rank)))
    out = [f"{'🔁' if n['kind'] == 'rebalance' else '⚠️'} **{_esc(n['text'])}**" for n in ns]
    by_reason: dict[str, list[str]] = {}
    for o in rep["card"]["blocked"]:
        what = "" if o["code"] == "*" else f"{_side(o['side']) + ' ' if o['side'] else ''}{_stock(o['code'], o['name'])}" + (
            f" {o['shares']:,}株" if o["shares"] else "")
        by_reason.setdefault(o["reason"], []).append(what)
    for why, xs in by_reason.items():
        what = "、".join(x for x in xs if x)
        out.append(f"⚠️ **安全装置で止めた注文: {what + '（' + _esc(why) + '）' if what else _esc(why)}**")
    return out


def _orders(rep: dict) -> list[str]:
    names = rep["card"]["names"]
    return [f"**{_side(o['side'])}** {_stock(o['code'], names.get(o['code']))}{SEP}{o['shares']:,}株{SEP}"
            f"目安 {o['ref']:,.1f}円{SEP}{_esc(o['reason'])}" for o in rep["orders"]]


def _holdings(rep: dict) -> tuple[list[str], float]:
    rows, total = [], 0.0
    for p in rep["positions"]:
        px = rep["card"]["close"].get(p["code"])
        r = px / p["entry"] - 1 if px and p["entry"] else 0.0
        pnl = (px - p["entry"]) * p["shares"] if px else 0.0
        total += pnl
        mark = "🟢" if pnl > 0 else "🔴" if pnl < 0 else "⚪"
        tail = f"{_pct(r)}{SEP}{_yen(pnl)}" if px else "今日の値段なし（取得価格で計算）"
        rows.append((r, f"{mark} {_stock(p['code'], rep['card']['names'].get(p['code']))}{SEP}{tail}"))
    return [x for _, x in sorted(rows, key=lambda t: -t[0])], total


def _events(rep: dict) -> list[str]:
    names, out = rep["card"]["names"], []
    for e in rep["card"]["events"]:
        k = e["kind"]
        day = "" if e["date"] == rep["date"] else f"{_md(e['date'], rep['date'])} "
        if k in ("fill", "cash_out"):
            head = "現金化" if k == "cash_out" else _side(e["side"])
            pnl = f"{SEP}損益 {_yen(e['pnl'])}（{_pct(e['net'])}）" if e["side"] == "sell" else ""
            out.append(f"{day}**{head}** {_stock(e['code'], names.get(e['code']))}{SEP}{e['shares']:,}株 × {e['px']:,.1f}円{pnl}{SEP}{_esc(e['reason'])}")
        elif k == "unfilled":
            out.append(f"{day}⚠️ **{_side(e['side'])}** {_stock(e['code'], names.get(e['code']))}{SEP}{e['shares']:,}株{SEP}{_esc(e['text'])}")
        elif k == "dividend":
            who = "、".join(_stock(c, names.get(c)) for c in e["codes"])
            out.append(f"{day}**配当** {who}{SEP}{_yen(e['yen'])}（税引き後）")
        elif k == "split":
            out += [f"{day}**{'分割' if r > 1 else '併合'}** {_stock(c, names.get(c))}{SEP}1株 → {r:g}株" for c, r in e["ratios"].items()]
        elif k != "rebalance":  # 比率を戻す知らせは「注意」に出す
            out.append(f"{day}{_esc(e['text'])}")
    return out


def _compare(rep: dict) -> tuple[str, list[str], list[str]]:
    """（見出しに足す始めた日, 前置きの行, 口座の行）。%の高い順。始めた日が本番と違う口座があれば、そのまま比べられないと書く。"""
    c, sh = rep["card"], rep.get("shadows") or {}
    rows = [(rep["equity"] / c["capital"] - 1, rep["equity"], "本番", rep["since"], True, "")]
    for name, a in sh.items():
        state = "（新規の買いを停止中）" if a.get("halted") else "（見直しの線に到達）" if a.get("dd_review") else ""
        rows.append((a["equity"] / c["capital"] - 1, a["equity"], ACCOUNTS.get(name, name), a.get("since"), False, state))
    rows.sort(key=lambda r: -r[0])
    differ = [r for r in rows if r[3] != rep["since"]]
    out = []
    for i, (ret, eq, name, since, main, state) in enumerate(rows, 1):
        text = f"{_esc(name)}{SEP}{_pct(ret)}{SEP}{eq:,.0f}円{state}"
        if since != rep["since"]:
            text += f"（{_md(since, rep['date'])}から）" if since else "（始めた日が不明）"
        out.append(f"{i}位 " + (f"**{text}**" if main else text))
    pre = [f"⚠️ 始めた日が本番（{_md(rep['since'], rep['date'])}）と違う口座があります。その口座の%は、そのまま比べられません"] if differ else []
    failed = rep.get("shadow_failed") or []
    if failed:
        pre.append("⚠️ 今回計算できなかった口座: " + "、".join(_esc(ACCOUNTS.get(n, n)) for n in failed))
    return "" if differ else f"（どれも {_md(rep['since'], rep['date'])} から）", pre, out


# ---------------------------------------------------------------- 組み立て
def payload(rep: dict) -> dict:
    """Discord に送る形（{"embeds": [...]}）。"""
    c, d = rep["card"], date.fromisoformat(rep["date"])
    notices, orders, events = _notices(rep), _orders(rep), _events(rep)
    holdings, pnl = _holdings(rep)
    since, pre, compare = _compare(rep)
    color = RED if rep["halted"] else YELLOW if notices else GREEN
    dd = rep["equity"] / rep["peak"] - 1 if rep["peak"] else 0.0

    fields = [dict(name="資産", value=f"**{rep['equity']:,.0f}円**\n始めてから {_pct(rep['equity'] / c['capital'] - 1)}", inline=True)]
    prev = rep.get("prev")
    if prev:
        many = c["days"] > 1  # 何日分かをまとめて処理した: 「前日」ではない
        fields.append(dict(name="前回比" if many else "前日比",
                           value=f"{_yen(rep['equity'] - prev['equity'])}\n{_md(prev['date'], rep['date'])}の{prev['equity']:,.0f}円から", inline=True))
    fields += [dict(name="最高値から", value=_pct(dd) + ("（いまが最高値）" if dd >= 0 else ""), inline=True),
               dict(name="現金", value=f"{rep['cash']:,.0f}円", inline=True)]
    if c.get("index"):
        fields.append(dict(name=f"うち指数（{c['index']['name']}）", value=f"{c['index']['value']:,.0f}円", inline=True))

    if not c["days"]:
        events = events or ["新しく処理した営業日はありません"]
    n_ev = len(events) if c["days"] else 0
    head = dict(title=f"🤖 autotrade {d.month}/{d.day}({WEEKDAYS[d.weekday()]}) 引け後", color=color, fields=fields)
    e_ord = dict(title=f"🌅 明日の朝の注文（{len(orders)}件・次の営業日の寄付）", color=color)
    e_pos = dict(title=f"📦 保有 {len(holdings)}銘柄（含み損益 {_yen(pnl)}）", color=color)
    e_ev = dict(title=(f"🔁 今日の約定（{n_ev}件）" if c["days"] <= 1 else f"🔁 約定（{c['days']}営業日分・{n_ev}件）"), color=color)
    e_cmp = dict(title=f"📊 ほかの口座との比較{since}", color=color, footer=dict(text=FOOTER))
    embeds = [head, e_ord, e_pos, e_ev, e_cmp]

    must = [notices, orders or ["なし"]]
    rest = [holdings or ["なし"], events or ["なし"], compare]
    need = lambda x: size("\n".join(x))
    left = MAX_TOTAL - total(embeds) - need(pre) - 1
    got = share([need(x) for x in must], left - 60)  # 60 = 残りの3つに「ほか N 件」と書く分
    texts = [fit(x, b) for x, b in zip(must, got)]
    left -= sum(size(t) for t in texts)
    texts += [fit(x, b) for x, b in zip(rest, share([need(x) for x in rest], left))]
    texts[-1] = "\n".join([*pre, texts[-1]])
    for e, t in zip(embeds, texts):
        if t:
            e["description"] = t
    return {"embeds": embeds}


def total(embeds: list[dict]) -> int:
    """1通の合計の文字数（Discord の数え方: 題名・説明・項目・フッター）。"""
    return sum(size(e.get("title", "")) + size(e.get("description", "")) + size((e.get("footer") or {}).get("text", ""))
               + sum(size(f["name"]) + size(f["value"]) for f in e.get("fields", [])) for e in embeds)
