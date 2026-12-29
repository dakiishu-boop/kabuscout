import pandas as pd

from kabuscout import tdnet


def test_classify_buyout_targets():
    c = tdnet.classify
    assert "tob_target" in c("エリアリンク株式会社による当社株券等に対する公開買付けに関する賛同の意見表明及び応募推奨のお知らせ")
    assert "tob_target" in c("ＭＢＯの実施及び応募の推奨に関するお知らせ")
    assert "tob_target" in c("住友商事株式会社による当社株式に対する公開買付けの結果及び主要株主である筆頭株主の異動に関するお知らせ")
    assert "tob_target" in c("株式併合並びに単元株式数の定めの廃止及び定款の一部変更に係る承認決議に関するお知らせ")
    assert "tob_target" not in c("自己株式の取得及び自己株式の公開買付けに関するお知らせ")
    assert "tob_target" not in c("株式会社カカクコムによる自己株式の公開買付けへの応募に関するお知らせ")
    assert "tob_target" not in c("株式会社ＳＥＲＩＯホールディングス株券（証券コード：6567）に対する公開買付けの開始に関するお知らせ")
    assert "tob_target" not in c("（訂正）「当社株券等に対する公開買付けに関する意見表明のお知らせ」の一部訂正について")
    assert c("株式会社Ａによる当社株券等に対する公開買付けの結果（不成立）に関するお知らせ") == ["tob_end"]
    assert c("自己株式の取得に係る事項の決定に関するお知らせ") == ["buyback"]


def test_own_shares_are_the_target_even_when_the_title_mentions_a_subsidiary():
    """買う側の説明に「子会社」があっても、買われるのが自社なら印を付ける。空白・かっこが間に入る題名も拾う（§175 で見つけた本物の書き方）。"""
    c = tdnet.classify
    assert c("親会社である甲株式会社の子会社である合同会社乙による当社株式に対する公開買付けに関する賛同の意見表明及び応募推奨のお知らせ") == ["tob_target"]
    assert c("支配株主である甲株式会社による当社株式に対する 公開買付けに関する賛同の意見表明及び応募推奨に関するお知らせ") == ["tob_target"]
    assert c("甲株式会社による当社株券等に対する\u3000公開買付けに関する意見表明のお知らせ") == ["tob_target"]
    assert c("甲株式会社による当社株式（証券コード：1234）に対する公開買付け実施に向けた進捗状況のお知らせ") == ["tob_target"]
    assert c("ＭＢＯの実施及び応募の推奨並びに子会社における会社分割（吸収分割）及び子会社の異動を伴う株式譲渡に関するお知らせ") == ["tob_target"]
    assert c("甲株式会社の子会社による当社株式に対する 公開買付けの結果（不成立）に関するお知らせ") == ["tob_end"]
    for t in ("当社連結子会社である甲株式会社のＭＢＯの実施に関するお知らせ",                                       # 買われるのは子会社
              "当社の連結子会社株式に対する公開買付けの開始に関するお知らせ",
              "当社の株式会社甲製作所（証券コード：1234）に対する公開買付けに係る手続完了について",                     # 自社は買う側
              "甲氏による当社株式（証券コード：1234）の公開買付けに準ずる行為として政令で定める買集め行為に関するお知らせ",
              "甲株式会社の子会社による当社株式に対する公開買付けに関する意見表明（反対）のお知らせ",
              "（訂正）「甲株式会社の子会社による当社株式に対する公開買付けに関する意見表明のお知らせ」の一部訂正について",
              "甲株式会社による 自己株式の公開買付けへの応募に関するお知らせ"):
        assert "tob_target" not in c(t), t
    # 買収以外の分類（AI の材料）は、空白があっても今までと同じ
    assert c("甲株式会社の子会社による当社株式に対する公開買付けに関する意見表明及び第三者割当による新株式発行のお知らせ") == ["tob_target", "offering"]
    assert c("自己株式 の取得に係る事項の決定に関するお知らせ") == []
    assert c("当社 株式に対する公開買付けの撤回及び第三者割当による新株式発行のお知らせ") == ["tob_end", "offering"]


def test_pending_buyouts_window_and_end():
    td = pd.DataFrame({"pubdate": pd.to_datetime(["2026-08-06 16:00", "2026-09-01 15:00", "2026-09-20 15:00", "2025-01-10 15:00"]),
                       "code": ["3676", "4320", "4320", "9999"], "title": "", "events": ["tob_target", "tob_target", "tob_end", "tob_target"]})
    p = tdnet.pending_buyouts(td, pd.Timestamp("2026-11-06"))
    assert set(p) == {"3676"}  # 4320 は不成立で終わり、9999 は1年より前
    assert tdnet.pending_buyouts(None, pd.Timestamp("2026-11-06")) == {}


def test_stored_titles_get_tob_target_after_rule_change(tmp_path):
    """別の分類で保存済みだった題名にも、買収の印が付く（取り直しでも、手元の分類し直しでも）。"""
    title = "株式会社Ａによる当社株式に対する公開買付けに関する意見表明及び第三者割当による新株式発行のお知らせ"
    assert tdnet.classify(title) == ["tob_target", "offering"]
    ts = pd.Timestamp("2026-03-24 11:30")
    old = pd.DataFrame({"pubdate": [ts, pd.Timestamp("2024-01-10 15:00")], "code": ["5202", "7088"], "title": [title, title],
                        "events": ["offering", "offering"]})
    assert tdnet._reclassify(old, pd.Timestamp("2025-10-01")) == 1  # 期間より前の行は触らない
    assert list(old["events"]) == ["tob_target,offering", "offering"]
    old["events"] = "offering"
    new = tdnet._save(tmp_path / "t.parquet", tmp_path / "t.json", old, [dict(pubdate=ts, code="5202", title=title, events="tob_target,offering")], set())
    assert len(new) == 2 and set(new[new["code"] == "5202"]["events"]) == {"tob_target,offering"}
