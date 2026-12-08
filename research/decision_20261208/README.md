# 12/8 の決定の検証結果（生データ）

| ファイル | 出どころ | 中身 |
|---|---|---|
| q1_compare.json | Actions run 47952303820（lab_q1.yml、キャッシュ A＝12/6 のデータ）、`python -m research.repro_p1 compare-fixed` | 並びを固定した本番 AI 7種（42〜48）を PR 63 のコードで2回、PR 63 前の表で1回。12/6 の stop_seeds.json との比較 |
| q2_lines.json | Actions run 47956085879（lab_q2b.yml、run 47952303810 の成果物を集計し直し、キャッシュ B＝12/7 のデータ）、`python -m research.lines_q2` | 30回（種42〜47×並び1〜5、lab-p56）の最大下落の分布（全期間・ローリング1年・2年）、線の候補、並び固定7種の%点とゲート |

成果物はクラウドから直接落とせないため、ジョブのログの `=====…_BEGIN=====` と `_END` の間を写した。
