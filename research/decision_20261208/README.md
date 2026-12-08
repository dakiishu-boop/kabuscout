# 12/8 の決定の検証結果（生データ）

| ファイル | 出どころ | 中身 |
|---|---|---|
| q1_compare.json | Actions run 47952303820（lab_q1.yml、キャッシュ A＝12/6 のデータ）、`python -m research.repro_p1 compare-fixed` | 並びを固定した本番 AI 7種（42〜48）を PR 63 のコードで2回、PR 63 前の表で1回。12/6 の stop_seeds.json との比較 |
| q2_lines.json | Actions run 47956085879（lab_q2b.yml、run 47952303810 の成果物を集計し直し、キャッシュ B＝12/7 のデータ）、`python -m research.lines_q2` | 30回（種42〜47×並び1〜5、lab-p56）の最大下落の分布（全期間・ローリング1年・2年）、線の候補、並び固定7種の%点とゲート |

成果物はクラウドから直接落とせないため、ジョブのログの `=====…_BEGIN=====` と `_END` の間を写した。

## PR 63 のマージ前の確認（ユーザーの決定 12/8、完全一致の代わりの 1〜3）

| ファイル | 出どころ | 中身 |
|---|---|---|
| q3_diff_summary.json・q3_cells.csv・q3_rows_added.json | Actions run 47975024753（lab_q3b.yml、キャッシュ A＝12/6 のデータ）、`python research/featcheck_q3.py run out` | 1. PR 63 の前後のシグナル表の差分。値が変わったセルの全件（11,297）と増えた行（85）、分類 |
| q3_parity.json | 同上（同じ実行の後半） | 2. 26 日について、本番の経路（その日までのデータで build_window）と検証の経路（build_full）の特徴量 112 列の比較 |
| q3_runs.jsonl | Actions run 47970899437（lab_q3.yml の seeds、キャッシュ B＝12/7 のデータ、lab-p56 と同じ表） | 3. 新しいコード（並び固定）の本番 AI 7 種。ledger_row は台帳の行（kind=bugfix_rerun、original_id=f176355a8b6a4291） |
| q4_compare.json | Actions run 47995584930（lab_q4.yml、キャッシュ A）、`python research/parity_q4.py run`（main b9a4c92・PR 63 の土台 1aad3fe・PR 63 の3通り）→ `compare` | 3 列のずれが main と PR 63 で同じ日・同じ値か |
| q4_extra.json | Actions run 48001590257（lab_q4b.yml、上の成果物）、`python research/parity_q4.py extra` | PR 63 にだけあるずれのセル（各列 3 件）の中身。一致テスト tests/test_parity_live.py は run 48001754320 で PR 63 は 5 passed、main は days_to_ex で 2 failed |
