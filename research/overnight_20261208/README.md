# 夜間の自律実行（2026-12-08）の結果ファイル

GitHub Actions の lab の実行ログ（`=====…_BEGIN=====` と `=====…_END=====` の間の JSON）を、そのまま写したもの。
成果物（artifact）はこの環境からダウンロードできなかったので、ログから取った。

| ファイル | 出どころ（run id・ジョブ） | コマンド |
|---|---|---|
| p1_pools.json | lab-p1 run 47878600278・pools | `python research/repro_p1.py pools out` |
| p1_seeds.jsonl | lab-p1 run 47878600278・seeds（21本のうち20本。fresh_old 47 は p1_compare.json にある） | `python research/repro_p1.py seed VARIANT SEED out` |
| p1_compare.json | lab-p1c run 47888916704 | `python research/repro_p1.py compare all cmp.json` |
| p2.json | lab-p2 run 47886054367（3回目。2回目 47882841597 は同じ数字で手計算の例が0件だった） | `python research/divcheck_p2.py out` |
| p3_fp.json・p3_test.txt | lab-p3 run 47884445557 | `python research/fp_p3.py …`・`KABUSCOUT_REPRO_20261206=1 python -m pytest -q tests/test_repro_20261206.py -rA` |
| p4.jsonl | lab-p4 run 47882841565（run A・run B・compare の3行） | `python research/order_p4.py run A/B out`・`compare a b cmp.json` |
| p5_prep.json | lab-p56 run 47882841557・prep | `python research/robust_p5.py prep out` |
| p5_runs.jsonl | lab-p56 run 47882841557・run（30本） | `python research/robust_p5.py run SEED ORDER prep/pool.parquet out` |
| p56.json | lab-p56 run 47882841557・aggregate（ログには per_run を除いた形で出している） | `python research/robust_p5.py aggregate all p56.json` |
