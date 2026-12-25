"""daily の data/ のキャッシュを保存するかの判定（kabuscout/cache_save.py、ジャーナル §157）。迷ったら保存する側に倒れること。"""
import json
from pathlib import Path

import pytest
import yaml

from kabuscout import cache_save as cs
from kabuscout.db import connect

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    for rel in ("prices/open.parquet", "prices/high.parquet", "prices/low.parquet", "prices/close.parquet", "prices/volume.parquet", "prices/splits.parquet", "prices/dividends.parquet", "prices/meta.json",
                "macro.parquet", "core_indices.parquet", "autotrade/state.json", "autotrade/state_weak5.json",
                "autotrade/report.json", "autotrade/report.md", "autotrade/report_weak5.md", "scored/2026-12-22.parquet"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text("before")
    connect(d / "kabuscout.db").close()
    return d


def run(data, tmp_path, monkeypatch, change):
    mark, out = tmp_path / "mark.json", tmp_path / "out"
    cs.main(["mark", "--mark", str(mark), "--data", str(data)])
    change(data)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    cs.main(["check", "--mark", str(mark), "--data", str(data)])
    return out.read_text().strip()


def test_nothing_changed(data, tmp_path, monkeypatch):
    assert run(data, tmp_path, monkeypatch, lambda d: None) == "save=false"


def test_only_refetched_files_changed(data, tmp_path, monkeypatch):
    def change(d):
        for rel in ("prices/high.parquet", "prices/low.parquet", "prices/volume.parquet", "macro.parquet", "core_indices.parquet",
                    "autotrade/report.json", "autotrade/report.md", "autotrade/report_weak5.md"):
            (d / rel).write_text("after")
        connect(d / "kabuscout.db").close()  # 開いて閉じるだけでは DB のファイルは変わらない（処理済みの実行と同じ）
    assert run(data, tmp_path, monkeypatch, change) == "save=false"


@pytest.mark.parametrize("rel", [
    "autotrade/state.json",         # 1回目に autotrade が失敗して、2回目で口座が進んだ
    "autotrade/state_weak5.json",   # 比較用の口座だけが2回目で進んだ
    "prices/open.parquet", "prices/close.parquet",  # 始値・終値は1つだけ変わっても保存する
    "prices/splits.parquet", "prices/dividends.parquet", "prices/meta.json",  # 分割の表・全期間の取り直し
    "scored/2026-12-22.parquet",
    "scored/2026-12-23.parquet",    # 新しいファイル
    "autotrade/new.json", "unknown.bin",  # 知らないファイル
])
def test_saves_when_anything_else_changed(data, tmp_path, monkeypatch, rel):
    assert run(data, tmp_path, monkeypatch, lambda d: (d / rel).write_text("after")) == "save=true"


def test_saves_when_db_changed(data, tmp_path, monkeypatch):
    def change(d):
        con = connect(d / "kabuscout.db")
        con.execute("INSERT INTO runs VALUES ('2026-12-22', '', '', 'ok', '')")
        con.commit()
        con.close()
    assert run(data, tmp_path, monkeypatch, change) == "save=true"


def test_saves_when_file_removed(data, tmp_path, monkeypatch):
    assert run(data, tmp_path, monkeypatch, lambda d: (d / "scored/2026-12-22.parquet").unlink()) == "save=true"


@pytest.mark.parametrize("text", [None, "", "{broken", "{}", "[]"])
def test_saves_without_usable_mark(data, tmp_path, text):
    mark = tmp_path / "mark.json"
    if text is not None:
        mark.write_text(text)
    assert cs.decide(data, mark)[0] is True


def test_daily_workflow_defaults_to_saving():
    """指紋 → スクリーニング → 口座 → 判定 → 保存の順で、判定が失敗しても本番が止まらず保存されること。"""
    steps = yaml.safe_load((ROOT / ".github/workflows/daily.yml").read_text())["jobs"]["screen"]["steps"]
    at = lambda text: next(i for i, s in enumerate(steps) if text in json.dumps(s))
    order = [at("actions/cache/restore"), at("kabuscout restore --from"), at("cache_save mark"), at("kabuscout daily"),
             at("autotrade daily"), at("cache_save check"), at("actions/cache/save"), at("kabuscout backup")]
    assert order == sorted(order)
    mark, check, save = steps[order[2]], steps[order[5]], steps[order[6]]
    assert mark["continue-on-error"] is True and check["continue-on-error"] is True
    assert mark["if"] == "steps.cache.outputs.cache-matched-key != ''"  # バックアップから戻した日は指紋なし＝保存
    assert save["if"] == f"steps.{check['id']}.outputs.save != 'false'"  # 出力が無ければ保存
