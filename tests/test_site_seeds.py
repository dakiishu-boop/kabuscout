"""乱数の種7つの過去ペーパートレード（stop_seeds.json、§117）を、運の幅としてページに出す（ジャーナル §119、§108 の A-07）。"""
import json

from kabuscout import db, site
from kabuscout.pool import POOL_VERSION


def _write(cfg, version):
    rows = [dict(seed=42 + k, cagr=0.09 + 0.01 * k, max_dd=-0.2 - 0.01 * k, worst_year=-0.1, trades=2000,
                 since_cagr=0.05 + 0.01 * k, since_max_dd=-0.2) for k in range(7)]
    (cfg["data"]["db_path"].parent / "stop_seeds.json").write_text(
        json.dumps(dict(created="2026-12-07T00:40:00+09:00", pool_version=version, end="2026-12-04", seeds=rows, worst_dd=-0.26)))


def test_seeds_are_shown_only_for_the_current_signal_table(cfg):
    con = db.connect(cfg["data"]["db_path"])
    assert site.collect(con, cfg)["seeds"] is None  # まだ回していない
    _write(cfg, POOL_VERSION)
    got = site.collect(con, cfg)["seeds"]
    assert len(got["seeds"]) == 7 and got["worst_dd"] == -0.26
    _write(cfg, POOL_VERSION - 1)  # シグナル表の版が古い → 止める線と同じく使わない
    assert site.collect(con, cfg)["seeds"] is None


def test_template_has_the_seed_table():
    t = site.TEMPLATE.read_text()
    assert "function seedRange(D)" in t and "${seedRange(DATA.seeds)}" in t
