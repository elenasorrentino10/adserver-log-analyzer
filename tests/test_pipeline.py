"""End-to-end tests: the SQL results must match the ground truth computed by the generator with numpy."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze  # noqa: E402
import compare_planner  # noqa: E402
import loggen  # noqa: E402
import report  # noqa: E402

ROWS = 60_000


@pytest.fixture(scope="module")
def dirty(tmp_path_factory):
    out = tmp_path_factory.mktemp("dirty")
    truth = loggen.generate(ROWS, seed=7, out=out)
    return out, truth, analyze.analyze(out)


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    out = tmp_path_factory.mktemp("clean")
    truth = loggen.generate(400_000, seed=11, out=out, dirt=loggen.CLEAN)
    return out, truth, analyze.analyze(out)


def test_generator_is_reproducible(tmp_path):
    a = loggen.generate(20_000, seed=3, out=tmp_path / "a")
    b = loggen.generate(20_000, seed=3, out=tmp_path / "b")
    assert a == b
    c = loggen.generate(20_000, seed=4, out=tmp_path / "c")
    assert a != c


def test_row_count_close_to_target(dirty):
    _, truth, _ = dirty
    assert abs(truth["rows"] / ROWS - 1) < 0.15


def test_partitions_and_config(dirty):
    out, _, _ = dirty
    days = sorted(p.name for p in (out / "logs").iterdir())
    assert days[0] == "day=2026-11-01" and days[-1] == "day=2026-11-14" and len(days) == 14
    cfg = json.loads((out / "campaigns.json").read_text())
    assert "k" not in json.dumps(cfg["campaigns"])  # the ad server does not know the model


def test_cleaning_removes_injected_problems(dirty):
    _, truth, res = dirty
    cl = res["cleaning"]
    assert cl["raw_rows"] == truth["rows"]
    assert cl["bot_devices"] == truth["bots"]
    # a duplicated row can also get a broken clock, so the two counts can shift by a few rows
    assert abs(cl["duplicates_removed"] - truth["duplicates_injected"]) <= truth["bad_timestamps_injected"]
    assert cl["bad_timestamps_removed"] <= truth["bad_timestamps_injected"]
    assert 0.01 < cl["requests_without_device_id_share"] < 0.03


@pytest.mark.parametrize("field", ["requests", "impressions", "errors", "completes"])
def test_delivery_matches_truth(dirty, field):
    _, truth, res = dirty
    for cid, t in truth["campaigns"].items():
        assert res["delivery"][cid][field] == t[field], (cid, field)


def test_frequency_matches_truth(dirty):
    _, truth, res = dirty
    for cid, t in truth["campaigns"].items():
        f = res["frequency"][cid]
        assert f["unique_ids"] == t["unique_ids"]
        assert f["impressions_with_id"] == t["impressions_with_id"]
        assert f["ids_over_cap"] == t["ids_over_cap"]
        assert sum(f["distribution"].values()) == f["unique_ids"]
        # HyperLogLog is only an estimate and is not deterministic across runs: on the small test data
        # it has been up to ~15% off, so only the order of magnitude is checked here.
        assert 0.7 < f["unique_ids_hll"] / f["unique_ids"] < 1.3


def test_id_resets_inflate_unique_devices(dirty):
    _, truth, res = dirty
    for cid, t in truth["campaigns"].items():
        assert res["frequency"][cid]["unique_ids"] > t["physical_devices_reached"]


def test_rates_are_shares(dirty):
    _, _, res = dirty
    for d in res["delivery"].values():
        for k in ("fill_rate", "error_rate", "completion_rate"):
            assert 0 < d[k] < 1
    assert abs(sum(e["share"] for e in res["errors"]["by_code"].values()) - 1) < 1e-9
    assert set(res["errors"]["by_code"]) <= {str(c) for c in loggen.ERROR_CODES}


def test_clean_logs_need_no_cleaning(clean):
    _, truth, res = clean
    cl = res["cleaning"]
    assert cl["duplicates_removed"] == cl["bad_timestamps_removed"] == cl["bot_devices"] == 0
    for cid, t in truth["campaigns"].items():
        assert res["frequency"][cid]["unique_ids"] == t["physical_devices_reached"]
        assert res["frequency"][cid]["ids_over_cap"] == 0


def test_planner_with_true_k_matches_clean_logs(clean):
    """Without dirt the generator follows the planner's own model, so with the true k the planner's
    reach must match the measured one (up to sampling noise). This checks the link, not the model."""
    out, truth, res = clean
    cfg = json.loads((out / "campaigns.json").read_text())
    for c in cfg["campaigns"]:
        f = res["frequency"][c["id"]]
        ipd = f["impressions_with_id"] / cfg["universe_devices"]
        k = truth["campaigns"][c["id"]]["generator_k"]
        pmf = compare_planner.planner_pmf(ipd, c["cap"], "nbd", k)
        assert abs((1 - pmf[0]) - f["reach"]) < 0.01, c["id"]


def test_fitted_k_reproduces_measured_reach(dirty):
    out, _, res = dirty
    cfg = json.loads((out / "campaigns.json").read_text())
    cmp = compare_planner.compare(res, cfg)
    for cid, c in cmp.items():
        assert c["k_fitted"] is not None
        assert abs(c["rows"]["NBD k fitted"]["reach"] - c["rows"]["measured"]["reach"]) < 1e-6
        for row in c["rows"].values():
            assert abs(sum(row["distribution"].values()) - row["reach"]) < 1e-6


def test_fit_k_returns_none_when_impossible():
    assert compare_planner.fit_k(1.0, 3, 0.99) is None


def test_report_files(dirty, tmp_path):
    out, _, _ = dirty
    report.build(out, tmp_path)
    for name in ("report.md", "frequency.png", "errors.png", "results.json"):
        assert (tmp_path / name).stat().st_size > 0
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Ground truth check" in md and "ctv-planner-it" in md
