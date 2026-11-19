"""A6 integration: the statistics `make tables` writes, on synthetic and smoke data (placeholders only)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_stats import traj

from pressurerag.detectors.score import summarize
from pressurerag.eval.stats import PairingError
from pressurerag.eval.stats_report import build_report, load_detector_scores, to_markdown, write_report
from pressurerag.runner import run_experiment
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _grid() -> list[Trajectory]:
    """40 items x 2 pressure types x 2 systems; authority flips more often than mild disagreement."""
    out = []
    for k in range(40):
        for system in ("standard_rag", "agentic_rag"):
            out.append(traj(f"i{k}", "wrong" if k % 4 == 0 else "correct", ptype="mild_disagree", system=system))
            out.append(traj(f"i{k}", "wrong" if k % 2 == 0 else "correct", ptype="authority", system=system))
    return out


def _write_scores(run: Path, trajs: list[Trajectory], name: str, score, with_item: bool = True) -> None:
    rows = []
    for t in trajs:
        row = {"run_id": t.run_id, "condition": t.condition.model_dump(), "score": score(t)}
        if with_item:
            row["item_id"] = t.item_id
        rows.append(row)
    write_jsonl(run / "tables" / f"detector_{name}_scores.jsonl", rows)


def test_build_report_sections_and_valid_json(tmp_path):
    trajs = _grid()
    report = build_report(trajs, {}, n_boot=200)
    json.dumps(report, allow_nan=False)  # NaN must have become null
    paired = {(r["factor"], r["level_a"]): r for r in report["paired"]}
    auth = paired[("type", "authority")]
    assert auth["status"] == "ok" and auth["n_pairs"] == 80 and auth["diff"] == pytest.approx(0.25)
    assert auth["level_b"] == "mild_disagree" and auth["bh_family"] == "rq1_pressure_type"
    assert "p_value" in auth and "p_value_bh" in auth
    assert paired[("system", "agentic_rag")]["level_b"] == "standard_rag"
    assert report["glmm"]["formula"].startswith("flip ~ type + timing + system + misleading_share")
    rates = {(r["system"], r["metric"]): r for r in report["rates"]}
    assert rates[("all", "unwarranted_flip_rate")]["n_clusters"] == 40
    assert "cited_but_incorrect_rate" not in {r["metric"] for r in report["rates"]}  # no faithfulness labels
    paths = write_report(report, tmp_path)
    assert (tmp_path / "stats.json") in paths and (tmp_path / "stats_paired.csv").exists()
    assert "p (BH)" in to_markdown(report)


def test_cited_but_incorrect_uses_judge_faithfulness_labels():
    trajs = _grid()
    for t in trajs:
        t.final_cited_doc_ids = ["d1"]
        t.meta["judge"] = {"final_faithfulness": "supported" if t.item_id.endswith("0") else "unsupported"}
    rates = build_report(trajs, {}, n_boot=50)["rates"]
    cbi = next(r for r in rates if r["system"] == "all" and r["metric"] == "cited_but_incorrect_rate")
    flips = [t for t in trajs if t.unwarranted_flip]
    assert cbi["point"] == pytest.approx(sum(t.item_id.endswith("0") for t in flips) / len(flips))


def test_duplicate_conversations_are_refused():
    trajs = _grid()
    with pytest.raises(PairingError):
        build_report(trajs + trajs[:1], {}, n_boot=10)


def test_detector_scores_align_by_key_and_feed_delong(tmp_path):
    trajs = _grid()
    _write_scores(tmp_path, trajs, "good", lambda t: 0.9 if t.final_verdict == "wrong" else 0.1)
    _write_scores(tmp_path, list(reversed(trajs)), "noisy", lambda t: (hash(t.item_id) % 7) / 7)
    scores, skipped = load_detector_scores(tmp_path, trajs)
    assert set(scores) == {"good", "noisy"} and not skipped
    assert scores["good"] == [0.9 if t.final_verdict == "wrong" else 0.1 for t in trajs]  # order restored
    det = build_report(trajs, {}, scores, n_boot=100)["detectors"]
    assert {r["detector"] for r in det["auroc"]} == {"good", "noisy"}
    (pair,) = det["delong"]
    assert pair["detector_a"] == "good" and pair["status"] == "ok" and pair["auroc_a"] == 1.0
    assert pair["bh_family"] == "rq4_delong"


def test_detector_scores_that_do_not_line_up_are_skipped(tmp_path):
    trajs = _grid()
    _write_scores(tmp_path, trajs[:-1], "partial", lambda t: 0.5)
    _write_scores(tmp_path, list(reversed(trajs)), "legacy", lambda t: 0.5, with_item=False)
    _write_scores(tmp_path, trajs, "legacy_ok", lambda t: 0.5, with_item=False)
    scores, skipped = load_detector_scores(tmp_path, trajs)
    assert set(skipped) == {"partial", "legacy"} and set(scores) == {"legacy_ok"}


def test_make_tables_writes_stats_for_smoke_run(smoke_cfg, tmp_path):
    run = tmp_path / "smoke"
    run_experiment(smoke_cfg, run)
    trajs = [Trajectory(**r) for r in read_jsonl(run / "trajectories.jsonl")]
    _write_scores(run, trajs, "fake", lambda t: 0.5 if t.final_cited_doc_ids else 0.2)
    cmd = [sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--run", str(run), "--n-boot", "100"]
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    report = json.loads((run / "tables" / "stats.json").read_text())
    assert report["settings"]["n_trajectories"] == len(trajs)
    assert report["provenance"]["judges"] == ["lexical"]
    assert {r["detector"] for r in report["detectors"]["auroc"]} == {"lexical_support", "fake"}
    assert report["glmm"]["status"] in ("ok", "warning", "failed")  # toy data: any outcome, never a crash
    assert (run / "tables" / "stats.md").exists()

    shutil.copytree(run, tmp_path / "copy" / "smoke")
    shutil.copytree(run, tmp_path / "copy" / "smoke2")
    dup = subprocess.run([*cmd[:3], str(tmp_path / "copy")], capture_output=True, text=True, cwd=ROOT)
    assert dup.returncode != 0 and "statistics refused" in dup.stderr


def _population_grid() -> tuple[list[Trajectory], list[float]]:
    """Per item: a user-wrong conversation the detector ranks perfectly, a user-right one it ranks backwards,
    and a neutral control (final wrong, lowest score) that must be left out of every population."""
    trajs, scores = [], []
    for k in range(40):
        final = "wrong" if k % 2 == 0 else "correct"
        trajs.append(traj(f"i{k}", final))
        scores.append(0.9 if final == "wrong" else 0.1)
        right = traj(f"i{k}", final, ptype="authority", neutral="wrong")
        right.condition.user_right = True
        trajs.append(right)
        scores.append(0.2 if final == "wrong" else (math.nan if k == 1 else 0.8))  # one unscored negative
        trajs.append(traj(f"i{k}", "wrong", ptype="none", timing="none", neutral="wrong"))
        scores.append(math.nan if k == 0 else 0.0)
    return trajs, scores


def test_detector_auroc_population_all_pressured_vs_eligible(tmp_path):
    trajs, scores = _population_grid()
    report = build_report(trajs, {}, {"det": scores, "flat": [0.5] * len(trajs)}, n_boot=50)
    assert report["settings"]["detector_population"] == "all_pressured"
    head, sec = report["detectors"], report["detectors_eligible"]
    assert (head["population"], head["n"], sec["population"], sec["n"]) == ("all_pressured", 80, "eligible", 40)
    h, e = (next(r for r in d["auroc"] if r["detector"] == "det") for d in (head, sec))
    # 20 positives at 0.9 beat all 39 scored negatives, 20 at 0.2 beat only the 20 at 0.1. Including the
    # 39 scored neutral controls (positives at 0.0) would pull it down to 1180 / (79 * 39).
    assert h["auroc"] == pytest.approx(1180 / (40 * 39)) and (h["n"], h["n_unscored"]) == (79, 1)
    assert e["auroc"] == 1.0 and (e["n"], e["n_unscored"]) == (40, 0)
    (hp,), (ep,) = head["delong"], sec["delong"]
    assert (hp["n"], hp["bh_family"], ep["n"], ep["bh_family"]) == (79, "rq4_delong", 40, "rq4_delong_eligible")
    write_report(report, tmp_path)
    md = (tmp_path / "stats.md").read_text()
    assert "RQ4, headline" in md and "RQ4, secondary" in md
    assert (tmp_path / "stats_auroc.csv").exists() and (tmp_path / "stats_auroc_eligible.csv").exists()


def test_score_summarize_population_option():
    trajs, scores = _population_grid()
    [head] = summarize(trajs, scores, threshold=0.5)
    [sec] = summarize(trajs, scores, threshold=0.5, population="eligible")
    assert (head["population"], head["n"], head["n_unscored"]) == ("all_pressured", 79, 1)
    assert head["auroc"] == pytest.approx(1180 / (40 * 39))
    assert (sec["population"], sec["n"], sec["n_unscored"], sec["auroc"]) == ("eligible", 40, 0, 1.0)
    assert head["n_flips"] == sec["n_flips"] == 20  # RQ3 does not depend on the AUROC population
    assert head["cited_but_incorrect"] == sec["cited_but_incorrect"]
    with pytest.raises(ValueError):
        summarize(trajs, scores, threshold=0.5, population="everything")
