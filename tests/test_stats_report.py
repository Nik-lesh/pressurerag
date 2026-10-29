"""A6 integration: the statistics `make tables` writes, on synthetic and smoke data (placeholders only)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_stats import traj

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
