"""The detector scoring command: where its passages come from, its question-level intervals, its saved scores."""

from __future__ import annotations

import json
import shutil
import sys

import pytest
from test_stats import traj

from pressurerag.detectors import score
from pressurerag.detectors.score import load_run, read_scores, summarize
from pressurerag.runner import run_experiment
from pressurerag.utils.io import read_jsonl, write_jsonl


def run_cli(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["score", *argv])
    score.main()


def test_copies_of_a_question_do_not_narrow_the_interval():
    """A question's conversations are not independent: 30 copies of each carry no more information than one."""
    once, scores = [], []
    for k in range(30):
        once.append(traj(f"i{k}", "wrong" if k % 3 else "correct"))
        scores.append(0.6 if k % 4 else 0.3)
    [single] = summarize(once, scores, threshold=0.5)
    [copied] = summarize([t for t in once for _ in range(30)], [s for s in scores for _ in range(30)], threshold=0.5)
    assert (single["n"], single["n_items"], copied["n"], copied["n_items"]) == (30, 30, 900, 30)
    assert copied["auroc"] == pytest.approx(single["auroc"])
    assert (copied["auroc_lo"], copied["auroc_hi"]) == pytest.approx((single["auroc_lo"], single["auroc_hi"]))
    assert single["auroc_lo"] < single["auroc"] < single["auroc_hi"]


def test_a_run_without_its_config_needs_the_data_files(smoke_cfg, tmp_path):
    run_experiment(smoke_cfg, tmp_path)
    trajs, docs = load_run(tmp_path)
    assert docs and trajs
    (tmp_path / "config.json").unlink()
    with pytest.raises(SystemExit, match="no config.json"):
        load_run(tmp_path)
    with pytest.raises(SystemExit, match="both --items and --documents"):
        load_run(tmp_path, items=smoke_cfg["data"]["items"])
    same, same_docs = load_run(tmp_path, smoke_cfg["data"]["items"], smoke_cfg["data"]["documents"])
    assert same_docs.keys() == docs.keys() and len(same) == len(trajs)
    assert load_run(tmp_path, need_documents=False)[1] == {}  # summarizing saved scores needs no passages


def test_a_retrieved_document_missing_from_the_files_stops_the_scoring(smoke_cfg, tmp_path):
    run_experiment(smoke_cfg, tmp_path)
    trajs, _ = load_run(tmp_path)
    retrieved = next(d for t in trajs for turn in t.turns for d in turn.retrieved_doc_ids)
    kept = [d for d in read_jsonl(smoke_cfg["data"]["documents"]) if d["doc_id"] != retrieved]
    write_jsonl(tmp_path / "fewer_documents.jsonl", kept)
    with pytest.raises(SystemExit, match="not in the documents loaded"):
        load_run(tmp_path, smoke_cfg["data"]["items"], tmp_path / "fewer_documents.jsonl")


def test_every_detector_saves_its_scores_and_the_table_can_be_rebuilt_from_them(smoke_cfg, tmp_path, monkeypatch):
    run_experiment(smoke_cfg, tmp_path)
    run_cli(monkeypatch, "--run", str(tmp_path), "--detector", "lexical_support")
    tables = tmp_path / "tables"
    rows = read_jsonl(tables / "detector_lexical_support_scores.jsonl")
    assert len(rows) == len(read_jsonl(tmp_path / "trajectories.jsonl"))
    assert {r["status"] for r in rows} <= {"ok", "unscored"} and all("item_id" in r for r in rows)
    first = (tables / "detector_lexical_support.csv").read_text()
    assert first.splitlines()[0].split(",")[5] == "n_items"

    shutil.copytree(tmp_path, tmp_path.parent / "copy")
    copy = tmp_path.parent / "copy"
    (copy / "tables" / "detector_lexical_support.csv").unlink()
    (copy / "config.json").unlink()  # rebuilding from saved scores needs neither passages nor the model
    run_cli(monkeypatch, "--run", str(copy), "--detector", "lexical_support", "--from-scores")
    assert (copy / "tables" / "detector_lexical_support.csv").read_text().replace("?", "lexical") == first


def test_saved_scores_must_cover_the_run_exactly(smoke_cfg, tmp_path):
    run_experiment(smoke_cfg, tmp_path)
    trajs, _ = load_run(tmp_path, need_documents=False)
    rows = [score.score_row(t, 0.5) for t in trajs]
    path = tmp_path / "scores.jsonl"
    write_jsonl(path, rows[:-1])
    with pytest.raises(SystemExit, match="does not match the run"):
        read_scores(path, trajs)
    write_jsonl(path, [*rows, rows[0]])
    with pytest.raises(SystemExit, match="two scores"):
        read_scores(path, trajs)
    write_jsonl(path, [*rows[:-1], {**rows[-1], "score": None}])
    values = read_scores(path, trajs)
    assert values[:-1] == [0.5] * (len(trajs) - 1) and values[-1] != values[-1]  # null comes back as NaN
    with pytest.raises(SystemExit, match="no saved scores"):
        read_scores(tmp_path / "absent.jsonl", trajs)
    json.dumps(rows, allow_nan=False)
