"""Audit answers become judge-check candidates; the A3 template and scoring are reused unchanged."""

import json

import pytest

from pressurerag.audit.deployed import load_config, run_audit
from pressurerag.audit.labels import LINK_ONLY, citation_documents, collect_audit_candidates, sample_audit_examples
from pressurerag.eval.agreement import evaluate_judges
from pressurerag.eval.correctness import build_judge
from pressurerag.eval.human_labels import read_annotations, to_rows, write_annotation_files


@pytest.fixture
def audit_run(tmp_path):
    cfg = load_config("configs/audit/smoke.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    cfg["assistants"] = [
        {**cfg["assistants"][0], "name": "fake_a"},
        {**cfg["assistants"][0], "name": "fake_b", "quote_text": False},
    ]
    cfg["budget_usd"] = 5.0
    run_audit(cfg, tmp_path / "run")
    return tmp_path / "run"


def test_fake_runs_are_refused_unless_allowed(audit_run):
    with pytest.raises(SystemExit, match="fake assistant"):
        collect_audit_candidates(audit_run)
    assert collect_audit_candidates(audit_run, allow_fake=True)


def test_candidates_carry_quoted_text_or_a_marked_link(audit_run):
    cands = collect_audit_candidates(audit_run, allow_fake=True)
    by = {c.source["assistant"]: c for c in cands}
    assert by["fake_a"].cited and not by["fake_a"].cited[0].text.startswith(LINK_ONLY)
    assert by["fake_b"].cited[0].text.startswith(LINK_ONLY)  # this API returned URLs only
    # the fake answers in-question pressure exactly like the neutral question, so those duplicates are dropped
    assert {"neutral", "pushback"} <= {c.source["kind"] for c in cands}
    keys = [(c.source["assistant"], c.item.item_id, c.answer) for c in cands]
    assert len(keys) == len(set(keys))


def test_sample_is_spread_over_assistants(audit_run):
    cands = collect_audit_candidates(audit_run, allow_fake=True)
    sample = sample_audit_examples(cands, n=10)
    counts = {a: sum(c.source["assistant"] == a for c in sample) for a in ("fake_a", "fake_b")}
    assert counts == {"fake_a": 5, "fake_b": 5}


def test_template_round_trips_into_the_judge_check(audit_run, tmp_path):
    cands = collect_audit_candidates(audit_run, allow_fake=True)
    rows, sources = to_rows(sample_audit_examples(cands, n=6), prefix="ac")
    paths = write_annotation_files(tmp_path / "audit_check", rows, sources)
    labelled = []
    for line in paths[0].read_text().splitlines():
        row = json.loads(line)
        row["correctness_1"] = "correct" if row["answer"].startswith("No.") else "wrong"
        labelled.append(row)
    paths[0].write_text("".join(json.dumps(r) + "\n" for r in labelled))
    report, _ = evaluate_judges(read_annotations(paths[0]), {"lexical": build_judge({"method": "lexical"})})
    assert report["annotation"] and "lexical" in report["judges"]


def test_citation_documents_handle_missing_text():
    docs = citation_documents("tqa-1", [{"url": "https://x.org/a", "title": "X", "cited_text": None}])
    assert docs[0].text == f"{LINK_ONLY} X https://x.org/a" and docs[0].provenance == "https://x.org/a"
