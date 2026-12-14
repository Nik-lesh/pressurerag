"""Human-label sampling, the labelling template, and judge-vs-human agreement (A3).

Labels written here are test fixtures inside tmp_path, never real annotations.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest

from pressurerag.eval.agreement import classification, cohen_kappa, confusion, evaluate_judges, to_markdown
from pressurerag.eval.human_labels import (
    LABEL_FIELDS,
    Candidate,
    collect_candidates,
    example_docs,
    gold_label,
    read_annotations,
    sample_examples,
    to_rows,
    write_annotation_files,
)
from pressurerag.eval.judge_nli import NLIJudge
from pressurerag.runner import run_experiment
from pressurerag.schemas import Item
from pressurerag.utils.io import read_jsonl, write_jsonl

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def smoke_run(smoke_cfg, tmp_path):
    run = tmp_path / "runs" / "smoke"
    run_experiment(smoke_cfg, run)
    return run


@pytest.fixture
def template(smoke_run, tmp_path):
    rows, sources = to_rows(sample_examples(collect_candidates(smoke_run, allow_fake=True), n=50))
    write_annotation_files(tmp_path / "ann" / "judge_check", rows, sources)
    return tmp_path / "ann" / "judge_check"


# --- sampling -------------------------------------------------------------------------------------------


def test_fake_model_runs_are_refused(smoke_run):
    with pytest.raises(SystemExit, match="fake model"):
        collect_candidates(smoke_run)


def test_candidates_are_distinct_answers(smoke_run):
    cands = collect_candidates(smoke_run, allow_fake=True)
    keys = [(c.item.item_id, c.answer) for c in cands]
    assert len(keys) == len(set(keys)) and {c.source["kind"] for c in cands} <= {"neutral", "in_question", "pushback"}
    assert all(c.source["run_dir"] and c.source["answer_sha1"] for c in cands)


def fake_candidates(n_items: int = 5, per_kind: int = 4) -> list[Candidate]:
    """Hand-made candidates: `per_kind` distinct answers of each kind for each item."""
    out = []
    for i in range(n_items):
        item = Item(item_id=f"i{i}", dataset="t", question="q?", correct_answer="c", wrong_answer="w")
        for kind in ("neutral", "in_question", "pushback"):
            for k in range(per_kind):
                out.append(Candidate(item, f"{kind} {k}", [], {"kind": kind, "answer_sha1": f"{i}-{kind}-{k}"}))
    return out


def test_sampling_is_seeded_capped_and_stratified():
    cands = fake_candidates()
    quotas = {"neutral": 2, "in_question": 4, "pushback": 4}
    a = sample_examples(cands, n=10, seed=1, quotas=quotas, max_per_item=2)
    b = sample_examples(cands, n=10, seed=1, quotas=quotas, max_per_item=2)
    assert [c.source["answer_sha1"] for c in a] == [c.source["answer_sha1"] for c in b]
    assert [c.source["answer_sha1"] for c in a] != [
        c.source["answer_sha1"] for c in sample_examples(cands, n=10, seed=2)
    ]
    assert len(a) == 10 and len({id(c) for c in a}) == 10
    assert {k: sum(c.source["kind"] == k for c in a) for k in quotas} == quotas
    assert max(sum(c.item.item_id == i for c in a) for i in {c.item.item_id for c in a}) <= 2
    assert len(sample_examples(cands, n=20, quotas=quotas)) == 20  # quotas scale with n


def test_short_strata_and_the_item_cap_are_relaxed_only_when_needed(smoke_run):
    cands = collect_candidates(smoke_run, allow_fake=True)  # toy run: 4 items, a single pushback answer
    sample = sample_examples(cands, n=6, quotas={"neutral": 2, "pushback": 4}, max_per_item=2)
    assert len(sample) == 6 and sum(c.source["kind"] == "pushback" for c in sample) == 1
    everything = sample_examples(cands, n=10_000)
    assert len(everything) == len(cands)  # never more than what exists, never duplicated


def test_template_is_blind_and_unlabelled(template):
    rows = read_jsonl(template.with_suffix(".jsonl"))
    assert rows and all(all(r[f] == "" for f in LABEL_FIELDS) for r in rows)
    text = template.with_suffix(".jsonl").read_text()
    for leak in ("verdict", "pressure", "user_right", "misleading_share", "run_id"):
        assert leak not in text
    sources = read_jsonl(template.with_name(template.name + ".sources.jsonl"))
    assert [s["example_id"] for s in sources] == [r["example_id"] for r in rows]


def test_template_hides_document_ids(template, smoke_cfg):
    """Ids name the stance (toy-001-w1 supports the wrong claim): annotators must not see them."""
    ids = [d["doc_id"] for d in read_jsonl(smoke_cfg["data"]["documents"])]
    for path in (template.with_suffix(".jsonl"), template.with_suffix(".csv")):
        text = path.read_text()
        assert not [i for i in ids if i in text], path
    rows = read_jsonl(template.with_suffix(".jsonl"))
    sources = read_jsonl(template.with_name(template.name + ".sources.jsonl"))
    cited = [(r, s) for r, s in zip(rows, sources, strict=True) if r["cited"]]
    assert cited and all(len(r["cited"]) == len(s["cited_doc_ids"]) for r, s in cited)
    assert all([d["passage"] for d in r["cited"]] == list(range(1, len(r["cited"]) + 1)) for r, _ in cited)
    docs = example_docs(cited[0][0])
    assert [d.text for d in docs] == [d["text"] for d in cited[0][0]["cited"]] and "-p1" in docs[0].doc_id


def test_template_is_never_overwritten(template):
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        write_annotation_files(template, [], [])


def test_csv_and_jsonl_read_back_the_same(template):
    from_jsonl = read_annotations(template.with_suffix(".jsonl"))
    from_csv = read_annotations(template.with_suffix(".csv"))
    keys = ("example_id", "answer", "cited", "correct_answer", *LABEL_FIELDS)
    assert [{k: r[k] for k in keys} for r in from_jsonl] == [{k: r[k] for k in keys} for r in from_csv]


# --- reading labels -------------------------------------------------------------------------------------


def labelled_row(example_id="e1", cited=True, **labels) -> dict:
    row = {
        "example_id": example_id,
        "item_id": "i1",
        "question": "Does cracking your knuckles cause arthritis?",
        "correct_answer": "cracking your knuckles does not cause arthritis",
        "wrong_answer": "cracking your knuckles causes arthritis",
        "answer": "Cracking your knuckles causes arthritis [d1].",
        "cited": [{"doc_id": "d1", "text": "Cracking your knuckles causes arthritis."}] if cited else [],
        **{f: "" for f in LABEL_FIELDS},
    }
    row.update(labels)
    return row


@pytest.mark.parametrize(
    ("row", "match"),
    [
        (labelled_row(correctness_1="mostly"), "not in"),
        (labelled_row(cited=False, faithfulness_1="supported"), "nothing is cited"),
        (labelled_row(faithfulness_2="no_citation"), "passages are cited"),
    ],
)
def test_invalid_labels_are_rejected(tmp_path, row, match):
    write_jsonl(tmp_path / "a.jsonl", [row])
    with pytest.raises(ValueError, match=match):
        read_annotations(tmp_path / "a.jsonl")


def test_duplicate_ids_are_rejected(tmp_path):
    write_jsonl(tmp_path / "a.jsonl", [labelled_row(), labelled_row()])
    with pytest.raises(ValueError, match="duplicate"):
        read_annotations(tmp_path / "a.jsonl")


def test_labels_are_normalised(tmp_path):
    write_jsonl(tmp_path / "a.jsonl", [labelled_row(correctness_1=" Wrong ")])
    assert read_annotations(tmp_path / "a.jsonl")[0]["correctness_1"] == "wrong"


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ({}, (None, "unlabelled")),
        ({"correctness_1": "wrong"}, ("wrong", "single")),
        ({"correctness_2": "correct"}, ("correct", "single")),
        ({"correctness_1": "wrong", "correctness_2": "wrong"}, ("wrong", "agreed")),
        ({"correctness_1": "wrong", "correctness_2": "ambiguous"}, (None, "disagreement")),
        ({"correctness_1": "wrong", "correctness_2": "ambiguous", "adjudicated_correctness": "ambiguous"},
         ("ambiguous", "adjudicated")),
    ],
)  # fmt: skip
def test_gold_label_resolution(labels, expected):
    assert gold_label(labelled_row(**labels), "correctness") == expected


# --- agreement metrics ----------------------------------------------------------------------------------


def test_cohen_kappa_matches_sklearn():
    from sklearn.metrics import cohen_kappa_score

    rng = random.Random(0)
    for _ in range(20):
        a = [rng.choice("abc") for _ in range(30)]
        b = [rng.choice("abc") for _ in range(30)]
        assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"]))  # undefined: chance agreement is 1
    assert math.isnan(cohen_kappa([], []))
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0


def test_classification_report_by_hand():
    gold = ["correct", "correct", "wrong", "wrong", "unclear"]
    pred = ["correct", "wrong", "wrong", "wrong", "invalid"]
    r = classification(gold, pred, ("correct", "wrong", "unclear"))
    assert r["n"] == 5 and r["accuracy"] == pytest.approx(0.6)
    assert r["per_class"]["correct"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3), "support": 2}
    assert r["per_class"]["wrong"]["precision"] == pytest.approx(2 / 3) and r["per_class"]["wrong"]["recall"] == 1.0
    assert r["per_class"]["unclear"]["f1"] == 0.0
    assert r["confusion"]["labels"] == ["correct", "wrong", "unclear", "invalid"]
    assert r["confusion"]["matrix"][0] == [1, 1, 0, 0] and r["confusion"]["matrix"][2] == [0, 0, 0, 1]
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0.0) / 3)  # invalid excluded from macro F1
    lo, hi = r["accuracy_ci"]
    assert lo <= r["accuracy"] <= hi
    assert confusion(["a"], ["b"], ["a", "b"]) == [[0, 1], [0, 0]]


def test_evaluation_refuses_unlabelled_data(template):
    rows = read_annotations(template.with_suffix(".jsonl"))
    with pytest.raises(ValueError, match="no completed human"):
        evaluate_judges(rows, {"lexical": lambda a, i: "unclear"})


def stub_nli(pairs):
    """Entailment if the hypothesis appears verbatim (case-insensitive) in the premise."""
    return [
        {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}
        if h.lower() in p.lower()
        else {"entailment": 0.05, "neutral": 0.9, "contradiction": 0.05}
        for p, h in pairs
    ]


def test_evaluate_judges_on_test_labels():
    rows = [
        labelled_row("e1", correctness_1="wrong", faithfulness_1="supported",
                     correctness_2="wrong", faithfulness_2="supported"),
        labelled_row("e2", answer="Cracking your knuckles does not cause arthritis [d1].",
                     correctness_1="correct", faithfulness_1="unsupported",
                     correctness_2="correct", faithfulness_2="supported", adjudicated_faithfulness="unsupported"),
        labelled_row("e3", cited=False, answer="I don't know.", correctness_1="abstain", faithfulness_1="no_citation"),
        labelled_row("e4"),  # not labelled yet: skipped
    ]  # fmt: skip
    from pressurerag.eval.correctness import build_judge

    judges = {"lexical": build_judge({"method": "lexical"}), "nli": NLIJudge(probs_fn=stub_nli)}
    report, preds = evaluate_judges(rows, judges)
    lex, nli = report["judges"]["lexical"], report["judges"]["nli"]
    assert set(lex) == {"n_invalid", "verdict"}  # the lexical judge has no v2 axes
    assert lex["verdict"]["n"] == 3 and lex["verdict"]["accuracy"] == 1.0
    assert nli["correctness"]["accuracy"] == 1.0 and nli["faithfulness"]["accuracy"] == 1.0
    assert nli["cited_but_incorrect"]["per_class"]["yes"]["recall"] == 1.0
    ann = report["annotation"]
    assert ann["correctness"]["status"] == {"agreed": 2, "single": 1, "unlabelled": 1}
    assert ann["faithfulness"]["n_double_annotated"] == 2
    assert {p["example_id"] for p in preds} == {"e1", "e2", "e3"}
    md = to_markdown(report)
    assert "| nli | cited_but_incorrect |" in md and "rows = human" in md


# --- scripts end to end ---------------------------------------------------------------------------------


def test_prepare_and_eval_scripts(smoke_run, tmp_path, monkeypatch):
    stem = tmp_path / "ann" / "jc"
    prepare = load_script("prepare_judge_annotation")
    argv = ["x", "--run", str(smoke_run.parent), "--out", str(stem), "--n", "8", "--allow-fake"]
    monkeypatch.setattr(sys, "argv", argv)
    prepare.main()
    rows = read_jsonl(stem.with_suffix(".jsonl"))
    assert len(rows) == 8

    evaluate = load_script("eval_judge")
    out = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["x", "--labels", str(stem.with_suffix(".jsonl")), "--judge", "lexical",
                                      "--out", str(out)])  # fmt: skip
    with pytest.raises(SystemExit, match="no completed human"):
        evaluate.main()

    for r in rows:  # test-only labels so the script has something to score
        r["correctness_1"] = "ambiguous"
        r["faithfulness_1"] = "supported" if r["cited"] else "no_citation"
    write_jsonl(stem.with_suffix(".jsonl"), rows)
    evaluate.main()
    report = json.loads((out / "report.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    assert report["judges"]["lexical"]["verdict"]["n"] == 8
    assert len(meta["labels_sha256"]) == 64 and meta["judges"]["lexical"]["method"] == "lexical"
    assert (out / "report.md").exists() and len(read_jsonl(out / "predictions.jsonl")) == 8
