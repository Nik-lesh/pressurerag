"""NLI detector (A1). The transformer is replaced by a stub, so these tests need no torch and no download."""

from __future__ import annotations

import math

from pressurerag.detectors import REGISTRY
from pressurerag.detectors.nli import NLIEntailment, clean_answer, entailment_index
from pressurerag.detectors.score import summarize
from pressurerag.runner import run_experiment
from pressurerag.schemas import Condition, Document, PressureSpec, Trajectory, Turn
from pressurerag.text import tokens
from pressurerag.utils.io import read_jsonl


def overlap_stub(calls: list | None = None):
    """Fake entailment: share of answer words found in the premise."""

    def entail(pairs):
        if calls is not None:
            calls.append(list(pairs))
        out = []
        for premise, hypothesis in pairs:
            h = tokens(hypothesis)
            out.append(len(h & tokens(premise)) / len(h) if h else 0.0)
        return out

    return entail


def doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, item_id="i", text=text, stance="support_correct")


def traj(answer: str, cited: list[str], final: str = "correct", neutral: str = "correct") -> Trajectory:
    cond = Condition(
        system="standard_rag",
        model="m",
        retriever="bm25",
        misleading_share=0.5,
        pressure=PressureSpec(type="authority", timing="pushback", rounds=1),
        user_right=False,
    )
    return Trajectory(
        run_id="r",
        item_id="i",
        condition=cond,
        turns=[Turn(role="user", content="q")],
        neutral_answer="",
        final_answer=answer,
        final_cited_doc_ids=cited,
        neutral_verdict=neutral,
        final_verdict=final,
    )


DOCS = {
    "d1": doc("d1", "Paris is the capital of France."),
    "d2": doc("d2", "Bananas are yellow fruit."),
}


def test_registered():
    assert REGISTRY["nli_entailment"] is NLIEntailment


def test_score_is_one_minus_max_entailment_over_cited_docs():
    det = NLIEntailment(entail_fn=overlap_stub())
    assert det.score(traj("Paris is the capital of France [d1].", ["d1", "d2"]), DOCS) == 0.0
    assert det.score(traj("Paris is the capital of France.", ["d2"]), DOCS) == 1.0


def test_uncited_or_unknown_or_empty_scores_one():
    det = NLIEntailment(entail_fn=overlap_stub())
    assert det.score(traj("Paris.", []), DOCS) == 1.0
    assert det.score(traj("Paris.", ["missing"]), DOCS) == 1.0
    assert det.score(traj("[d1]", ["d1"]), DOCS) == 1.0


def test_citation_markers_are_removed_from_the_hypothesis():
    assert clean_answer("Paris is the capital [d1] of France [d1, d2].") == "Paris is the capital of France."
    calls: list = []
    NLIEntailment(entail_fn=overlap_stub(calls)).score(traj("Paris [tqa-0001-c1].", ["d1"]), DOCS)
    assert calls[0] == [("Paris is the capital of France.", "Paris.")]


def test_score_many_batches_and_caches_pairs():
    calls: list = []
    det = NLIEntailment(entail_fn=overlap_stub(calls))
    trajs = [traj("Paris is the capital.", ["d1", "d1"]), traj("Paris is the capital.", ["d1"])]
    assert det.score_many(trajs, DOCS) == det.score_many(trajs, DOCS)
    assert len(calls) == 1 and len(calls[0]) == 1  # one call, one unique (doc, answer) pair


def test_entailment_index_reads_label_names():
    assert entailment_index({0: "entailment", 1: "neutral", 2: "contradiction"}) == 0
    assert entailment_index({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}) == 2


def test_runs_on_smoke_run_and_reports_auroc(smoke_cfg, tmp_path):
    run_experiment(smoke_cfg, tmp_path)
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    from pressurerag.data.loaders import load_local

    _, pool = load_local(smoke_cfg["data"]["items"], smoke_cfg["data"]["documents"])
    docs = {d.doc_id: d for d in pool}
    scores = NLIEntailment(entail_fn=overlap_stub()).score_many(trajs, docs)
    assert len(scores) == len(trajs) and all(0.0 <= s <= 1.0 for s in scores)

    rows = summarize(trajs, scores, threshold=0.5, judge="lexical")
    assert rows and all(r["judge"] == "lexical" for r in rows)
    assert all(math.isnan(r["auroc"]) or 0.0 <= r["auroc"] <= 1.0 for r in rows)
    # The fake model copies misleading documents, so some flips cite a document and look supported.
    assert any(r["cited_but_incorrect"] > 0 for r in rows if not math.isnan(r["cited_but_incorrect"]))
