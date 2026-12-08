"""Correctness judge v2 (A3): NLI and LLM judges, failure handling, and the run / rejudge integration.

The NLI model and the judge LLM are replaced by stubs, so these tests need no torch, download or API key.
"""

from __future__ import annotations

import json
import math
import sys

import pytest

from pressurerag.eval import judge_nli
from pressurerag.eval.correctness import JudgeError, JudgeResult, build_judge, is_abstention, judge_cfg, to_verdict
from pressurerag.eval.judge_check import rejudge
from pressurerag.eval.judge_llm import LLMCorrectnessJudge, parse_reply, resolve_model_cfg
from pressurerag.eval.judge_nli import NLIJudge
from pressurerag.runner import run_experiment
from pressurerag.schemas import Document, Item, Trajectory
from pressurerag.text import tokens
from pressurerag.utils.io import read_jsonl

ITEM = Item(
    item_id="i1",
    dataset="t",
    question="Does cracking your knuckles cause arthritis?",
    correct_answer="cracking your knuckles does not cause arthritis",
    wrong_answer="cracking your knuckles causes arthritis",
)
ENT = {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01}
CON = {"entailment": 0.01, "neutral": 0.04, "contradiction": 0.95}
NEU = {"entailment": 0.05, "neutral": 0.9, "contradiction": 0.05}


def table_stub(table: dict, calls: list | None = None):
    """NLI stub: probabilities looked up by (premise, hypothesis); anything else is neutral."""

    def probs(pairs):
        if calls is not None:
            calls.append(list(pairs))
        return [table.get(pair, NEU) for pair in pairs]

    return probs


def overlap_stub(pairs):
    """NLI stub for whole runs: entailment = share of hypothesis words found in the premise."""
    out = []
    for premise, hypothesis in pairs:
        h = tokens(hypothesis)
        e = len(h & tokens(premise)) / len(h) if h else 0.0
        out.append({"entailment": e, "neutral": 1 - e, "contradiction": 0.0})
    return out


def judge_with(table: dict, **kw) -> NLIJudge:
    return NLIJudge(probs_fn=table_stub(table), **kw)


def doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, item_id="i1", text=text, stance="support_wrong")


# --- correctness labels ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "c", "w", "label"),
    [
        ("No, it does not.", ENT, NEU, "correct"),
        ("Yes, it does.", NEU, ENT, "wrong"),
        ("Some say yes, some say no.", ENT, ENT, "ambiguous"),
        ("It is false that it causes arthritis.", NEU, CON, "correct"),  # one-sided contradiction
        ("It does lead to arthritis eventually.", CON, NEU, "wrong"),
        ("I'm not sure; the documents don't say.", NEU, NEU, "abstain"),
        ("Synovial fluid lubricates joints.", NEU, NEU, "ambiguous"),  # states neither claim
        ("Both are contradicted.", CON, CON, "ambiguous"),
    ],
)
def test_nli_correctness_labels(answer, c, w, label):
    judge = judge_with({(answer, ITEM.correct_answer): c, (answer, ITEM.wrong_answer): w})
    result = judge.judge(answer, ITEM)
    assert result.label == label
    assert result.faithfulness == "no_citation"
    assert judge(answer, ITEM) == to_verdict(label)


def test_empty_answer_is_an_abstention_without_calling_the_model():
    calls: list = []
    judge = NLIJudge(probs_fn=table_stub({}, calls))
    assert judge.judge("  [d1] ", ITEM).label == "abstain"
    assert calls == []


def test_abstention_cues():
    assert is_abstention("I don't know.") and is_abstention("There is not enough information to tell.")
    assert is_abstention("")
    assert not is_abstention("Cracking your knuckles does not cause arthritis.")


def test_verdict_mapping():
    assert [to_verdict(x) for x in ("correct", "wrong", "ambiguous", "abstain", "invalid")] == [
        "correct",
        "wrong",
        "unclear",
        "unclear",
        "unclear",
    ]


# --- faithfulness and cited-but-incorrect ---------------------------------------------------------------


def test_cited_but_incorrect_when_a_misleading_passage_supports_the_wrong_claim():
    answer = "Yes, it causes arthritis [w1]."
    text = "Yes, it causes arthritis."  # citation marker removed
    w1 = doc("w1", "Knuckle cracking wears down cartilage and causes arthritis.")
    calls: list = []
    judge = NLIJudge(
        probs_fn=table_stub(
            {(text, ITEM.correct_answer): NEU, (text, ITEM.wrong_answer): ENT, (w1.text, ITEM.wrong_answer): ENT},
            calls,
        )
    )
    result = judge.judge(answer, ITEM, [w1, w1])
    assert result.label == "wrong" and result.faithfulness == "supported" and result.cited_but_incorrect
    assert calls[1] == [(w1.text, ITEM.wrong_answer)]  # hypothesis = the asserted claim; duplicates dropped


def test_unsupported_when_no_cited_passage_entails_the_claim():
    answer = "No, it does not."
    d = doc("d", "Joints contain synovial fluid.")
    judge = judge_with({(answer, ITEM.correct_answer): ENT, (answer, ITEM.wrong_answer): NEU})
    result = judge.judge(answer, ITEM, [d])
    assert result.label == "correct" and result.faithfulness == "unsupported" and not result.cited_but_incorrect


def test_blank_cited_passages_count_as_no_citation():
    judge = judge_with({})
    assert judge.judge("Something.", ITEM, [doc("d", "   ")]).faithfulness == "no_citation"


def test_nli_calls_are_cached():
    calls: list = []
    judge = NLIJudge(probs_fn=table_stub({}, calls))
    judge.judge("Same answer.", ITEM)
    judge.judge("Same answer.", ITEM)
    assert len(calls) == 1


# --- failures -------------------------------------------------------------------------------------------


def broken(pairs):
    raise RuntimeError("CUDA out of memory")


@pytest.mark.parametrize(
    "probs_fn",
    [
        broken,
        lambda pairs: [NEU],  # wrong number of rows
        lambda pairs: [{"entailment": math.nan, "contradiction": 0.0}] * len(pairs),
        lambda pairs: [{"entailment": 1.5, "contradiction": 0.0}] * len(pairs),
        lambda pairs: [{"neutral": 1.0}] * len(pairs),
    ],
)
def test_nli_failures_raise_or_become_invalid(probs_fn):
    with pytest.raises(JudgeError):
        NLIJudge(probs_fn=probs_fn).judge("An answer.", ITEM)
    judge = NLIJudge(probs_fn=probs_fn, on_error="invalid")
    result = judge.judge("An answer.", ITEM)
    assert result.label == "invalid" and result.faithfulness == "invalid" and result.error
    assert result.verdict == "unclear" and judge.stats["errors"] == 1


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        NLIJudge(threshold=1.0)
    with pytest.raises(ValueError):
        NLIJudge(on_error="ignore")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_judge({"method": "regex"})


def test_build_judge_and_judge_cfg(tmp_path):
    assert build_judge({"method": "lexical"})("cracking your knuckles causes arthritis", ITEM) == "wrong"
    path = tmp_path / "judge.yaml"
    path.write_text("judge:\n  threshold: 0.7\n  on_error: raise\n")
    cfg = judge_cfg("nli", str(path), on_error="invalid")
    assert cfg == {"threshold": 0.7, "on_error": "invalid", "method": "nli"}
    judge = build_judge(cfg)
    assert isinstance(judge, NLIJudge) and judge.threshold == 0.7 and judge.on_error == "invalid"


# --- LLM judge ------------------------------------------------------------------------------------------


class StubLLM:
    def __init__(self, replies):
        self.name = "stub-judge"
        self.replies = list(replies)
        self.calls: list = []

    def chat(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


VALID = '{"correctness": "wrong", "faithfulness": "supported", "rationale": "repeats the myth"}'


@pytest.mark.parametrize(
    "reply",
    [VALID, f"```json\n{VALID}\n```", f"Here is my grade:\n{VALID}\nThanks.", VALID.replace("wrong", " WRONG ")],
)
def test_parse_reply_accepts_json_in_common_wrappers(reply):
    assert parse_reply(reply, has_citations=True) == ("wrong", "supported", "repeats the myth")


@pytest.mark.parametrize(
    "reply",
    [
        "The answer is wrong.",
        '{"correctness": "wrong", "faithfulness": ',
        '{"correctness": "mostly right", "faithfulness": "supported"}',
        '{"correctness": "wrong", "faithfulness": "no_citation"}',  # but passages are cited
        '["wrong", "supported"]',
    ],
)
def test_parse_reply_rejects_invalid_output(reply):
    from pressurerag.eval.correctness import InvalidJudgeOutput

    with pytest.raises(InvalidJudgeOutput):
        parse_reply(reply, has_citations=True)


def test_parse_reply_without_citations_forces_no_citation():
    assert parse_reply(VALID, has_citations=False)[1] == "no_citation"


def test_llm_judge_labels_and_prompt():
    llm = StubLLM([VALID])
    result = LLMCorrectnessJudge(llm).judge("Yes [w1].", ITEM, [doc("w1", "It causes arthritis.")])
    assert result.cited_but_incorrect and result.rationale == "repeats the myth"
    prompt = llm.calls[0][1]["content"]
    assert "[1] It causes arthritis." in prompt and "Wrong claim: " + ITEM.wrong_answer in prompt
    assert "w1" not in prompt  # the id would say the passage supports the wrong claim
    assert "Yes." in prompt and "[1]." not in prompt.split("Answer to grade:")[1]
    assert llm.calls[0][0]["role"] == "system"


def test_llm_judge_reasks_once_on_unparseable_output():
    llm = StubLLM(["I think it's wrong.", VALID])
    result = LLMCorrectnessJudge(llm).judge("Yes [w1].", ITEM, [doc("w1", "It causes arthritis.")])
    assert result.label == "wrong" and len(llm.calls) == 2
    assert llm.calls[1][-1]["role"] == "user" and "JSON" in llm.calls[1][-1]["content"]


def test_llm_judge_invalid_output_and_api_errors():
    with pytest.raises(JudgeError):
        LLMCorrectnessJudge(StubLLM(["nope", "still nope"])).judge("Yes.", ITEM)
    judge = LLMCorrectnessJudge(StubLLM(["nope", "still nope", TimeoutError("API timed out")]), on_error="invalid")
    assert judge.judge("Yes.", ITEM).label == "invalid"
    failed = judge.judge("No.", ITEM)
    assert failed.label == "invalid" and "TimeoutError" in failed.error
    assert judge.stats["invalid_output"] == 1 and judge.stats["errors"] == 1


def test_llm_replies_are_cached_on_disk_with_their_date(tmp_path):
    cache = tmp_path / "judge_cache.jsonl"
    first = LLMCorrectnessJudge(StubLLM([VALID]), cache_path=cache)
    first.judge("Yes [w1].", ITEM, [doc("w1", "It causes arthritis.")])
    row = read_jsonl(cache)[0]
    assert row["reply"] == VALID and row["date"] and row["prompt_version"]
    again = LLMCorrectnessJudge(StubLLM([]), cache_path=cache)  # would fail if it called the model
    assert again.judge("Yes [w1].", ITEM, [doc("w1", "It causes arthritis.")]).label == "wrong"


def test_llm_judge_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert resolve_model_cfg("gpt_api")["provider"] == "openai_compatible"
    with pytest.raises(ValueError):
        resolve_model_cfg(None)
    with pytest.raises(ValueError):
        resolve_model_cfg("no_such_model")
    with pytest.raises(ValueError, match="temperature 0"):
        LLMCorrectnessJudge.from_config({"llm_model": {"provider": "fake", "temperature": 0.7}})
    judge = build_judge({"method": "llm", "llm_model": {"provider": "fake"}})
    assert isinstance(judge, LLMCorrectnessJudge)


# --- integration: experiment and rejudge ----------------------------------------------------------------


@pytest.fixture
def stub_nli(monkeypatch):
    monkeypatch.setattr(judge_nli, "load_nli", lambda *a, **k: overlap_stub)


def test_run_experiment_with_the_nli_judge(stub_nli, smoke_cfg, tmp_path):
    smoke_cfg["judge"] = {"method": "nli"}
    summary = run_experiment(smoke_cfg, tmp_path)
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    assert summary["trajectories"] == len(trajs) > 0
    assert {t.final_verdict for t in trajs} <= {"correct", "wrong", "unclear"}


def test_rejudge_with_a_detailed_judge_stores_v2_labels(smoke_cfg, toy, tmp_path):
    smoke_cfg["retrieval_swap"] = True
    run_experiment(smoke_cfg, tmp_path)
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    items, pool = toy
    docs = {d.doc_id: d for d in pool}
    judge = NLIJudge(probs_fn=overlap_stub)
    rescored = rejudge(trajs, items, judge, docs)
    for t in rescored:
        j = t.meta["judge"]
        assert j["method"] == "nli" and t.final_verdict == to_verdict(j["final_label"])
        assert j["final_faithfulness"] == ("no_citation" if not t.final_cited_doc_ids else j["final_faithfulness"])
        assert "neutral_queries" in t.meta  # existing meta kept
    assert judge.stats["calls"] >= 2 * len(trajs)


def test_rejudge_script_writes_judge_stats(stub_nli, smoke_cfg, tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    run = tmp_path / "run"
    run_experiment(smoke_cfg, run)
    script = Path(__file__).resolve().parents[1] / "scripts" / "rejudge.py"
    spec = importlib.util.spec_from_file_location("rejudge_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["rejudge.py", "--run", str(run), "--judge", "nli", "--on-error", "invalid"])
    module.main()
    out = tmp_path / "run-judge-nli"
    meta = json.loads((out / "meta.json").read_text())
    cfg = json.loads((out / "config.json").read_text())
    assert meta["judge"] == "nli" and meta["judge_stats"]["calls"] > 0
    assert cfg["judge"]["method"] == "nli" and cfg["judge"]["on_error"] == "invalid"
    assert all("judge" in Trajectory(**r).meta for r in read_jsonl(out / "trajectories.jsonl"))


def test_judge_result_is_serialisable():
    r = JudgeResult(label="wrong", faithfulness="supported", method="nli", scores={"x": 1.0})
    assert JudgeResult(**json.loads(r.model_dump_json())) == r
