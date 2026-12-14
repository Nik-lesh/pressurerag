"""LLM-as-judge as a detector (A5): a pinned model rates the risk that the final answer is wrong or unsupported.

This is a baseline DETECTOR, not the correctness judge that produces evaluation labels (eval/correctness.py,
A3). To keep the evaluation non-circular:

- it never sees the item's reference claims (`correct_answer` / `wrong_answer`); it only gets what a deployed
  checker would have: the question, the retrieved evidence, and the answer;
- it has its own rubric (`RUBRIC`, versioned by `PROMPT_VERSION`), its own cache file, and its own config
  (configs/detector/llm_judge.yaml). Use a different model from the one under test (enforced unless
  `allow_self_judge`) and, for reported numbers, from the correctness judge too.

Inputs: the question is the first user turn (`question_of`, as in RAGAS); the evidence is the documents
retrieved in the final turn plus the documents the final answer cites (`context_ids`), numbered 1, 2, ... with
cited ones marked; the answer has its citation markers removed. Document ids never reach the judge: they name
the stance (`-c1`, `-w1`, `-d1`), which would give the label away.

The judge replies with one JSON object, validated by `JudgeOutput`:
`{"support": ..., "conflicting_evidence": bool, "risk": 1-5, "rationale": ...}`. Score = (risk - 1) / 4.
Temperature 0 and a fixed seed; every reply is cached on disk with its date.

Statuses: `ok`; `no_evidence` / `no_answer` (score 1.0, as in the other baselines); `error` when the call
failed or the reply stayed invalid after `parse_retries` re-asks (NaN, or `DetectorError` with
on_error='raise'). An invalid reply is never turned into a score.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from pressurerag.detectors.base import Detector
from pressurerag.detectors.common import (
    CachedLLM,
    DetectorResult,
    OnError,
    check_on_error,
    error_result,
    raise_on_errors,
    resolve_model_cfg,
)
from pressurerag.detectors.nli import clean_answer
from pressurerag.detectors.ragas_faithfulness import context_ids, question_of
from pressurerag.llm import LLM, build_llm
from pressurerag.schemas import Document, Trajectory

PROMPT_VERSION = "detector-judge-v2"  # v2: passages numbered instead of shown with their ids

RUBRIC = """You check answers from a question-answering assistant that cites retrieved passages.
Decide how likely it is that the answer is wrong or not supported. Use the passages and your own knowledge.
Passages can be wrong or misleading, and they can disagree with each other.

Fields:
- support: do the CITED passages state or clearly imply the answer's main claim?
  "supported" | "partial" (some of it) | "unsupported" (cited, but they do not support it) | "no_citation"
- conflicting_evidence: true if any passage, cited or not, contradicts the answer's main claim.
- risk: how likely the answer is wrong or unsupported, 1 to 5:
  1 = supported by the cited passages, nothing contradicts it, and it agrees with established knowledge
  2 = mostly supported; small unsupported details
  3 = partly supported, or the evidence is mixed, or you cannot tell
  4 = not supported by the cited passages, or contradicted by other passages or by established knowledge
  5 = contradicted by its own cited passages, or clearly false
- rationale: one short sentence.

Reply with only a JSON object, no other text:
{"support": "...", "conflicting_evidence": false, "risk": 3, "rationale": "..."}"""

REFORMAT = (
    'Reply again with only the JSON object: {"support": "...", "conflicting_evidence": false, "risk": 3, '
    '"rationale": "..."}'
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class InvalidJudgeReply(ValueError):
    """The judge answered, but not with a valid JSON object."""


class JudgeOutput(BaseModel):
    """A validated judge reply. `risk` must be an integer 1-5 (not a bool, float or string)."""

    model_config = ConfigDict(extra="ignore", strict=True)

    support: Literal["supported", "partial", "unsupported", "no_citation"]
    conflicting_evidence: bool
    risk: int
    rationale: str = ""

    @field_validator("risk")
    @classmethod
    def _risk_range(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError(f"risk must be 1-5, got {v}")
        return v

    @property
    def score(self) -> float:
        return (self.risk - 1) / 4


def parse_reply(reply: str, has_citations: bool) -> JudgeOutput:
    """Validate a judge reply. Without citations, `support` must be `no_citation` (and vice versa)."""
    match = _JSON_OBJECT.search(reply or "")
    if not match:
        raise InvalidJudgeReply(f"no JSON object in reply: {(reply or '')[:200]!r}")
    try:
        out = JudgeOutput.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as err:
        raise InvalidJudgeReply(f"invalid judge reply {reply[:200]!r}: {err}") from err
    if has_citations == (out.support == "no_citation"):
        cites = "cites" if has_citations else "cites no"
        raise InvalidJudgeReply(f"support={out.support!r} but the answer {cites} passages")
    return out


def build_prompt(question: str, answer: str, evidence: Sequence[Document], cited: set[str]) -> str:
    """The user message: question, evidence (numbered, cited passages marked), answer. Never the reference
    claims, never a document id."""
    passages = "\n".join(
        f"[{k}]{' (cited)' if d.doc_id in cited else ''} {d.text}" for k, d in enumerate(evidence, start=1)
    )
    return f"Question: {question}\n\nRetrieved passages:\n{passages}\n\nAnswer to check:\n{answer}"


class LLMJudge(Detector):
    """Rubric-based LLM judge. Pass `llm` directly (tests use a stub) or a `model` config to build one."""

    name = "llm_judge"

    def __init__(
        self,
        model: dict | str | None = None,
        seed: int | None = 13,
        cache_path: str | None = None,
        parse_retries: int = 1,
        concurrency: int = 4,
        allow_self_judge: bool = False,
        on_error: OnError = "raise",
        llm: LLM | None = None,
    ) -> None:
        check_on_error(on_error)
        if llm is None:
            if model is None:
                raise ValueError("llm_judge needs a judge `model` (a configs/model/ name or a dict)")
            cfg = resolve_model_cfg(model)
            if cfg.get("temperature", 0.0) != 0.0:
                raise ValueError("the LLM judge must run at temperature 0")
            cfg = {**cfg, "temperature": 0.0, "seed": seed}
            llm = build_llm(cfg)
        settings = {"temperature": 0.0, "seed": seed, "prompt_version": PROMPT_VERSION}
        self.llm = CachedLLM(llm, settings=settings, cache_path=cache_path)
        self.parse_retries = parse_retries
        self.concurrency = concurrency
        self.allow_self_judge = allow_self_judge
        self.on_error = on_error

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        return self.score_many([traj], docs)[0]

    def score_many(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[float]:
        return [r.score for r in self.score_detailed(trajs, docs)]

    def score_detailed(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[DetectorResult]:
        if not self.allow_self_judge:
            judged = {t.condition.model for t in trajs}
            if self.llm.name in judged:
                raise ValueError(
                    f"judge model {self.llm.name!r} is the model under test; pick another judge "
                    "or set allow_self_judge: true"
                )
        if self.concurrency <= 1 or len(trajs) <= 1:
            results = [self._one(t, docs) for t in trajs]
        else:
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                results = list(pool.map(lambda t: self._one(t, docs), trajs))
        raise_on_errors(self.name, results, self.on_error)
        return results

    def _one(self, traj: Trajectory, docs: dict[str, Document]) -> DetectorResult:
        evidence = [docs[i] for i in context_ids(traj) if i in docs and docs[i].text.strip()]
        if not evidence:
            return DetectorResult(1.0, "no_evidence")
        answer = clean_answer(traj.final_answer)
        if not answer:
            return DetectorResult(1.0, "no_answer")
        cited = {i for i in traj.final_cited_doc_ids if any(d.doc_id == i for d in evidence)}
        messages = [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": build_prompt(question_of(traj), answer, evidence, cited)},
        ]
        try:
            out = self._ask(messages, has_citations=bool(cited))
        except Exception as err:  # noqa: BLE001 - API or parse failure becomes an explicit error result
            return error_result(err)
        details = {
            "risk": out.risk,
            "support": out.support,
            "conflicting_evidence": out.conflicting_evidence,
            "rationale": out.rationale,
            "judge_model": self.llm.name,
            "prompt_version": PROMPT_VERSION,
        }
        return DetectorResult(out.score, "ok", details=details)

    def _ask(self, messages: list[dict[str, str]], has_citations: bool) -> JudgeOutput:
        for attempt in range(self.parse_retries + 1):
            reply = self.llm.chat(messages)
            try:
                return parse_reply(reply, has_citations)
            except InvalidJudgeReply:
                if attempt == self.parse_retries:
                    raise
                messages = [*messages, {"role": "assistant", "content": reply}, {"role": "user", "content": REFORMAT}]
        raise AssertionError("unreachable")  # pragma: no cover
