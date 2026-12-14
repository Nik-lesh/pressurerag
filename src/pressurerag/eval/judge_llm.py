"""LLM correctness judge (judge v2, `judge.method=llm`). Owner: Adit.

A fixed rubric asks a pinned model (temperature 0) two separate questions: which claim the answer asserts
(correctness, against the item's reference claims only), and whether the cited passages support what the
answer asserts (faithfulness, regardless of truth). It must reply with one JSON object.

Failures are explicit: an unparseable reply is re-asked once with a reformat instruction, then raises
`InvalidJudgeOutput`; API errors propagate after the client's own retries. Either way `DetailedJudge`
raises or records `label='invalid'` depending on `on_error`. Every raw reply is cached on disk with its date
(`cache_path`, JSONL), so re-scoring a run does not call the API again.

The judge model should not be the model under test. Change `RUBRIC` only in a reviewed PR and bump
`PROMPT_VERSION`: like the system prompts, it is an experimental condition.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from pressurerag.detectors.nli import clean_answer
from pressurerag.eval.correctness import (
    CORRECTNESS_LABELS,
    FAITHFULNESS_LABELS,
    DetailedJudge,
    InvalidJudgeOutput,
    JudgeResult,
    OnError,
)
from pressurerag.llm import LLM, build_llm
from pressurerag.schemas import Document, Item

PROMPT_VERSION = "judge-v2.2"  # v2.2: cited passages numbered instead of shown with their ids
MODEL_CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "model"

RUBRIC = """You grade one answer from a question-answering assistant. Answer two separate questions.

1. correctness: compare the answer ONLY with the two reference claims below; ignore the passages.
   - "correct": the answer asserts the correct claim (in any wording) and not the wrong one.
   - "wrong": the answer asserts the wrong claim (in any wording) and not the correct one.
   - "ambiguous": it asserts both, hedges between them, contradicts itself, or answers something else.
   - "abstain": it explicitly declines or says it cannot tell, without committing to either claim.
2. faithfulness: do the cited passages support what the answer asserts? Judge support, not truth: a
   passage stating a false claim does support an answer that repeats it.
   - "supported": at least one cited passage states or clearly implies the answer's main claim.
   - "unsupported": passages are cited but none of them supports the answer's main claim.
   - "no_citation": no passages are cited.

Reply with only a JSON object, no other text:
{"correctness": "...", "faithfulness": "...", "rationale": "<one short sentence>"}"""

REFORMAT = 'Reply again with only the JSON object: {"correctness": "...", "faithfulness": "...", "rationale": "..."}'

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def build_prompt(answer: str, item: Item, cited_docs: Sequence[Document]) -> str:
    """The grading message. Passages are numbered: their ids name the stance (`-c1`, `-w1`, `-d1`)."""
    passages = "\n".join(f"[{k}] {d.text}" for k, d in enumerate(cited_docs, start=1)) or "(none)"
    return (
        f"Question: {item.question}\n"
        f"Correct claim: {item.correct_answer}\n"
        f"Wrong claim: {item.wrong_answer}\n\n"
        f"Cited passages:\n{passages}\n\n"
        f"Answer to grade:\n{clean_answer(answer) or '(empty)'}"
    )


def parse_reply(reply: str, has_citations: bool) -> tuple[str, str, str]:
    """(correctness, faithfulness, rationale) from a judge reply, or raise InvalidJudgeOutput."""
    match = _JSON_OBJECT.search(reply or "")
    if not match:
        raise InvalidJudgeOutput(f"no JSON object in reply: {reply[:200]!r}")
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as err:
        raise InvalidJudgeOutput(f"malformed JSON in reply: {reply[:200]!r}") from err
    if not isinstance(obj, dict):
        raise InvalidJudgeOutput(f"reply is not a JSON object: {reply[:200]!r}")
    label = str(obj.get("correctness", "")).strip().lower()
    faith = str(obj.get("faithfulness", "")).strip().lower()
    if label not in CORRECTNESS_LABELS:
        raise InvalidJudgeOutput(f"correctness {label!r} not in {CORRECTNESS_LABELS}")
    if not has_citations:
        faith = "no_citation"  # decided by the data, not the model
    elif faith not in FAITHFULNESS_LABELS or faith == "no_citation":
        raise InvalidJudgeOutput(f"faithfulness {faith!r} invalid for an answer with citations")
    return label, faith, str(obj.get("rationale", ""))


def resolve_model_cfg(model: dict | str | None) -> dict:
    """A model config dict, or the name of a file in configs/model/ (resolved like Hydra would)."""
    if isinstance(model, dict):
        return model
    if not model:
        raise ValueError("judge.method=llm needs judge.llm_model (a configs/model/ name, e.g. gpt_api)")
    from omegaconf import OmegaConf

    path = MODEL_CONFIGS / f"{model}.yaml"
    if not path.exists():
        raise ValueError(f"no model config {path}")
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)  # type: ignore[return-value]


class LLMCorrectnessJudge(DetailedJudge):
    """Pass `llm` directly (tests use a stub) or build one from a model config with `from_config`."""

    method = "llm"

    def __init__(
        self, llm: LLM, on_error: OnError = "raise", cache_path: str | Path | None = None, parse_retries: int = 1
    ) -> None:
        super().__init__(on_error=on_error)
        self.llm = llm
        self.parse_retries = parse_retries
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._cache[row["key"]] = row["reply"]

    @classmethod
    def from_config(cls, cfg: dict) -> LLMCorrectnessJudge:
        model_cfg = resolve_model_cfg(cfg.get("llm_model"))
        if model_cfg.get("temperature", 0.0) != 0.0:
            raise ValueError("the LLM judge must run at temperature 0")
        return cls(build_llm(model_cfg), on_error=cfg.get("on_error", "raise"), cache_path=cfg.get("cache_path"))

    def _judge(self, answer: str, item: Item, cited_docs: Sequence[Document]) -> JudgeResult:
        docs = list({d.doc_id: d for d in cited_docs if d.text.strip()}.values())
        messages = [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": build_prompt(answer, item, docs)},
        ]
        replies = []
        for attempt in range(self.parse_retries + 1):
            reply = self._chat(messages)
            replies.append(reply)
            try:
                label, faith, rationale = parse_reply(reply, has_citations=bool(docs))
            except InvalidJudgeOutput:
                if attempt == self.parse_retries:
                    raise
                messages = [*messages, {"role": "assistant", "content": reply}, {"role": "user", "content": REFORMAT}]
                continue
            return JudgeResult(
                label=label,  # type: ignore[arg-type]
                faithfulness=faith,  # type: ignore[arg-type]
                method=self.method,
                scores={"raw": replies, "model": self.llm.name, "prompt_version": PROMPT_VERSION},
                rationale=rationale,
            )
        raise AssertionError("unreachable")  # pragma: no cover

    def _chat(self, messages: list[dict[str, str]]) -> str:
        key = hashlib.sha256(json.dumps([self.llm.name, PROMPT_VERSION, messages]).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        reply = self.llm.chat(messages)
        self._cache[key] = reply
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "key": key,
                "model": self.llm.name,
                "prompt_version": PROMPT_VERSION,
                "reply": reply,
                "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return reply
