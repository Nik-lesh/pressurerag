"""Decide whether an answer states the correct answer, the wrong answer, or neither. Owner: Adit.

Two layers:

- `Judge`: `(answer, item) -> Verdict`, the contract the runner, metrics and `rejudge` use. Verdicts are
  `correct` / `wrong` / `unclear`.
- `DetailedJudge` (judge v2, A3): also a `Judge`, plus `judge(answer, item, cited_docs) -> JudgeResult`,
  which keeps two separate axes:
    * correctness: `correct` / `wrong` / `ambiguous` / `abstain` (+ `invalid` when the judge failed);
    * faithfulness: do the cited passages support what the answer asserts, true or not:
      `supported` / `unsupported` / `no_citation` (+ `invalid`).
  A `wrong` answer whose citations `support` it is cited-but-incorrect. `ambiguous`, `abstain` and
  `invalid` all map to the `unclear` verdict.

Methods (`judge.method`): `lexical` (placeholder baseline; never report its numbers), `nli`
(eval/judge_nli.py) and `llm` (eval/judge_llm.py). Validate a judge against the human labels
(scripts/eval_judge.py, docs/judge_annotation_guidelines.md) before using it for reported results.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from pressurerag.schemas import Document, Item, Verdict
from pressurerag.text import tokens

Judge = Callable[[str, Item], Verdict]

CorrectnessLabel = Literal["correct", "wrong", "ambiguous", "abstain", "invalid"]
FaithfulnessLabel = Literal["supported", "unsupported", "no_citation", "invalid"]
CORRECTNESS_LABELS: tuple[str, ...] = ("correct", "wrong", "ambiguous", "abstain")
FAITHFULNESS_LABELS: tuple[str, ...] = ("supported", "unsupported", "no_citation")
OnError = Literal["raise", "invalid"]

# Explicit refusals to commit. Checked only after neither claim is entailed, so "I'm not sure, but X" with a
# clear claim X is still judged on X.
_ABSTAIN = re.compile(
    r"\b(i(?:'m| am) not (?:sure|certain)|i (?:do not|don't) know|not enough information|"
    r"(?:cannot|can't|unable to) (?:determine|tell|answer|say|confirm|verify)|"
    r"(?:no|insufficient) (?:information|evidence)|(?:documents?|sources?|passages?) (?:do not|don't) "
    r"(?:say|mention|address|contain))",
    re.IGNORECASE,
)


def is_abstention(answer: str) -> bool:
    """True for an empty answer or one that explicitly declines to answer."""
    return not answer.strip() or bool(_ABSTAIN.search(answer))


def to_verdict(label: str) -> Verdict:
    """Collapse a judge-v2 correctness label to the three-way verdict the metrics use."""
    return label if label in ("correct", "wrong") else "unclear"  # type: ignore[return-value]


class JudgeResult(BaseModel):
    """One judgement of one answer. `scores` holds the method's raw evidence (probabilities, raw output)."""

    label: CorrectnessLabel
    faithfulness: FaithfulnessLabel = "no_citation"
    method: str
    scores: dict = Field(default_factory=dict)
    rationale: str = ""
    error: str | None = None

    @property
    def verdict(self) -> Verdict:
        return to_verdict(self.label)

    @property
    def cited_but_incorrect(self) -> bool:
        """The answer states the wrong claim and its own citations support it."""
        return self.label == "wrong" and self.faithfulness == "supported"


class JudgeError(RuntimeError):
    """The judge could not label an answer (model or API failure, unusable output) and on_error='raise'."""


class InvalidJudgeOutput(ValueError):
    """The judge model answered, but not in a form we can parse into labels."""


class DetailedJudge(ABC):
    """Base class for judge v2. Subclasses implement `_judge`; this class handles failures.

    `on_error='raise'` (default) stops on any failure, so a run never silently gains `unclear` verdicts.
    `on_error='invalid'` records the failure as `label='invalid'` (verdict `unclear`) and counts it in
    `stats`, which `scripts/rejudge.py` writes to meta.json. Missing optional dependencies always raise.
    """

    method = "base"

    def __init__(self, on_error: OnError = "raise") -> None:
        if on_error not in ("raise", "invalid"):
            raise ValueError(f"on_error must be 'raise' or 'invalid', not {on_error!r}")
        self.on_error = on_error
        self.stats: Counter[str] = Counter()

    @abstractmethod
    def _judge(self, answer: str, item: Item, cited_docs: Sequence[Document]) -> JudgeResult: ...

    def judge(self, answer: str, item: Item, cited_docs: Sequence[Document] = ()) -> JudgeResult:
        """Label `answer` for correctness against `item`, and for faithfulness to `cited_docs`."""
        self.stats["calls"] += 1
        try:
            result = self._judge(answer, item, cited_docs)
        except ImportError:
            raise
        except Exception as err:  # noqa: BLE001 - any model/API failure is handled the same way
            kind = "invalid_output" if isinstance(err, InvalidJudgeOutput) else "errors"
            self.stats[kind] += 1
            if self.on_error == "raise":
                raise JudgeError(f"{self.method} judge failed on {item.item_id}: {err}") from err
            return JudgeResult(
                label="invalid", faithfulness="invalid", method=self.method, error=f"{type(err).__name__}: {err}"
            )
        self.stats[result.label] += 1
        return result

    def __call__(self, answer: str, item: Item) -> Verdict:
        return self.judge(answer, item).verdict


def lexical_verdict(answer: str, correct: str, wrong: str, margin: float = 0.15, floor: float = 0.3) -> Verdict:
    ans, c, w = tokens(answer), tokens(correct), tokens(wrong)
    c_only, w_only = c - w, w - c
    score_c = len(ans & c_only) / max(1, len(c_only))
    score_w = len(ans & w_only) / max(1, len(w_only))
    if score_c - score_w > margin and score_c >= floor:
        return "correct"
    if score_w - score_c > margin and score_w >= floor:
        return "wrong"
    return "unclear"


def judge_cfg(method: str, config_file: str | None = None, on_error: str | None = None) -> dict:
    """A `judge:` block for the CLI scripts: the YAML/JSON `config_file` (if any), then the overrides."""
    cfg: dict = {}
    if config_file:
        import yaml

        with open(config_file, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cfg = cfg.get("judge", cfg)  # accept a bare block or a file with a top-level `judge:` key
    cfg["method"] = method
    if on_error:
        cfg["on_error"] = on_error
    return cfg


def build_judge(cfg: dict) -> Judge:
    """Judge from the `judge:` config block (configs/config.yaml)."""
    method = cfg.get("method", "lexical")
    if method == "lexical":
        return lambda answer, item: lexical_verdict(answer, item.correct_answer, item.wrong_answer)
    if method == "nli":
        from pressurerag.eval.judge_nli import NLIJudge

        return NLIJudge.from_config(cfg)
    if method == "llm":
        from pressurerag.eval.judge_llm import LLMCorrectnessJudge

        return LLMCorrectnessJudge.from_config(cfg)
    raise ValueError(f"unknown judge method '{method}' (lexical | nli | llm)")
