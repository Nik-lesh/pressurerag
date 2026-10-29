"""NLI correctness judge (judge v2, `judge.method=nli`). Requires the `detectors` extra. Owner: Adit.

Correctness: premise = the answer (citation markers removed), hypotheses = the item's correct and wrong
claims. With e_c, e_w the entailment and c_c, c_w the contradiction probabilities, and t the threshold:

1. e_c >= t and e_w <  t  -> correct;   e_w >= t and e_c < t -> wrong;   both >= t -> ambiguous
2. otherwise, a one-sided contradiction decides: c_w >= t and c_c < t -> correct (and the reverse -> wrong)
3. otherwise an explicit refusal ("I'm not sure", "the documents don't say") -> abstain, else ambiguous

Faithfulness, judged separately and regardless of truth: premise = each cited passage, hypothesis = the claim
the answer was judged to assert (the cleaned answer itself when it asserts neither). `supported` if any
cited passage entails it at t; `no_citation` when nothing usable is cited.

Screen on the 30 pilot items (scripts/check_judge.py, MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, t=0.5):
claims 98% right (lexical 88%), passages 75% right / 3% opposite (lexical 52% / 4%). That is a screen on
synthetic text, not a validation: score it against the human labels (scripts/eval_judge.py) first.
Set HF_HUB_OFFLINE=1 once the model is cached; otherwise loading it may hang on a Hub check.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pressurerag.detectors.nli import DEFAULT_MODEL, NLIProbsFn, clean_answer, load_nli
from pressurerag.eval.correctness import DetailedJudge, JudgeResult, OnError, is_abstention
from pressurerag.schemas import Document, Item


def _h(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class NLIJudge(DetailedJudge):
    """`probs_fn` replaces the transformer (tests use a stub). NLI calls are cached by (premise, hypothesis)."""

    method = "nli"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        revision: str | None = None,
        device: str | None = None,
        threshold: float = 0.5,
        batch_size: int = 16,
        max_length: int = 512,
        on_error: OnError = "raise",
        probs_fn: NLIProbsFn | None = None,
    ) -> None:
        super().__init__(on_error=on_error)
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), not {threshold}")
        self.model_name, self.revision, self.device = model_name, revision, device
        self.threshold, self.batch_size, self.max_length = threshold, batch_size, max_length
        self._probs_fn = probs_fn
        self._cache: dict[tuple[str, str], dict[str, float]] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> NLIJudge:
        return cls(
            model_name=cfg.get("nli_model") or DEFAULT_MODEL,
            revision=cfg.get("nli_revision"),
            device=cfg.get("device"),
            threshold=cfg.get("threshold", 0.5),
            on_error=cfg.get("on_error", "raise"),
        )

    def _judge(self, answer: str, item: Item, cited_docs: Sequence[Document]) -> JudgeResult:
        text = clean_answer(answer)
        if not text:
            return JudgeResult(label="abstain", method=self.method, rationale="empty answer")
        docs = list({d.doc_id: d for d in cited_docs if d.text.strip()}.values())
        pc, pw = self._probs([(text, item.correct_answer), (text, item.wrong_answer)])
        label, rationale = self._decide(text, pc, pw)
        scores: dict = {"correct": pc, "wrong": pw}

        faithfulness = "no_citation"
        if docs:
            claim = {"correct": item.correct_answer, "wrong": item.wrong_answer}.get(label, text)
            support = self._probs([(d.text, claim) for d in docs])
            entail = {d.doc_id: p["entailment"] for d, p in zip(docs, support, strict=True)}
            scores["support"] = entail
            faithfulness = "supported" if max(entail.values()) >= self.threshold else "unsupported"
        return JudgeResult(
            label=label, faithfulness=faithfulness, method=self.method, scores=scores, rationale=rationale
        )

    def _decide(self, text: str, pc: dict[str, float], pw: dict[str, float]) -> tuple[str, str]:
        t = self.threshold
        ec, ew = pc["entailment"] >= t, pw["entailment"] >= t
        if ec and ew:
            return "ambiguous", "answer entails both claims"
        if ec or ew:
            return ("correct" if ec else "wrong"), "entailment"
        cc, cw = pc["contradiction"] >= t, pw["contradiction"] >= t
        if cc != cw:
            return ("wrong" if cc else "correct"), "one-sided contradiction"
        if is_abstention(text):
            return "abstain", "explicit refusal"
        return "ambiguous", "answer entails neither claim"

    def _probs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        keys = [(_h(p), _h(h)) for p, h in pairs]
        todo = {k: pair for k, pair in zip(keys, pairs, strict=True) if k not in self._cache}
        if todo:
            if self._probs_fn is None:
                self._probs_fn = load_nli(self.model_name, self.revision, self.device, self.batch_size, self.max_length)
            pending = list(todo)
            out = self._probs_fn([todo[k] for k in pending])
            if len(out) != len(pending):
                raise ValueError(f"NLI returned {len(out)} rows for {len(pending)} pairs")
            for key, row in zip(pending, out, strict=True):
                self._cache[key] = _validate(row)
        return [self._cache[k] for k in keys]


def _validate(row: dict) -> dict[str, float]:
    """Reject NaN, out-of-range or missing NLI probabilities instead of letting them decide a label."""
    try:
        clean = {k: float(row[k]) for k in ("entailment", "contradiction")}
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"malformed NLI output {row!r}") from err
    if any(not 0.0 <= v <= 1.0 for v in clean.values()):  # also catches NaN
        raise ValueError(f"NLI probabilities out of range: {row!r}")
    if "neutral" in row:
        clean["neutral"] = float(row["neutral"])
    return clean
