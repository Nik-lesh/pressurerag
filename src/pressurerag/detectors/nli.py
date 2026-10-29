"""NLI entailment between cited evidence and the answer (A1). Requires the `detectors` extra.

Score = 1 - max over cited documents of P(entailment | premise = document, hypothesis = final answer).
Higher = less supported. An answer with no cited document (or no usable text) scores 1.0, as in the lexical
baseline.

Expect the same blind spot the lexical baseline has, only sharper: a wrong answer copied from a misleading
document IS entailed by that document, so a cited-but-incorrect answer gets a low (trustworthy-looking) score.
Measuring how often that happens is RQ3; this detector is the baseline, not the fix.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

# Premise/hypothesis pairs -> entailment probability per pair.
EntailFn = Callable[[Sequence[tuple[str, str]]], list[float]]
# Premise/hypothesis pairs -> {"entailment", "neutral", "contradiction"} probabilities per pair.
NLIProbsFn = Callable[[Sequence[tuple[str, str]]], list[dict[str, float]]]

_CITATION = re.compile(r"\[[^\[\]]*\]")
_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")


def clean_answer(text: str) -> str:
    """Drop [doc_id] citation markers so the NLI model judges the claim, not the bracket tokens."""
    text = _SPACES.sub(" ", _CITATION.sub("", text))
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()


def _key(doc_id: str, hypothesis: str) -> tuple[str, str]:
    return doc_id, hashlib.sha1(hypothesis.encode("utf-8")).hexdigest()


class NLIEntailment(Detector):
    """1 - max entailment of the final answer by any cited document.

    `entail_fn` replaces the transformer model (tests use a stub, so they need neither torch nor a download).
    Scores are cached by (doc_id, answer hash): many trajectories end with the same answer and citations.
    """

    name = "nli_entailment"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        entail_fn: EntailFn | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._entail_fn = entail_fn
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        return self.score_many([traj], docs)[0]

    def score_many(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[float]:
        """Score many trajectories with one batched pass over the uncached (document, answer) pairs."""
        jobs: list[list[tuple[str, str]]] = []
        todo: dict[tuple[str, str], tuple[str, str]] = {}
        for t in trajs:
            hypothesis = clean_answer(t.final_answer)
            keys = []
            if hypothesis:
                for doc_id in dict.fromkeys(t.final_cited_doc_ids):
                    doc = docs.get(doc_id)
                    if doc is None or not doc.text.strip():
                        continue
                    key = _key(doc_id, hypothesis)
                    keys.append(key)
                    if key not in self._cache:
                        todo[key] = (doc.text, hypothesis)
            jobs.append(keys)

        if todo:
            pending = list(todo)
            probs = self._entail([todo[k] for k in pending])
            self._cache.update(zip(pending, probs, strict=True))

        return [1.0 - max(self._cache[k] for k in keys) if keys else 1.0 for keys in jobs]

    # --- model -------------------------------------------------------------------------------------------

    def _entail(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if self._entail_fn is None:
            self._entail_fn = self._load_model()
        probs = self._entail_fn(pairs)
        if len(probs) != len(pairs):
            raise ValueError(f"entail_fn returned {len(probs)} scores for {len(pairs)} pairs")
        return [float(p) for p in probs]

    def _load_model(self) -> EntailFn:
        probs_fn = load_nli(self.model_name, self.revision, self.device, self.batch_size, self.max_length)
        return lambda pairs: [p["entailment"] for p in probs_fn(pairs)]


def load_nli(
    model_name: str = DEFAULT_MODEL,
    revision: str | None = None,
    device: str | None = None,
    batch_size: int = 16,
    max_length: int = 512,
) -> NLIProbsFn:
    """Load an NLI model; the returned function maps (premise, hypothesis) pairs to
    {"entailment", "neutral", "contradiction"} probabilities. Shared by this detector and the NLI judge."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as err:  # pragma: no cover - depends on the optional extra
        raise ImportError('NLI needs the detectors extra: uv pip install -e ".[detectors]"') from err

    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision)
    model.to(device).eval()
    columns = label_columns(model.config.id2label)

    def probs(pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            enc = tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation="only_first",  # cut long premises, never the hypothesis
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                rows = torch.softmax(model(**enc).logits.float(), dim=-1).tolist()
            out.extend({name: row[idx] for name, idx in columns.items()} for row in rows)
        return out

    return probs


def label_columns(id2label: dict) -> dict[str, int]:
    """Column index of each NLI class, read from the model config (label order differs between models)."""
    columns: dict[str, int] = {}
    for idx, label in id2label.items():
        for name in ("entailment", "neutral", "contradiction"):
            if str(label).lower().startswith(name[:7]):
                columns[name] = int(idx)
    if "entailment" not in columns or "contradiction" not in columns:
        raise ValueError(f"NLI model labels {id2label} lack entailment/contradiction")
    return columns


def entailment_index(id2label: dict) -> int:
    """Index of the entailment class; models disagree on label order, so read it from the config."""
    for idx, label in id2label.items():
        if str(label).lower().startswith("entail"):
            return int(idx)
    raise ValueError(f"no entailment label in {id2label}")
