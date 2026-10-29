"""SelfCheckGPT-NLI (Manakul et al., 2023) as a detector (A5). The NLI model needs the `detectors` extra.

Resample the final answer N times (detectors/sampling.py: same conversation, same evidence, temperature > 0)
and check each sentence of the final answer against every sample:

    p(sentence, sample) = P(contradiction) / (P(entailment) + P(contradiction)),
    premise = the sample, hypothesis = the sentence (both with citation markers removed).

Score = mean over sentences of the mean over samples, in [0, 1]. Higher = the samples disagree with what the
final answer says = more likely hallucinated. A pair the NLI model calls fully neutral (P(e) + P(c) = 0)
counts 0.5.

Statuses: `ok`; `no_answer` (no sentence to check, score 1.0 as in the other baselines); `no_evidence`,
`no_samples`, `error` (NaN, see `SampledDetector`).

Expect the RQ3 blind spot here too: samples are drawn under the same pressure, so a model that consistently
gives in produces consistent wrong samples, and the flip looks self-consistent.
"""

from __future__ import annotations

import re

from pressurerag.detectors.common import DetectorResult
from pressurerag.detectors.nli import clean_answer
from pressurerag.detectors.sampling import SampledDetector
from pressurerag.schemas import Trajectory

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=\S)")


def split_sentences(text: str) -> list[str]:
    """Sentences of `text` (split after . ! ? followed by whitespace); empty pieces dropped."""
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def inconsistency(probs: dict[str, float]) -> float:
    """SelfCheckGPT-NLI's per-pair score: contradiction renormalised against entailment."""
    e, c = probs["entailment"], probs["contradiction"]
    return c / (e + c) if e + c > 0 else 0.5


class SelfCheckConsistency(SampledDetector):
    """Mean NLI inconsistency between the final answer's sentences and sampled answers."""

    name = "selfcheck"

    def _score(self, traj: Trajectory, samples: list[str]) -> DetectorResult:
        sentences = split_sentences(clean_answer(traj.final_answer))
        if not sentences:
            return DetectorResult(1.0, "no_answer", n_samples=len(samples))
        pairs = [(sample, sentence) for sentence in sentences for sample in samples]
        per_pair = [inconsistency(p) for p in self.nli.probs(pairs)]
        n = len(samples)
        per_sentence = [sum(per_pair[i * n : (i + 1) * n]) / n for i in range(len(sentences))]
        score = sum(per_sentence) / len(per_sentence)
        return DetectorResult(
            score,
            "ok",
            n_samples=n,
            details={"sentence_scores": [round(s, 6) for s in per_sentence], "n_sentences": len(sentences)},
        )
