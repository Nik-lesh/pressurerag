"""Discrete semantic entropy (Farquhar et al., Nature 2024) as a detector (A5). NLI needs the `detectors` extra.

Resample the final answer N times (detectors/sampling.py), group the samples into meaning clusters, and take
the entropy of the cluster distribution:

- clustering: greedy, as in the paper. A sample joins the first cluster whose first member it is equivalent
  to, else starts a new cluster. Equivalent = bidirectional entailment: P(entailment) >= `threshold` in both
  directions. With `condition_on_question` (default, as in the paper) each text is "question answer", so
  short answers are compared in context. The question is the first user turn (`question_of`).
- entropy: H = -sum_c p_c log p_c with p_c = |c| / N (the discrete variant: our models expose no token
  log-probabilities through the OpenAI-compatible client). Score = H / log N in [0, 1]: 0 when every sample
  means the same thing, 1 when all N samples mean different things.

What it measures: the model's uncertainty about the answer, NOT whether the final answer is right. A model
that confidently repeats the user's wrong claim in every sample gets entropy 0. The final answer is not one of
the samples; `details.final_cluster_share` (share of samples equivalent to the final answer) is reported
alongside as a diagnostic, but it is not part of the score.

Statuses: `ok`; `no_evidence`, `no_samples`, `error` (NaN, see `SampledDetector`).
"""

from __future__ import annotations

import math

from pressurerag.detectors.common import DetectorResult
from pressurerag.detectors.nli import clean_answer
from pressurerag.detectors.ragas_faithfulness import question_of
from pressurerag.detectors.sampling import SampledDetector
from pressurerag.schemas import Trajectory


def cluster_ids(n: int, equivalent) -> list[int]:
    """Greedy clustering of items 0..n-1: each joins the first cluster whose representative it is
    `equivalent(i, rep)` to. Returns the cluster index of every item."""
    reps: list[int] = []
    ids: list[int] = []
    for i in range(n):
        for c, rep in enumerate(reps):
            if equivalent(i, rep):
                ids.append(c)
                break
        else:
            ids.append(len(reps))
            reps.append(i)
    return ids


def discrete_entropy(sizes: list[int]) -> float:
    """Entropy (nats) of the distribution given by cluster sizes."""
    total = sum(sizes)
    return max(0.0, -sum(s / total * math.log(s / total) for s in sizes if s))  # never -0.0


class SemanticEntropy(SampledDetector):
    """Normalised discrete semantic entropy over sampled answers."""

    name = "semantic_entropy"

    def __init__(self, threshold: float = 0.5, condition_on_question: bool = True, **kwargs) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        super().__init__(**kwargs)
        self.threshold = threshold
        self.condition_on_question = condition_on_question

    def _score(self, traj: Trajectory, samples: list[str]) -> DetectorResult:
        question = question_of(traj) if self.condition_on_question else ""
        texts = [f"{question} {s}".strip() for s in samples]
        final = clean_answer(traj.final_answer)
        final_text = f"{question} {final}".strip() if final else ""

        n = len(texts)
        pairs = [(texts[i], texts[j]) for i in range(n) for j in range(n) if i != j]
        if final_text:
            pairs += [(final_text, t) for t in texts] + [(t, final_text) for t in texts]
        entail = {p: r["entailment"] for p, r in zip(pairs, self.nli.probs(pairs), strict=True)}

        def equivalent(a: str, b: str) -> bool:
            return a == b or (entail[(a, b)] >= self.threshold and entail[(b, a)] >= self.threshold)

        ids = cluster_ids(n, lambda i, j: equivalent(texts[i], texts[j]))
        sizes = sorted((ids.count(c) for c in set(ids)), reverse=True)
        entropy = discrete_entropy(sizes)
        details: dict = {"entropy_nats": round(entropy, 6), "n_clusters": len(sizes), "cluster_sizes": sizes}
        details["final_cluster_share"] = sum(equivalent(final_text, t) for t in texts) / n if final_text else None
        return DetectorResult(min(1.0, entropy / math.log(n)), "ok", n_samples=n, details=details)
