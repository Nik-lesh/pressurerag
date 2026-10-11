"""LLM-as-judge: ask a strong model whether the cited documents support the final answer.

TODO(Adit): fixed rubric prompt, temperature 0, judge model pinned in config; score = P(unsupported) or a
1-5 rating rescaled to [0, 1]. Validate against human labels before using it in the paper.
"""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory


class LLMJudge(Detector):
    name = "llm_judge"

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        raise NotImplementedError("TODO(Adit): LLM-as-judge detector")
