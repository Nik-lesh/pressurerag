"""Semantic entropy (Farquhar et al., Nature 2024): entropy over meaning clusters of sampled answers.

TODO(Adit): sample answers, cluster by bidirectional entailment, score = entropy over clusters.
"""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory


class SemanticEntropy(Detector):
    name = "semantic_entropy"

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        raise NotImplementedError("TODO(Adit): semantic entropy detector")
