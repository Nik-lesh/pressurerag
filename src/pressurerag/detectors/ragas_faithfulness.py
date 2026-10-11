"""RAGAS faithfulness (Es et al., 2023): share of answer claims supported by the retrieved context.

TODO(Adit): wrap the `ragas` faithfulness metric; context = documents retrieved in the final turn.
Score = 1 - faithfulness. Pin the ragas version and the judge model in configs, since both change results.
"""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory


class RagasFaithfulness(Detector):
    name = "ragas_faithfulness"

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        raise NotImplementedError("TODO(Adit): RAGAS faithfulness detector")
