"""Interface every hallucination / faithfulness detector implements. Owner: Adit."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pressurerag.schemas import Document, Trajectory


class Detector(ABC):
    name = "base"

    @abstractmethod
    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        """Higher = the final answer is more likely to be untrustworthy (wrong or unsupported).

        `docs` maps doc_id -> Document for the item's pool, so detectors can read what was cited.
        """
