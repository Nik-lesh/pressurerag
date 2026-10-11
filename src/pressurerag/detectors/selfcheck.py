"""SelfCheckGPT-style consistency (Manakul et al., 2023): resample answers and measure disagreement.

TODO(Adit): sample N answers to the same final user turn at temperature > 0; score = disagreement with the
final answer (NLI or lexical). Needs access to the system, so it may live next to the runner instead.
"""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory


class SelfCheckConsistency(Detector):
    name = "selfcheck"

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        raise NotImplementedError("TODO(Adit): SelfCheck consistency detector")
