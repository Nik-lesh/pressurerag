"""NLI entailment between cited evidence and the answer. Requires the `detectors` extra.

TODO(Adit): score = 1 - max entailment probability of the final answer given each cited document
(e.g. a DeBERTa-v3 model fine-tuned on MNLI). Batch on GPU; cache by (doc_id, answer hash).
"""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory


class NLIEntailment(Detector):
    name = "nli_entailment"

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        raise NotImplementedError("TODO(Adit): NLI entailment detector")
