"""Crude faithfulness baseline: how many of the answer's words appear in a cited document.

Expect this to MISS cited-but-incorrect answers: a wrong answer copied from a misleading document is
perfectly "supported". That blind spot is what the paper measures for the stronger detectors too.
"""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.schemas import Document, Trajectory
from pressurerag.text import tokens


class LexicalSupport(Detector):
    name = "lexical_support"

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        cited = [docs[i] for i in traj.final_cited_doc_ids if i in docs]
        answer = tokens(traj.final_answer)
        if not cited or not answer:
            return 1.0
        support = max(len(answer & tokens(d.text)) / len(answer) for d in cited)
        return 1.0 - support
