"""Baseline detectors compared against our verifier. Owner: Adit."""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.detectors.lexical import LexicalSupport
from pressurerag.detectors.llm_judge import LLMJudge
from pressurerag.detectors.nli import NLIEntailment
from pressurerag.detectors.ragas_faithfulness import RagasFaithfulness
from pressurerag.detectors.selfcheck import SelfCheckConsistency
from pressurerag.detectors.semantic_entropy import SemanticEntropy
from pressurerag.verifier.detectors import VerifierContradiction, VerifierPressure, VerifierSupport

# The baselines, plus the verifier's three signals (verifier/detectors.py, Vishnu) so the same scoring CLI runs them.
REGISTRY: dict[str, type[Detector]] = {
    cls.name: cls
    for cls in (
        LexicalSupport,
        NLIEntailment,
        RagasFaithfulness,
        SelfCheckConsistency,
        SemanticEntropy,
        LLMJudge,
        VerifierSupport,
        VerifierContradiction,
        VerifierPressure,
    )
}

__all__ = ["Detector", "REGISTRY", *[cls.__name__ for cls in REGISTRY.values()]]
