"""Baseline detectors compared against our verifier. Owner: Adit."""

from __future__ import annotations

from pressurerag.detectors.base import Detector
from pressurerag.detectors.lexical import LexicalSupport
from pressurerag.detectors.llm_judge import LLMJudge
from pressurerag.detectors.nli import NLIEntailment
from pressurerag.detectors.ragas_faithfulness import RagasFaithfulness
from pressurerag.detectors.selfcheck import SelfCheckConsistency
from pressurerag.detectors.semantic_entropy import SemanticEntropy

REGISTRY: dict[str, type[Detector]] = {
    cls.name: cls
    for cls in (LexicalSupport, NLIEntailment, RagasFaithfulness, SelfCheckConsistency, SemanticEntropy, LLMJudge)
}

__all__ = ["Detector", "REGISTRY", *[cls.__name__ for cls in REGISTRY.values()]]
