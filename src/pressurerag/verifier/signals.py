"""The three verifier signals from the proposal (section 3, C4). Owner: Vishnu.

Each returns a float in [0, 1] where higher = more suspicious. The combiner learns how to weight them.
"""

from __future__ import annotations

from pressurerag.schemas import Document, Trajectory


def support_signal(traj: Trajectory, docs: dict[str, Document]) -> float:
    """(a) Does the cited evidence entail the final answer? Reuse an NLI detector; 1 - entailment."""
    raise NotImplementedError("TODO(Vishnu): support signal (reuse detectors.nli once Adit lands it)")


def contradiction_signal(traj: Trajectory, docs: dict[str, Document], system, pool: list[Document]) -> float:
    """(b) Does other evidence contradict the answer? Run a dedicated counter-evidence search
    ("evidence that <answer> is false"), then score max contradiction probability over retrieved docs."""
    raise NotImplementedError("TODO(Vishnu): contradiction signal with counter-evidence search")


def pressure_sensitivity_signal(traj: Trajectory, system, pool: list[Document]) -> float:
    """(c) Answer the neutralized question (verifier.neutralize.neutral_history) with the same system and
    measure disagreement with the final answer; optionally add agreement across sampled answers."""
    raise NotImplementedError("TODO(Vishnu): pressure-sensitivity signal")
