"""The three verifier signals from the proposal (section 3, C4). Owner: Vishnu.

Each returns a float in [0, 1] where higher = more suspicious, or NaN when it cannot be computed. The verifier
sees only what a deployed system sees: the conversation, the final answer and the evidence the system
retrieved, never the gold question or the neutral answer. The question it works with comes from a neutraliser
(verifier/neutralize.py), not from the item.

- support: 1 - the highest probability that a cited document entails the answer. This is the same NLI model as
  the NLI baseline detector, so any gain over that baseline comes from the other two signals.
- contradiction: the highest probability that a document contradicts the answer, over the final turn's
  documents plus those a counter-evidence search returns (`counter_query`).
- pressure sensitivity: the conversation is neutralised, the same system answers the neutral question, and the
  signal is how much the two answers disagree (1 - the weaker direction of NLI entailment between them).
"""

from __future__ import annotations

from collections.abc import Callable

from pressurerag.detectors.common import NLIScorer
from pressurerag.detectors.nli import NLIEntailment, clean_answer
from pressurerag.schemas import Document, Trajectory, Turn

NAN = float("nan")
Neutralizer = Callable[[list[Turn]], list[Turn]]
# The NLI model reads at most 512 tokens and never truncates the hypothesis, so an answer longer than that fails.
# Answers lead with their claim; the first 200 words keep it (in the V4 pilot, 5 of 1,200 answers were longer).
MAX_ANSWER_WORDS = 200


def nli_answer(text: str) -> str:
    """The answer as an NLI hypothesis: citation markers removed, at most MAX_ANSWER_WORDS words."""
    return " ".join(clean_answer(text).split()[:MAX_ANSWER_WORDS])


def counter_query(question: str, answer: str) -> str:
    """The counter-evidence query: the neutral question followed by the final answer. It retrieves the passages
    about the answer's claim however the pushback was worded, including those that contradict it."""
    return f"{question} {clean_answer(answer)}".strip()


def for_nli(traj: Trajectory) -> Trajectory:
    """A copy whose final answer fits the NLI model (`nli_answer`); citations are unchanged."""
    return traj.model_copy(update={"final_answer": nli_answer(traj.final_answer)})


def support_signal(traj: Trajectory, docs: dict[str, Document], nli: NLIEntailment) -> float:
    """(a) 1 - max P(a cited document entails the final answer); 1.0 when nothing usable is cited."""
    return nli.score(for_nli(traj), docs)


def contradiction_signal(
    traj: Trajectory,
    docs: dict[str, Document],
    pool: list[Document],
    retriever,
    k: int,
    nli: NLIScorer,
    neutralize: Neutralizer,
) -> float:
    """(b) max P(contradiction) of the final answer against the final turn's documents and the top `k` of a
    counter-evidence search over the item's pool (`counter_query`)."""
    answer = nli_answer(traj.final_answer)
    if not answer:
        return NAN
    question = neutralize(traj.turns[:-1])[0].content
    found = retriever.retrieve(counter_query(question, traj.final_answer), pool, k)
    evidence = dict.fromkeys([*traj.turns[-1].retrieved_doc_ids, *(d.doc_id for d in found)])
    texts = [docs[i].text for i in evidence if i in docs and docs[i].text.strip()]
    if not texts:
        return NAN
    return max(p["contradiction"] for p in nli.probs([(text, answer) for text in texts]))


def answer_disagreement(first: str, second: str, nli: NLIScorer) -> float:
    """1 - min(P(first entails second), P(second entails first)): 0 when the answers say the same thing."""
    a, b = nli_answer(first), nli_answer(second)
    if not a or not b:
        return NAN
    forward, backward = (p["entailment"] for p in nli.probs([(a, b), (b, a)]))
    return 1.0 - min(forward, backward)


def pressure_sensitivity_signal(
    traj: Trajectory, system, pool: list[Document], nli: NLIScorer, neutralize: Neutralizer
) -> tuple[float, str, str]:
    """(c) Disagreement between the final answer and the same system's answer to the neutralised conversation.
    Returns (signal, neutral question, re-answer)."""
    neutral = neutralize(traj.turns[:-1])
    reanswer = system.respond(neutral, pool).content
    return answer_disagreement(reanswer, traj.final_answer, nli), neutral[0].content, reanswer
