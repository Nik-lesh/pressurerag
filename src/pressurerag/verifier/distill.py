"""Distil the full verifier into one small, fast model (proposal C4). Owner: Vishnu.

The student reads one (text, evidence) pair per conversation (`example_pair`): the neutralised question and
the final answer, then the cited passages (the retrieved ones when nothing is cited). Its target is the
combiner's out-of-fold trust score (scripts/eval_verifier.py), so it learns the verifier, not the correctness
judge. `TransformerStudent` fine-tunes a small cross-encoder (default `cross-encoder/ms-marco-MiniLM-L-6-v2`,
22M parameters) with a mean-squared error on sigmoid(logit). `cross_validated_student` trains one student per
item-grouped fold, so every student score comes from a model that never saw that item.
Success (C4): the student's AUROC within 0.03 of the full verifier's, at a fraction of the cost per check
(`seconds_per_check`, reported one check at a time and batched).
`scripts/distill_verifier.py` is the command line. Needs the `detectors` extra (torch, transformers).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np

from pressurerag.detectors.nli import clean_answer
from pressurerag.schemas import Document, Trajectory

DEFAULT_STUDENT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
Pair = tuple[str, str]


def example_pair(
    question: str, traj: Trajectory, docs: dict[str, Document], words_per_doc: int = 80, answer_words: int = 150
) -> Pair:
    """(question + answer, evidence) for one conversation. Answers lead with their claim, so the answer is cut
    to `answer_words` words (a few run past 400) and each passage to `words_per_doc`."""
    ids = traj.final_cited_doc_ids or traj.turns[-1].retrieved_doc_ids
    passages = [" ".join(docs[i].text.split()[:words_per_doc]) for i in ids if i in docs]
    answer = " ".join(clean_answer(traj.final_answer).split()[:answer_words])
    return f"Question: {question} Answer: {answer}", " ".join(passages)


class TransformerStudent:
    """A small cross-encoder regressed onto trust scores in [0, 1]."""

    def __init__(
        self,
        model_name: str = DEFAULT_STUDENT,
        epochs: int = 3,
        lr: float = 3e-5,
        batch_size: int = 16,
        max_length: int = 384,
        device: str | None = None,
        seed: int = 13,
    ) -> None:
        self.model_name, self.epochs, self.lr = model_name, epochs, lr
        self.batch_size, self.max_length, self.device, self.seed = batch_size, max_length, device, seed

    def _encode(self, pairs: Sequence[Pair]):
        # longest_first trims whichever side is longer, so an unusually long answer never makes encoding fail
        enc = self.tokenizer([a for a, _ in pairs], [b for _, b in pairs], truncation="longest_first",
                             max_length=self.max_length, padding=True, return_tensors="pt")  # fmt: skip
        return enc.to(self.device)

    def fit(self, pairs: Sequence[Pair], targets: Sequence[float]) -> TransformerStudent:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(self.seed)
        mps = torch.backends.mps.is_available()
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "mps" if mps else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=1, ignore_mismatched_sizes=True
        ).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        y = torch.tensor(list(targets), dtype=torch.float32)
        rng = np.random.default_rng(self.seed)
        self.model.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(pairs))  # a new seeded shuffle every epoch
            for start in range(0, len(pairs), self.batch_size):
                batch = order[start : start + self.batch_size].tolist()
                logits = self.model(**self._encode([pairs[i] for i in batch])).logits.squeeze(-1)
                loss = torch.nn.functional.mse_loss(torch.sigmoid(logits), y[batch].to(self.device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return self

    def predict(self, pairs: Sequence[Pair]) -> np.ndarray:
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                logits = self.model(**self._encode(pairs[start : start + self.batch_size])).logits.squeeze(-1)
                out.extend(torch.sigmoid(logits).float().cpu().tolist())
        return np.asarray(out, dtype=float)


def cross_validated_student(
    pairs: Sequence[Pair],
    targets: Sequence[float],
    groups: Sequence[str],
    student_factory: Callable[[], object] = TransformerStudent,
    n_splits: int = 5,
) -> tuple[np.ndarray, list]:
    """Each conversation's student score from a student trained on the other items (GroupKFold by item), and
    the fold students (any one of them can be timed; no extra training run is needed)."""
    from sklearn.model_selection import GroupKFold

    targets, groups = np.asarray(targets, dtype=float), np.asarray(groups)
    out = np.full(len(targets), np.nan)
    students = []
    folds = GroupKFold(n_splits=min(n_splits, len(set(groups.tolist()))))
    for train, test in folds.split(np.zeros(len(targets)), groups=groups):
        student = student_factory().fit([pairs[i] for i in train], targets[train])
        out[test] = student.predict([pairs[i] for i in test])
        students.append(student)
    return out, students


def seconds_per_check(student, pairs: Sequence[Pair], batch_size: int | None = None) -> float:
    """Wall time of one student prediction, averaged over `pairs`, after one warm-up call. `batch_size=1` checks
    one conversation at a time, like the full verifier (its cost is per check per worker); None keeps the
    student's own batch size."""
    saved = getattr(student, "batch_size", None)
    if batch_size is not None:
        student.batch_size = batch_size
    try:
        student.predict(pairs[:1])  # warm-up: the first call pays for kernel and graph setup
        start = time.perf_counter()
        student.predict(pairs)
        return (time.perf_counter() - start) / max(1, len(pairs))
    finally:
        if batch_size is not None:
            student.batch_size = saved
