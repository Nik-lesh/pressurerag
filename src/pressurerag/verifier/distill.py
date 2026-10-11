"""Distil the full verifier into one small, fast classifier (proposal C4). Owner: Vishnu.

TODO(Vishnu): build (conversation, final answer, cited docs) -> trust-score training pairs from the dev split,
fine-tune a small model (e.g. DeBERTa-v3 or a ~1B LM with LoRA), and report AUROC vs the full verifier
(success criterion: within 0.03) plus cost per check.
"""

from __future__ import annotations


def train_distilled_verifier(train_path: str, out_dir: str) -> None:
    raise NotImplementedError("TODO(Vishnu): distilled verifier")
