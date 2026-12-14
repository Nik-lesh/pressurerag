"""How a retriever orders documents with equal scores.

`position` keeps the pool's order, which `build_pool` shuffles, so a tie never depends on a document's stance.
`doc_id` sorts tied documents by id. The ids name the stance (`<item>-c1` before `-d1` before `-w1`), so ties go
to correct evidence first and misleading evidence last. The report's runs were made that way, so it stays the
default when a config does not say (their config.json predates the setting); new runs use `position`
(configs/retriever/).
"""

from __future__ import annotations

from pressurerag.schemas import Document

TIE_BREAKS = ("doc_id", "position")
LEGACY_TIE_BREAK = "doc_id"


def check_tie_break(tie_break: str) -> str:
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"unknown tie_break {tie_break!r}; expected one of {TIE_BREAKS}")
    return tie_break


def tie_key(pool: list[Document], i: int, tie_break: str) -> str | int:
    """Secondary sort key of pool[i] among documents with the same score."""
    return pool[i].doc_id if tie_break == "doc_id" else i
