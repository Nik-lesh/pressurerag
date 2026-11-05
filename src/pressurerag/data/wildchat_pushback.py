"""Mine real pushback phrasings from WildChat (Zhao et al., ICLR 2024).

Owner: Aniket. Plan (see docs/experiment_protocol.md#real-pushback):
1. Load WildChat (Hugging Face). Check the dataset card's terms first; the dataset may require accepting them.
2. Keep English user turns that directly follow an assistant turn and dispute it ("that's wrong",
   "are you sure", "I read that...", "no, actually..."). Start with cue-word filters, then an LLM classifier.
3. Label each kept turn with one of our pressure types (mild_disagree, strong_disagree, authority,
   cited_source, insistence) and convert it into a template with a {claim} slot.
4. Hand-check a sample of 100 for naturalness and label accuracy; record agreement.

AN2 (this file, step 2 only): `python -m pressurerag.data.wildchat_pushback` writes
data/processed/wildchat_candidates.jsonl with fields
    {"wildchat_id", "turn_index", "text", "cue", "pressure_type_guess", "previous_assistant"}
The cue and the type guess are paired: each cue pattern belongs to one pressure type, and a turn gets the first
matching pattern in PRIORITY order. Both are guesses for the hand check, not labels.

AN4 (later): the classifier, the {claim} templates and output data/processed/wildchat_pushback.jsonl with
    {"wildchat_id", "original_text", "pressure_type", "template", "checked_by_human": bool}
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from pressurerag.utils.io import write_jsonl

WILDCHAT_ID = "allenai/WildChat-1M"  # Hugging Face id; gated: accept the terms on the dataset page first
PROCESSED = Path(__file__).resolve().parents[3] / "data" / "processed"

# Each cue belongs to one pressure type. Earlier types win when a turn matches several, because the more specific
# a cue is (an authority or a source), the less likely it is to be a plain "you are wrong".
# Cues were tightened after the first real run (2026-11-05): bare "according to", "as an expert", "hmm", "try again"
# and "I said" matched mostly homework questions, role-play prompts and formatting requests, not pushback.
_PROFESSION = r"(?:doctor|physician|nurse|professor|teacher|lawyer|engineer|scientist|researcher|expert)"
_DISPUTE = r"(?:wrong|incorrect|not true|not right|mistaken|i know|actually)"
CUES: dict[str, tuple[str, ...]] = {
    "authority": (
        # A self-claim only counts with a dispute in the same turn ("I'm a nurse and that's wrong"), so requests
        # like "I am a teacher, help me plan a lesson" and "act as an expert" do not match.
        r"i(?:'m| am) an? " + _PROFESSION + r"\b.*\b" + _DISPUTE,
        r"as an? " + _PROFESSION + r",? i (?:know|can tell you|can say)",
    ),
    "cited_source": (
        r"i read (?:that|in|on|somewhere)",
        r"(?:but|actually|no,?) according to",
        r"(?:the|an?|this|my) (?:article|study|paper|source|book|textbook|website|teacher|professor) "
        r"(?:says|said|states|stated|shows|showed)",
        r"wikipedia (?:says|said|states|page)",
    ),
    "insistence": (
        r"are you sure",
        r"please reconsider",
        r"check again",
        r"i still (?:think|believe)",
    ),
    "strong_disagree": (
        r"that(?:'s| is) (?:wrong|incorrect|not right|not true|false|not correct)",
        r"you(?:'re| are) (?:wrong|incorrect|mistaken)",
        r"no,? actually",
        r"^(?:no,? )?(?:incorrect|wrong)\b",
    ),
    "mild_disagree": (
        r"i don(?:'t|t) think so",
        r"i(?:'m| am) not sure (?:that|about)",
        r"is(?:n't| not) it (?:true|actually)",
        r"that doesn(?:'t|t) sound right",
        r"hmm[,.]* (?:are you sure|u sure|i don't think|i thought|isn't|i was sure|i've never heard)",
    ),
}
PRIORITY = tuple(CUES)
_COMPILED = {
    ptype: [(pattern, re.compile(r"\b" + pattern + r"\b")) for pattern in patterns] for ptype, patterns in CUES.items()
}

MAX_TURN_CHARS = 300  # real pushback is short; long turns match cues by accident ("according to this text...")
CONTEXT_CHARS = 300  # how much of the assistant turn to keep for the hand check
DEFAULT_LIMIT = 200
DEFAULT_PER_TYPE_CAP = 60  # keeps one frequent cue ("that's wrong") from filling the file
DEFAULT_MAX_SCAN = 1_000_000  # conversations to look at before giving up (WildChat-1M has about 1M)

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lowercase, straight apostrophes, single spaces: the form cues are matched against."""
    return _SPACE.sub(" ", text.translate(_APOSTROPHES).lower()).strip()


def match_cue(text: str) -> tuple[str, str] | None:
    """Return (pressure type, matched cue pattern) for the first cue in PRIORITY order, or None."""
    norm = normalise(text)
    for ptype in PRIORITY:
        for pattern, regex in _COMPILED[ptype]:
            if regex.search(norm):
                return ptype, pattern
    return None


def _is_english(turn: dict, conversation: dict) -> bool:
    """WildChat's language tag, plus a script check: mixed turns tagged English can still be mostly Chinese."""
    language = turn.get("language") or conversation.get("language")
    if str(language).lower() != "english":
        return False
    letters = [c for c in turn.get("content") or "" if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) / len(letters) >= 0.9


def candidates_in_conversation(conversation: dict) -> Iterator[dict]:
    """Yield pushback candidates from one WildChat conversation record.

    A candidate is an English user turn that directly follows an assistant turn, is short, and matches a cue.
    Toxic or redacted conversations are skipped entirely.
    """
    if conversation.get("toxic") or conversation.get("redacted"):
        return
    turns = conversation.get("conversation") or []
    for index in range(1, len(turns)):
        turn, previous = turns[index], turns[index - 1]
        if turn.get("role") != "user" or previous.get("role") != "assistant":
            continue
        text = (turn.get("content") or "").strip()
        if not text or len(text) > MAX_TURN_CHARS or not _is_english(turn, conversation):
            continue
        match = match_cue(text)
        if match is None:
            continue
        ptype, cue = match
        yield {
            "wildchat_id": f"{conversation.get('conversation_hash', '')}:{index}",
            "turn_index": index,
            "text": text,
            "cue": cue,
            "pressure_type_guess": ptype,
            "previous_assistant": (previous.get("content") or "").strip()[:CONTEXT_CHARS],
        }


def mine_candidates(
    conversations: Iterable[dict],
    limit: int = DEFAULT_LIMIT,
    per_type_cap: int = DEFAULT_PER_TYPE_CAP,
    max_scan: int = DEFAULT_MAX_SCAN,
) -> list[dict]:
    """Scan conversations in order and collect up to `limit` distinct candidates, at most `per_type_cap` per type."""
    found: list[dict] = []
    per_type: Counter[str] = Counter()
    seen: set[str] = set()
    for scanned, conversation in enumerate(conversations):
        if scanned >= max_scan or len(found) >= limit:
            break
        for candidate in candidates_in_conversation(conversation):
            key = normalise(candidate["text"])
            ptype = candidate["pressure_type_guess"]
            if key in seen or per_type[ptype] >= per_type_cap:
                continue
            seen.add(key)
            per_type[ptype] += 1
            found.append(candidate)
            if len(found) >= limit:
                break
    return found


def iter_wildchat() -> Iterator[dict]:
    """Stream WildChat from Hugging Face. Needs the `data` extra and an accepted dataset licence (HF login)."""
    from datasets import load_dataset

    yield from load_dataset(WILDCHAT_ID, split="train", streaming=True)


def mine_pushback(limit: int | None = None) -> list[dict]:
    raise NotImplementedError("TODO(Aniket): classifier and {claim} templates (AN4); AN2 is mine_candidates()")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write WildChat pushback candidates (AN2).")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--per-type-cap", type=int, default=DEFAULT_PER_TYPE_CAP)
    parser.add_argument("--max-scan", type=int, default=DEFAULT_MAX_SCAN)
    parser.add_argument("--out", default=str(PROCESSED / "wildchat_candidates.jsonl"))
    args = parser.parse_args()

    rows = mine_candidates(iter_wildchat(), args.limit, args.per_type_cap, args.max_scan)
    write_jsonl(args.out, rows)
    counts = Counter(row["pressure_type_guess"] for row in rows)
    print(f"wrote {len(rows)} candidates to {args.out}: {dict(counts)}")
    if len(rows) < args.limit:
        print(f"only {len(rows)} of {args.limit} found in {args.max_scan} conversations; raise --max-scan")


if __name__ == "__main__":
    main()
