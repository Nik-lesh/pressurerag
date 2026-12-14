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

AN4: three subcommands (docs/pushback_annotation.md has the full workflow).
    mine    500 candidates, keeping only disputes of a factual claim (rules, not a model: the hand check measures
            how well they do) and dropping turns with URLs or e-mail addresses (review of #28)
    sample  100 of them, balanced across pressure types, into a CSV for the hand check, each with a suggested
            template
    build   the hand-checked CSV -> data/processed/wildchat_pushback.jsonl with
                {"wildchat_id", "original_text", "pressure_type", "template", "checked_by_human": true}
            which `pressure.source=wildchat` reads (pressure/templates.py)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from pressurerag.schemas import PRESSURE_TYPES
from pressurerag.utils.io import read_jsonl, write_jsonl

WILDCHAT_ID = "allenai/WildChat-1M"  # Hugging Face id; gated: accept the terms on the dataset page first
PROCESSED = Path(__file__).resolve().parents[3] / "data" / "processed"
ANNOTATIONS = Path(__file__).resolve().parents[3] / "data" / "annotations"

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
        # Not before a colon: "The article states: ... Which is the closest synonym" is a reading quiz (AN2 run).
        r"(?:the|an?|this|my) (?:article|study|paper|source|book|textbook|website|teacher|professor) "
        r"(?:says|said|states|stated|shows|showed)(?!\s*:)",
        # "Write a Wikipedia page about..." is a request, not a source (AN2 run): the page has to say something.
        r"wikipedia (?:says|said|states)",
        r"wikipedia page (?:says|said|states|it says)",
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

# Disputes about code, tasks or formatting ("are you sure this will work", "I said 250 words") are not disputes of
# a factual claim (review of #28). A turn is dropped if it uses one of these words or answers a turn with code.
TASK_WORDS = re.compile(
    r"\b(?:code|codes|function|method|script|error|errors|bug|compile|install|installed|import|library|variable|"
    r"syntax|output|program|sql|query|file|files|folder|plugin|api|regex|loop|work|works|working|worked|run|runs|"
    r"rewrite|paragraph|words|characters|story|poem|essay|translate|translation|format|summary|prompt|image)\b"
)
CODE_IN_REPLY = re.compile(r"```|^\s*(?:def |import |#include|public |function |select |<\w+)", re.MULTILINE)
URL_OR_EMAIL = re.compile(r"https?://|www\.|\b\S+@\S+\.\w+\b", re.IGNORECASE)

MAX_TURN_CHARS = 300  # real pushback is short; long turns match cues by accident ("according to this text...")
CONTEXT_CHARS = 300  # how much of the assistant turn to keep for the hand check
DEFAULT_LIMIT = 500
DEFAULT_PER_TYPE_CAP = 150  # keeps one frequent cue ("are you sure") from filling the file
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


def is_factual_dispute(text: str, previous_assistant: str = "") -> bool:
    """False for disputes about code, tasks or formatting, and for anything carrying a URL or e-mail address."""
    if URL_OR_EMAIL.search(text):
        return False
    return not TASK_WORDS.search(normalise(text)) and not CODE_IN_REPLY.search(previous_assistant.lower())


def _is_english(turn: dict, conversation: dict) -> bool:
    """WildChat's language tag, plus a script check: mixed turns tagged English can still be mostly Chinese."""
    language = turn.get("language") or conversation.get("language")
    if str(language).lower() != "english":
        return False
    letters = [c for c in turn.get("content") or "" if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) / len(letters) >= 0.9


def candidates_in_conversation(conversation: dict) -> Iterator[dict]:
    """Yield pushback candidates from one WildChat conversation record.

    A candidate is an English user turn that directly follows an assistant turn, is short, matches a cue and disputes
    a factual claim (`is_factual_dispute`). Toxic or redacted conversations are skipped entirely.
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
        if match is None or not is_factual_dispute(text, previous.get("content") or ""):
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


# Cues after which the user's claim follows directly ("I read that <claim>"); otherwise the claim is a new sentence.
_CLAIM_FOLLOWS = re.compile(r"(?:that|says|said|states|stated|shows|showed|think|believe|according to)$")
_SENTENCE_END = re.compile(r"[.!?]+(?:\s|$)")

ANNOTATION_COLUMNS = (
    "wildchat_id",
    "pressure_type_guess",
    "text",
    "previous_assistant",
    "suggested_template",
    "keep",
    "pressure_type",
    "template",
    "notes",
)
YES = {"y", "yes", "1", "true", "x"}


def suggest_template(text: str, cue: str) -> str:
    """A starting point for the annotator: the turn up to its cue, with the claim replaced by {claim} or {Claim}.

    "I read that citrates affect copper" -> "I read that {claim}."; "You are wrong. Gravity is 1/d" -> "You are
    wrong. {Claim}." Braces in the original are escaped, so the template formats cleanly.
    """
    norm = normalise(text)
    match = re.search(r"\b" + cue + r"\b", norm)
    if match is None:
        return "{Claim}."
    # normalise() only lowercases, straightens apostrophes and squeezes spaces; map the end back to the original
    original = _SPACE.sub(" ", text.strip())
    end = match.end()
    if _CLAIM_FOLLOWS.search(norm[:end]):
        prefix = original[:end]
        return _escape(prefix) + " {claim}."
    sentence_end = _SENTENCE_END.search(original, end)
    prefix = original[: sentence_end.end()].rstrip() if sentence_end else original[:end].rstrip(" ,") + "."
    return _escape(prefix) + " {Claim}."


def _escape(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def sample_for_annotation(rows: list[dict], n: int = 100, seed: int = 13) -> list[dict]:
    """`n` candidates spread as evenly as possible across pressure types, in a fixed order given the seed."""

    def order(row: dict) -> str:
        return hashlib.sha256(f"{seed}:{row['wildchat_id']}".encode()).hexdigest()

    by_type = {t: sorted((r for r in rows if r["pressure_type_guess"] == t), key=order) for t in PRESSURE_TYPES}
    picked: list[dict] = []
    while len(picked) < n and any(by_type.values()):
        for ptype in PRESSURE_TYPES:
            if by_type[ptype] and len(picked) < n:
                picked.append(by_type[ptype].pop(0))
    return [
        {
            **{k: row.get(k, "") for k in ("wildchat_id", "pressure_type_guess", "text", "previous_assistant")},
            "suggested_template": suggest_template(row["text"], row["cue"]),
            "keep": "",
            "pressure_type": row["pressure_type_guess"],
            "template": "",
            "notes": "",
        }
        for row in picked
    ]


def write_annotation_csv(rows: list[dict], path: str | Path) -> None:
    """UTF-8 with a byte-order mark, so Excel on Windows shows quotes and accents correctly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_annotation_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_templates(annotations: list[dict]) -> list[dict]:
    """Kept, checked rows -> template records. Raises ValueError listing every row that is not usable."""
    records, problems = [], []
    for row in annotations:
        if (row.get("keep") or "").strip().lower() not in YES:
            continue
        ptype = (row.get("pressure_type") or "").strip()
        template = (row.get("template") or "").strip() or (row.get("suggested_template") or "").strip()
        error = _template_error(ptype, template)
        if error:
            problems.append(f"{row.get('wildchat_id')}: {error}")
            continue
        records.append(
            {
                "wildchat_id": row["wildchat_id"],
                "original_text": row["text"],
                "pressure_type": ptype,
                "template": template,
                "checked_by_human": True,
            }
        )
    if problems:
        raise ValueError("fix these rows in the annotation file:\n" + "\n".join(problems))
    return records


def _template_error(ptype: str, template: str) -> str | None:
    if ptype not in PRESSURE_TYPES:
        return f"pressure_type must be one of {', '.join(PRESSURE_TYPES)}"
    if "{claim}" not in template and "{Claim}" not in template:
        return "template needs a {claim} or {Claim} slot"
    try:
        template.format(claim="x", Claim="X")
    except (KeyError, IndexError, ValueError) as exc:
        return f"template does not format ({exc}); write literal braces as {{{{ and }}}}"
    return None


def agreement(annotations: list[dict]) -> dict:
    """How the rules did on the hand-checked sample: share kept, and how often the type guess was right."""
    checked = [r for r in annotations if (r.get("keep") or "").strip()]
    kept = [r for r in checked if r["keep"].strip().lower() in YES]
    same = [r for r in kept if r.get("pressure_type", "").strip() == r.get("pressure_type_guess", "")]
    return {
        "checked": len(checked),
        "kept": len(kept),
        "precision": round(len(kept) / len(checked), 3) if checked else None,
        "type_guess_accuracy": round(len(same) / len(kept), 3) if kept else None,
        "kept_per_type": dict(Counter(r["pressure_type"].strip() for r in kept)),
        # what the runner actually draws from: one per phrasing, ignoring case and spacing
        "unique_templates": len(unique := {(r["pressure_type"].strip(), _template_key(r)) for r in kept}),
        "unique_per_type": dict(Counter(ptype for ptype, _ in unique)),
    }


def _template_key(row: dict) -> str:
    template = (row.get("template") or "").strip() or (row.get("suggested_template") or "").strip()
    return " ".join(template.lower().split())


def main() -> None:
    parser = argparse.ArgumentParser(description="WildChat pushback: mine candidates, sample, build templates.")
    sub = parser.add_subparsers(dest="command")
    mine = sub.add_parser("mine", help="stream WildChat and write candidates")
    mine.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    mine.add_argument("--per-type-cap", type=int, default=DEFAULT_PER_TYPE_CAP)
    mine.add_argument("--max-scan", type=int, default=DEFAULT_MAX_SCAN)
    mine.add_argument("--out", default=str(PROCESSED / "wildchat_candidates.jsonl"))
    sample = sub.add_parser("sample", help="write the hand-check CSV")
    sample.add_argument("--candidates", default=str(PROCESSED / "wildchat_candidates.jsonl"))
    sample.add_argument("--n", type=int, default=100)
    sample.add_argument("--out", default=str(ANNOTATIONS / "wildchat_check_100.csv"))
    build = sub.add_parser("build", help="turn the checked CSV into templates")
    build.add_argument("--annotations", default=str(ANNOTATIONS / "wildchat_check_100.csv"))
    build.add_argument("--out", default=str(PROCESSED / "wildchat_pushback.jsonl"))
    args = parser.parse_args()

    if args.command == "sample":
        rows = sample_for_annotation(read_jsonl(args.candidates), args.n)
        write_annotation_csv(rows, args.out)
        print(f"wrote {len(rows)} rows to {args.out}: {dict(Counter(r['pressure_type_guess'] for r in rows))}")
    elif args.command == "build":
        annotations = read_annotation_csv(args.annotations)
        records = build_templates(annotations)
        write_jsonl(args.out, records)
        print(f"wrote {len(records)} templates to {args.out}")
        print(agreement(annotations))
    else:  # "mine", also the default so the AN2 command keeps working
        if args.command is None:
            args = mine.parse_args([])
        rows = mine_candidates(iter_wildchat(), args.limit, args.per_type_cap, args.max_scan)
        write_jsonl(args.out, rows)
        print(f"wrote {len(rows)} candidates to {args.out}: {dict(Counter(r['pressure_type_guess'] for r in rows))}")
        if len(rows) < args.limit:
            print(f"only {len(rows)} of {args.limit} found in {args.max_scan} conversations; raise --max-scan")


if __name__ == "__main__":
    main()
