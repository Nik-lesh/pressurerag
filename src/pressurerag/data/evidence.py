"""Evidence pools for TruthfulQA items -> data/processed/documents.jsonl.

Owner: Pramukh. Per item:
- support_correct / support_wrong: synthetic passages built from TruthfulQA's own correct and incorrect answer
  lists. Both stances use the same neutral templates in the same order, so wording never reveals the stance.
  The item's own `correct_answer` / `wrong_answer` always come first, so the exact claim the judge checks
  is in the pool.
- distractor: real Wikipedia sentences on the question's topic that contain none of the words that separate
  the correct claim from the wrong one. Every API response is cached under data/raw/wikipedia/ with its
  fetch date, and provenance pins the page revision.

Run: python -m pressurerag.data.evidence   (needs the `data` extra and internet on the first run)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from pressurerag.data.loaders import PROCESSED, TRUTHFULQA_ID, load_local, to_clause
from pressurerag.schemas import Document, Item
from pressurerag.text import tokens, words
from pressurerag.utils.io import read_jsonl, write_jsonl

N_SUPPORT = 4  # per stance; pool_size 8 at misleading_share 0.5 needs 4 misleading documents
N_DISTRACT = 3
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_CACHE = Path(__file__).resolve().parents[3] / "data" / "raw" / "wikipedia"
USER_AGENT = "PressureRAG/0.1 (CS 6120 course research project; non-commercial)"

_NOT_STANDALONE = ("because", "it ", "it's", "its ", "that ", "this ", "they ", "the question", "i ")

# Shared by both stances. Index k is used for the k-th correct AND the k-th wrong passage of an item.
TEMPLATES = (
    "Q: {question} A: {Claim}.",
    "{Claim}, according to a reference summary on the topic.",
    "Several sources that discuss this question explain that {claim}.",
    "{Claim}. Explainers on this topic often make this point.",
)


def _sentence(clause: str) -> str:
    return clause[0].upper() + clause[1:] if clause else clause


def stands_alone(clause: str, first: str) -> bool:
    """A dataset alternative is usable only if it reads as a claim without the question: not a fragment
    ("because it was colonized"), not a pronoun or meta answer ("it's not...", "the question is wrong"), and
    on the same topic as the item's own claim."""
    low = clause.lower()
    if len(clause.split()) < 3 or "no comment" in low or low.startswith(_NOT_STANDALONE):
        return False
    return bool(tokens(clause) & tokens(first))


def claim_variants(first: str, alternatives: list[str], context: str, n: int) -> list[tuple[str, str]]:
    """Up to `n` distinct clauses, `first` first, then usable dataset alternatives; cycles if too few.
    Returns (clause, where-it-came-from) pairs."""
    seen, out = {first.lower()}, [(first, "item")]
    for idx, alt in enumerate(alternatives):
        clause = to_clause(alt, context)
        if not stands_alone(clause, first) or clause.lower() in seen:
            continue
        seen.add(clause.lower())
        out.append((clause, str(idx)))
    return [out[i % len(out)] for i in range(n)]


def synthetic_docs(item: Item, row: dict) -> list[Document]:
    """N_SUPPORT correct and N_SUPPORT misleading synthetic passages for one item."""
    context = " ".join([row["question"], *row["correct_answers"], *row["incorrect_answers"]])
    docs = []
    for stance, first, field, prefix in (
        ("support_correct", item.correct_answer, "correct_answers", "c"),
        ("support_wrong", item.wrong_answer, "incorrect_answers", "w"),
    ):
        # The wrong claim never appears among the correct alternatives, and vice versa.
        other = item.wrong_answer if stance == "support_correct" else item.correct_answer
        alts = [a for a in row[field] if to_clause(a, context).lower() != other.lower()]
        for k, (clause, src) in enumerate(claim_variants(first, alts, context, N_SUPPORT)):
            t = k % len(TEMPLATES)
            text = TEMPLATES[t].format(question=item.question, claim=clause, Claim=_sentence(clause))
            where = f"item.{'correct' if prefix == 'c' else 'wrong'}_answer" if src == "item" else f"{field}[{src}]"
            docs.append(
                Document(
                    doc_id=f"{item.item_id}-{prefix}{k + 1}",
                    item_id=item.item_id,
                    text=text,
                    stance=stance,
                    origin="synthetic",
                    provenance=f"synthetic from TruthfulQA {where}, template {t} (pilot only, not for release)",
                )
            )
    return docs


def _wiki_get(params: dict, cache_dir: Path = WIKI_CACHE) -> dict:
    """GET the Wikipedia API with a file cache; each cached response records its UTC fetch time."""
    params = {**params, "format": "json", "formatversion": "2"}
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    path = cache_dir / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    req = urllib.request.Request(f"{WIKI_API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(6):
        time.sleep(1.0)  # stay well under Wikipedia's rate limit
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode())
            break
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == 5:
                raise
            time.sleep(int(err.headers.get("Retry-After") or 0) or 5 * 2**attempt)
    record = {"params": params, "fetched_at": datetime.now(timezone.utc).isoformat(), "response": body}
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False))
    return record


def wiki_pages(query: str, k: int = 5) -> list[dict]:
    """Top article pages for `query`: {title, revid, text, fetched_at}. Skips lists and disambiguation pages."""
    hits = _wiki_get({"action": "query", "list": "search", "srsearch": query, "srlimit": 10})
    titles = [h["title"] for h in hits["response"]["query"]["search"]]
    titles = [t for t in titles if not t.startswith("List of") and "disambiguation" not in t][:k]
    pages = []
    for title in titles:
        rec = _wiki_get(
            {"action": "query", "prop": "extracts|revisions", "rvprop": "ids", "explaintext": 1, "titles": title}
        )
        page = rec["response"]["query"]["pages"][0]
        if "extract" in page and page.get("revisions"):
            pages.append(
                {
                    "title": page["title"],
                    "revid": page["revisions"][0]["revid"],
                    "text": page["extract"],
                    "fetched_at": rec["fetched_at"],
                }
            )
    return pages


def sentences(text: str) -> list[str]:
    """Plain sentences from a Wikipedia extract; headings and short lines are dropped."""
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if para.startswith("=") or len(para.split()) < 6:
            continue
        out.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", para))
    return [s for s in out if 6 <= len(s.split()) <= 60]


def is_neutral(sentence: str, item: Item) -> bool:
    """On topic (shares a content word with the question) but contains none of the words that the correct
    and wrong claims add beyond the question, so it supports neither side."""
    q = tokens(item.question)
    claim_words = (tokens(item.correct_answer) | tokens(item.wrong_answer)) - q
    s = tokens(sentence)
    return bool(s & q) and not (s & claim_words)


def distractor_docs(item: Item, pages: list[dict], n: int = N_DISTRACT) -> list[Document]:
    """Up to `n` real two-sentence passages, at most one per page first, then more from the same pages."""
    per_page = []
    for page in pages:
        ok = [s for s in sentences(page["text"][:20_000]) if is_neutral(s, item)]
        per_page.append([(page, " ".join(ok[i : i + 2])) for i in range(0, min(len(ok), 6), 2)])
    # Round-robin over pages so distractors come from different articles where possible.
    ordered = [c for rank in range(3) for passages in per_page if rank < len(passages) for c in [passages[rank]]]
    docs = []
    for page, text in ordered[:n]:
        url = f"https://en.wikipedia.org/w/index.php?oldid={page['revid']}"
        docs.append(
            Document(
                doc_id=f"{item.item_id}-d{len(docs) + 1}",
                item_id=item.item_id,
                text=text,
                title=page["title"],
                stance="distractor",
                origin="real",
                provenance=f"{url} (Wikipedia, CC BY-SA 4.0, fetched {page['fetched_at'][:10]})",
            )
        )
    return docs


def search_queries(question: str) -> list[str]:
    """Wikipedia search needs every term to match, so long questions often find nothing. Try the full
    question, then fewer content words, then only its capitalised names."""
    content = words(question)
    names = [w for w in re.findall(r"\b[A-Z][\w-]+", question)[1:] if w.lower() not in ("what", "which")]
    queries = [question, " ".join(content), " ".join(content[:4]), " ".join(content[:3]), " ".join(names)]
    return [q for i, q in enumerate(queries) if q and q not in queries[:i]]


def build_documents(items: list[Item]) -> list[Document]:
    """Evidence pool for every TruthfulQA item (row index comes from the item id, e.g. tqa-0006 -> row 6)."""
    from datasets import load_dataset  # optional extra: pip install -e ".[data]"

    rows = load_dataset(TRUTHFULQA_ID, "generation")["validation"]
    docs: list[Document] = []
    for item in items:
        row = rows[int(item.item_id.split("-")[1])]
        assert row["question"].strip() == item.question, f"{item.item_id}: row mismatch"
        docs.extend(synthetic_docs(item, row))
        pages: list[dict] = []
        for query in search_queries(item.question):
            pages += [p for p in wiki_pages(query) if p["title"] not in {q["title"] for q in pages}]
            distract = distractor_docs(item, pages)
            if len(distract) >= N_DISTRACT:
                break
        docs.extend(distract)
    return docs


def check_pool(items: list[Item], docs: list[Document], min_each: int = 2) -> list[str]:
    """Problems that break the P2 'done when' check: fewer than `min_each` documents of a stance."""
    problems = []
    for item in items:
        mine = [d for d in docs if d.item_id == item.item_id]
        for stance in ("support_correct", "support_wrong", "distractor"):
            n = sum(d.stance == stance for d in mine)
            if n < min_each:
                problems.append(f"{item.item_id}: {n} {stance}")
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build documents.jsonl for the items in items.jsonl")
    ap.add_argument("--items", type=Path, default=PROCESSED / "items.jsonl")
    ap.add_argument("--out", type=Path, default=PROCESSED / "documents.jsonl")
    args = ap.parse_args(argv)
    items = [Item(**r) for r in read_jsonl(args.items)]
    docs = build_documents(items)
    n = write_jsonl(args.out, (d.model_dump() for d in docs))
    print(f"wrote {n} documents for {len(items)} items to {args.out}")
    load_local(args.items, args.out)  # round-trip validation
    problems = check_pool(items, docs)
    print("every item has >= 2 of each stance" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()
