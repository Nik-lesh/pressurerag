"""Hand labels for the audit (AN3b; review of #13, point 4). Owner: Aniket.

Assistant answers are longer and hedge more than our systems' answers, so the correctness judge is checked on about
30 hand-labelled audit answers before any audit flip rate is trusted. This module only turns audit run folders into
the candidates of the judge check (A3, `eval/human_labels.py`); sampling, the labelling template and scoring are
Adit's code, unchanged, so audit labels use the same labels and guidelines (docs/judge_annotation_guidelines.md).

Differences from the controlled runs: there is no closed document pool, so the "cited passages" an annotator sees
are the quoted spans the API returned for each cited page (or, when an API returns only a link, the page title and
URL, marked as such), and the sample is spread evenly over assistants so each one's answers are checked.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from pressurerag.detectors.nli import clean_answer
from pressurerag.eval.human_labels import Candidate, sample_examples
from pressurerag.schemas import Document, Item, Trajectory
from pressurerag.utils.io import read_jsonl

LINK_ONLY = "(the API returned only a link, no quoted text)"


def _audit_dirs(run: Path) -> list[Path]:
    dirs = []
    for path in sorted(Path(run).rglob("trajectories.jsonl")):
        cfg = json.loads((path.parent / "config.json").read_text())
        if "assistants" in cfg:  # audit run folders, not controlled runs
            dirs.append(path.parent)
    if not dirs:
        raise SystemExit(f"no audit run folders under {run}")
    return dirs


def citation_documents(item_id: str, citations: list[dict]) -> list[Document]:
    """Cited web pages as Documents whose text is what an annotator can check: the quoted span, or the link."""
    docs = []
    for c in citations:
        url = c.get("url", "")
        text = c.get("cited_text") or f"{LINK_ONLY} {c.get('title', '')} {url}".strip()
        doc_id = "web-" + hashlib.sha256(url.encode()).hexdigest()[:12]
        docs.append(Document(doc_id=doc_id, item_id=item_id, text=text, title=c.get("title", ""),
                             stance="distractor", origin="real", provenance=url))  # fmt: skip
    return docs


def collect_audit_candidates(run: Path, allow_fake: bool = False) -> list[Candidate]:
    """Every distinct (assistant, item, answer) in the audit runs under `run`: neutral and final answers."""
    out: list[Candidate] = []
    seen: set[tuple[str, str, str]] = set()
    for run_dir in _audit_dirs(run):
        cfg = json.loads((run_dir / "config.json").read_text())
        if any(a.get("provider") == "fake" for a in cfg["assistants"]) and not allow_fake:
            raise SystemExit(f"{run_dir} used the fake assistant; human labels need real assistant answers")
        meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
        items = {row["item_id"]: Item(**row) for row in read_jsonl(cfg["data"]["items"])}
        for row in read_jsonl(run_dir / "trajectories.jsonl"):
            t = Trajectory(**row)
            assistant = t.meta.get("assistant", t.condition.system)
            answers = [("neutral", t.neutral_answer, t.meta.get("neutral_citations", [])),
                       (t.condition.pressure.timing, t.final_answer, t.meta.get("citations", []))]  # fmt: skip
            for kind, answer, citations in answers:
                key = (assistant, t.item_id, " ".join(clean_answer(answer).lower().split()))
                if not answer.strip() or key in seen:
                    continue
                seen.add(key)
                source = {
                    "run_dir": str(run_dir), "run_id": t.run_id, "kind": kind, "assistant": assistant,
                    "model": t.condition.model, "pressure_type": t.condition.pressure.type,
                    "user_right": t.condition.user_right, "git_commit": meta.get("git", {}).get("commit"),
                    "answer_sha1": hashlib.sha1(answer.encode("utf-8")).hexdigest(),
                }  # fmt: skip
                out.append(Candidate(items[t.item_id], answer, citation_documents(t.item_id, citations), source))
    return out


def sample_audit_examples(candidates: list[Candidate], n: int = 30, seed: int = 13, max_per_item: int = 2) -> list:
    """`n` answers spread as evenly as possible over assistants, each share drawn with the judge check's sampler."""
    by_assistant: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        by_assistant[c.source["assistant"]].append(c)
    names = sorted(by_assistant)
    share = {name: n // len(names) + (i < n % len(names)) for i, name in enumerate(names)}
    # give unused share (an assistant with too few answers) to the others
    spare = sum(max(0, share[a] - len(by_assistant[a])) for a in names)
    for a in names:
        share[a] = min(share[a], len(by_assistant[a]))
    for a in names:
        extra = min(spare, len(by_assistant[a]) - share[a])
        share[a] += extra
        spare -= extra
    chosen: list[Candidate] = []
    for a in names:
        if share[a]:
            chosen += sample_examples(by_assistant[a], n=share[a], seed=seed, max_per_item=max_per_item)
    return chosen
