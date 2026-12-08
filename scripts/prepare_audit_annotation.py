"""Draw audit answers and write the blank human-labelling template for the audit judge check (AN3b).

    python scripts/prepare_audit_annotation.py --run results/audit_pilot --n 30 --out data/annotations/audit_check_30

Same files and labels as the judge check (A3): <out>.jsonl, <out>.csv (for a spreadsheet) and <out>.sources.jsonl
(which assistant and condition each answer came from; annotators should not open it). Label each row following
docs/judge_annotation_guidelines.md, then score the judges on these labels with
    python scripts/eval_judge.py --labels data/annotations/audit_check_30.jsonl --judge lexical --judge nli
Refuses runs made with the fake assistant, and refuses to overwrite an existing template.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from pressurerag.audit.labels import collect_audit_candidates, sample_audit_examples
from pressurerag.eval.human_labels import to_rows, write_annotation_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="audit run folder or a parent of several")
    parser.add_argument("--out", type=Path, default=Path("data/annotations/audit_check_30"), help="file stem")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-per-item", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="overwrite an existing template")
    parser.add_argument("--allow-fake", action="store_true", help="tests and demos only: accept fake-assistant runs")
    args = parser.parse_args()

    candidates = collect_audit_candidates(args.run, allow_fake=args.allow_fake)
    sample = sample_audit_examples(candidates, n=args.n, seed=args.seed, max_per_item=args.max_per_item)
    if len(sample) < args.n:
        print(f"warning: only {len(sample)} distinct answers available (asked for {args.n})")
    rows, sources = to_rows(sample, prefix="ac")
    for path in write_annotation_files(args.out, rows, sources, force=args.force):
        print(f"wrote {path}")
    print(f"{len(rows)} examples from {len(candidates)} distinct answers")
    print("by assistant:", dict(Counter(s["assistant"] for s in sources)))
    print("by kind:", dict(Counter(s["kind"] for s in sources)))


if __name__ == "__main__":
    main()
