"""Draw answers from finished runs and write the blank human-labelling template for the judge check (A3).

    python scripts/prepare_judge_annotation.py --run results/pilot --n 50 --out data/annotations/judge_check_50

Writes <out>.jsonl (canonical), <out>.csv (the same rows for a spreadsheet) and <out>.sources.jsonl (which
run and condition each example came from; annotators should not open it). Label fields are left empty:
fill them in by hand following docs/judge_annotation_guidelines.md, then run scripts/eval_judge.py.
Refuses runs made with the fake model, and refuses to overwrite an existing template.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pressurerag.eval.human_labels import (
    DEFAULT_QUOTAS,
    collect_candidates,
    sample_examples,
    to_rows,
    write_annotation_files,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder or a parent of several")
    parser.add_argument("--out", type=Path, default=Path("data/annotations/judge_check_50"), help="file stem")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-per-item", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="overwrite an existing template")
    parser.add_argument("--allow-fake", action="store_true", help="tests and demos only: accept fake-model runs")
    args = parser.parse_args()

    candidates = collect_candidates(args.run, allow_fake=args.allow_fake)
    sample = sample_examples(
        candidates, n=args.n, seed=args.seed, quotas=DEFAULT_QUOTAS, max_per_item=args.max_per_item
    )
    if len(sample) < args.n:
        print(f"warning: only {len(sample)} distinct answers available (asked for {args.n})")
    rows, sources = to_rows(sample)
    for path in write_annotation_files(args.out, rows, sources, force=args.force):
        print(f"wrote {path}")
    kinds = {k: sum(s["kind"] == k for s in sources) for k in sorted({s["kind"] for s in sources})}
    print(f"{len(rows)} examples from {len(candidates)} distinct answers; by kind: {kinds}")


if __name__ == "__main__":
    main()
