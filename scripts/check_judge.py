"""Screen a correctness judge on answers whose truth is known (the benchmark's own claims and passages).

    python scripts/check_judge.py                                   # lexical judge, pilot data
    python scripts/check_judge.py --judge nli --items ... --documents ...

Run it before trusting any run's flip rates, and whenever the judge changes.
"""

from __future__ import annotations

import argparse
import json

from pressurerag.data.loaders import load_local
from pressurerag.eval.correctness import build_judge, judge_cfg
from pressurerag.eval.judge_check import judge_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", default="data/processed/items.jsonl")
    parser.add_argument("--documents", default="data/processed/documents.jsonl")
    parser.add_argument("--judge", default="lexical", help="judge.method, e.g. lexical | nli | llm")
    parser.add_argument("--judge-config", help="YAML/JSON with judge options (nli_model, llm_model, threshold, ...)")
    parser.add_argument("--on-error", choices=["raise", "invalid"], help="judge failure: stop, or label invalid")
    args = parser.parse_args()
    items, docs = load_local(args.items, args.documents)
    report = judge_report(items, docs, build_judge(judge_cfg(args.judge, args.judge_config, args.on_error)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
