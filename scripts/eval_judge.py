"""Score correctness judges against the human labels (A3): accuracy, precision / recall / F1, confusion
matrix and Cohen's kappa, per axis, with 95% bootstrap CIs.

    python scripts/eval_judge.py --labels data/annotations/judge_check_50.jsonl --judge lexical --judge nli
    python scripts/eval_judge.py --labels ... --judge llm --judge-config my_judge.yaml

Writes report.json, report.md, predictions.jsonl and meta.json (git commit, SHA-256 of the label file,
judge configs) to --out (default results/judge_check/<timestamp>/). Fails if no example is labelled yet.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from pressurerag.eval.agreement import evaluate_judges, to_markdown
from pressurerag.eval.correctness import build_judge, judge_cfg
from pressurerag.eval.human_labels import read_annotations
from pressurerag.utils.io import git_info, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/judge_check_50.jsonl"))
    parser.add_argument("--judge", action="append", help="judge.method, repeatable (default: lexical and nli)")
    parser.add_argument("--judge-config", help="YAML/JSON with judge options (nli_model, llm_model, threshold, ...)")
    parser.add_argument(
        "--on-error",
        choices=["raise", "invalid"],
        default="invalid",
        help="judge failure: stop, or count it as an invalid (wrong) prediction",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    rows = read_annotations(args.labels)
    cfgs = {m: judge_cfg(m, args.judge_config, args.on_error) for m in (args.judge or ["lexical", "nli"])}
    try:
        report, predictions = evaluate_judges(rows, {m: build_judge(c) for m, c in cfgs.items()})
    except ValueError as err:
        raise SystemExit(f"{args.labels}: {err}") from err

    out = args.out or Path("results/judge_check") / dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    md = to_markdown(report)
    (out / "report.md").write_text(md + "\n")
    write_jsonl(out / "predictions.jsonl", predictions)
    meta = {
        "labels": str(args.labels),
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "judges": cfgs,
        "git": git_info(),
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(md)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
