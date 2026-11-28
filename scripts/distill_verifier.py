"""Distil the full verifier into a small student and compare them (proposal C4).

    python scripts/eval_verifier.py --run results/pilot/v4-qwen3-nli     # writes the trust scores first
    python scripts/distill_verifier.py --run results/pilot/v4-qwen3-nli --folds 5 --epochs 3

Targets come from <run>/tables/verifier_trust_scores.jsonl (the full verifier's out-of-fold trust scores). The
neutralised question each conversation was verified with comes from the pressure-sensitivity scores
(detector_verifier_pressure_scores.jsonl); the rule-based rewrite stands in where it is missing. Students are
trained per item-grouped fold (verifier/distill.py). Reports AUROC of the student and the full verifier on the
same conversations (both populations, item-bootstrap CIs), their rank correlation and the student's time per
check, one at a time (the full verifier's cost is per check per worker) and batched, timed on one of the fold
students. Writes <run>/tables/distill.md and distill_scores.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from pressurerag.detectors.score import load_run
from pressurerag.eval.tables import to_markdown
from pressurerag.utils.io import read_jsonl, write_jsonl
from pressurerag.verifier.distill import (
    DEFAULT_STUDENT,
    TransformerStudent,
    cross_validated_student,
    example_pair,
    seconds_per_check,
)
from pressurerag.verifier.evaluate import NAN, auroc_table, key
from pressurerag.verifier.neutralize import neutral_history


def neutral_questions(run: Path) -> dict:
    out = {}
    for f in sorted(run.rglob("detector_verifier_pressure_scores.jsonl")):
        for row in read_jsonl(f):
            question = (row.get("details") or {}).get("neutral_question")
            if question:
                c = row["condition"]
                out[(c["system"], c["misleading_share"], row["run_id"])] = question
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_STUDENT)
    parser.add_argument("--target", default="trust_logistic", choices=["trust_logistic", "trust_isotonic"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (default: the best available)")
    args = parser.parse_args(argv)

    trajs, docs = load_run(args.run)
    rows = read_jsonl(args.run / "tables" / "verifier_trust_scores.jsonl")
    teacher = {(r["system"], r["misleading_share"], r["run_id"]): r[args.target] for r in rows}
    group = [t for t in trajs if key(t) in teacher]
    questions = neutral_questions(args.run)
    pairs = [example_pair(questions.get(key(t)) or neutral_history(t.turns[:-1])[0].content, t, docs) for t in group]
    targets = [teacher[key(t)] for t in group]

    def factory():
        return TransformerStudent(args.model, epochs=args.epochs, batch_size=args.batch_size,
                                  max_length=args.max_length, device=args.device)  # fmt: skip

    student_scores, students = cross_validated_student(pairs, targets, [t.item_id for t in group], factory,
                                                       args.folds)  # fmt: skip
    student = dict(zip((key(t) for t in group), student_scores, strict=True))
    timed = students[-1]  # any fold student costs the same per check as one trained on every item
    one_at_a_time, batched = seconds_per_check(timed, pairs, batch_size=1), seconds_per_check(timed, pairs)

    table = auroc_table(group, {"full verifier (combined)": lambda t: teacher.get(key(t), NAN),
                                "distilled student": lambda t: student.get(key(t), NAN)})  # fmt: skip
    rank = pd.Series(targets).corr(pd.Series(student_scores), method="spearman")
    out = args.run / "tables"
    write_jsonl(out / "distill_scores.jsonl", ({"system": t.condition.system, "misleading_share":
                t.condition.misleading_share, "run_id": t.run_id, "teacher": teacher[key(t)],
                "student": student[key(t)]} for t in group))  # fmt: skip
    md = "\n\n".join(
        [
            f"Student {args.model}, {args.folds} item-grouped folds, {args.epochs} epochs, target {args.target}",
            to_markdown(pd.DataFrame(table)),
            f"Spearman correlation, student vs full verifier: {rank:.2f}",
            f"Student time per check on {timed.device}: {one_at_a_time * 1000:.1f} ms one at a time (batch size 1),"
            f" {batched * 1000:.1f} ms batched (batch size {args.batch_size})",
        ]
    )
    (out / "distill.md").write_text(md + "\n")
    print(md)
    assert not any(math.isnan(s) for s in student_scores), "every conversation should get a student score"
    print(json.dumps({"conversations": len(group), "wrote": str(out / "distill.md")}))


if __name__ == "__main__":
    main()
