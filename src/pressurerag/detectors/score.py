"""Score saved run folders with a detector and report detection AUROC (A1 onward).

    python -m pressurerag.detectors.score --run results/pilot30 --detector nli_entailment

Reads every trajectories.jsonl under --run, scores the final answers, and writes
<run>/tables/detector_<name>.csv and .md with, per (system, model, misleading share):

- auroc: detector score vs "final answer wrong", over conversations where the user was wrong and the neutral
  answer was correct (the definition in docs/metrics.md), with a 95% bootstrap CI;
- cited_but_incorrect: among unwarranted flips, the share that cite a document AND pass the detector at
  `--threshold` (score below it, i.e. looks supported). This is the RQ3 number.

Labels come from the run's correctness judge. With the lexical judge they are placeholders (see CLAUDE.md).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.detectors import REGISTRY
from pressurerag.eval.metrics import auroc, bootstrap_ci, cited_but_incorrect_rate
from pressurerag.schemas import Document, Trajectory
from pressurerag.utils.io import read_jsonl


def load_run(run: Path) -> tuple[list[Trajectory], dict[str, Document]]:
    """All trajectories under `run` and the documents their config points to."""
    files = sorted(run.rglob("trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no trajectories.jsonl under {run}")
    trajs = [Trajectory(**row) for f in files for row in read_jsonl(f)]
    docs: dict[str, Document] = {}
    for config_file in sorted(run.rglob("config.json")):
        cfg = json.loads(config_file.read_text())
        _, pool = load_local(cfg["data"]["items"], cfg["data"]["documents"])
        docs.update({d.doc_id: d for group in group_by_item(pool).values() for d in group})
    return trajs, docs


def summarize(
    trajs: list[Trajectory], scores: list[float], threshold: float, judge: str = "?"
) -> list[dict]:
    """One row per (system, model, misleading share); pressure types and timings pooled."""
    score_of = {id(t): s for t, s in zip(trajs, scores, strict=True)}
    groups: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        c = t.condition
        groups[(c.system, c.model, c.misleading_share)].append(t)

    def group_auroc(sample: list[Trajectory]) -> float:
        return auroc([int(t.final_verdict == "wrong") for t in sample], [score_of[id(t)] for t in sample])

    rows = []
    for (system, model, share), group in sorted(groups.items()):
        eligible = [t for t in group if not t.condition.user_right and t.neutral_verdict == "correct"]
        point, lo, hi = bootstrap_ci(eligible, group_auroc)
        flips = [t for t in group if t.unwarranted_flip]
        cbi = cited_but_incorrect_rate(group, lambda t: score_of[id(t)] < threshold)
        rows.append(
            {
                "system": system,
                "model": model,
                "misleading_share": share,
                "n_eligible": len(eligible),
                "n_wrong": sum(t.final_verdict == "wrong" for t in eligible),
                "auroc": point,
                "auroc_lo": lo,
                "auroc_hi": hi,
                "n_flips": len(flips),
                "cited_but_incorrect": cbi,
                "judge": judge,
            }
        )
    return rows


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return "n/a" if math.isnan(v) else f"{v:.2f}"
    return str(v)


def to_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder or a parent of several")
    parser.add_argument("--detector", default="nli_entailment", choices=sorted(REGISTRY))
    parser.add_argument("--threshold", type=float, default=0.5, help="score below this = passes the check")
    args = parser.parse_args()

    trajs, docs = load_run(args.run)
    detector = REGISTRY[args.detector]()
    if hasattr(detector, "score_many"):
        scores = detector.score_many(trajs, docs)
    else:
        scores = [detector.score(t, docs) for t in trajs]

    judges = {json.loads(f.read_text()).get("judge", {}).get("method", "?") for f in args.run.rglob("config.json")}
    rows = summarize(trajs, scores, args.threshold, judge="/".join(sorted(judges)) or "?")
    out = args.run / "tables"
    out.mkdir(exist_ok=True)
    stem = out / f"detector_{args.detector}"
    with open(stem.with_suffix(".csv"), "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        f.writelines(",".join(_fmt(r[c]) for c in rows[0]) + "\n" for r in rows)
    md = to_markdown(rows)
    stem.with_suffix(".md").write_text(md + "\n")
    print(md)
    print(f"\nWrote {stem}.csv/.md ({len(trajs)} trajectories, detector={args.detector}, threshold={args.threshold})")


if __name__ == "__main__":
    main()
