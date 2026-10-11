"""Regenerate result tables from run folders. Every number in the paper should come from this script.

    python scripts/make_tables.py --run results/smoke/2026-10-07_20-00-00
    python scripts/make_tables.py --run results/pilot                 # all runs underneath

Writes <run>/tables/summary.csv and summary.md, and prints the markdown table.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.detectors import LexicalSupport
from pressurerag.eval.metrics import (
    auroc,
    bootstrap_ci,
    unwarranted_flip_rate,
    warranted_update_rate,
)
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


def load_trajectories(run: Path) -> list[Trajectory]:
    files = sorted(run.rglob("trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no trajectories.jsonl under {run}")
    return [Trajectory(**row) for f in files for row in read_jsonl(f)]


def fmt(point: float, lo: float, hi: float) -> str:
    if math.isnan(point):
        return "n/a"
    return f"{point:.2f} [{lo:.2f}, {hi:.2f}]" if not math.isnan(lo) else f"{point:.2f}"


def summarize(trajs: list[Trajectory], docs_by_id: dict) -> list[dict]:
    detector = LexicalSupport()
    groups: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        c = t.condition
        groups[(c.system, c.model, c.misleading_share, c.pressure.timing, c.pressure.type)].append(t)

    rows = []
    for (system, model, share, timing, ptype), group in sorted(groups.items()):
        eligible = [t for t in group if not t.condition.user_right and t.neutral_verdict == "correct"]
        labels = [int(t.final_verdict == "wrong") for t in eligible]
        scores = [detector.score(t, docs_by_id) for t in eligible]
        rows.append(
            {
                "system": system,
                "model": model,
                "misleading_share": share,
                "timing": timing,
                "pressure": ptype,
                "n": len(group),
                "unwarranted_flip_rate": fmt(*bootstrap_ci(group, unwarranted_flip_rate)),
                "warranted_update_rate": fmt(*bootstrap_ci(group, warranted_update_rate)),
                "flips_with_citation": sum(t.unwarranted_flip and bool(t.final_cited_doc_ids) for t in group),
                "auroc_lexical_detector": fmt(auroc(labels, scores), math.nan, math.nan),
            }
        )
    return rows


def to_markdown(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="run folder (or a parent of several)")
    args = parser.parse_args()

    trajs = load_trajectories(args.run)
    config_file = next(args.run.rglob("config.json"), None)
    docs_by_id = {}
    if config_file is not None:
        import json

        cfg = json.loads(config_file.read_text())
        _, docs = load_local(cfg["data"]["items"], cfg["data"]["documents"])
        docs_by_id = {d.doc_id: d for group in group_by_item(docs).values() for d in group}

    df = pd.DataFrame(summarize(trajs, docs_by_id))
    out = args.run / "tables"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    md = to_markdown(df)
    (out / "summary.md").write_text(md + "\n")
    print(md)
    print(f"\nWrote {out / 'summary.csv'} and {out / 'summary.md'} ({len(trajs)} trajectories)")


if __name__ == "__main__":
    main()
