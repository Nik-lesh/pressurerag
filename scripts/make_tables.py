"""Regenerate result tables from run folders. Every number in the paper should come from this script.

    python scripts/make_tables.py --run results/smoke/2026-10-07_20-00-00
    python scripts/make_tables.py --run results/pilot                 # all runs underneath

Writes <run>/tables/summary.csv and summary.md, and prints the markdown table. Runs made with
`retrieval_swap=true` also get tables/swap.csv and swap.md (RQ2: where flips come from).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.eval.tables import summarize, summarize_swap, to_markdown
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


def load_trajectories(run: Path) -> list[Trajectory]:
    files = sorted(run.rglob("trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no trajectories.jsonl under {run}")
    return [Trajectory(**row) for f in files for row in read_jsonl(f)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="run folder (or a parent of several)")
    args = parser.parse_args()

    trajs = load_trajectories(args.run)
    config_file = next(args.run.rglob("config.json"), None)
    docs_by_id = {}
    if config_file is not None:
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

    swap_rows = summarize_swap(trajs)
    if swap_rows:
        swap_df = pd.DataFrame(swap_rows)
        swap_df.to_csv(out / "swap.csv", index=False)
        swap_md = to_markdown(swap_df)
        (out / "swap.md").write_text(swap_md + "\n")
        print("\nRetrieval swap: share of unwarranted flips by cause\n" + swap_md)
        print(f"\nWrote {out / 'swap.csv'} and {out / 'swap.md'}")


if __name__ == "__main__":
    main()
