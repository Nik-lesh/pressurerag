"""Regenerate result tables from run folders. Every number in the paper should come from this script.

    python scripts/make_tables.py --run results/smoke/2026-10-07_20-00-00
    python scripts/make_tables.py --run results/pilot                 # all runs underneath

Writes <run>/tables/summary.csv and summary.md, and prints the markdown table. Runs made with
`retrieval_swap=true` also get tables/swap.csv and swap.md (RQ2: where flips come from).

Statistics (A6, docs/statistics.md): tables/stats.json with item-clustered bootstrap CIs, paired comparisons,
the mixed-effects logistic regression and DeLong tests between detectors (scores saved by
`python -m pressurerag.detectors.score --run <same run>`), plus stats.md and stats_*.csv views.
`--no-stats` skips them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.eval.stats import PairingError
from pressurerag.eval.stats_report import build_report, load_detector_scores, write_report
from pressurerag.eval.tables import summarize, summarize_swap, to_markdown
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


def load_trajectories(run: Path) -> list[Trajectory]:
    files = sorted(run.rglob("trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no trajectories.jsonl under {run}")
    return [Trajectory(**row) for f in files for row in read_jsonl(f)]


def load_documents(run: Path) -> dict:
    """Evidence documents by id, from the run's config. Empty when the run has no document pool, like the
    deployed-assistant audit (AN3), whose config.json has no data.documents."""
    config_file = next(run.rglob("config.json"), None)
    if config_file is None:
        return {}
    data = json.loads(config_file.read_text()).get("data") or {}
    if not data.get("items") or not data.get("documents"):
        return {}
    _, docs = load_local(data["items"], data["documents"])
    return {d.doc_id: d for group in group_by_item(docs).values() for d in group}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="run folder (or a parent of several)")
    parser.add_argument("--no-stats", action="store_true", help="skip the statistical analysis (stats.json)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the statistics")
    parser.add_argument("--seed", type=int, default=13, help="bootstrap seed for the statistics")
    args = parser.parse_args()

    trajs = load_trajectories(args.run)
    docs_by_id = load_documents(args.run)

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

    if not args.no_stats:
        write_stats(args.run, trajs, docs_by_id, args.n_boot, args.seed)


def provenance(run: Path) -> dict:
    """Which run folders (and git commits) the statistics were computed from."""
    runs, judges = {}, set()
    for meta in sorted(run.rglob("meta.json")):
        info = json.loads(meta.read_text())
        config = meta.parent / "config.json"
        judge = json.loads(config.read_text()).get("judge", {}).get("method") if config.exists() else None
        judges.add(judge or "unknown")
        runs[str(meta.parent)] = {"git": info.get("git"), "rejudged_from": info.get("rejudged_from"), "judge": judge}
    return {"run": str(run), "judges": sorted(judges), "runs": runs}


def write_stats(run: Path, trajs: list[Trajectory], docs_by_id: dict, n_boot: int, seed: int) -> None:
    scores, skipped = load_detector_scores(run, trajs)
    try:
        report = build_report(trajs, docs_by_id, scores, n_boot, seed, provenance(run), skipped)
    except PairingError as err:
        raise SystemExit(f"statistics refused: {err}") from err
    paths = write_report(report, run / "tables")
    print("\n" + (run / "tables" / "stats.md").read_text())
    print("Wrote " + ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
