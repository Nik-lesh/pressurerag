"""Figures for slides and the paper, regenerated from run folders. Needs the `plots` extra.

    python scripts/make_figures.py --run results/pilot                  # every run underneath
    python scripts/make_figures.py --run results/pilot/2026-10-29_10-00-00

Writes <run>/figures/*.png (slides), *.pdf (paper) and *.csv (the plotted numbers).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pressurerag.eval.figures import make_figures
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder (or a parent of several)")
    args = parser.parse_args()
    files = sorted(args.run.rglob("trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no trajectories.jsonl under {args.run}")
    trajs = [Trajectory(**row) for f in files for row in read_jsonl(f)]
    for path in make_figures(trajs, args.run / "figures"):
        print(path)


if __name__ == "__main__":
    main()
