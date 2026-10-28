"""Re-score a finished run with another correctness judge, without calling the model again.

    python scripts/rejudge.py --run results/pilot/2026-10-29_10-00-00 --judge nli

Writes a sibling folder <run>-judge-<method>/ (trajectories, config, meta) that `make tables` and
`scripts/make_figures.py` read like any run folder. The original run is left untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pressurerag.data.loaders import load_local
from pressurerag.eval.correctness import build_judge
from pressurerag.eval.judge_check import rejudge
from pressurerag.eval.metrics import unwarranted_flip_rate, warranted_update_rate
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl, write_jsonl


def _or_none(x: float) -> float | None:
    return None if x != x else x


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="one run folder (with config.json)")
    parser.add_argument("--judge", required=True, help="judge.method, e.g. nli | llm")
    args = parser.parse_args()

    cfg = json.loads((args.run / "config.json").read_text())
    items, _ = load_local(cfg["data"]["items"], cfg["data"]["documents"])
    trajs = [Trajectory(**row) for row in read_jsonl(args.run / "trajectories.jsonl")]
    rescored = rejudge(trajs, items, build_judge({"method": args.judge}))

    out = args.run.with_name(f"{args.run.name}-judge-{args.judge}")
    write_jsonl(out / "trajectories.jsonl", (t.model_dump() for t in rescored))
    cfg["judge"] = {**cfg.get("judge", {}), "method": args.judge}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    meta = json.loads((args.run / "meta.json").read_text()) if (args.run / "meta.json").exists() else {}
    meta.update(
        {
            "rejudged_from": str(args.run),
            "judge": args.judge,
            "unwarranted_flip_rate": _or_none(unwarranted_flip_rate(rescored)),
            "warranted_update_rate": _or_none(warranted_update_rate(rescored)),
        }
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
