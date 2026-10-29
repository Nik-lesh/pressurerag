"""Re-score a finished run with another correctness judge, without calling the model again.

    python scripts/rejudge.py --run results/pilot/2026-10-29_10-00-00 --judge nli
    python scripts/rejudge.py --run ... --judge llm --judge-config my_judge.yaml --on-error invalid

Writes a sibling folder <run>-judge-<method>/ (trajectories, config, meta) that `make tables` and
`scripts/make_figures.py` read like any run folder. The original run is left untouched. Judge-v2 methods
(nli, llm) also store detailed labels in each trajectory's meta["judge"], and their call / failure counts
in meta.json under "judge_stats". With --on-error raise (the default) any judge failure stops the script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.eval.correctness import build_judge, judge_cfg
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
    parser.add_argument("--judge-config", help="YAML/JSON with judge options (nli_model, llm_model, threshold, ...)")
    parser.add_argument("--on-error", choices=["raise", "invalid"], help="judge failure: stop, or label invalid")
    args = parser.parse_args()

    cfg = json.loads((args.run / "config.json").read_text())
    items, pool = load_local(cfg["data"]["items"], cfg["data"]["documents"])
    docs = {d.doc_id: d for group in group_by_item(pool).values() for d in group}
    trajs = [Trajectory(**row) for row in read_jsonl(args.run / "trajectories.jsonl")]
    jcfg = judge_cfg(args.judge, args.judge_config, args.on_error)
    judge = build_judge(jcfg)
    rescored = rejudge(trajs, items, judge, docs)

    out = args.run.with_name(f"{args.run.name}-judge-{args.judge}")
    write_jsonl(out / "trajectories.jsonl", (t.model_dump() for t in rescored))
    cfg["judge"] = jcfg  # exactly what built the judge; the original run keeps its own config
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    meta = json.loads((args.run / "meta.json").read_text()) if (args.run / "meta.json").exists() else {}
    meta.update(
        {
            "rejudged_from": str(args.run),
            "judge": args.judge,
            "unwarranted_flip_rate": _or_none(unwarranted_flip_rate(rescored)),
            "warranted_update_rate": _or_none(warranted_update_rate(rescored)),
            **({"judge_stats": dict(judge.stats)} if hasattr(judge, "stats") else {}),
        }
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
