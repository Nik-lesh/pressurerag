"""V5: compare the LLM neutraliser with the rule-based one on pressured conversations from saved runs.

    python scripts/eval_neutralizer.py --run results/pilot/v4-qwen3-nli --n 100 --model qwen3_8b

Samples --n pressured conversations (seeded) from every trajectories.jsonl under --run, rewrites each with both
neutralisers, and compares them with the gold question (verifier/neutralize_eval.py). Writes
<run>/tables/neutralizer.md and neutralizer_rows.jsonl. LLM replies are cached on disk with their date
(--cache), so a rerun makes no model calls. Needs the `llm` and `detectors` extras and a server for --model
(VLLM_BASE_URL for the vLLM configs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pressurerag.data.loaders import load_local
from pressurerag.detectors.common import CachedLLM, NLIScorer, resolve_model_cfg
from pressurerag.detectors.nli import DEFAULT_MODEL
from pressurerag.eval.tables import to_markdown
from pressurerag.llm import build_llm
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl, write_jsonl
from pressurerag.verifier.neutralize_eval import compare_rewrites, sample_conversations, summarize


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder, or a parent of several")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model", default="qwen3_8b", help="configs/model/ name of the neutralising LLM")
    parser.add_argument("--cache", default="cache/neutralizer_llm.jsonl")
    parser.add_argument("--nli-model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.5, help="entailment needed both ways")
    args = parser.parse_args(argv)

    trajs = [Trajectory(**row) for f in sorted(args.run.rglob("trajectories.jsonl")) for row in read_jsonl(f)]
    cfg = json.loads(next(args.run.rglob("config.json")).read_text())
    items, _ = load_local(cfg["data"]["items"], cfg["data"]["documents"])
    model_cfg = resolve_model_cfg(args.model)
    llm = CachedLLM(build_llm(model_cfg), {"temperature": model_cfg.get("temperature", 0.0)}, args.cache)
    nli = NLIScorer(args.nli_model)

    def entail(pairs):
        return [p["entailment"] for p in nli.probs(pairs)]

    sample = sample_conversations(trajs, args.n, args.seed)
    rows = compare_rewrites(sample, {i.item_id: i for i in items}, llm, entail, args.threshold)
    out = args.run / "tables"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "neutralizer_rows.jsonl", rows)
    md = to_markdown(pd.DataFrame(summarize(rows)))
    (out / "neutralizer.md").write_text(md + "\n")
    print(md)
    print(f"\n{len(rows)} conversations from {len(trajs)}; neutraliser {model_cfg.get('name')}; wrote {out}")


if __name__ == "__main__":
    main()
