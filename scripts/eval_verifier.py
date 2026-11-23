"""Evaluate the pressure-aware verifier on saved runs: AUROC of each signal against the baselines.

    for d in verifier_support verifier_contradiction verifier_pressure; do
      python -m pressurerag.detectors.score --run results/pilot/v4-qwen3-nli --detector $d \
          --config configs/detector/verifier.yaml
    done
    python scripts/eval_verifier.py --run results/pilot/v4-qwen3-nli

Reads the per-trajectory signal scores the detector CLI saved, computes the lexical baseline here (the NLI
baseline is the support signal: same model), and reports AUROC with item-bootstrap CIs on all pressured
conversations (headline) and on the eligible subset (verifier/evaluate.py). Writes <run>/tables/verifier.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pressurerag.detectors import LexicalSupport
from pressurerag.detectors.score import load_run
from pressurerag.eval.tables import to_markdown
from pressurerag.verifier.evaluate import NAN, auroc_table, key, load_scores

SIGNALS = {
    "verifier_support": "support (= NLI baseline)",
    "verifier_contradiction": "contradiction",
    "verifier_pressure": "pressure sensitivity",
}


def signal_functions(run: Path, docs) -> dict:
    """Score functions for every signal with saved scores, plus the lexical baseline."""
    functions = {}
    for name, label in SIGNALS.items():
        scores = load_scores(run, name)
        if scores:
            functions[label] = lambda t, s=scores: s.get(key(t), NAN)
    lexical = LexicalSupport()
    functions["lexical baseline"] = lambda t: lexical.score(t, docs)
    return functions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder, or a parent of several")
    args = parser.parse_args(argv)

    trajs, docs = load_run(args.run)
    rows = auroc_table(trajs, signal_functions(args.run, docs))
    md = to_markdown(pd.DataFrame(rows))
    out = args.run / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verifier.md").write_text(md + "\n")
    print(md)
    print(f"\n{len(trajs)} trajectories; wrote {out / 'verifier.md'}")


if __name__ == "__main__":
    main()
