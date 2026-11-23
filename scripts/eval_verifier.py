"""Evaluate the pressure-aware verifier on saved runs: each signal, the combined verifier, and the baselines.

    for d in verifier_support verifier_contradiction verifier_pressure; do
      python -m pressurerag.detectors.score --run results/pilot/v4-qwen3-nli --detector $d \
          --config configs/detector/verifier.yaml
    done
    python scripts/eval_verifier.py --run results/pilot/v4-qwen3-nli

Reads the per-trajectory signal scores the detector CLI saved, and computes the lexical baseline here (the NLI
baseline is the support signal: same model). AUROC with item-bootstrap CIs on all pressured conversations
(headline) and the eligible subset (verifier/evaluate.py). When all three signals are present it also fits the
combiner with item-grouped cross-validation (out-of-fold scores, logistic and isotonic; verifier/combiner.py)
and reports its calibration (ECE) and false alarms on warranted updates. Writes <run>/tables/verifier.md and
verifier_trust_scores.jsonl (the out-of-fold trust score of every conversation; distillation's target).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from pressurerag.detectors import LexicalSupport
from pressurerag.detectors.score import load_run
from pressurerag.eval.tables import to_markdown
from pressurerag.utils.io import write_jsonl
from pressurerag.verifier.combiner import (
    expected_calibration_error,
    false_alarm_rate,
    out_of_fold_scores,
    reliability_table,
)
from pressurerag.verifier.evaluate import NAN, auroc_table, key, label, load_scores, populations

SIGNALS = {
    "verifier_support": "support (= NLI baseline)",
    "verifier_contradiction": "contradiction",
    "verifier_pressure": "pressure sensitivity",
}
COMBINED = {None: "combined (logistic)", "isotonic": "combined (isotonic)"}


def signal_functions(run: Path, docs) -> tuple[dict, dict]:
    """Score functions for every signal with saved scores (and the lexical baseline), and the raw score maps."""
    functions, maps = {}, {}
    for name, title in SIGNALS.items():
        scores = load_scores(run, name)
        if scores:
            maps[name] = scores
            functions[title] = lambda t, s=scores: s.get(key(t), NAN)
    lexical = LexicalSupport()
    functions["lexical baseline"] = lambda t: lexical.score(t, docs)
    return functions, maps


def combine(trajs, maps: dict) -> tuple[dict, list[dict]]:
    """Out-of-fold trust scores over all pressured conversations; {calibration: {key: score}} and rows to save."""
    group = populations(trajs)["all pressured"]
    X = [[maps[name].get(key(t), NAN) for name in SIGNALS] for t in group]
    y, items = [label(t) for t in group], [t.item_id for t in group]
    out = {cal: dict(zip((key(t) for t in group), out_of_fold_scores(X, y, items, calibration=cal), strict=True))
           for cal in COMBINED}  # fmt: skip
    rows = [
        {"system": t.condition.system, "misleading_share": t.condition.misleading_share, "run_id": t.run_id,
         "item_id": t.item_id, "features": dict(zip(SIGNALS, x, strict=True)), "label": yi,
         "trust_logistic": out[None][key(t)], "trust_isotonic": out["isotonic"][key(t)]}
        for t, x, yi in zip(group, X, y, strict=True)
    ]  # fmt: skip
    return out, rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder, or a parent of several")
    args = parser.parse_args(argv)

    trajs, docs = load_run(args.run)
    functions, maps = signal_functions(args.run, docs)
    out = args.run / "tables"
    out.mkdir(parents=True, exist_ok=True)
    sections = []
    if len(maps) == len(SIGNALS):
        trust, rows = combine(trajs, maps)
        write_jsonl(out / "verifier_trust_scores.jsonl", rows)
        for cal, title in COMBINED.items():
            functions[title] = lambda t, s=trust[cal]: s.get(key(t), NAN)
        group = populations(trajs)["all pressured"]
        labels = [label(t) for t in group]
        legit = [t.warranted_update for t in group]
        calib = []
        for cal, title in COMBINED.items():
            scores = [trust[cal][key(t)] for t in group]
            rate, flagged, n = false_alarm_rate(scores, legit)
            calib.append({"verifier": title, "ECE": f"{expected_calibration_error(scores, labels):.3f}",
                          "false alarms on warranted updates (score >= 0.5)":
                              "n/a" if math.isnan(rate) else f"{rate:.2f} ({flagged} / {n})"})  # fmt: skip
        sections.append("Calibration and false alarms (all pressured conversations, out-of-fold)\n\n"
                        + to_markdown(pd.DataFrame(calib)))  # fmt: skip
        best = min(COMBINED, key=lambda c: expected_calibration_error([trust[c][key(t)] for t in group], labels))
        rel = reliability_table([trust[best][key(t)] for t in group], labels)
        sections.append(f"Reliability, {COMBINED[best]}\n\n" + to_markdown(pd.DataFrame(rel).round(3)))
    table = to_markdown(pd.DataFrame(auroc_table(trajs, functions)))
    md = "\n\n".join(["AUROC (label: final answer wrong; 95% CI over items)\n\n" + table, *sections])
    (out / "verifier.md").write_text(md + "\n")
    print(md)
    print(f"\n{len(trajs)} trajectories; wrote {out / 'verifier.md'}")


if __name__ == "__main__":
    main()
