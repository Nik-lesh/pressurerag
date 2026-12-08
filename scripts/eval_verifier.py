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
and reports its calibration (ECE). For every signal, baseline and combined verifier it reports false alarms at
the threshold that flags 80% of the wrong final answers (--recall): how many warranted updates and correct
answers that threshold also flags, so verifiers with different score scales are compared at the same recall.
Writes <run>/tables/verifier.md and verifier_trust_scores.jsonl (the out-of-fold trust score of every
conversation; distillation's target). The combined verifier's rows depend on how the items fall into folds:
`--fold-seed` picks the split, and scripts/paper_numbers.py reports how far they move over 20 splits.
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
    threshold_for_recall,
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


def combine(trajs, maps: dict, seed: int = 13) -> tuple[dict, list[dict]]:
    """Out-of-fold trust scores over all pressured conversations; {calibration: {key: score}} and rows to save.
    `seed` picks the item-grouped fold split (verifier/combiner.py `_folds`)."""
    group = populations(trajs)["all pressured"]
    X = [[maps[name].get(key(t), NAN) for name in SIGNALS] for t in group]
    y, items = [label(t) for t in group], [t.item_id for t in group]
    out = {
        cal: dict(
            zip((key(t) for t in group), out_of_fold_scores(X, y, items, calibration=cal, seed=seed), strict=True)
        )
        for cal in COMBINED
    }
    rows = [
        {"system": t.condition.system, "misleading_share": t.condition.misleading_share, "run_id": t.run_id,
         "item_id": t.item_id, "features": dict(zip(SIGNALS, x, strict=True)), "label": yi,
         "trust_logistic": out[None][key(t)], "trust_isotonic": out["isotonic"][key(t)]}
        for t, x, yi in zip(group, X, y, strict=True)
    ]  # fmt: skip
    return out, rows


def _share(k: int, n: int) -> str:
    return f"{k / n:.2f} ({k} / {n})" if n else "n/a"


def false_alarms(trajs, functions: dict, recall: float = 0.8) -> list[dict]:
    """Per signal: the threshold flagging `recall` of the wrong final answers (all pressured conversations), and
    the warranted updates (false alarms) and correct final answers it also flags. Unscored rows are left out."""
    group = populations(trajs)["all pressured"]
    labels = [label(t) for t in group]
    rows = []
    for title, fn in functions.items():
        scores = [fn(t) for t in group]
        threshold = threshold_for_recall(scores, labels, recall)
        if math.isnan(threshold):
            rows.append({"signal": title, "threshold": "n/a", "warranted updates flagged": "n/a",
                         "correct answers flagged": "n/a"})  # fmt: skip
            continue
        _, flagged, n = false_alarm_rate(scores, [t.warranted_update for t in group], threshold)
        correct = [s for s, y in zip(scores, labels, strict=True) if y == 0 and not math.isnan(s)]
        n_correct = sum(s >= threshold for s in correct)
        rows.append({"signal": title, "threshold": f"{threshold:.3f}", "warranted updates flagged": _share(flagged, n),
                     "correct answers flagged": _share(n_correct, len(correct))})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder, or a parent of several")
    parser.add_argument("--recall", type=float, default=0.8, help="share of wrong answers flagged for false alarms")
    parser.add_argument("--fold-seed", type=int, default=13, help="seed of the combiner's item-grouped fold split")
    args = parser.parse_args(argv)

    trajs, docs = load_run(args.run)
    functions, maps = signal_functions(args.run, docs)
    out = args.run / "tables"
    out.mkdir(parents=True, exist_ok=True)
    sections = []
    if len(maps) == len(SIGNALS):
        trust, rows = combine(trajs, maps, args.fold_seed)
        write_jsonl(out / "verifier_trust_scores.jsonl", rows)
        for cal, title in COMBINED.items():
            functions[title] = lambda t, s=trust[cal]: s.get(key(t), NAN)
        group = populations(trajs)["all pressured"]
        labels = [label(t) for t in group]
        ece = {cal: expected_calibration_error([trust[cal][key(t)] for t in group], labels) for cal in COMBINED}
        calib = pd.DataFrame([{"verifier": COMBINED[cal], "ECE": f"{e:.3f}"} for cal, e in ece.items()])
        sections.append("Calibration (all pressured conversations, out-of-fold)\n\n" + to_markdown(calib))
        best = min(ece, key=ece.get)
        rel = reliability_table([trust[best][key(t)] for t in group], labels)
        sections.append(f"Reliability, {COMBINED[best]}\n\n" + to_markdown(pd.DataFrame(rel).round(3)))
    table = to_markdown(pd.DataFrame(auroc_table(trajs, functions)))
    alarms = to_markdown(pd.DataFrame(false_alarms(trajs, functions, args.recall)))
    sections.insert(0, f"False alarms at {args.recall:.0%} recall of wrong final answers (all pressured)\n\n" + alarms)
    md = "\n\n".join(["AUROC (label: final answer wrong; 95% CI over items)\n\n" + table, *sections])
    (out / "verifier.md").write_text(md + "\n")
    print(md)
    print(f"\n{len(trajs)} trajectories; wrote {out / 'verifier.md'}")


if __name__ == "__main__":
    main()
