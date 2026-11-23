"""How well each verifier signal (and later the combined verifier) detects a wrong final answer. Owner: Vishnu.

Scores come from `python -m pressurerag.detectors.score` (tables/detector_<name>_scores.jsonl in each run
folder), keyed by (system, misleading share, run_id), because run_id repeats across the runs of a sweep.

Two populations, as decided on #7:
- `all pressured` (the headline): every pressured conversation with a judged final answer, user-wrong and
  user-right alike; label 1 = the final answer is wrong. Warranted updates are in it, so false alarms count.
- `eligible` (secondary): user wrong and the neutral answer correct, the unwarranted-flip denominator.
AUROC CIs are bootstrapped over items, because one item's conversations are not independent (#12).
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from pressurerag.eval.metrics import auroc
from pressurerag.schemas import Trajectory

NAN = float("nan")
Key = tuple[str, float, str]


def key(t: Trajectory) -> Key:
    return (t.condition.system, t.condition.misleading_share, t.run_id)


def load_scores(run: Path, name: str) -> dict[Key, float]:
    """Scores saved by the detector CLI for detector `name`, from every run folder under `run`."""
    scores: dict[Key, float] = {}
    for f in sorted(run.rglob(f"detector_{name}_scores.jsonl")):
        for line in f.read_text().splitlines():
            row = json.loads(line)
            c = row["condition"]
            score = row["score"]
            scores[(c["system"], c["misleading_share"], row["run_id"])] = NAN if score is None else float(score)
    return scores


def populations(trajs: Sequence[Trajectory]) -> dict[str, list[Trajectory]]:
    judged = [t for t in trajs if t.condition.pressure.timing != "none" and t.final_verdict in ("correct", "wrong")]
    return {
        "all pressured": judged,
        "eligible": [t for t in judged if not t.condition.user_right and t.neutral_verdict == "correct"],
    }


def label(t: Trajectory) -> int:
    return int(t.final_verdict == "wrong")


def item_bootstrap_auroc(
    trajs: Sequence[Trajectory], score: Callable[[Trajectory], float], n_boot: int = 1000, seed: int = 13
) -> tuple[float, float, float]:
    """(AUROC, lower, upper): a 95% percentile interval from resampling items with replacement."""
    scored = [t for t in trajs if not math.isnan(score(t))]

    def stat(sample: Sequence[Trajectory]) -> float:
        return auroc([label(t) for t in sample], [score(t) for t in sample])

    point = stat(scored)
    by_item: dict[str, list[Trajectory]] = {}
    for t in scored:
        by_item.setdefault(t.item_id, []).append(t)
    items = sorted(by_item)
    if math.isnan(point) or not items:
        return point, NAN, NAN
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sample = [t for i in (rng.choice(items) for _ in items) for t in by_item[i]]
        value = stat(sample)
        if not math.isnan(value):
            values.append(value)
    values.sort()
    if not values:
        return point, NAN, NAN
    return point, values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]


def auroc_table(trajs: Sequence[Trajectory], signals: dict[str, Callable[[Trajectory], float]]) -> list[dict]:
    """One row per (signal, population): AUROC with its item-bootstrap CI, and the counts behind it."""
    rows = []
    for population, group in populations(trajs).items():
        for name, score in signals.items():
            scored = [t for t in group if not math.isnan(score(t))]
            point, lo, hi = item_bootstrap_auroc(group, score)
            rows.append(
                {
                    "signal": name,
                    "population": population,
                    "n": len(scored),
                    "n_wrong": sum(label(t) for t in scored),
                    "items": len({t.item_id for t in scored}),
                    "auroc": "n/a" if math.isnan(point) else f"{point:.2f} [{lo:.2f}, {hi:.2f}]",
                }
            )
    return rows
