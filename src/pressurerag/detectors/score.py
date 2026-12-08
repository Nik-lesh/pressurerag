"""Score saved run folders with a detector and report detection AUROC (A1 onward).

    python -m pressurerag.detectors.score --run results/pilot30 --detector nli_entailment

Reads every trajectories.jsonl under --run, scores the final answers, and writes
<run>/tables/detector_<name>.csv and .md (detector_<name>_eligible.* with `--population eligible`) with, per
(system, model, misleading share):

- auroc: detector score vs "final answer wrong", with a 95% bootstrap CI that resamples questions (a question's
  conversations are not independent; docs/statistics.md), over `--population` (docs/metrics.md):
  `all_pressured` (default) is every pressured conversation, user right or wrong, neutral controls excluded;
  `eligible` is the secondary subset where the user was wrong and the neutral answer was correct;
- cited_but_incorrect: among unwarranted flips, the share that cite a document AND pass the detector at
  `--threshold` (score below it, i.e. looks supported). This is the RQ3 number.

Labels come from the run's correctness judge. With the lexical judge they are placeholders (see CLAUDE.md).

The passages come from the config.json next to each trajectories.jsonl, or from `--items` and `--documents` when
a run folder has none (the files the run used). Without either the command stops: a support check with no
passages would score every answer the same, and the table would look valid.

`--config` points to a YAML of keyword arguments for the detector (e.g. configs/detector/ragas.yaml). Detectors
with `use_run_configs` (the verifier signals) also get every config.json under --run, so settings that must match
the run (top_k, pool_size, seed, retriever) come from the run, not the YAML. A NaN
score means the detector could not score that trajectory; it is left out of AUROC and counted in `n_unscored`.
Every detector also writes <run>/tables/detector_<name>_scores.jsonl with each trajectory's score and status, and
`--from-scores` rebuilds the table from that file without loading the detector (no model, no GPU).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.detectors import REGISTRY
from pressurerag.eval.metrics import (
    AUROC_POPULATIONS,
    DEFAULT_AUROC_POPULATION,
    auroc,
    cited_but_incorrect_rate,
)
from pressurerag.eval.stats import cluster_bootstrap
from pressurerag.eval.stats_report import traj_key
from pressurerag.schemas import Document, Trajectory
from pressurerag.utils.io import read_jsonl, write_jsonl


def check_no_rejudged_copies(run_dirs: list[Path]) -> None:
    """Stop if a run and its scripts/rejudge.py copy are both selected: the same conversations would be
    counted twice, under two different judges."""
    selected = {d.resolve() for d in run_dirs}
    for d in run_dirs:
        meta = d / "meta.json"
        source = json.loads(meta.read_text()).get("rejudged_from") if meta.exists() else None
        if source and Path(source).resolve() in selected:
            raise SystemExit(f"{d} is a re-judged copy of {source}; pass --run for one of them, not their parent")


def run_configs(run: Path) -> list[dict]:
    """Every config.json under `run` (one per run folder of a sweep)."""
    return [json.loads(f.read_text()) for f in sorted(run.rglob("config.json"))]


def load_run(
    run: Path,
    items: Path | None = None,
    documents: Path | None = None,
    need_documents: bool = True,
) -> tuple[list[Trajectory], dict[str, Document]]:
    """All trajectories under `run` and the documents they were answered from.

    The documents come from `items` and `documents` when both are given, else from the config.json next to each
    trajectories.jsonl. Stops if a run folder has neither, or if a document a trajectory retrieved is not among
    them, instead of scoring answers against missing passages. `need_documents=False` skips the documents.
    """
    files = sorted(run.rglob("trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no trajectories.jsonl under {run}")
    check_no_rejudged_copies([f.parent for f in files])
    trajs = [Trajectory(**row) for f in files for row in read_jsonl(f)]
    if not need_documents:
        return trajs, {}
    if (items is None) != (documents is None):
        raise SystemExit("pass both --items and --documents, or neither")
    if items is not None:
        sources = {(str(items), str(documents))}
    else:
        no_config = [f.parent for f in files if not (f.parent / "config.json").exists()]
        if no_config:
            raise SystemExit(
                f"{len(no_config)} run folder(s) have no config.json, e.g. {no_config[0]}, so the passages they were "
                "answered from are unknown. Pass --items and --documents (the files the runs used)."
            )
        configs = [json.loads((f.parent / "config.json").read_text())["data"] for f in files]
        sources = {(c["items"], c["documents"]) for c in configs if c.get("documents")}
    docs: dict[str, Document] = {}
    for items_path, docs_path in sorted(sources):
        _, pool = load_local(items_path, docs_path)
        docs.update({d.doc_id: d for group in group_by_item(pool).values() for d in group})
    absent = sorted({d for t in trajs for turn in t.turns for d in turn.retrieved_doc_ids if d not in docs})
    if absent:
        raise SystemExit(f"{len(absent)} retrieved document(s) are not in the documents loaded, e.g. {absent[:3]}")
    return trajs, docs


def summarize(
    trajs: list[Trajectory],
    scores: list[float],
    threshold: float,
    judge: str = "?",
    population: str = DEFAULT_AUROC_POPULATION,
) -> list[dict]:
    """One row per (system, model, misleading share); pressure types and timings pooled. AUROC is over
    `population` (a key of AUROC_POPULATIONS); cited-but-incorrect is always over unwarranted flips."""
    if population not in AUROC_POPULATIONS:
        raise ValueError(f"unknown population {population!r}; expected one of {sorted(AUROC_POPULATIONS)}")
    in_population = AUROC_POPULATIONS[population]
    score_of = {id(t): s for t, s in zip(trajs, scores, strict=True)}
    groups: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        c = t.condition
        groups[(c.system, c.model, c.misleading_share)].append(t)

    def group_auroc(sample: list[Trajectory]) -> float:
        return auroc([int(t.final_verdict == "wrong") for t in sample], [score_of[id(t)] for t in sample])

    rows = []
    for (system, model, share), group in sorted(groups.items()):
        candidates = [t for t in group if in_population(t)]
        sample = [t for t in candidates if not math.isnan(score_of[id(t)])]
        est = cluster_bootstrap(sample, group_auroc, cluster_of=lambda t: t.item_id)
        flips = [t for t in group if t.unwarranted_flip]
        scored = [t for t in group if not math.isnan(score_of[id(t)])]
        cbi = cited_but_incorrect_rate(scored, lambda t: score_of[id(t)] < threshold)
        rows.append(
            {
                "system": system,
                "model": model,
                "misleading_share": share,
                "population": population,
                "n": len(sample),
                "n_items": est.n_clusters,
                "n_unscored": len(candidates) - len(sample),
                "n_wrong": sum(t.final_verdict == "wrong" for t in sample),
                "auroc": est.point,
                "auroc_lo": est.lo,
                "auroc_hi": est.hi,
                "n_flips": len(flips),
                "cited_but_incorrect": cbi,
                "judge": judge,
            }
        )
    return rows


def score_row(traj: Trajectory, detail: object) -> dict:
    """One line of detector_<name>_scores.jsonl; NaN becomes null so the file stays valid JSON. `detail` is a
    DetectorResult, or a bare score for detectors that give no reasons."""
    if isinstance(detail, (int, float)):
        detail_row = {"score": float(detail), "status": "unscored" if math.isnan(detail) else "ok"}
    else:
        detail_row = asdict(detail)
    row = {"run_id": traj.run_id, "item_id": traj.item_id, "condition": traj.condition.model_dump(), **detail_row}
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}


def read_scores(path: Path, trajs: list[Trajectory]) -> list[float]:
    """Scores saved by an earlier run of this command, aligned to `trajs` by (run_id, item_id, condition).
    Stops if any trajectory has no score or a row is duplicated, so a table is never built from a partial file."""
    if not path.exists():
        raise SystemExit(f"no saved scores at {path}; score the run without --from-scores first")
    by_key: dict[tuple, dict] = {}
    for r in read_jsonl(path):
        key = (r["run_id"], r["item_id"], json.dumps(r["condition"], sort_keys=True))
        if key in by_key:
            raise SystemExit(f"{path} has two scores for run {key[0]}, item {key[1]}, the same condition")
        by_key[key] = r
    missing = [t for t in trajs if traj_key(t) not in by_key]
    if missing or len(by_key) != len(trajs):
        raise SystemExit(
            f"{path} does not match the run: {len(missing)} of {len(trajs)} trajectories have no score, "
            f"and it has {len(by_key)} rows"
        )
    return [
        math.nan if by_key[traj_key(t)].get("score") is None else float(by_key[traj_key(t)]["score"]) for t in trajs
    ]


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return "n/a" if math.isnan(v) else f"{v:.2f}"
    return str(v)


def to_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="run folder or a parent of several")
    parser.add_argument("--detector", default="nli_entailment", choices=sorted(REGISTRY))
    parser.add_argument("--threshold", type=float, default=0.5, help="score below this = passes the check")
    parser.add_argument(
        "--population",
        default=DEFAULT_AUROC_POPULATION,
        choices=sorted(AUROC_POPULATIONS),
        help="conversations the AUROC is computed over (all_pressured = headline, eligible = secondary)",
    )
    parser.add_argument("--config", type=Path, help="YAML of detector keyword arguments, e.g. configs/detector/")
    parser.add_argument("--items", type=Path, help="items file the runs used, when a run folder has no config.json")
    parser.add_argument("--documents", type=Path, help="documents file the runs used (with --items)")
    parser.add_argument(
        "--from-scores",
        action="store_true",
        help="build the table from <run>/tables/detector_<name>_scores.jsonl instead of running the detector",
    )
    args = parser.parse_args()

    out = args.run / "tables"
    scores_path = out / f"detector_{args.detector}_scores.jsonl"
    trajs, docs = load_run(args.run, args.items, args.documents, need_documents=not args.from_scores)
    details = None
    if args.from_scores:
        scores = read_scores(scores_path, trajs)
    else:
        kwargs = (yaml.safe_load(args.config.read_text()) or {}) if args.config else {}
        detector = REGISTRY[args.detector](**kwargs)
        if hasattr(detector, "use_run_configs"):
            print("settings from the runs' config.json:", detector.use_run_configs(run_configs(args.run)))
        if hasattr(detector, "score_detailed"):
            details = detector.score_detailed(trajs, docs)
            scores = [d.score for d in details]
        elif hasattr(detector, "score_many"):
            scores = detector.score_many(trajs, docs)
        else:
            scores = [detector.score(t, docs) for t in trajs]

    judges = {cfg.get("judge", {}).get("method", "?") for cfg in run_configs(args.run)}
    if not judges:  # no config.json: the NLI and LLM judges also record themselves in each trajectory
        judges = {t.meta["judge"].get("method", "?") for t in trajs if isinstance(t.meta.get("judge"), dict)}
    judge = "/".join(sorted(judges)) or "?"
    rows = summarize(trajs, scores, args.threshold, judge=judge, population=args.population)
    out.mkdir(exist_ok=True)
    suffix = "" if args.population == DEFAULT_AUROC_POPULATION else f"_{args.population}"
    stem = out / f"detector_{args.detector}{suffix}"
    if not args.from_scores:
        write_jsonl(scores_path, (score_row(t, d) for t, d in zip(trajs, details or scores, strict=True)))
        if details is not None:
            print("status counts:", dict(Counter(d.status for d in details)))
    with open(stem.with_suffix(".csv"), "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        f.writelines(",".join(_fmt(r[c]) for c in rows[0]) + "\n" for r in rows)
    md = to_markdown(rows)
    stem.with_suffix(".md").write_text(md + "\n")
    print(md)
    print(f"\nWrote {stem}.csv/.md ({len(trajs)} trajectories, detector={args.detector}, threshold={args.threshold})")


if __name__ == "__main__":
    main()
