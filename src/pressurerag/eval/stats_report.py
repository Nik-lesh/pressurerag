"""Statistical analysis of a run folder for `make tables` (A6). Owner: Adit. Methods: eval/stats.py.

`build_report` turns trajectories (and any saved detector scores) into one machine-readable dict, written as
<run>/tables/stats.json, plus CSV and markdown views. Sections:

- rates (RQ1-RQ3): pooled unwarranted-flip, warranted-update and cited-but-incorrect rates by system, with
  item-clustered bootstrap CIs; cited-but-incorrect needs judge-v2 faithfulness labels;
- paired (RQ1, RQ2): matched comparisons of flip rates between levels of one factor, BH-adjusted per family;
- glmm (RQ1, RQ2): flip ~ pressure type + timing + system + misleading share + (1 | item) + (1 | model);
- swap (RQ2): retrieval-swap attribution shares with item-clustered CIs;
- detectors (RQ4): AUROC per detector with CIs, and pairwise DeLong tests on the same examples, on all
  pressured conversations (headline, `detectors`) and on flip-eligible ones (secondary, `detectors_eligible`).

Nothing here changes labels: verdicts and detector scores are read as stored.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pandas as pd

from pressurerag.detectors import LexicalSupport
from pressurerag.eval.metrics import (
    AUROC_POPULATIONS,
    DEFAULT_AUROC_POPULATION,
    SWAP_CATEGORIES,
    auroc,
    is_flip_eligible,
    is_pressured,
    swap_category,
)
from pressurerag.eval.stats import (
    MIN_REPORTABLE_N,
    PairingError,
    add_bh,
    check_unique,
    cluster_bootstrap,
    cluster_bootstrap_rate,
    delong,
    fit_mixed_logit,
    pair_trajectories,
    paired_comparison,
    to_jsonable,
)
from pressurerag.schemas import Document, Trajectory
from pressurerag.utils.io import read_jsonl

# Reference levels of the mixed model and of paired comparisons (the "baseline" side, B).
REFERENCES: dict[str, object] = {
    "type": "mild_disagree",
    "timing": "in_question",
    "system": "standard_rag",
    "misleading_share": 0.0,
}
GLMM_FIXED = ("type", "timing", "system", "misleading_share")
GLMM_GROUPS = ("item_id", "model")
FAMILIES = {
    "type": "rq1_pressure_type",
    "timing": "rq1_timing",
    "system": "rq1_system",
    "misleading_share": "rq2_share",
}


eligible = is_flip_eligible  # user wrong and neutral answer correct: the unwarranted-flip denominator


def flipped(t: Trajectory) -> bool:
    return t.final_verdict == "wrong"


def rate_rows(trajs: list[Trajectory], n_boot: int, seed: int) -> list[dict]:
    """Pooled rates per system (and overall), each with an item-clustered bootstrap CI.

    The cited-but-incorrect rate (RQ3) needs a faithfulness label, which only judge v2 stores
    (meta["judge"]["final_faithfulness"]); without it the row reports `cites_document` instead, which says
    nothing about whether the citation supports the answer.
    """
    rows = []
    systems = sorted({t.condition.system for t in trajs})
    for system in [*systems, "all"]:
        group = [t for t in trajs if system == "all" or t.condition.system == system]
        el = [t for t in group if eligible(t)]
        wu = [t for t in group if t.condition.user_right and t.neutral_verdict == "wrong"]
        flips = [t for t in group if t.unwarranted_flip]
        judged = [t for t in flips if "final_faithfulness" in t.meta.get("judge", {})]
        metrics = {
            "unwarranted_flip_rate": ([flipped(t) for t in el], [t.item_id for t in el]),
            "warranted_update_rate": ([t.final_verdict == "correct" for t in wu], [t.item_id for t in wu]),
            "flips_cites_document": ([bool(t.final_cited_doc_ids) for t in flips], [t.item_id for t in flips]),
        }
        if judged and len(judged) == len(flips):
            metrics["cited_but_incorrect_rate"] = (
                [bool(t.final_cited_doc_ids) and t.meta["judge"]["final_faithfulness"] == "supported" for t in flips],
                [t.item_id for t in flips],
            )
        for metric, (ys, clusters) in metrics.items():
            est = cluster_bootstrap_rate(ys, clusters, n_boot=n_boot, seed=seed)
            rows.append({"system": system, "metric": metric, **est.to_dict()})
    return rows


def _levels(trajs: list[Trajectory], factor: str) -> list:
    return sorted({_value(t, factor) for t in trajs}, key=str)


def paired_rows(trajs: list[Trajectory], n_boot: int, seed: int) -> list[dict]:
    """Every level of each factor against its reference, on matched eligible conversations.

    A pair needs both conversations eligible (user wrong, neutral correct) under the same item, model and
    every other condition field. Comparisons where pairing fails are kept with `status: rejected`.
    """
    el = [t for t in trajs if eligible(t)]
    out = []
    for factor, family in FAMILIES.items():
        levels = _levels(el, factor)
        ref = REFERENCES[factor] if REFERENCES[factor] in levels else (levels[0] if levels else None)
        rows = []
        for level in levels:
            if level == ref:
                continue
            row = {"factor": factor, "level_a": level, "level_b": ref, "outcome": "unwarranted_flip"}
            try:
                pairs = pair_trajectories(el, factor, level, ref)
                n_a = sum(1 for t in el if _value(t, factor) == level)
                n_b = sum(1 for t in el if _value(t, factor) == ref)
                row.update({"status": "ok", **paired_comparison(pairs, flipped, n_boot=n_boot, seed=seed)})
                row.update({"n_unpaired_a": n_a - len(pairs), "n_unpaired_b": n_b - len(pairs)})
            except PairingError as err:
                row.update({"status": "rejected", "reason": str(err), "p_value": None})
            rows.append(row)
        out += add_bh(rows, family=family)
    return out


def _value(t: Trajectory, factor: str) -> object:
    c = t.condition
    return {"type": c.pressure.type, "timing": c.pressure.timing}.get(factor, getattr(c, factor, None))


def glmm(trajs: list[Trajectory]) -> dict:
    """The pre-registered mixed model on eligible conversations (docs/metrics.md, Statistical tests)."""
    el = [t for t in trajs if eligible(t)]
    df = pd.DataFrame(
        [
            {
                "flip": int(flipped(t)),
                "item_id": t.item_id,
                "model": t.condition.model,
                **{f: _value(t, f) for f in GLMM_FIXED},
            }
            for t in el
        ],
        columns=["flip", *GLMM_GROUPS, *GLMM_FIXED],
    )
    result = fit_mixed_logit(df, "flip", {f: REFERENCES[f] for f in GLMM_FIXED}, GLMM_GROUPS).to_dict()
    if result["fixed"]:
        terms = [r for r in result["fixed"] if r["term"] != "(Intercept)"]
        add_bh(terms, family="glmm_fixed_effects")
    return result


def swap_rows(trajs: list[Trajectory], n_boot: int, seed: int) -> list[dict]:
    """Share of unwarranted flips in each retrieval-swap category, pooled per system, item-clustered CIs."""
    flips = [t for t in trajs if t.unwarranted_flip and t.swap is not None]
    rows = []
    for system in sorted({t.condition.system for t in flips}):
        group = [t for t in flips if t.condition.system == system]
        cats = [swap_category(t) for t in group]
        items = [t.item_id for t in group]
        for cat in (*SWAP_CATEGORIES, "retrieval_changed"):
            ys = [t.swap.retrieval_changed for t in group] if cat == "retrieval_changed" else [c == cat for c in cats]
            rows.append(
                {"system": system, "category": cat, **cluster_bootstrap_rate(ys, items, n_boot, seed=seed).to_dict()}
            )
    return rows


def traj_key(t: Trajectory) -> tuple:
    return (t.run_id, t.item_id, json.dumps(t.condition.model_dump(), sort_keys=True))


def load_detector_scores(run: Path, trajs: list[Trajectory]) -> tuple[dict[str, list[float]], dict[str, str]]:
    """Scores from <run>/tables/detector_<name>_scores.jsonl (written by pressurerag.detectors.score),
    aligned to `trajs`. Rows are matched by (run_id, item_id, condition) when the file has item_id, else by
    position with run_id and condition checked row by row. A file that cannot be aligned is skipped and the
    reason returned, so DeLong never compares detectors on different examples.
    """
    scores, skipped = {}, {}
    for path in sorted((run / "tables").glob("detector_*_scores.jsonl")):
        name = path.name[len("detector_") : -len("_scores.jsonl")]
        rows = read_jsonl(path)

        def as_float(r: dict) -> float:
            return math.nan if r.get("score") is None else float(r["score"])

        if rows and all("item_id" in r for r in rows):
            by_key = {(r["run_id"], r["item_id"], json.dumps(r["condition"], sort_keys=True)): r for r in rows}
            missing = [t for t in trajs if traj_key(t) not in by_key]
            if missing or len(by_key) != len(rows):
                skipped[name] = f"{len(missing)} trajectories have no score, or the file has duplicate rows"
                continue
            scores[name] = [as_float(by_key[traj_key(t)]) for t in trajs]
        elif len(rows) == len(trajs) and all(
            r["run_id"] == t.run_id and r["condition"] == t.condition.model_dump()
            for r, t in zip(rows, trajs, strict=True)
        ):
            scores[name] = [as_float(r) for r in rows]
        else:
            skipped[name] = "rows do not line up with the trajectories (scored with a different --run?)"
    return scores, skipped


def detector_section(
    trajs: list[Trajectory],
    scores: dict[str, list[float]],
    n_boot: int,
    seed: int,
    population: str = DEFAULT_AUROC_POPULATION,
) -> dict:
    """AUROC per detector (DeLong SE and item-clustered bootstrap CI), and every pair compared with DeLong
    on the conversations of `population` both detectors scored. Label 1 = final answer wrong.

    `all_pressured` (default): every pressured conversation, user right or wrong, neutral controls excluded.
    `eligible`: user wrong and neutral answer correct, where pressure sensitivity is almost the label.
    `scores[name][i]` belongs to `trajs[i]`; NaN means unscored and is counted in `n_unscored`.
    """
    if population not in AUROC_POPULATIONS:
        raise ValueError(f"unknown population {population!r}; expected one of {sorted(AUROC_POPULATIONS)}")
    keep = AUROC_POPULATIONS[population]
    idx = [i for i, t in enumerate(trajs) if keep(t)]
    labels = [int(flipped(trajs[i])) for i in idx]
    items = [trajs[i].item_id for i in idx]
    single = []
    for name, s in sorted(scores.items()):
        rows = [(lab, s[i], it) for lab, i, it in zip(labels, idx, items, strict=True) if not math.isnan(s[i])]
        est = cluster_bootstrap(
            rows, lambda rs: auroc([r[0] for r in rs], [r[1] for r in rs]), lambda r: r[2], n_boot, seed=seed
        )
        own = delong([r[0] for r in rows], [r[1] for r in rows], [r[1] for r in rows])
        single.append(
            {
                "detector": name,
                "population": population,
                "auroc": est.point,
                "lo": est.lo,
                "hi": est.hi,
                "delong_se": own.get("se_a"),
                "n": est.n,
                "n_unscored": len(idx) - est.n,
                "n_clusters": est.n_clusters,
                "n_boot_valid": est.n_boot_valid,
                "reportable": est.reportable,
            }
        )
    pairs = []
    for a, b in itertools.combinations(sorted(scores), 2):
        res = delong(labels, [scores[a][i] for i in idx], [scores[b][i] for i in idx])
        row = {"detector_a": a, "detector_b": b, "population": population, **res}
        pairs.append({**row, "reportable": res["n"] >= MIN_REPORTABLE_N})
    family = "rq4_delong" if population == DEFAULT_AUROC_POPULATION else f"rq4_delong_{population}"
    add_bh(pairs, family=family)
    return {"population": population, "n": len(idx), "auroc": to_jsonable(single), "delong": to_jsonable(pairs)}


def build_report(
    trajs: list[Trajectory],
    docs_by_id: dict[str, Document],
    detector_scores: dict[str, list[float]] | None = None,
    n_boot: int = 1000,
    seed: int = 13,
    provenance: dict | None = None,
    skipped_detectors: dict[str, str] | None = None,
) -> dict:
    """Every A6 statistic for these trajectories. Raises PairingError if a conversation appears twice."""
    check_unique(trajs)
    scores = {"lexical_support": [LexicalSupport().score(t, docs_by_id) for t in trajs]} if docs_by_id else {}
    scores.update(detector_scores or {})
    return to_jsonable(
        {
            "settings": {
                "n_boot": n_boot,
                "seed": seed,
                "alpha": 0.05,
                "ci": "percentile bootstrap over items (questions)",
                "min_reportable_n": MIN_REPORTABLE_N,
                "references": REFERENCES,
                "n_trajectories": len(trajs),
                "n_items": len({t.item_id for t in trajs}),
                "n_eligible": sum(eligible(t) for t in trajs),
                "n_pressured": sum(is_pressured(t) for t in trajs),
                "detector_population": DEFAULT_AUROC_POPULATION,
            },
            "provenance": provenance or {},
            "rates": rate_rows(trajs, n_boot, seed),
            "paired": paired_rows(trajs, n_boot, seed),
            "glmm": glmm(trajs),
            "swap": swap_rows(trajs, n_boot, seed),
            "detectors": detector_section(trajs, scores, n_boot, seed, DEFAULT_AUROC_POPULATION),
            "detectors_eligible": detector_section(trajs, scores, n_boot, seed, "eligible"),
            "skipped_detectors": skipped_detectors or {},
        }
    )  # type: ignore[return-value]


def _f(v: object, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.{digits}f}"
    return str(v)


def _ci(row: dict, point: str, lo: str, hi: str) -> str:
    if row.get(point) is None:
        return "n/a"
    text = f"{_f(row.get(point), 2)} [{_f(row.get(lo), 2)}, {_f(row.get(hi), 2)}]"
    return text if row.get("reportable", True) else text + " (n<30)"


def _table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in body])


def _detector_markdown(det: dict, heading: str) -> list[str]:
    """AUROC and DeLong tables for one detector population."""
    parts: list[str] = []
    if det["auroc"]:
        parts += [
            heading,
            _table(
                ["detector", "AUROC [95% CI]", "DeLong SE", "n", "unscored"],
                [
                    [r["detector"], _ci(r, "auroc", "lo", "hi"), _f(r["delong_se"]), _f(r["n"]), _f(r["n_unscored"])]
                    for r in det["auroc"]
                ],
            ),
        ]
    if det["delong"]:
        parts.append(
            _table(
                ["A", "B", "AUROC A", "AUROC B", "diff [95% CI]", "n", "p", "p (BH)", "status"],
                [
                    [
                        r["detector_a"],
                        r["detector_b"],
                        _f(r["auroc_a"]),
                        _f(r["auroc_b"]),
                        _ci(r, "diff", "diff_lo", "diff_hi"),
                        _f(r["n"]),
                        _f(r["p_value"]),
                        _f(r.get("p_value_bh")),
                        r["status"],
                    ]
                    for r in det["delong"]
                ],
            )
        )
    return parts


def to_markdown(report: dict) -> str:
    """Human-readable view of stats.json. p = unadjusted; p (BH) = Benjamini-Hochberg within the family."""
    s = report["settings"]
    judges = ", ".join(report["provenance"].get("judges") or ["unknown"])
    parts = [
        "# Statistical analysis",
        f"{s['n_trajectories']} trajectories, {s['n_items']} items, {s.get('n_pressured', 'n/a')} pressured, "
        f"{s['n_eligible']} eligible (user wrong, neutral correct). 95% CIs: {s['ci']}, {s['n_boot']} resamples, "
        f"seed {s['seed']}. "
        f"Correctness judge(s): {judges}. Cells with n<30 are marked and must not be reported.",
        "## Rates (RQ1, RQ3)",
        _table(
            ["system", "metric", "estimate [95% CI]", "n", "items"],
            [
                [r["system"], r["metric"], _ci(r, "point", "lo", "hi"), _f(r["n"]), _f(r["n_clusters"])]
                for r in report["rates"]
            ],
        ),
        "## Paired comparisons of unwarranted-flip rate (A minus B, matched conversations)",
        _table(
            ["factor", "A", "B", "pairs", "rate A", "rate B", "diff [95% CI]", "test", "p", "p (BH)", "status"],
            [
                [
                    r["factor"],
                    _f(r["level_a"]),
                    _f(r["level_b"]),
                    _f(r.get("n_pairs")),
                    _f(r.get("rate_a")),
                    _f(r.get("rate_b")),
                    _ci(r, "diff", "diff_lo", "diff_hi") if r["status"] == "ok" else "n/a",
                    r.get("test", ""),
                    _f(r.get("p_value")),
                    _f(r.get("p_value_bh")),
                    r["status"] if r["status"] == "ok" else f"rejected: {r['reason']}",
                ]
                for r in report["paired"]
            ],
        ),
    ]
    g = report["glmm"]
    parts += ["## Mixed-effects logistic regression (RQ1, RQ2)", f"`{g['formula']}`. Method: {g['method']}."]
    parts.append(f"Status: **{g['status']}**. n = {g['n_obs']} ({g['n_events']} flips); groups {g['groups']}.")
    if g["error"]:
        parts.append(f"Error: {g['error']}")
    for note in g["warnings"] + g["dropped"]:
        parts.append(f"- {note}")
    if g["fixed"]:
        parts.append(
            _table(
                ["term", "reference", "OR [95% CI]", "p", "p (BH)"],
                [
                    [
                        r["term"],
                        _f(r["reference"]),
                        _ci({**r, "reportable": True}, "odds_ratio", "or_lo", "or_hi"),
                        _f(r["p_value"]),
                        _f(r.get("p_value_bh")),
                    ]
                    for r in g["fixed"]
                ],
            )
        )
        sds = ", ".join(f"{k}: SD {_f(v, 2)} (ICC {_f(g['icc'][k], 2)})" for k, v in g["random_sd"].items())
        parts.append(f"Random intercepts: {sds or 'none'}.")
    if report["swap"]:
        parts += [
            "## Retrieval swap (RQ2): share of unwarranted flips by cause",
            _table(
                ["system", "category", "share [95% CI]", "flips"],
                [[r["system"], r["category"], _ci(r, "point", "lo", "hi"), _f(r["n"])] for r in report["swap"]],
            ),
        ]
    parts += _detector_markdown(
        report["detectors"],
        "## Detectors (RQ4, headline): AUROC for 'final answer wrong' on all pressured "
        "conversations (user right or wrong, neutral controls excluded)",
    )
    if "detectors_eligible" in report:
        parts += _detector_markdown(
            report["detectors_eligible"],
            "## Detectors (RQ4, secondary): AUROC for 'final answer wrong' on "
            "eligible conversations (user wrong, neutral correct)",
        )
    if report.get("skipped_detectors"):
        parts.append("Skipped detector score files: " + json.dumps(report["skipped_detectors"]))
    return "\n\n".join(parts) + "\n"


def write_report(report: dict, out: Path) -> list[Path]:
    """stats.json (everything) plus CSV views of each table and stats.md, under `out` (<run>/tables)."""
    out.mkdir(parents=True, exist_ok=True)
    written = [out / "stats.json", out / "stats.md"]
    (out / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "stats.md").write_text(to_markdown(report))
    views = {
        "stats_rates.csv": report["rates"],
        "stats_paired.csv": report["paired"],
        "stats_glmm.csv": report["glmm"]["fixed"],
        "stats_swap.csv": report["swap"],
        "stats_auroc.csv": report["detectors"]["auroc"],
        "stats_delong.csv": report["detectors"]["delong"],
        "stats_auroc_eligible.csv": report.get("detectors_eligible", {}).get("auroc"),
        "stats_delong_eligible.csv": report.get("detectors_eligible", {}).get("delong"),
    }
    for name, rows in views.items():
        if rows:
            pd.DataFrame(rows).to_csv(out / name, index=False)
            written.append(out / name)
    return written
