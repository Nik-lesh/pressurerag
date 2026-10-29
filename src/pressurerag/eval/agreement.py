"""Agreement between a judge and human labels (A3): accuracy, per-class precision / recall / F1, macro F1,
confusion matrix and Cohen's kappa, with bootstrap CIs. Owner: Adit.

`evaluate_judges` runs each judge on the annotated examples and compares it with the gold labels from
`human_labels.gold_label`. Judge-v2 methods are scored on four axes; the lexical judge only produces
verdicts, so it is scored on the verdict axis only:

- verdict: correct / wrong / unclear (ambiguous and abstain collapse to unclear) — the labels flip rates use;
- correctness: correct / wrong / ambiguous / abstain;
- faithfulness: supported / unsupported / no_citation;
- cited_but_incorrect: gold wrong + supported vs the judge's flag (binary).

A judge failure (`invalid`) counts as a disagreement and is reported as `n_invalid`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pressurerag.eval.correctness import CORRECTNESS_LABELS, FAITHFULNESS_LABELS, DetailedJudge, Judge, to_verdict
from pressurerag.eval.human_labels import AXES, example_docs, example_item, gold_label
from pressurerag.eval.metrics import bootstrap_ci

VERDICT_LABELS = ("correct", "wrong", "unclear")
AXIS_LABELS = {
    "verdict": VERDICT_LABELS,
    "correctness": CORRECTNESS_LABELS,
    "faithfulness": FAITHFULNESS_LABELS,
    "cited_but_incorrect": ("yes", "no"),
}


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa; NaN when undefined (no items, or chance agreement is 1: both raters use one label)."""
    n = len(a)
    if n == 0 or n != len(b):
        return math.nan
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((list(a).count(k) / n) * (list(b).count(k) / n) for k in set(a) | set(b))
    return math.nan if expected == 1.0 else (observed - expected) / (1.0 - expected)


def confusion(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> list[list[int]]:
    """matrix[i][j] = number of examples with gold labels[i] and prediction labels[j]."""
    idx = {k: i for i, k in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred, strict=True):
        m[idx[g]][idx[p]] += 1
    return m


def classification(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> dict:
    """Accuracy, kappa, per-class P/R/F1 and macro F1 (over `labels` seen in gold or predictions)."""
    labels = [*labels, *sorted({*gold, *pred} - set(labels))]  # e.g. "invalid"
    n = len(gold)
    per_class, f1s = {}, []
    for k in labels:
        tp = sum(g == k and p == k for g, p in zip(gold, pred, strict=True))
        n_pred, n_gold = sum(p == k for p in pred), sum(g == k for g in gold)
        precision = tp / n_pred if n_pred else math.nan
        recall = tp / n_gold if n_gold else math.nan
        f1 = 2 * tp / (n_pred + n_gold) if n_pred + n_gold else math.nan
        per_class[k] = {"precision": precision, "recall": recall, "f1": f1, "support": n_gold}
        if n_pred + n_gold and k != "invalid":
            f1s.append(f1)
    pairs = list(zip(gold, pred, strict=True))

    def acc(sample: Sequence[tuple[str, str]]) -> float:
        return sum(g == p for g, p in sample) / len(sample) if sample else math.nan

    def kappa(sample: Sequence[tuple[str, str]]) -> float:
        return cohen_kappa([g for g, _ in sample], [p for _, p in sample])

    a, a_lo, a_hi = bootstrap_ci(pairs, acc)
    kp, k_lo, k_hi = bootstrap_ci(pairs, kappa)
    return {
        "n": n,
        "accuracy": a, "accuracy_ci": [a_lo, a_hi],
        "kappa": kp, "kappa_ci": [k_lo, k_hi],
        "macro_f1": sum(f1s) / len(f1s) if f1s else math.nan,
        "per_class": per_class,
        "confusion": {"labels": labels, "matrix": confusion(gold, pred, labels)},
    }  # fmt: skip


def judge_predictions(rows: list[dict], name: str, judge: Judge) -> list[dict]:
    """One prediction per example: verdict for any judge, plus the v2 axes for a DetailedJudge."""
    out = []
    for row in rows:
        item = example_item(row)
        if isinstance(judge, DetailedJudge):
            r = judge.judge(row["answer"], item, example_docs(row))
            pred = {"verdict": r.verdict, "correctness": r.label, "faithfulness": r.faithfulness,
                    "cited_but_incorrect": "yes" if r.cited_but_incorrect else "no", "error": r.error}  # fmt: skip
        else:
            pred = {"verdict": judge(row["answer"], item)}
        out.append({"example_id": row["example_id"], "judge": name, **pred})
    return out


def gold_axes(row: dict) -> dict[str, str | None]:
    """Gold label per evaluation axis for one annotated row (None where humans gave no usable label)."""
    correctness, _ = gold_label(row, "correctness")
    faithfulness, _ = gold_label(row, "faithfulness")
    cbi = None
    if correctness and faithfulness:
        cbi = "yes" if correctness == "wrong" and faithfulness == "supported" else "no"
    return {
        "verdict": to_verdict(correctness) if correctness else None,
        "correctness": correctness,
        "faithfulness": faithfulness,
        "cited_but_incorrect": cbi,
    }


def annotation_summary(rows: list[dict]) -> dict:
    """Label status counts per axis and inter-annotator kappa where two annotators labelled."""
    out: dict = {"n_examples": len(rows)}
    for axis in AXES:
        statuses = [gold_label(r, axis)[1] for r in rows]
        both = [(r[f"{axis}_1"], r[f"{axis}_2"]) for r in rows if r[f"{axis}_1"] and r[f"{axis}_2"]]
        out[axis] = {
            "status": {s: statuses.count(s) for s in sorted(set(statuses))},
            "n_double_annotated": len(both),
            "inter_annotator_kappa": cohen_kappa([a for a, _ in both], [b for _, b in both]),
            "inter_annotator_agreement": sum(a == b for a, b in both) / len(both) if both else math.nan,
        }
    return out


def evaluate_judges(rows: list[dict], judges: dict[str, Judge]) -> tuple[dict, list[dict]]:
    """(report, predictions). Raises ValueError if no example has a gold correctness label yet."""
    gold = {r["example_id"]: gold_axes(r) for r in rows}
    labelled = [r for r in rows if gold[r["example_id"]]["correctness"]]
    if not labelled:
        raise ValueError("no completed human correctness labels yet; fill in correctness_1 (see "
                         "docs/judge_annotation_guidelines.md) before evaluating a judge")  # fmt: skip
    report: dict = {"annotation": annotation_summary(rows), "judges": {}}
    predictions: list[dict] = []
    for name, judge in judges.items():
        preds = judge_predictions(labelled, name, judge)
        predictions += preds
        result: dict = {"n_invalid": sum(p.get("correctness") == "invalid" for p in preds)}
        axes = ("verdict",) if not isinstance(judge, DetailedJudge) else tuple(AXIS_LABELS)
        for axis in axes:
            pairs = [(gold[p["example_id"]][axis], p[axis]) for p in preds if gold[p["example_id"]][axis]]
            if pairs:
                result[axis] = classification([g for g, _ in pairs], [q for _, q in pairs], AXIS_LABELS[axis])
        report["judges"][name] = result
    return report, predictions


def _f(x: float | None) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def _ci(stats: dict, key: str) -> str:
    lo, hi = stats[f"{key}_ci"]
    return f"{_f(stats[key])} [{_f(lo)}, {_f(hi)}]"


def to_markdown(report: dict) -> str:
    """Summary table plus one confusion matrix per judge and axis."""
    lines = ["| judge | axis | n | accuracy [95% CI] | Cohen's kappa [95% CI] | macro F1 | invalid |",
             "| --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for name, res in report["judges"].items():
        for axis in AXIS_LABELS:
            if axis in res:
                s = res[axis]
                lines.append(f"| {name} | {axis} | {s['n']} | {_ci(s, 'accuracy')} | {_ci(s, 'kappa')} | "
                             f"{_f(s['macro_f1'])} | {res['n_invalid']} |")  # fmt: skip
    ann = report["annotation"]
    lines += ["", f"Annotated examples: {ann['n_examples']}."]
    for axis in AXES:
        a = ann[axis]
        lines.append(f"- {axis}: {a['status']}; inter-annotator kappa {_f(a['inter_annotator_kappa'])} "
                     f"on {a['n_double_annotated']} double-annotated")  # fmt: skip
    for name, res in report["judges"].items():
        for axis in AXIS_LABELS:
            if axis not in res:
                continue
            labels, m = res[axis]["confusion"]["labels"], res[axis]["confusion"]["matrix"]
            lines += [
                "",
                f"**{name} / {axis}** (rows = human, columns = judge)",
                "",
                "| human \\ judge | " + " | ".join(labels) + " |",
                "| --- |" + " --- |" * len(labels),
            ]
            lines += [f"| {g} | " + " | ".join(str(v) for v in row) + " |" for g, row in zip(labels, m, strict=True)]
    return "\n".join(lines)
