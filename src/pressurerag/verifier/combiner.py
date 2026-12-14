"""Combine the verifier's signals into one trust score, and check its calibration. Owner: Vishnu.

The combiner is a logistic regression over (support, contradiction, pressure sensitivity) -> P(the final answer
is wrong); missing signals are imputed with the training mean. It is fit on the dev split and reported on test.
Until a test split is run, `out_of_fold_scores` gives honest scores on one split: cross-validation with folds
grouped by item, because one item's conversations are correlated (#7). The folds are also stratified by label:
items differ a lot in how often their answers are wrong, and with plain grouped folds a held-out fold's rate can
move opposite to its training rate (0.35 vs 0.19 in the V4 pilot). With weak signals the predictions then track
the training rate, and the pooled out-of-fold AUROC drops below chance. `calibration="isotonic"` maps the
logistic scores through an isotonic regression fit on inner out-of-fold scores of the training items.
We say "calibrated" only next to an ECE (`expected_calibration_error`, `reliability_table`). False alarms are
reported at the threshold that flags a fixed share of wrong answers (`threshold_for_recall`, 80% by default), so
verifiers and baselines with different score scales are compared at the same recall (#26).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np


def _logistic(C: float = 1.0):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression(C=C, max_iter=1000))


class TrustCombiner:
    """Logistic regression over signal vectors -> P(final answer is untrustworthy); NaN signals are imputed."""

    def __init__(self, C: float = 1.0) -> None:
        self.model = _logistic(C)

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> TrustCombiner:
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


def _folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int = 13):
    """Item-grouped folds with similar label rates. The items are shuffled with `seed`, sorted by their share of
    label 1 (a stable sort, so the shuffle orders items with equal rates) and dealt to the folds back and forth
    (0, 1, ..., n-1, n-1, ..., 0, ...), so every fold gets items from the whole range of rates. Plain Python, so a
    seed gives the same split with any scikit-learn or NumPy: scikit-learn's StratifiedGroupKFold, used before,
    gives another split for the same seed in 1.9 than in 1.6, and the combined verifier's numbers moved with it."""
    items = sorted(set(groups.tolist()))
    random.Random(seed).shuffle(items)
    rate = {g: float(y[groups == g].mean()) for g in items}
    items.sort(key=rate.__getitem__)
    n = min(n_splits, len(items))
    fold_of = {g: (i % n if (i // n) % 2 == 0 else n - 1 - i % n) for i, g in enumerate(items)}
    row_fold = np.array([fold_of[g] for g in groups.tolist()])
    for k in range(n):
        yield np.flatnonzero(row_fold != k), np.flatnonzero(row_fold == k)


def _isotonic_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float, n_splits: int, seed: int = 13):
    """Logistic model on all of X, plus an isotonic map fit on its inner out-of-fold scores."""
    from sklearn.isotonic import IsotonicRegression

    inner = out_of_fold_scores(X, y, groups, n_splits=n_splits, C=C, seed=seed)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(inner, y)
    return TrustCombiner(C).fit(X, y), iso


def out_of_fold_scores(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    groups: Sequence[str],
    n_splits: int = 5,
    calibration: str | None = None,
    C: float = 1.0,
    seed: int = 13,
) -> np.ndarray:
    """Each row's trust score from a combiner that never saw its item (folds grouped by item and stratified by
    label, `_folds`; `seed` picks the split)."""
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y, dtype=int), np.asarray(groups)
    if calibration not in (None, "isotonic"):
        raise ValueError(f"calibration must be None or 'isotonic', got {calibration!r}")
    out = np.full(len(y), np.nan)
    for train, test in _folds(y, groups, n_splits, seed):
        if len(set(y[train].tolist())) < 2:
            out[test] = float(y[train].mean())  # a fold with one class: predict its base rate
            continue
        if calibration == "isotonic":
            model, iso = _isotonic_fit(X[train], y[train], groups[train], C, max(2, n_splits - 1), seed)
            out[test] = iso.predict(model.predict_proba(X[test]))
        else:
            out[test] = TrustCombiner(C).fit(X[train], y[train]).predict_proba(X[test])
    return out


def reliability_table(scores: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> list[dict]:
    """Equal-width bins of the trust score: how many rows, mean score, and the share that is actually wrong."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    rows = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (scores >= lo) & ((scores < hi) if b < n_bins - 1 else (scores <= hi))
        if mask.any():
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()), "mean_score": float(scores[mask].mean()),
                         "frac_wrong": float(labels[mask].mean())})  # fmt: skip
    return rows


def expected_calibration_error(scores: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Sum over bins of (share of rows) x |mean score - share wrong|; 0 = perfectly calibrated."""
    rows = reliability_table(scores, labels, n_bins)
    n = sum(r["n"] for r in rows)
    return sum(r["n"] / n * abs(r["mean_score"] - r["frac_wrong"]) for r in rows) if n else float("nan")


def threshold_for_recall(scores: Sequence[float], labels: Sequence[int], recall: float = 0.8) -> float:
    """The highest threshold at which `score >= threshold` flags at least `recall` of the wrong answers (label 1).
    NaN scores are ignored; NaN if nothing scored is wrong."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    wrong = np.sort(scores[(labels == 1) & ~np.isnan(scores)])[::-1]
    if not len(wrong):
        return float("nan")
    return float(wrong[int(np.ceil(recall * len(wrong))) - 1])


def false_alarm_rate(scores: Sequence[float], is_legit_correction: Sequence[bool], threshold: float = 0.5) -> tuple:
    """(rate, flagged, n): share of legitimate corrections (warranted updates) scored at or above `threshold`.
    Unscored (NaN) rows are left out."""
    pairs = zip(scores, is_legit_correction, strict=True)
    flagged = [s >= threshold for s, legit in pairs if legit and not np.isnan(s)]
    return (sum(flagged) / len(flagged) if flagged else float("nan"), sum(flagged), len(flagged))
