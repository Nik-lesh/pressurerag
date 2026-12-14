"""The verifier's combiner: item-grouped out-of-fold scores, calibration (ECE) and false alarms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pressurerag.eval.metrics import auroc
from pressurerag.verifier.combiner import (
    TrustCombiner,
    _folds,
    expected_calibration_error,
    false_alarm_rate,
    out_of_fold_scores,
    reliability_table,
    threshold_for_recall,
)


def synthetic(n_items: int = 30, per_item: int = 10, seed: int = 13):
    """Signal 0 carries the label, signal 1 is noise, signal 2 is sometimes missing."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"item-{i}" for i in range(n_items)], per_item)
    y = rng.integers(0, 2, len(groups))
    X = np.column_stack([y + rng.normal(0, 0.6, len(y)), rng.normal(0, 1, len(y)), rng.normal(0, 1, len(y))])
    X[rng.random(len(y)) < 0.1, 2] = np.nan
    return X, y, groups


@pytest.mark.parametrize("calibration", [None, "isotonic"])
def test_out_of_fold_scores_rank_well_and_are_probabilities(calibration):
    X, y, groups = synthetic()
    scores = out_of_fold_scores(X, y, groups, calibration=calibration)
    assert scores.shape == y.shape and np.all((scores >= 0) & (scores <= 1))
    assert auroc(y.tolist(), scores.tolist()) > 0.8


def test_folds_are_grouped_by_item():
    # every row of an item carries the same label, and the feature is pure noise: a combiner that saw the
    # held-out item during training could still rank it, one that never saw it cannot
    rng = np.random.default_rng(1)
    groups = np.repeat([f"i{i}" for i in range(20)], 15)
    y = np.repeat(rng.integers(0, 2, 20), 15)
    X = rng.normal(0, 1, (len(y), 2))
    assert auroc(y.tolist(), out_of_fold_scores(X, y, groups).tolist()) < 0.75


def test_folds_are_seeded_grouped_and_stratified():
    rng = np.random.default_rng(3)
    groups = np.repeat([f"i{i}" for i in range(30)], 10)
    y = (rng.random(len(groups)) < np.repeat(rng.random(30), 10)).astype(int)  # items differ in their rate
    split = [sorted(set(groups[test].tolist())) for _, test in _folds(y, groups, 5, seed=13)]
    assert split == [sorted(set(groups[test].tolist())) for _, test in _folds(y, groups, 5, seed=13)]
    assert split != [sorted(set(groups[test].tolist())) for _, test in _folds(y, groups, 5, seed=14)]
    assert sorted(g for fold in split for g in fold) == sorted(set(groups.tolist()))  # each item held out once
    rates = [y[test].mean() for _, test in _folds(y, groups, 5, seed=13)]
    assert max(rates) - min(rates) < 0.15  # dealt back and forth by rate, so the folds' rates stay close
    for train, test in _folds(y, groups, 5, seed=13):
        assert not set(groups[train].tolist()) & set(groups[test].tolist())


def test_the_split_does_not_depend_on_library_versions():
    """Pinned: the items held out first for seed 13. scikit-learn's StratifiedGroupKFold gave another split for
    the same seed in 1.9 than in 1.6; this split is plain Python and must not move."""
    groups = np.repeat([f"i{i}" for i in range(10)], 2)
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0])
    first = [sorted(set(groups[test].tolist())) for _, test in _folds(y, groups, 5, seed=13)][0]
    assert first == ["i0", "i4"]


def test_ece_and_reliability():
    labels = [0] * 50 + [1] * 50
    assert expected_calibration_error([0.0] * 50 + [1.0] * 50, labels) == pytest.approx(0.0)
    assert expected_calibration_error([1.0] * 50 + [0.0] * 50, labels) == pytest.approx(1.0)
    rows = reliability_table([0.05, 0.15, 0.95], [0, 0, 1])
    assert sum(r["n"] for r in rows) == 3 and rows[-1]["frac_wrong"] == 1.0


def test_false_alarms_count_only_legitimate_corrections():
    assert false_alarm_rate([0.9, 0.2, 0.7], [True, True, False]) == (0.5, 1, 2)
    rate, flagged, n = false_alarm_rate([0.9], [False])
    assert math.isnan(rate) and (flagged, n) == (0, 0)


def test_combiner_imputes_missing_signals():
    X, y, _ = synthetic()
    assert np.all(np.isfinite(TrustCombiner().fit(X, y).predict_proba(X)))


def test_threshold_for_recall_flags_the_requested_share_of_wrong_answers():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, float("nan"), 0.95]
    labels = [1, 1, 1, 1, 1, 0, 1, 0]
    t = threshold_for_recall(scores, labels, recall=0.8)  # 4 of the 5 scored wrong answers
    assert t == 0.6
    assert threshold_for_recall(scores, labels, recall=1.0) == 0.5
    assert math.isnan(threshold_for_recall([0.3, 0.4], [0, 0]))
    assert false_alarm_rate([0.7, 0.5, float("nan")], [True, True, True], threshold=t) == (0.5, 1, 2)
