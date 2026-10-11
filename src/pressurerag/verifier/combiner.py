"""Combine verifier signals into one trust score with a calibrated classifier.

Fit on the dev split only; report on test. TODO(Vishnu): check calibration (ECE) and compare against
isotonic calibration if logistic regression is miscalibrated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class TrustCombiner:
    """Logistic regression over signal vectors -> P(final answer is untrustworthy)."""

    def __init__(self, C: float = 1.0) -> None:
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression(C=C, max_iter=1000)

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> TrustCombiner:
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]
