"""
ClassicalSVMBaseline: sklearn SVC with RBF kernel for head-to-head comparison
against the quantum kernel SVM.

The RBF kernel is k(x, x') = exp(-γ||x - x'||²), which can be viewed as
computing inner products in an infinite-dimensional feature space.  It is the
standard classical benchmark for kernel methods.
"""

from __future__ import annotations

import time
import numpy as np
from numpy.typing import NDArray
from typing import Any

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


class ClassicalSVMBaseline:
    """
    Classical SVM with RBF kernel.

    Parameters
    ----------
    C : float
        SVM regularisation parameter.
    gamma : str | float
        RBF kernel coefficient. 'scale' uses 1/(n_features * X.var()).
    seed : int
        Random seed.
    """

    def __init__(
        self,
        C: float = 1.0,
        gamma: str | float = "scale",
        seed: int = 42,
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.seed = seed
        self._svc = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed)
        self._train_time: float = 0.0

    def fit(
        self, X_train: NDArray[np.float64], y_train: NDArray
    ) -> "ClassicalSVMBaseline":
        """
        Fit the RBF SVM.

        Parameters
        ----------
        X_train : (n_samples, n_features)
        y_train : (n_samples,)

        Returns
        -------
        self
        """
        t0 = time.perf_counter()
        self._svc.fit(X_train, y_train)
        self._train_time = time.perf_counter() - t0
        return self

    def predict(self, X_test: NDArray[np.float64]) -> NDArray:
        """Predict class labels for X_test."""
        return self._svc.predict(X_test)

    def score(
        self,
        X_test: NDArray[np.float64],
        y_test: NDArray,
    ) -> dict[str, Any]:
        """
        Compute classification metrics on X_test.

        Returns
        -------
        dict with keys: accuracy, precision, recall, f1, report, train_time_s.
        """
        y_pred = self.predict(X_test)
        avg = "binary" if len(np.unique(y_test)) == 2 else "weighted"
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
            "recall": recall_score(y_test, y_pred, average=avg, zero_division=0),
            "f1": f1_score(y_test, y_pred, average=avg, zero_division=0),
            "report": classification_report(y_test, y_pred, zero_division=0),
            "train_time_s": self._train_time,
        }

    def __repr__(self) -> str:
        return f"ClassicalSVMBaseline(C={self.C}, gamma={self.gamma!r})"
