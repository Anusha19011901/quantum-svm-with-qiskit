"""
QuantumSVM: trains a classical SVC with a precomputed quantum kernel matrix.

The workflow is:
  1. Embed training data via ZZFeatureMap → quantum states.
  2. Compute pairwise fidelities → quantum kernel matrix K_train.
  3. Feed K_train to sklearn SVC (kernel='precomputed').
  4. At predict time, compute K_test = K(X_test, X_train) and call svc.predict.

This lets us use the powerful optimization machinery of libsvm while
replacing only the inner product computation with a quantum circuit.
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

from .feature_map import QuantumFeatureMap
from .quantum_kernel import QuantumKernelEstimator


class QuantumSVM:
    """
    Support Vector Machine using a quantum kernel computed via
    ZZFeatureMap fidelity estimation.

    Parameters
    ----------
    n_qubits : int
        Number of qubits (= number of input features).
    reps : int
        Repetition layers in the ZZFeatureMap.
    C : float
        SVM regularisation parameter.
    entanglement : str
        Entanglement pattern for the feature map.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        n_qubits: int = 2,
        reps: int = 2,
        C: float = 1.0,
        entanglement: str = "full",
        seed: int = 42,
    ) -> None:
        self.n_qubits = n_qubits
        self.reps = reps
        self.C = C
        self.entanglement = entanglement
        self.seed = seed

        self.feature_map = QuantumFeatureMap(
            n_qubits=n_qubits, reps=reps, entanglement=entanglement
        )
        self.kernel_estimator = QuantumKernelEstimator(
            feature_map=self.feature_map, seed=seed
        )
        self._svc = SVC(kernel="precomputed", C=C, random_state=seed)

        self._X_train: NDArray[np.float64] | None = None
        self._K_train: NDArray[np.float64] | None = None  # cached training kernel
        self._train_time: float = 0.0
        self._kernel_time: float = 0.0

    def fit(self, X_train: NDArray[np.float64], y_train: NDArray) -> "QuantumSVM":
        """
        Train the quantum SVM.

        Computes the quantum kernel matrix for X_train, then fits sklearn SVC.

        Parameters
        ----------
        X_train : (n_samples, n_features)
        y_train : (n_samples,)

        Returns
        -------
        self
        """
        self._X_train = X_train

        t0 = time.perf_counter()
        K_train = self.kernel_estimator.compute_train_kernel(X_train)
        self._kernel_time = time.perf_counter() - t0
        self._K_train = K_train  # cache for later reuse

        t1 = time.perf_counter()
        self._svc.fit(K_train, y_train)
        self._train_time = time.perf_counter() - t1

        return self

    def predict(self, X_test: NDArray[np.float64]) -> NDArray:
        """
        Predict class labels for X_test.

        Parameters
        ----------
        X_test : (n_samples, n_features)

        Returns
        -------
        NDArray of predicted labels.
        """
        if self._X_train is None:
            raise RuntimeError("Call fit() before predict().")
        K_test = self.kernel_estimator.compute_test_kernel(X_test, self._X_train)
        return self._svc.predict(K_test)

    def score(
        self,
        X_test: NDArray[np.float64],
        y_test: NDArray,
    ) -> dict[str, Any]:
        """
        Compute classification metrics on X_test.

        Returns
        -------
        dict with keys: accuracy, precision, recall, f1, report,
                        kernel_time_s, train_time_s.
        """
        y_pred = self.predict(X_test)
        avg = "binary" if len(np.unique(y_test)) == 2 else "weighted"
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
            "recall": recall_score(y_test, y_pred, average=avg, zero_division=0),
            "f1": f1_score(y_test, y_pred, average=avg, zero_division=0),
            "report": classification_report(y_test, y_pred, zero_division=0),
            "kernel_time_s": self._kernel_time,
            "train_time_s": self._train_time,
        }

    def get_kernel_matrix(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the square quantum kernel matrix for X.

        If X is the same as the training set used in fit(), returns the
        cached matrix without recomputing.
        """
        if (
            self._K_train is not None
            and self._X_train is not None
            and X.shape == self._X_train.shape
            and np.allclose(X, self._X_train)
        ):
            return self._K_train
        return self.kernel_estimator.compute_train_kernel(X)

    def __repr__(self) -> str:
        return (
            f"QuantumSVM(n_qubits={self.n_qubits}, reps={self.reps}, C={self.C})"
        )
