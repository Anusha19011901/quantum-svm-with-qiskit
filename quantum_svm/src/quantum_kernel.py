"""
QuantumKernelEstimator: computes the quantum kernel matrix using
Qiskit Machine Learning's FidelityQuantumKernel.

The quantum kernel is defined as:
    K(x, x') = |⟨φ(x)|φ(x')⟩|²

where |φ(x)⟩ = U_φ(x)|0⟩ is the quantum feature state produced by the
ZZFeatureMap circuit.  Computing this fidelity requires running the circuit
U_φ(x)† U_φ(x') and measuring the probability of the all-zeros outcome.

For n_qubits qubits the feature space dimension is 2^n, which grows
exponentially and cannot be stored classically for large n — this is the
source of potential quantum advantage.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel

from .feature_map import QuantumFeatureMap


class QuantumKernelEstimator:
    """
    Wraps FidelityQuantumKernel and provides convenience methods for
    computing train/test kernel matrices.

    Parameters
    ----------
    feature_map : QuantumFeatureMap
        The feature map whose circuit defines the embedding φ(x).
    shots : int | None
        Number of shots for the sampler.  None → exact statevector (fast).
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        feature_map: QuantumFeatureMap,
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        self.feature_map = feature_map
        self.shots = shots
        self.seed = seed

        sampler = StatevectorSampler(seed=seed)
        self._kernel = FidelityQuantumKernel(feature_map=feature_map.circuit)

    def compute_kernel_matrix(
        self,
        X_train: NDArray[np.float64],
        X_test: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """
        Compute the kernel matrix K where K[i,j] = |⟨φ(xᵢ)|φ(xⱼ)⟩|².

        Parameters
        ----------
        X_train : array of shape (n_train, n_features)
            Training samples.
        X_test : array of shape (n_test, n_features) or None
            If provided, returns the rectangular test kernel matrix
            K_test[i,j] = K(x_test_i, x_train_j).
            If None, returns the square training kernel matrix.

        Returns
        -------
        NDArray of shape (n_train, n_train) or (n_test, n_train).
        """
        if X_test is None:
            return self._kernel.evaluate(x_vec=X_train)
        return self._kernel.evaluate(x_vec=X_test, y_vec=X_train)

    def compute_train_kernel(
        self, X_train: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Convenience: square training kernel matrix."""
        return self.compute_kernel_matrix(X_train)

    def compute_test_kernel(
        self,
        X_test: NDArray[np.float64],
        X_train: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Convenience: rectangular test kernel matrix K(X_test, X_train)."""
        return self.compute_kernel_matrix(X_train, X_test)

    def __repr__(self) -> str:
        return (
            f"QuantumKernelEstimator(feature_map={self.feature_map!r}, "
            f"shots={self.shots})"
        )
