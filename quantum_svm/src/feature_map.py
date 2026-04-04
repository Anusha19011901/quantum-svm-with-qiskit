"""
QuantumFeatureMap: wraps Qiskit's ZZFeatureMap for configurable quantum feature encoding.

ZZFeatureMap encodes classical data x into a quantum state |φ(x)⟩ via:
  U_φ(x) = exp(i * Σ_{jk} x_j*x_k * Z_j⊗Z_k) * exp(i * Σ_j x_j * Z_j) * H^⊗n

The resulting state lives in a 2^n dimensional Hilbert space, enabling a kernel
k(x, x') = |⟨φ(x)|φ(x')⟩|² that is classically hard to compute for large n.
"""

from __future__ import annotations

from qiskit.circuit.library import ZZFeatureMap
from qiskit import QuantumCircuit


class QuantumFeatureMap:
    """
    Wrapper around Qiskit's ZZFeatureMap.

    Parameters
    ----------
    n_qubits : int
        Number of qubits (equals the number of input features).
    reps : int
        Number of repetition layers in the feature map circuit.
        More reps → richer entanglement, slower circuit.
    entanglement : str
        Entanglement strategy: 'full', 'linear', or 'circular'.
    """

    def __init__(
        self,
        n_qubits: int = 2,
        reps: int = 2,
        entanglement: str = "full",
    ) -> None:
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
        self._feature_map = ZZFeatureMap(
            feature_dimension=n_qubits,
            reps=reps,
            entanglement=entanglement,
        )

    @property
    def circuit(self) -> QuantumCircuit:
        """Return the underlying Qiskit QuantumCircuit."""
        return self._feature_map

    @property
    def feature_dimension(self) -> int:
        """Number of features (qubits) this map accepts."""
        return self.n_qubits

    def get_circuit(self) -> QuantumCircuit:
        """
        Return the ZZFeatureMap circuit with parameters unbound.

        The returned circuit has `n_qubits` parameters (one per feature).
        """
        return self._feature_map

    def draw(self, output: str = "mpl", fold: int = -1):
        """
        Render the feature map circuit diagram.

        Parameters
        ----------
        output : str
            Qiskit drawer backend: 'mpl', 'text', or 'latex'.
        fold : int
            Wrap circuit at this gate count. -1 means no wrap.

        Returns
        -------
        matplotlib Figure (when output='mpl') or str/LaTeX object.
        """
        return self._feature_map.decompose().draw(output=output, fold=fold)

    def __repr__(self) -> str:
        return (
            f"QuantumFeatureMap(n_qubits={self.n_qubits}, "
            f"reps={self.reps}, entanglement='{self.entanglement}')"
        )
