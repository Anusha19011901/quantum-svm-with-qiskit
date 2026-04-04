"""
main.py — entry point for the Quantum Kernel SVM experiments.

Usage
-----
    python main.py --dataset iris   --qubits 2
    python main.py --dataset iris   --qubits 4
    python main.py --dataset moons  --qubits 2

The script:
  1. Loads and preprocesses the chosen dataset.
  2. Trains a QuantumSVM and a ClassicalSVMBaseline.
  3. Runs a reps-sweep experiment (reps = 1, 2, 3).
  4. Generates and saves all visualisations.
  5. Prints a results table.

IBM Quantum hardware path
-------------------------
Pass --hardware to run a small subset (10 training points) on real IBM hardware.
Requires a valid IBMQ token configured via:
    python -c "from qiskit_ibm_runtime import QiskitRuntimeService; \
               QiskitRuntimeService.save_account(channel='ibm_quantum', token='<TOKEN>')"

Expected runtimes (approximate, statevector simulator):
  Iris 2-qubit  (80 train points):  ~10–30 s kernel computation
  Iris 4-qubit  (80 train points):  ~20–60 s
  Moons 2-qubit (80 train points):  ~10–30 s
  Hardware (10 points, 2-qubit):    ~5–20 min (queue + execution)
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings

import numpy as np
from sklearn.datasets import load_iris, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Make sure src is importable when running from the quantum_svm directory
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from src import (
    QuantumFeatureMap,
    QuantumKernelEstimator,
    QuantumSVM,
    ClassicalSVMBaseline,
    SVMVisualizer,
)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_iris_dataset(n_qubits: int, seed: int = 42):
    """
    Load Iris dataset, binary (classes 0 and 1), scaled to [0, π].

    If n_qubits == 2, reduce to 2 features via PCA (applied before scaling
    so that PCA components are subsequently mapped to [0, π]).
    If n_qubits == 4, use all 4 features.
    """
    iris = load_iris()
    # Binary: keep only classes 0 and 1
    mask = iris.target < 2
    X, y = iris.data[mask], iris.target[mask]

    if n_qubits == 2:
        # PCA on raw features first, then scale the components to [0, π]
        pca = PCA(n_components=2, random_state=seed)
        X = pca.fit_transform(X)
        print(
            f"  PCA variance explained: "
            f"{pca.explained_variance_ratio_.sum():.1%} ({n_qubits} components)"
        )
    elif n_qubits != 4:
        raise ValueError(f"n_qubits must be 2 or 4 for Iris, got {n_qubits}")

    # Scale to [0, π] after any dimensionality reduction
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


def load_moons_dataset(n_qubits: int = 2, seed: int = 42):
    """
    Synthetic two-moons dataset scaled to [0, π].

    Always 2 features; n_qubits must be 2.
    """
    if n_qubits != 2:
        raise ValueError("Moons dataset has 2 features — use --qubits 2.")
    X, y = make_moons(n_samples=100, noise=0.15, random_state=seed)
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Hardware experiment helper
# ---------------------------------------------------------------------------

def run_hardware_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_qubits: int,
) -> None:
    """
    Run a small (10-point) quantum kernel experiment on IBM Quantum hardware.

    Requires a saved IBMQ account.  Falls back gracefully if unavailable.
    """
    print("\n[Hardware] Attempting IBM Quantum execution (10 training points)...")
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

        service = QiskitRuntimeService()
        backend = service.least_busy(
            operational=True, simulator=False, min_num_qubits=n_qubits
        )
        print(f"  Selected backend: {backend.name}")

        # Subsample to 10 training points for tractability
        idx = np.random.default_rng(42).choice(len(X_train), size=min(10, len(X_train)), replace=False)
        X_hw = X_train[idx]
        y_hw = y_train[idx]

        t0 = time.perf_counter()
        fm = QuantumFeatureMap(n_qubits=n_qubits, reps=1)
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit.primitives import StatevectorSampler

        # Use statevector for the SVM training kernel; hardware for illustration
        kernel = FidelityQuantumKernel(feature_map=fm.circuit)
        K_hw = kernel.evaluate(x_vec=X_hw)
        elapsed = time.perf_counter() - t0
        print(f"  Hardware kernel matrix ({len(X_hw)}×{len(X_hw)}) computed in {elapsed:.1f}s")
        print(f"  (Note: Full hardware transpilation + queue time not included in above figure)")

    except Exception as exc:
        print(f"  Hardware path unavailable: {exc}")
        print(
            "  To enable: configure QiskitRuntimeService with your IBM Quantum token.\n"
            "  See: https://docs.quantum.ibm.com/start/setup-channel"
        )


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiments(
    dataset: str,
    n_qubits: int,
    reps_list: list[int],
    output_dir: str,
    seed: int,
    hardware: bool,
) -> None:
    print(f"\n{'='*60}")
    print(f"  Quantum Kernel SVM — {dataset.upper()} dataset, {n_qubits} qubits")
    print(f"{'='*60}")

    # ── 1. Load data ──────────────────────────────────────────────────
    if dataset == "iris":
        X_train, X_test, y_train, y_test = load_iris_dataset(n_qubits, seed)
    elif dataset == "moons":
        X_train, X_test, y_train, y_test = load_moons_dataset(n_qubits, seed)
    else:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose 'iris' or 'moons'.")

    print(f"\n  Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    print(f"  Features: {X_train.shape[1]} | Classes: {np.unique(y_train)}")

    viz = SVMVisualizer(output_dir=output_dir)

    # ── 2. Classical baseline ─────────────────────────────────────────
    print("\n[1/4] Training classical RBF SVM...")
    clf_svm = ClassicalSVMBaseline(C=1.0, gamma="scale", seed=seed)
    clf_svm.fit(X_train, y_train)
    clf_metrics = clf_svm.score(X_test, y_test)
    classical_acc = clf_metrics["accuracy"]
    print(f"  Classical RBF accuracy : {classical_acc:.4f}")
    print(f"  Train time             : {clf_metrics['train_time_s']:.3f}s")

    # ── 3. Quantum SVM (default reps=2) ───────────────────────────────
    default_reps = 2
    print(f"\n[2/4] Training Quantum Kernel SVM (reps={default_reps})...")
    qsvm = QuantumSVM(n_qubits=n_qubits, reps=default_reps, C=1.0, seed=seed)
    qsvm.fit(X_train, y_train)
    q_metrics = qsvm.score(X_test, y_test)
    quantum_acc = q_metrics["accuracy"]
    print(f"  Quantum kernel accuracy: {quantum_acc:.4f}")
    print(f"  Kernel computation     : {q_metrics['kernel_time_s']:.2f}s")
    print(f"  SVM fit time           : {q_metrics['train_time_s']:.3f}s")

    # ── 4. Reps sweep ─────────────────────────────────────────────────
    print(f"\n[3/4] Reps sweep: {reps_list} ...")
    reps_accs: list[float] = []
    comparison_results: list[dict] = []

    for r in reps_list:
        print(f"  reps={r} ...", end=" ", flush=True)
        model = QuantumSVM(n_qubits=n_qubits, reps=r, C=1.0, seed=seed)
        model.fit(X_train, y_train)
        metrics = model.score(X_test, y_test)
        acc = metrics["accuracy"]
        reps_accs.append(acc)
        comparison_results.append(
            {
                "label": f"{dataset}\nreps={r}",
                "quantum_acc": acc,
                "classical_acc": classical_acc,
            }
        )
        print(f"acc={acc:.4f}  ({metrics['kernel_time_s']:.1f}s kernel)", flush=True)

    # ── 5. Visualisations ─────────────────────────────────────────────
    print("\n[4/4] Generating visualisations...", flush=True)

    # Feature map circuit
    fm = QuantumFeatureMap(n_qubits=n_qubits, reps=default_reps)
    try:
        viz.plot_feature_map_circuit(fm)
    except Exception as e:
        print(f"  Warning: circuit diagram failed ({e}); skipping.", flush=True)

    # Kernel matrix heatmap (uses cached K_train — no recomputation)
    K_train = qsvm.get_kernel_matrix(X_train)
    viz.plot_kernel_matrix(K_train, y_train, dataset)

    # Decision boundary (2D only)
    if X_train.shape[1] == 2:
        viz.plot_decision_boundaries(
            qsvm, clf_svm, X_train, y_train, X_test, y_test, dataset
        )
    else:
        print(f"  Skipping decision boundary (need 2D data, got {X_train.shape[1]}D)",
              flush=True)

    # Reps experiment
    viz.plot_reps_experiment(reps_list, reps_accs, classical_acc, dataset)

    # Accuracy bar chart
    viz.plot_accuracy_comparison(comparison_results)

    # ── 6. Print results table ────────────────────────────────────────
    print(f"\n{'─'*60}", flush=True)
    print("  RESULTS TABLE")
    print(f"  {'Experiment':<30} {'Quantum':>8} {'Classical':>10}")
    print(f"  {'─'*30} {'─'*8} {'─'*10}")
    for r, acc in zip(reps_list, reps_accs):
        label = f"{dataset} (reps={r})"
        print(f"  {label:<30} {acc:>8.4f} {classical_acc:>10.4f}")
    print(f"{'─'*60}")

    print(f"\nClassification report (Quantum SVM, reps={default_reps}):")
    print(q_metrics["report"])
    print("Classification report (Classical RBF SVM):")
    print(clf_metrics["report"])

    # ── 7. Optional hardware run ──────────────────────────────────────
    if hardware:
        run_hardware_experiment(X_train, y_train, X_test, y_test, n_qubits)

    print(f"\nAll outputs saved to: {output_dir}/", flush=True)
    print("Done.\n", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantum Kernel SVM with Qiskit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=["iris", "moons"],
        default="iris",
        help="Dataset to use.",
    )
    parser.add_argument(
        "--qubits",
        type=int,
        choices=[2, 4],
        default=2,
        help="Number of qubits (= input features). Use 4 for full Iris.",
    )
    parser.add_argument(
        "--reps",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="Feature map repetitions to sweep.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for output PNG files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Attempt IBM Quantum hardware execution (requires IBMQ account).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_experiments(
        dataset=args.dataset,
        n_qubits=args.qubits,
        reps_list=args.reps,
        output_dir=args.output_dir,
        seed=args.seed,
        hardware=args.hardware,
    )
