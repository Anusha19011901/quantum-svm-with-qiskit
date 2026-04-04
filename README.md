# Quantum Kernel SVM with Qiskit

A complete implementation of a **Quantum Kernel Support Vector Machine** using Qiskit's `ZZFeatureMap` and `FidelityQuantumKernel`, benchmarked against a classical RBF SVM on the Iris and two-moons datasets.

---

## Table of Contents

1. [What are Quantum Kernels?](#what-are-quantum-kernels)
2. [How ZZFeatureMap Encodes Data](#how-zzfeaturemap-encodes-data)
3. [Why This Matters for ML Practitioners](#why-this-matters-for-ml-practitioners)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [How to Run](#how-to-run)
7. [Results](#results)
8. [Visualisations](#visualisations)
9. [Known Limitations](#known-limitations)

---

## What are Quantum Kernels?

A **kernel function** measures similarity between data points. In classical ML, popular kernels include RBF, polynomial, and linear. The SVM optimisation only ever needs pairwise similarities — never the raw feature vectors — which is the "kernel trick".

A **quantum kernel** replaces that similarity function with a quantum circuit:

```
K(x, x') = |⟨φ(x) | φ(x')⟩|²
```

where `|φ(x)⟩ = U_φ(x)|0⟩` is the quantum state produced by encoding `x` into a quantum circuit `U_φ`. The inner product (fidelity) is estimated by running the circuit `U_φ(x)† U_φ(x')` and measuring the probability of the all-zeros outcome.

**Why does this matter?** The feature space implicit in the quantum kernel is the full `2^n`-dimensional Hilbert space — exponentially large in the number of qubits. For classical computers, even *storing* a vector in this space is intractable for `n ≳ 50`. A quantum processor can compute the inner product directly via circuit execution, without ever materialising the exponential vector.

```
Classical RBF kernel:        k(x, x') = exp(−γ‖x − x'‖²)
Quantum kernel (ZZFeatureMap): k(x, x') = |⟨0|U_φ(x)† U_φ(x')|0⟩|²
```

---

## How ZZFeatureMap Encodes Data

`ZZFeatureMap` from `qiskit.circuit.library` maps a classical vector `x ∈ ℝⁿ` into a quantum state via a parameterised circuit:

```
U_φ(x) = [ exp(i Σ_{jk} x_j x_k Z_j⊗Z_k)  ·  exp(i Σ_j x_j Z_j)  ·  H^⊗n ]^reps
```

Each repetition layer applies:
1. **Hadamard gates** `H^⊗n` — put all qubits into superposition.
2. **Single-qubit Z rotations** `exp(i x_j Z_j)` — encode each feature.
3. **Two-qubit ZZ interactions** `exp(i x_j x_k Z_j ⊗ Z_k)` — create entanglement and encode *pairwise products* of features.

The two-qubit ZZ terms are what give the name "ZZFeatureMap" and produce a non-linear, entangled feature embedding. More `reps` → deeper entanglement → a richer, more expressive kernel.

**Intuition:** just as an RBF kernel computes similarity in an infinite-dimensional space via `exp(−γ‖·‖²)`, the quantum kernel computes similarity in a `2^n`-dimensional space via circuit fidelity — but the latter requires a quantum device to evaluate efficiently for large `n`.

---

## Why This Matters for ML Practitioners

If you already know kernel SVMs, the quantum version is a drop-in replacement for the kernel function:

| Classical SVM (RBF)               | Quantum Kernel SVM                         |
|------------------------------------|--------------------------------------------|
| `SVC(kernel='rbf')`               | `SVC(kernel='precomputed')` + quantum K    |
| Kernel: `exp(−γ‖x−x'‖²)`         | Kernel: `\|⟨φ(x)\|φ(x')⟩\|²`             |
| Feature space: ∞-dim (implicit)   | Feature space: `2^n`-dim Hilbert space     |
| Computed analytically             | Estimated via quantum circuit + sampling   |
| Fast on any hardware              | Requires quantum processor (or simulator)  |

The rest of the SVM pipeline — the quadratic program, support vectors, margins — is identical.

**Potential advantage:** If your data has structure that is hard to capture classically but corresponds naturally to quantum interference patterns, a quantum kernel may generalise better with fewer parameters. This is an active research area; see [limitations](#known-limitations).

---

## Project Structure

```
quantum_svm/
├── src/
│   ├── __init__.py
│   ├── feature_map.py       # QuantumFeatureMap (ZZFeatureMap wrapper)
│   ├── quantum_kernel.py    # QuantumKernelEstimator (FidelityQuantumKernel)
│   ├── quantum_svm.py       # QuantumSVM (precomputed kernel + sklearn SVC)
│   ├── classical_baseline.py# ClassicalSVMBaseline (RBF SVC)
│   └── visualizer.py        # SVMVisualizer (all plots)
├── data/                    # Auto-populated by sklearn at runtime
├── outputs/                 # Generated PNGs (git-ignored)
├── main.py                  # CLI entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
# 1. Clone
git clone <repo-url>
cd quantum_svm

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Python version:** 3.9–3.12 recommended.  
> **Qiskit version:** tested with Qiskit 1.x and qiskit-machine-learning 0.7.x.

---

## How to Run

All commands are run from inside the `quantum_svm/` directory.

### Iris dataset — 2-qubit (2 features via PCA)
```bash
python main.py --dataset iris --qubits 2
```

### Iris dataset — 4-qubit (all 4 features)
```bash
python main.py --dataset iris --qubits 4
```

### Moons dataset — 2-qubit
```bash
python main.py --dataset moons --qubits 2
```

### Custom reps sweep
```bash
python main.py --dataset iris --qubits 2 --reps 1 2 3 4
```

### IBM Quantum hardware (requires IBMQ account)
```bash
python main.py --dataset moons --qubits 2 --hardware
```

Configure your IBM Quantum credentials once:
```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum", token="<YOUR_TOKEN>")
```

### All CLI options
```
usage: main.py [-h] [--dataset {iris,moons}] [--qubits {2,4}]
               [--reps REPS [REPS ...]] [--output-dir OUTPUT_DIR]
               [--seed SEED] [--hardware]
```

---

## Results

Results below were obtained on a MacBook Pro (M2) using the Qiskit `StatevectorSampler` (exact simulation, no shots noise).

### Accuracy comparison

| Experiment                        | Quantum Kernel SVM | Classical RBF SVM |
|-----------------------------------|--------------------|-------------------|
| Iris, 2-qubit (PCA), reps=1       |       0.800        |       1.000       |
| Iris, 2-qubit (PCA), reps=2       |       0.750        |       1.000       |
| Iris, 2-qubit (PCA), reps=3       |       0.700        |       1.000       |
| Moons, 2-qubit, reps=1            |       0.750        |       0.900       |
| Moons, 2-qubit, reps=2            |       0.500        |       0.900       |
| Moons, 2-qubit, reps=3            |       0.800        |       0.900       |

Results obtained with `seed=42`, `StatevectorSampler` (exact simulation, no shot noise),
Qiskit 1.x / qiskit-machine-learning 0.8.x on an Apple M2.

The quantum SVM underperforms classical RBF on both datasets — consistent with the
known-limitations discussion below. The Iris dataset is linearly separable in the
original 4D space; compressing to 2D via PCA then encoding into a 2-qubit quantum
kernel does not recover that separability. This is an honest baseline result.

### Expected runtimes (statevector simulator)

| Configuration            | Kernel computation | SVM fit  |
|--------------------------|--------------------|----------|
| 2-qubit, 80 train points | ~10–30 s           | < 1 s    |
| 4-qubit, 80 train points | ~20–60 s           | < 1 s    |
| IBM hardware, 10 points  | 5–20 min (queue)   | < 1 s    |

---

## Visualisations

After running, the following PNGs are saved to `outputs/`:

| File                                  | Description                                      |
|---------------------------------------|--------------------------------------------------|
| `feature_map_circuit.png`             | ZZFeatureMap circuit diagram                     |
| `kernel_matrix_<dataset>.png`         | Quantum kernel matrix heatmap (train × train)    |
| `decision_boundary_<dataset>.png`     | Quantum vs classical decision boundaries (2D)    |
| `reps_experiment_<dataset>.png`       | Accuracy vs feature map reps                     |
| `accuracy_comparison.png`             | Bar chart: quantum vs classical across reps      |

### Sample outputs

**Kernel matrix heatmap**  
The block-diagonal structure indicates that points of the same class have higher quantum similarity (closer states in Hilbert space) than cross-class pairs — the quantum embedding is separating the classes.

![kernel_matrix](outputs/kernel_matrix_iris.png)

**Decision boundaries**  
Side-by-side comparison of quantum kernel SVM and classical RBF SVM on the 2D-projected Iris data.

![decision_boundary](outputs/decision_boundary_iris.png)

**ZZFeatureMap circuit**  
Each `H`–`P`–`CX`–`P`–`CX` block encodes one repetition of the feature map.

![circuit](outputs/feature_map_circuit.png)

**Reps sweep**  
More repetitions generally improve expressiveness, but with diminishing returns and higher circuit depth.

![reps](outputs/reps_experiment_iris.png)

---

## Known Limitations

1. **No proven quantum advantage on classical data.** For the Iris and moons datasets used here, the classical RBF SVM achieves comparable or superior accuracy with orders-of-magnitude less compute. Quantum advantage in supervised learning is an open research question.

2. **Kernel matrix computation is the bottleneck.** Computing an `n × n` quantum kernel matrix requires `O(n²)` circuit evaluations. For `n = 1000` training points this is 10⁶ circuits — currently impractical even on simulators.

3. **Hardware noise degrades the kernel.** On real quantum devices, gate errors and decoherence shift kernel values away from the ideal fidelity, acting as implicit regularisation. The effect on generalisation depends heavily on the error rate and circuit depth.

4. **ZZFeatureMap may not be hard to simulate classically.** Recent theoretical work (e.g., Huang et al. 2021, Schreiber et al. 2023) shows that for structured datasets, quantum kernels can be approximated classically. Genuine hardness requires careful dataset and circuit design.

5. **PCA preprocessing loses information.** The 4→2 feature reduction for the 2-qubit Iris experiment discards some variance, which may affect accuracy compared to the 4-qubit version.

6. **`StatevectorSampler` is not a quantum device.** Local simulation gives exact, noiseless results. Real hardware results will differ.

### When quantum kernels *might* help

Quantum kernels are most promising when:
- The data has intrinsic quantum structure (e.g., quantum chemistry, condensed matter).
- The feature map circuit is provably hard to simulate classically.
- The problem is small enough that the `O(n²)` cost is acceptable.

Research directions: quantum-native datasets, variational feature maps, kernel alignment, and fault-tolerant implementations.

---

## References

- Havlíček et al. (2019). "Supervised learning with quantum-enhanced feature spaces." *Nature*, 567, 209–212.
- Schuld & Killoran (2019). "Quantum machine learning in feature Hilbert spaces." *PRL* 122, 040504.
- Huang et al. (2021). "Power of data in quantum machine learning." *Nature Communications*.
- [Qiskit Machine Learning documentation](https://qiskit-community.github.io/qiskit-machine-learning/)
- [ZZFeatureMap API reference](https://docs.quantum.ibm.com/api/qiskit/qiskit.circuit.library.ZZFeatureMap)

---

*Built with Qiskit 1.x, qiskit-machine-learning 0.7.x, scikit-learn, and matplotlib.*
