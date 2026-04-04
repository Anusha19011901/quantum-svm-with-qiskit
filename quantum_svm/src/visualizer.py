"""
SVMVisualizer: generates all output plots for the quantum vs classical SVM comparison.

Plots produced:
  1. decision_boundary_<dataset>.png  — quantum vs classical side by side on 2D data
  2. kernel_matrix_<dataset>.png      — quantum kernel matrix heatmap
  3. feature_map_circuit.png          — ZZFeatureMap circuit diagram
  4. accuracy_comparison.png          — bar chart across datasets and reps experiments
"""

from __future__ import annotations

import os
import numpy as np
from numpy.typing import NDArray
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap

from sklearn.svm import SVC

from .feature_map import QuantumFeatureMap
from .quantum_svm import QuantumSVM
from .classical_baseline import ClassicalSVMBaseline


_PALETTE = ["#4c72b0", "#dd8452", "#55a868"]
_LIGHT_PALETTE = ["#aec6e8", "#f4c08a", "#a8d8b9"]


class SVMVisualizer:
    """
    Generates publication-quality plots for the quantum kernel SVM experiments.

    Parameters
    ----------
    output_dir : str
        Directory in which PNG files are saved.
    dpi : int
        Output resolution.
    """

    def __init__(self, output_dir: str = "outputs", dpi: int = 150) -> None:
        self.output_dir = output_dir
        self.dpi = dpi
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Decision boundary plot
    # ------------------------------------------------------------------

    def plot_decision_boundaries(
        self,
        quantum_svm: QuantumSVM,
        classical_svm: ClassicalSVMBaseline,
        X_train: NDArray[np.float64],
        y_train: NDArray,
        X_test: NDArray[np.float64],
        y_test: NDArray,
        dataset_name: str,
        resolution: int = 100,
        quantum_resolution: int = 25,
    ) -> str:
        """
        Plot quantum vs classical SVM decision boundaries side by side.

        Works only on 2-feature data (plots the first two features if more exist).

        Parameters
        ----------
        resolution : int
            Grid points per axis for the classical decision surface.
        quantum_resolution : int
            Grid points per axis for the quantum decision surface.
            Kept small (default 25) because each grid point requires
            n_train kernel evaluations — a 25x25 grid needs only
            625 × n_train circuit runs vs 10,000 for a 100x100 grid.

        Returns
        -------
        Path to the saved PNG file.
        """
        X_all = np.vstack([X_train, X_test])
        x_min, x_max = X_all[:, 0].min() - 0.3, X_all[:, 0].max() + 0.3
        y_min, y_max = X_all[:, 1].min() - 0.3, X_all[:, 1].max() + 0.3

        # Coarse grid for quantum SVM (each point = n_train kernel evals)
        xx_q, yy_q = np.meshgrid(
            np.linspace(x_min, x_max, quantum_resolution),
            np.linspace(y_min, y_max, quantum_resolution),
        )
        grid_q = np.c_[xx_q.ravel(), yy_q.ravel()]

        # Fine grid for classical SVM (analytic, free)
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, resolution),
            np.linspace(y_min, y_max, resolution),
        )
        grid = np.c_[xx.ravel(), yy.ravel()]

        classes = np.unique(y_train)
        n_classes = len(classes)
        bg_cmap = ListedColormap(_LIGHT_PALETTE[:n_classes])
        pt_cmap = ListedColormap(_PALETTE[:n_classes])

        print("    Computing quantum decision surface "
              f"({quantum_resolution}×{quantum_resolution} grid)...", flush=True)
        Z_q = quantum_svm.predict(grid_q).reshape(xx_q.shape)
        print("    Computing classical decision surface "
              f"({resolution}×{resolution} grid)...", flush=True)
        Z_c = classical_svm.predict(grid).reshape(xx.shape)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        fig.suptitle(
            f"Decision Boundaries — {dataset_name.capitalize()} dataset",
            fontsize=14,
            fontweight="bold",
        )

        configs = [
            ("Quantum Kernel SVM\n"
             f"(grid: {quantum_resolution}×{quantum_resolution})", Z_q, xx_q, yy_q),
            (f"Classical RBF SVM\n(grid: {resolution}×{resolution})", Z_c, xx, yy),
        ]

        for ax, (title, Z, gx, gy) in zip(axes, configs):
            ax.contourf(gx, gy, Z, alpha=0.35, cmap=bg_cmap)
            ax.contour(gx, gy, Z, colors="white", linewidths=0.8, alpha=0.7)

            for cls, color in zip(classes, _PALETTE[:n_classes]):
                mask_tr = y_train == cls
                mask_te = y_test == cls
                ax.scatter(
                    X_train[mask_tr, 0], X_train[mask_tr, 1],
                    c=color, edgecolors="k", linewidths=0.5,
                    s=60, label=f"Class {cls} (train)", zorder=3,
                )
                ax.scatter(
                    X_test[mask_te, 0], X_test[mask_te, 1],
                    c=color, edgecolors="k", linewidths=0.5,
                    s=100, marker="*", label=f"Class {cls} (test)", zorder=4,
                )

            ax.set_title(title, fontsize=12)
            ax.set_xlabel("Feature 1")
            ax.set_ylabel("Feature 2")
            ax.legend(fontsize=7, loc="best")

        path = os.path.join(self.output_dir, f"decision_boundary_{dataset_name}.png")
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}", flush=True)
        return path

    # ------------------------------------------------------------------
    # 2. Kernel matrix heatmap
    # ------------------------------------------------------------------

    def plot_kernel_matrix(
        self,
        K: NDArray[np.float64],
        y_labels: NDArray,
        dataset_name: str,
    ) -> str:
        """
        Plot the quantum kernel matrix as a sorted heatmap.

        Points are sorted by class label so block structure is visible.

        Returns
        -------
        Path to the saved PNG file.
        """
        sort_idx = np.argsort(y_labels)
        K_sorted = K[np.ix_(sort_idx, sort_idx)]
        y_sorted = y_labels[sort_idx]

        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        im = ax.imshow(K_sorted, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        fig.colorbar(im, ax=ax, label="Kernel value |⟨φ(xᵢ)|φ(xⱼ)⟩|²")

        # Draw class boundary lines
        classes, counts = np.unique(y_sorted, return_counts=True)
        cum = np.cumsum(counts)[:-1]
        for c in cum:
            ax.axhline(c - 0.5, color="white", linewidth=1.5)
            ax.axvline(c - 0.5, color="white", linewidth=1.5)

        ax.set_title(
            f"Quantum Kernel Matrix — {dataset_name.capitalize()} (training set)",
            fontsize=13,
        )
        ax.set_xlabel("Training point index (sorted by class)")
        ax.set_ylabel("Training point index (sorted by class)")

        path = os.path.join(self.output_dir, f"kernel_matrix_{dataset_name}.png")
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}", flush=True)
        return path

    # ------------------------------------------------------------------
    # 3. Feature map circuit diagram
    # ------------------------------------------------------------------

    def plot_feature_map_circuit(
        self,
        feature_map: QuantumFeatureMap,
        filename: str = "feature_map_circuit.png",
    ) -> str:
        """
        Draw and save the ZZFeatureMap circuit diagram.

        Returns
        -------
        Path to the saved PNG file.
        """
        fig = feature_map.draw(output="mpl", fold=20)
        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}", flush=True)
        return path

    # ------------------------------------------------------------------
    # 4. Accuracy comparison bar chart
    # ------------------------------------------------------------------

    def plot_accuracy_comparison(
        self,
        results: list[dict[str, Any]],
        filename: str = "accuracy_comparison.png",
    ) -> str:
        """
        Bar chart comparing quantum vs classical accuracy across experiments.

        Parameters
        ----------
        results : list of dicts, each with keys:
            label (str), quantum_acc (float), classical_acc (float)

        Returns
        -------
        Path to the saved PNG file.
        """
        labels = [r["label"] for r in results]
        q_accs = [r["quantum_acc"] for r in results]
        c_accs = [r["classical_acc"] for r in results]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5), constrained_layout=True)
        bars_q = ax.bar(x - width / 2, q_accs, width, label="Quantum Kernel SVM",
                        color=_PALETTE[0], edgecolor="k", linewidth=0.6)
        bars_c = ax.bar(x + width / 2, c_accs, width, label="Classical RBF SVM",
                        color=_PALETTE[1], edgecolor="k", linewidth=0.6)

        ax.bar_label(bars_q, fmt="%.3f", padding=2, fontsize=8)
        ax.bar_label(bars_c, fmt="%.3f", padding=2, fontsize=8)

        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Accuracy")
        ax.set_title("Quantum vs Classical SVM Accuracy", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.legend(fontsize=10)
        ax.yaxis.grid(True, alpha=0.4)
        ax.set_axisbelow(True)

        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}", flush=True)
        return path

    # ------------------------------------------------------------------
    # 5. Reps experiment line plot
    # ------------------------------------------------------------------

    def plot_reps_experiment(
        self,
        reps_list: list[int],
        quantum_accs: list[float],
        classical_acc: float,
        dataset_name: str,
        filename: str | None = None,
    ) -> str:
        """
        Line plot: quantum SVM accuracy as a function of feature map reps,
        with a horizontal line for the classical baseline.

        Returns
        -------
        Path to the saved PNG file.
        """
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        ax.plot(reps_list, quantum_accs, "o-", color=_PALETTE[0],
                linewidth=2, markersize=8, label="Quantum Kernel SVM")
        ax.axhline(classical_acc, color=_PALETTE[1], linewidth=2,
                   linestyle="--", label="Classical RBF SVM")

        ax.set_xlabel("Feature map repetitions (reps)")
        ax.set_ylabel("Test accuracy")
        ax.set_title(
            f"Effect of ZZFeatureMap Reps on Accuracy\n({dataset_name.capitalize()} dataset)",
            fontsize=12,
        )
        ax.set_xticks(reps_list)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=10)
        ax.yaxis.grid(True, alpha=0.4)
        ax.set_axisbelow(True)

        if filename is None:
            filename = f"reps_experiment_{dataset_name}.png"
        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}", flush=True)
        return path
