"""ImpulseDE2 result container."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class ImpulseDE2Result:
    """Container for ImpulseDE2 analysis results."""

    df_results: pd.DataFrame
    impulse_params: dict[str, np.ndarray]  # condition -> (G, 6) params
    constant_params: dict[str, np.ndarray]  # condition -> (G, 1) params
    sigmoid_params: Optional[np.ndarray]  # (G, 4) params or None
    size_factors: np.ndarray
    dispersions: np.ndarray
    gene_names: list[str]
    sample_names: list[str]
    gene_mask: np.ndarray  # bool mask of genes that passed filtering
    counts_normalized: np.ndarray  # (G_filtered, S) counts / size_factors
    sample_timepoints: np.ndarray  # (S,) actual time value for each sample
    condition_mask: Optional[np.ndarray]  # (S,) True = case; None if not case-control

    def significant(self, q: float = 0.05) -> pd.DataFrame:
        """Return results for genes with padj <= q."""
        return self.df_results[self.df_results["padj"] <= q].copy()

    def to_csv(self, path: str) -> None:
        """Export results to CSV."""
        self.df_results.to_csv(path, index=False)

    def plot_gene(
        self,
        gene: str,
        condition: str = "case",
        show_data: bool = True,
    ):
        """Plot fitted trajectory for a single gene.

        Args:
            gene: Gene name to plot.
            condition: Condition to plot ("case" or "control").
            show_data: Whether to overlay raw normalized data points.

        Returns:
            matplotlib Figure.
        """
        import matplotlib.pyplot as plt
        from pyimpulsede2.models.impulse import eval_impulse
        import jax.numpy as jnp

        gene_idx = self.gene_names.index(gene)
        params = self.impulse_params[condition][gene_idx]
        row = self.df_results[self.df_results["gene"] == gene].iloc[0]

        t_min = float(self.sample_timepoints.min())
        t_max = float(self.sample_timepoints.max())
        margin = max((t_max - t_min) * 0.05, 0.5)
        t_dense = np.linspace(t_min - margin, t_max + margin, 300)

        fig, ax = plt.subplots(figsize=(8, 5))

        if show_data:
            if condition == "case" and self.condition_mask is not None:
                sample_mask = self.condition_mask
            elif condition == "control" and self.condition_mask is not None:
                sample_mask = ~self.condition_mask
            else:
                sample_mask = np.ones(len(self.sample_timepoints), dtype=bool)
            ax.scatter(
                self.sample_timepoints[sample_mask],
                self.counts_normalized[gene_idx, sample_mask],
                color="steelblue", alpha=0.6, s=30, zorder=3, label="Data",
            )

        y_dense = np.array(eval_impulse(jnp.array(params), jnp.array(t_dense)))
        ax.plot(t_dense, y_dense, color="steelblue", linewidth=2, label="Impulse fit")

        ax.set_xlabel("Time")
        ax.set_ylabel("Normalized expression")
        ax.set_title(f"{gene}  (padj = {row['padj']:.2e})")
        ax.legend()

        return fig

    def plot_heatmap(self, q: float = 0.05, top_n: int = 50):
        """Plot heatmap of top DE genes.

        Args:
            q: FDR threshold.
            top_n: Maximum number of genes to show.

        Returns:
            matplotlib Figure.
        """
        import matplotlib.pyplot as plt
        from pyimpulsede2.models.impulse import eval_impulse
        import jax.numpy as jnp

        sig = self.significant(q)
        if len(sig) == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No significant genes", ha="center", va="center")
            return fig

        # Sort by padj and take top_n
        sig = sig.nsmallest(top_n, "padj")

        fig, ax = plt.subplots(figsize=(10, max(6, len(sig) * 0.3)))

        gene_indices = [self.gene_names.index(g) for g in sig["gene"]]
        params_arr = self.impulse_params.get("case", list(self.impulse_params.values())[0])

        # Get timepoint range from first gene's params
        all_t1 = params_arr[gene_indices, 4]
        all_t2 = params_arr[gene_indices, 5]
        t_min = float(np.min(all_t1)) - 1
        t_max = float(np.max(all_t2)) + 1
        t_dense = np.linspace(t_min, t_max, 100)

        # Build expression matrix
        expr_matrix = np.zeros((len(gene_indices), len(t_dense)))
        for i, gi in enumerate(gene_indices):
            y = np.array(eval_impulse(jnp.array(params_arr[gi]), jnp.array(t_dense)))
            # Z-score normalize per gene
            expr_matrix[i] = (y - y.mean()) / (y.std() + 1e-10)

        im = ax.imshow(expr_matrix, aspect="auto", cmap="RdBu_r",
                        extent=[t_min, t_max, len(gene_indices), 0])
        ax.set_yticks(np.arange(len(sig)) + 0.5)
        ax.set_yticklabels(sig["gene"].values, fontsize=8)
        ax.set_xlabel("Time")
        ax.set_title(f"Top {len(sig)} DE genes (padj < {q})")
        plt.colorbar(im, ax=ax, label="Z-score")

        return fig

    def to_anndata(self, adata=None):
        """Attach results to AnnData. See data.anndata_adapter.to_anndata."""
        from pyimpulsede2.data.anndata_adapter import to_anndata
        return to_anndata(self, adata)
