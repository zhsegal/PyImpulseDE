"""Heatmap visualization of differentially expressed genes."""
from __future__ import annotations

import numpy as np


def plot_de_heatmap(
    result,
    q: float = 0.05,
    top_n: int = 50,
    condition: str = "case",
    ax=None,
):
    """Plot heatmap of top DE genes' fitted trajectories.

    Args:
        result: ImpulseDE2Result object.
        q: FDR threshold.
        top_n: Maximum number of genes to display.
        condition: Condition to plot.
        ax: Optional matplotlib Axes.

    Returns:
        matplotlib Axes.
    """
    import matplotlib.pyplot as plt
    import jax.numpy as jnp
    from pyimpulsede2.models.impulse import eval_impulse

    sig = result.significant(q)
    if len(sig) == 0:
        if ax is None:
            _, ax = plt.subplots()
        ax.text(0.5, 0.5, "No significant genes", ha="center", va="center",
                transform=ax.transAxes)
        return ax

    sig = sig.nsmallest(top_n, "padj")
    gene_indices = [result.gene_names.index(g) for g in sig["gene"]]
    params_arr = result.impulse_params.get(
        condition, list(result.impulse_params.values())[0]
    )

    # Determine time range
    all_t1 = params_arr[gene_indices, 4]
    all_t2 = params_arr[gene_indices, 5]
    t_min = float(np.min(all_t1)) - 1
    t_max = float(np.max(all_t2)) + 1
    t_dense = np.linspace(t_min, t_max, 100)

    # Build z-scored expression matrix
    expr_matrix = np.zeros((len(gene_indices), len(t_dense)))
    for i, gi in enumerate(gene_indices):
        y = np.array(eval_impulse(jnp.array(params_arr[gi]), jnp.array(t_dense)))
        std = y.std()
        expr_matrix[i] = (y - y.mean()) / (std if std > 1e-10 else 1.0)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(6, len(gene_indices) * 0.3)))

    im = ax.imshow(
        expr_matrix, aspect="auto", cmap="RdBu_r",
        extent=[t_min, t_max, len(gene_indices), 0],
    )
    ax.set_yticks(np.arange(len(sig)) + 0.5)
    ax.set_yticklabels(sig["gene"].values, fontsize=8)
    ax.set_xlabel("Time")
    ax.set_title(f"Top {len(sig)} DE genes (padj < {q})")
    plt.colorbar(im, ax=ax, label="Z-score")

    return ax
