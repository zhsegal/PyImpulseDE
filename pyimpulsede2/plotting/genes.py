"""Gene-level trajectory plotting."""
from __future__ import annotations

import numpy as np


def plot_gene_trajectory(
    result,
    gene: str,
    condition: str = "case",
    n_points: int = 200,
    ax=None,
):
    """Plot fitted impulse trajectory for a single gene.

    Args:
        result: ImpulseDE2Result object.
        gene: Gene name.
        condition: Which condition's fit to plot.
        n_points: Number of points for the fitted curve.
        ax: Optional matplotlib Axes. If None, creates new figure.

    Returns:
        matplotlib Axes.
    """
    import matplotlib.pyplot as plt
    import jax.numpy as jnp
    from pyimpulsede2.models.impulse import eval_impulse

    gene_idx = result.gene_names.index(gene)
    params = result.impulse_params[condition][gene_idx]

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    # Dense timepoints for smooth curve
    t1, t2 = float(params[4]), float(params[5])
    margin = (t2 - t1) * 0.3 if t2 > t1 else 1.0
    t_min = t1 - margin
    t_max = t2 + margin
    t_dense = np.linspace(t_min, t_max, n_points)

    y_dense = np.array(eval_impulse(jnp.array(params), jnp.array(t_dense)))
    ax.plot(t_dense, y_dense, "b-", linewidth=2, label="Impulse fit")

    row = result.df_results[result.df_results["gene"] == gene]
    if len(row) > 0:
        padj = row.iloc[0]["padj"]
        ax.set_title(f"{gene} (padj={padj:.2e})")

    ax.set_xlabel("Time")
    ax.set_ylabel("Expression")
    ax.legend()

    return ax
