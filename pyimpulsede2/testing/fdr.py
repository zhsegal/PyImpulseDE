"""Multiple testing correction via Benjamini-Hochberg FDR."""
from __future__ import annotations

import numpy as np
from statsmodels.stats.multitest import multipletests


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR correction.

    Args:
        p_values: (G,) array of raw p-values.

    Returns:
        (G,) array of adjusted p-values.
    """
    # Handle edge cases
    if len(p_values) == 0:
        return np.array([])

    # Replace NaN with 1.0 for correction, then restore
    nan_mask = np.isnan(p_values)
    p_clean = np.where(nan_mask, 1.0, p_values)

    _, padj, _, _ = multipletests(p_clean, method="fdr_bh")

    padj[nan_mask] = np.nan
    return padj
