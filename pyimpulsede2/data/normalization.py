from __future__ import annotations

import numpy as np


def compute_size_factors(counts: np.ndarray) -> np.ndarray:
    """Compute size factors using the median ratio method (DESeq2 style).

    Args:
        counts: (G, S) count matrix.

    Returns:
        (S,) array of size factors, one per sample.
    """
    # Only use genes with no zero counts for geometric mean computation
    nonzero_mask = np.all(counts > 0, axis=1)
    if nonzero_mask.sum() == 0:
        # Fallback: use all genes, replacing zeros with nan
        nonzero_mask = counts.sum(axis=1) > 0

    counts_sub = counts[nonzero_mask].astype(np.float64)

    # Geometric mean per gene across samples
    log_counts = np.log(np.where(counts_sub > 0, counts_sub, 1.0))
    log_geo_means = log_counts.mean(axis=1)  # (G_sub,)

    # Only use genes with finite geometric means
    finite_mask = np.isfinite(log_geo_means)
    log_counts = log_counts[finite_mask]
    log_geo_means = log_geo_means[finite_mask]

    # Ratio of each sample's count to the geometric mean, per gene
    log_ratios = log_counts - log_geo_means[:, np.newaxis]  # (G_sub, S)

    # Size factor = median of ratios per sample (in log space, then exp)
    size_factors = np.exp(np.median(log_ratios, axis=0))  # (S,)

    # Guard against zero or negative size factors
    size_factors = np.maximum(size_factors, 1e-10)

    return size_factors
