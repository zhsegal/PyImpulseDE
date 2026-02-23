"""Transient vs monotonous gene classification.

A gene is classified as:
- Transient: impulse model significantly better than sigmoid (biphasic pattern)
- Monotonous: sigmoid significantly better than constant, but impulse not
  significantly better than sigmoid (monotonic trend)
"""
from __future__ import annotations

import numpy as np

from pyimpulsede2.testing.lrt import likelihood_ratio_test
from pyimpulsede2.testing.fdr import benjamini_hochberg


def classify_transient_genes(
    ll_impulse: np.ndarray,
    ll_sigmoid: np.ndarray,
    ll_constant: np.ndarray,
    q_threshold: float = 0.05,
) -> dict[str, np.ndarray]:
    """Classify genes as transient or monotonous.

    Args:
        ll_impulse: (G,) impulse model log-likelihoods.
        ll_sigmoid: (G,) sigmoid model log-likelihoods.
        ll_constant: (G,) constant model log-likelihoods.
        q_threshold: FDR threshold for significance.

    Returns:
        Dictionary with keys:
        - impulse_vs_sigmoid_p: raw p-values for impulse vs sigmoid
        - impulse_vs_sigmoid_padj: adjusted p-values
        - sigmoid_vs_constant_p: raw p-values for sigmoid vs constant
        - sigmoid_vs_constant_padj: adjusted p-values
        - is_transient: boolean mask
        - is_monotonous: boolean mask
    """
    # Impulse vs sigmoid: df = 6 - 4 = 2
    p_imp_vs_sig = likelihood_ratio_test(ll_impulse, ll_sigmoid, df_diff=2)
    padj_imp_vs_sig = benjamini_hochberg(p_imp_vs_sig)

    # Sigmoid vs constant: df = 4 - 1 = 3
    p_sig_vs_const = likelihood_ratio_test(ll_sigmoid, ll_constant, df_diff=3)
    padj_sig_vs_const = benjamini_hochberg(p_sig_vs_const)

    # Classification
    is_transient = (padj_imp_vs_sig <= q_threshold) & (padj_sig_vs_const <= q_threshold)
    is_monotonous = (~is_transient) & (padj_sig_vs_const <= q_threshold)

    return {
        "impulse_vs_sigmoid_p": p_imp_vs_sig,
        "impulse_vs_sigmoid_padj": padj_imp_vs_sig,
        "sigmoid_vs_constant_p": p_sig_vs_const,
        "sigmoid_vs_constant_padj": padj_sig_vs_const,
        "is_transient": is_transient,
        "is_monotonous": is_monotonous,
    }
