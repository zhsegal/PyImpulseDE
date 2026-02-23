"""Likelihood ratio test for differential expression."""
from __future__ import annotations

import numpy as np
from scipy import stats


def likelihood_ratio_test(
    ll_full: np.ndarray,
    ll_reduced: np.ndarray,
    df_diff: int,
) -> np.ndarray:
    """Compute p-values from likelihood ratio test.

    Uses the asymptotic chi-squared distribution of the deviance statistic.

    Args:
        ll_full: (G,) log-likelihoods from the full model.
        ll_reduced: (G,) log-likelihoods from the reduced model.
        df_diff: Difference in degrees of freedom (full - reduced).

    Returns:
        (G,) array of p-values.
    """
    deviance = 2.0 * (ll_full - ll_reduced)
    deviance = np.maximum(deviance, 0.0)
    p_values = stats.chi2.sf(deviance, df=df_diff)
    return p_values
