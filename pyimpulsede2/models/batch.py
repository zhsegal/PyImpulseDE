"""Batch correction via multiplicative factors per confounder level.

For each confounder with K levels, K-1 parameters are added (first level is reference).
The model mean is scaled: mu_corrected = mu_model * prod(exp(batch_params)) per sample.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from pyimpulsede2.utils.numerics import LOG_CLAMP_MIN, LOG_CLAMP_MAX


def build_batch_design_matrix(
    batch_indices: list[list[list[int]]],
    n_samples: int,
) -> jnp.ndarray:
    """Build a batch design matrix mapping batch parameters to samples.

    Args:
        batch_indices: [confounder][level] -> list of sample indices.
            First level of each confounder is reference (not included).
        n_samples: Total number of samples.

    Returns:
        (S, n_batch_params) design matrix where entry (s, p) is 1 if
        sample s belongs to the batch level corresponding to parameter p.
    """
    n_batch_params = sum(len(levels) - 1 for levels in batch_indices)
    design = np.zeros((n_samples, n_batch_params), dtype=np.float64)

    param_idx = 0
    for confounder_levels in batch_indices:
        # Skip first level (reference)
        for level_idx in range(1, len(confounder_levels)):
            sample_indices = confounder_levels[level_idx]
            design[sample_indices, param_idx] = 1.0
            param_idx += 1

    return jnp.array(design)


def apply_batch_correction(
    model_mean: jnp.ndarray,
    batch_params: jnp.ndarray,
    batch_design: jnp.ndarray,
) -> jnp.ndarray:
    """Apply multiplicative batch correction to model means.

    Args:
        model_mean: (S,) model-predicted mean per sample for one gene.
        batch_params: (n_batch_params,) log-scale batch correction parameters.
        batch_design: (S, n_batch_params) design matrix.

    Returns:
        (S,) corrected mean expression values.
    """
    # log_factors: (S,) = sum of relevant batch params per sample
    log_factors = batch_design @ batch_params  # (S,)
    return model_mean * jnp.exp(jnp.clip(log_factors, LOG_CLAMP_MIN, LOG_CLAMP_MAX))
