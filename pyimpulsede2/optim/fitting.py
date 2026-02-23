"""Batched model fitting via jaxopt L-BFGS + jax.vmap.

Core strategy:
1. Define a single-gene fitting function using jaxopt.LBFGS
2. Use jax.vmap to vectorize across all genes
3. Run dual initializations (peak/valley or up/down) and select best per gene
"""
from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jaxopt import LBFGS

from pyimpulsede2.models.impulse import (
    eval_impulse,
    init_impulse_peak,
    init_impulse_valley,
)
from pyimpulsede2.models.sigmoid import (
    eval_sigmoid,
    init_sigmoid_up,
    init_sigmoid_down,
)
from pyimpulsede2.models.constant import eval_constant, init_constant
from pyimpulsede2.optim.likelihood import nb_log_likelihood
from pyimpulsede2.utils.numerics import LOG_CLAMP_MIN, LOG_CLAMP_MAX


def _nb_nll_single_gene(
    params: jnp.ndarray,
    model_fn: Callable,
    counts: jnp.ndarray,
    dispersion: jnp.ndarray,
    size_factors: jnp.ndarray,
    timepoints: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    batch_design: jnp.ndarray | None,
    n_model_params: int,
) -> jnp.ndarray:
    """Negative log-likelihood for a single gene. Used inside L-BFGS."""
    model_params = params[:n_model_params]
    mean_at_tp = model_fn(model_params, timepoints)
    mean_at_samples = mean_at_tp[sample_to_time]

    if batch_design is not None:
        batch_params = params[n_model_params:]
        log_factors = batch_design @ batch_params
        mean_at_samples = mean_at_samples * jnp.exp(jnp.clip(log_factors, LOG_CLAMP_MIN, LOG_CLAMP_MAX))

    mu = mean_at_samples * size_factors
    return -nb_log_likelihood(counts, mu, dispersion)


def _fit_single_gene(
    init_params: jnp.ndarray,
    counts: jnp.ndarray,
    dispersion: jnp.ndarray,
    size_factors: jnp.ndarray,
    timepoints: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    batch_design: jnp.ndarray,
    n_model_params: int,
    model_fn: Callable,
    max_iter: int,
    tol: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit a single gene using L-BFGS. Will be vmapped across genes."""
    solver = LBFGS(
        fun=partial(
            _nb_nll_single_gene,
            model_fn=model_fn,
            counts=counts,
            dispersion=dispersion,
            size_factors=size_factors,
            timepoints=timepoints,
            sample_to_time=sample_to_time,
            batch_design=batch_design,
            n_model_params=n_model_params,
        ),
        maxiter=max_iter,
        tol=tol,
        history_size=10,
    )
    result = solver.run(init_params)
    opt_params = result.params

    # Compute final log-likelihood (positive, for comparison)
    final_nll = _nb_nll_single_gene(
        opt_params,
        model_fn=model_fn,
        counts=counts,
        dispersion=dispersion,
        size_factors=size_factors,
        timepoints=timepoints,
        sample_to_time=sample_to_time,
        batch_design=batch_design,
        n_model_params=n_model_params,
    )

    return opt_params, -final_nll, result.state.error


def compute_mean_per_timepoint(
    counts: jnp.ndarray,
    size_factors: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    n_timepoints: int,
) -> jnp.ndarray:
    """Compute mean normalized expression per gene per timepoint.

    Args:
        counts: (G, S) count matrix.
        size_factors: (S,) size factors.
        sample_to_time: (S,) integer indices.
        n_timepoints: Number of unique timepoints.

    Returns:
        (G, T) mean normalized expression.
    """
    normalized = counts / size_factors[jnp.newaxis, :]  # (G, S)

    # Aggregate by timepoint: sum and count
    # Use segment_sum style via scatter
    n_genes = counts.shape[0]
    tp_sums = jnp.zeros((n_genes, n_timepoints))
    tp_counts = jnp.zeros((n_genes, n_timepoints))

    for s in range(counts.shape[1]):
        tp_idx = sample_to_time[s]
        tp_sums = tp_sums.at[:, tp_idx].add(normalized[:, s])
        tp_counts = tp_counts.at[:, tp_idx].add(1.0)

    tp_counts = jnp.maximum(tp_counts, 1.0)
    return tp_sums / tp_counts


def _init_all_genes(
    mean_per_tp: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
    init_fn: Callable,
) -> jnp.ndarray:
    """Initialize parameters for all genes using vmap.

    Args:
        mean_per_tp: (G, T) mean expression per gene per timepoint.
        unique_timepoints: (T,) unique time values.
        init_fn: Initialization function (mean_per_tp_single, timepoints) -> params.

    Returns:
        (G, P) initial parameters for all genes.
    """
    return jax.vmap(init_fn, in_axes=(0, None))(mean_per_tp, unique_timepoints)


def fit_model(
    model_fn: Callable,
    init_fns: tuple[Callable, Callable],
    n_model_params: int,
    counts: jnp.ndarray,
    dispersions: jnp.ndarray,
    size_factors: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    batch_design: jnp.ndarray | None = None,
    n_batch_params: int = 0,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit a model to all genes with dual initialization.

    Args:
        model_fn: Model evaluation function.
        init_fns: Tuple of two initialization functions (e.g., peak and valley).
        n_model_params: Number of model-specific parameters.
        counts: (G, S) count matrix.
        dispersions: (G,) NB size parameters.
        size_factors: (S,) size factors.
        unique_timepoints: (T,) unique time values.
        sample_to_time: (S,) integer indices.
        batch_design: (S, n_batch_params) or None.
        n_batch_params: Number of batch correction parameters.
        max_iter: Maximum L-BFGS iterations.
        tol: Convergence tolerance.

    Returns:
        best_params: (G, n_model_params + n_batch_params) optimized parameters.
        best_ll: (G,) log-likelihoods at optimum.
        best_error: (G,) optimization error (0 = converged).
    """
    n_genes = counts.shape[0]
    n_timepoints = unique_timepoints.shape[0]
    n_total_params = n_model_params + n_batch_params

    # Compute per-gene per-timepoint means for initialization
    mean_per_tp = compute_mean_per_timepoint(
        counts, size_factors, sample_to_time, n_timepoints
    )

    # Use a dummy batch_design if None (so JAX shapes are static)
    if batch_design is None:
        _batch_design = jnp.zeros((counts.shape[1], 0))
    else:
        _batch_design = batch_design

    # Create vmapped fit function
    fit_fn = partial(
        _fit_single_gene,
        size_factors=size_factors,
        timepoints=unique_timepoints,
        sample_to_time=sample_to_time,
        batch_design=_batch_design,
        n_model_params=n_model_params,
        model_fn=model_fn,
        max_iter=max_iter,
        tol=tol,
    )

    # vmap across genes: init_params (G, P), counts (G, S), dispersions (G,)
    fit_all = jax.vmap(fit_fn, in_axes=(0, 0, 0))

    results = []
    for init_fn in init_fns:
        # Initialize model params for all genes
        model_init = _init_all_genes(mean_per_tp, unique_timepoints, init_fn)

        # Append batch params (zeros)
        if n_batch_params > 0:
            batch_init = jnp.zeros((n_genes, n_batch_params))
            all_init = jnp.concatenate([model_init, batch_init], axis=1)
        else:
            all_init = model_init

        params, ll, error = fit_all(all_init, counts, dispersions)
        results.append((params, ll, error))

    # Select best initialization per gene
    if len(results) == 2:
        params_a, ll_a, error_a = results[0]
        params_b, ll_b, error_b = results[1]
        use_b = ll_b > ll_a
        best_params = jnp.where(use_b[:, None], params_b, params_a)
        best_ll = jnp.where(use_b, ll_b, ll_a)
        best_error = jnp.where(use_b, error_b, error_a)
    else:
        best_params, best_ll, best_error = results[0]

    return best_params, best_ll, best_error


def fit_impulse(
    counts: jnp.ndarray,
    dispersions: jnp.ndarray,
    size_factors: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    batch_design: jnp.ndarray | None = None,
    n_batch_params: int = 0,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit impulse model to all genes with dual init (peak/valley)."""
    return fit_model(
        model_fn=eval_impulse,
        init_fns=(init_impulse_peak, init_impulse_valley),
        n_model_params=6,
        counts=counts,
        dispersions=dispersions,
        size_factors=size_factors,
        unique_timepoints=unique_timepoints,
        sample_to_time=sample_to_time,
        batch_design=batch_design,
        n_batch_params=n_batch_params,
        max_iter=max_iter,
        tol=tol,
    )


def fit_sigmoid(
    counts: jnp.ndarray,
    dispersions: jnp.ndarray,
    size_factors: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    batch_design: jnp.ndarray | None = None,
    n_batch_params: int = 0,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit sigmoid model to all genes with dual init (up/down)."""
    return fit_model(
        model_fn=eval_sigmoid,
        init_fns=(init_sigmoid_up, init_sigmoid_down),
        n_model_params=4,
        counts=counts,
        dispersions=dispersions,
        size_factors=size_factors,
        unique_timepoints=unique_timepoints,
        sample_to_time=sample_to_time,
        batch_design=batch_design,
        n_batch_params=n_batch_params,
        max_iter=max_iter,
        tol=tol,
    )


def fit_constant(
    counts: jnp.ndarray,
    dispersions: jnp.ndarray,
    size_factors: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
    sample_to_time: jnp.ndarray,
    batch_design: jnp.ndarray | None = None,
    n_batch_params: int = 0,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit constant model to all genes (single init)."""
    return fit_model(
        model_fn=eval_constant,
        init_fns=(init_constant,),
        n_model_params=1,
        counts=counts,
        dispersions=dispersions,
        size_factors=size_factors,
        unique_timepoints=unique_timepoints,
        sample_to_time=sample_to_time,
        batch_design=batch_design,
        n_batch_params=n_batch_params,
        max_iter=max_iter,
        tol=tol,
    )
