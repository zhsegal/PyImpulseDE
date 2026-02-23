"""Constant model: f(t) = mu

Parameters (in optimization space):
    params[0] = log(mu)    (mean amplitude, log-linked)
"""
from __future__ import annotations

import jax.numpy as jnp

from pyimpulsede2.utils.numerics import MIN_VAL, MAX_VAL, stable_exp


def eval_constant(params: jnp.ndarray, timepoints: jnp.ndarray) -> jnp.ndarray:
    """Evaluate constant model at given timepoints.

    Args:
        params: (1,) parameter vector in optimization space.
        timepoints: (T,) time values.

    Returns:
        (T,) predicted mean expression values (all identical).
    """
    mu = stable_exp(params[0])
    return jnp.full_like(timepoints, jnp.clip(mu, MIN_VAL, MAX_VAL))


def init_constant(
    mean_per_tp: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
) -> jnp.ndarray:
    """Initialize constant model with global mean.

    Args:
        mean_per_tp: (T,) mean normalized expression per unique timepoint.
        unique_timepoints: (T,) sorted unique time values (unused).

    Returns:
        (1,) initial parameter vector in optimization space.
    """
    mu = jnp.clip(jnp.mean(mean_per_tp), MIN_VAL, None)
    return jnp.array([jnp.log(mu)])
