"""Sigmoid model: f(t) = h0 + (h1 - h0) * sigmoid(beta * (t - t1))

Parameters (in optimization space):
    params[0] = beta       (slope, not log-linked)
    params[1] = log(h0)    (start amplitude, log-linked)
    params[2] = log(h1)    (end amplitude, log-linked)
    params[3] = t1         (transition time)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyimpulsede2.utils.numerics import MIN_VAL, MAX_VAL, stable_exp


def eval_sigmoid(params: jnp.ndarray, timepoints: jnp.ndarray) -> jnp.ndarray:
    """Evaluate sigmoid model at given timepoints.

    Args:
        params: (4,) parameter vector in optimization space.
        timepoints: (T,) time values.

    Returns:
        (T,) predicted mean expression values.
    """
    beta = params[0]
    h0 = stable_exp(params[1])
    h1 = stable_exp(params[2])
    t1 = params[3]

    sig = jax.nn.sigmoid(beta * (timepoints - t1))
    value = h0 + (h1 - h0) * sig
    return jnp.clip(value, MIN_VAL, MAX_VAL)


def init_sigmoid_up(
    mean_per_tp: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
) -> jnp.ndarray:
    """Initialize sigmoid with increasing trend (h0 < h1).

    Args:
        mean_per_tp: (T,) mean normalized expression per unique timepoint.
        unique_timepoints: (T,) sorted unique time values.

    Returns:
        (4,) initial parameter vector in optimization space.
    """
    mean_clamped = jnp.clip(mean_per_tp, MIN_VAL, None)

    mid = mean_per_tp.shape[0] // 2

    # h0 = mean of first half, h1 = mean of second half
    h0 = jnp.mean(mean_clamped[:mid])
    h1 = jnp.mean(mean_clamped[mid:])

    # Ensure h0 <= h1 for up initialization
    h0_final = jnp.minimum(h0, h1)
    h1_final = jnp.maximum(h0, h1)

    # t1 = midpoint of timepoints
    t1 = (unique_timepoints[0] + unique_timepoints[-1]) / 2.0

    beta = 1.0

    return jnp.array([
        beta,
        jnp.log(h0_final),
        jnp.log(h1_final),
        t1,
    ])


def init_sigmoid_down(
    mean_per_tp: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
) -> jnp.ndarray:
    """Initialize sigmoid with decreasing trend (h0 > h1).

    Args:
        mean_per_tp: (T,) mean normalized expression per unique timepoint.
        unique_timepoints: (T,) sorted unique time values.

    Returns:
        (4,) initial parameter vector in optimization space.
    """
    mean_clamped = jnp.clip(mean_per_tp, MIN_VAL, None)

    mid = mean_per_tp.shape[0] // 2

    h0 = jnp.mean(mean_clamped[:mid])
    h1 = jnp.mean(mean_clamped[mid:])

    # For down init, ensure h0 >= h1
    h0_final = jnp.maximum(h0, h1)
    h1_final = jnp.minimum(h0, h1)

    t1 = (unique_timepoints[0] + unique_timepoints[-1]) / 2.0

    beta = 1.0

    return jnp.array([
        beta,
        jnp.log(h0_final),
        jnp.log(h1_final),
        t1,
    ])
