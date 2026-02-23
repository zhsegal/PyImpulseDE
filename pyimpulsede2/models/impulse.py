"""Impulse model: f(t) = (1/h1) * [h0 + (h1-h0)*sig(b*(t-t1))] * [h2 + (h1-h2)*sig(-b*(t-t2))]

Parameters (in optimization space):
    params[0] = beta       (slope, not log-linked)
    params[1] = log(h0)    (baseline amplitude, log-linked)
    params[2] = log(h1)    (peak/valley amplitude, log-linked)
    params[3] = log(h2)    (final amplitude, log-linked)
    params[4] = t1         (first transition time)
    params[5] = t2         (second transition time)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyimpulsede2.utils.numerics import MIN_VAL, MAX_VAL, stable_exp


def eval_impulse(params: jnp.ndarray, timepoints: jnp.ndarray) -> jnp.ndarray:
    """Evaluate impulse model at given timepoints.

    Args:
        params: (6,) parameter vector in optimization space.
        timepoints: (T,) time values.

    Returns:
        (T,) predicted mean expression values.
    """
    beta = params[0]
    h0 = stable_exp(params[1])
    h1 = stable_exp(params[2])
    h2 = stable_exp(params[3])
    t1 = params[4]
    t2 = params[5]

    sig1 = jax.nn.sigmoid(beta * (timepoints - t1))
    sig2 = jax.nn.sigmoid(-beta * (timepoints - t2))

    value = (1.0 / h1) * (h0 + (h1 - h0) * sig1) * (h2 + (h1 - h2) * sig2)
    return jnp.clip(value, MIN_VAL, MAX_VAL)


def init_impulse_peak(
    mean_per_tp: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
) -> jnp.ndarray:
    """Initialize impulse parameters using peak strategy.

    Identifies the maximum expression at interior timepoints as the peak (h1).

    Args:
        mean_per_tp: (T,) mean normalized expression per unique timepoint.
        unique_timepoints: (T,) sorted unique time values.

    Returns:
        (6,) initial parameter vector in optimization space.
    """
    n_tp = unique_timepoints.shape[0]
    mean_clamped = jnp.clip(mean_per_tp, MIN_VAL, None)

    # h0 = first timepoint mean, h2 = last timepoint mean
    h0 = mean_clamped[0]
    h2 = mean_clamped[-1]

    # h1 = max of interior timepoints (or all if < 3 timepoints)
    h1 = jnp.max(mean_clamped)

    # Find index of peak
    peak_idx = jnp.argmax(mean_clamped)

    # t1 = midpoint between start and peak, t2 = midpoint between peak and end
    t_start = unique_timepoints[0]
    t_end = unique_timepoints[-1]
    t_peak = unique_timepoints[peak_idx]

    t1 = (t_start + t_peak) / 2.0
    t2 = (t_peak + t_end) / 2.0

    # Ensure t1 < t2
    t1 = jnp.minimum(t1, t2 - 0.1)

    beta = 1.0

    return jnp.array([
        beta,
        jnp.log(h0),
        jnp.log(h1),
        jnp.log(h2),
        t1,
        t2,
    ])


def init_impulse_valley(
    mean_per_tp: jnp.ndarray,
    unique_timepoints: jnp.ndarray,
) -> jnp.ndarray:
    """Initialize impulse parameters using valley strategy.

    Identifies the minimum expression at interior timepoints as the valley (h1).

    Args:
        mean_per_tp: (T,) mean normalized expression per unique timepoint.
        unique_timepoints: (T,) sorted unique time values.

    Returns:
        (6,) initial parameter vector in optimization space.
    """
    mean_clamped = jnp.clip(mean_per_tp, MIN_VAL, None)

    h0 = mean_clamped[0]
    h2 = mean_clamped[-1]
    h1 = jnp.min(mean_clamped)

    valley_idx = jnp.argmin(mean_clamped)

    t_start = unique_timepoints[0]
    t_end = unique_timepoints[-1]
    t_valley = unique_timepoints[valley_idx]

    t1 = (t_start + t_valley) / 2.0
    t2 = (t_valley + t_end) / 2.0
    t1 = jnp.minimum(t1, t2 - 0.1)

    beta = 1.0

    return jnp.array([
        beta,
        jnp.log(h0),
        jnp.log(h1),
        jnp.log(h2),
        t1,
        t2,
    ])
