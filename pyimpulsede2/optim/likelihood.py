"""Negative binomial log-likelihood for model fitting.

The NB distribution is parameterized with mean (mu) and size (r = 1/alpha):
    P(k | mu, r) = C(k+r-1, k) * (r/(r+mu))^r * (mu/(r+mu))^k

Log-likelihood:
    log P(k | mu, r) = lgamma(k+r) - lgamma(r) - lgamma(k+1)
                       + r*log(r/(r+mu)) + k*log(mu/(r+mu))
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyimpulsede2.utils.numerics import MIN_VAL, stable_log


def nb_log_likelihood(
    counts: jnp.ndarray,
    mu: jnp.ndarray,
    dispersion: jnp.ndarray,
) -> jnp.ndarray:
    """Compute negative binomial log-likelihood.

    Args:
        counts: (S,) observed counts for one gene.
        mu: (S,) predicted mean expression (model * size_factor * batch_factor).
        dispersion: scalar, NB size parameter (r = 1/alpha).

    Returns:
        Scalar log-likelihood (sum across samples).
    """
    mu = jnp.clip(mu, MIN_VAL, None)
    r = jnp.clip(dispersion, MIN_VAL, None)
    k = counts

    ll = (
        jax.scipy.special.gammaln(k + r)
        - jax.scipy.special.gammaln(r)
        - jax.scipy.special.gammaln(k + 1.0)
        + r * stable_log(r / (r + mu))
        + k * stable_log(mu / (r + mu))
    )
    return jnp.sum(ll)
