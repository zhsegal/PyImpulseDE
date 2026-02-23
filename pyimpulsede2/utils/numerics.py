from __future__ import annotations

import jax.numpy as jnp

MIN_VAL = 1e-10
MAX_VAL = 1e10
LOG_CLAMP_MIN = -23.0
LOG_CLAMP_MAX = 23.0


def stable_exp(x: jnp.ndarray) -> jnp.ndarray:
    """Numerically stable exp with input clamping to prevent overflow."""
    return jnp.exp(jnp.clip(x, LOG_CLAMP_MIN, LOG_CLAMP_MAX))


def stable_log(x: jnp.ndarray) -> jnp.ndarray:
    """Numerically stable log with floor clamping to prevent -inf."""
    return jnp.log(jnp.clip(x, MIN_VAL, None))
