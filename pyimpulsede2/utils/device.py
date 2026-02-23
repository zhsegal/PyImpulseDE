from __future__ import annotations

import jax
import jax.numpy as jnp


def get_device_info() -> dict:
    """Return information about available JAX devices."""
    devices = jax.devices()
    return {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in devices],
        "gpu_available": any(d.platform == "gpu" for d in devices),
    }


def setup_jax() -> None:
    """Configure JAX for ImpulseDE2 (float64 precision)."""
    jax.config.update("jax_enable_x64", True)
    _check = jnp.array(1.0, dtype=jnp.float64)
    if _check.dtype != jnp.float64:
        raise RuntimeError(
            "JAX float64 mode could not be enabled on the active backend "
            f"({jax.default_backend()!r}). "
            "All ImpulseDE2 computations require float64 (gammaln cancellation, "
            "LRT deviance, L-BFGS tol=1e-8).\n\n"
            "Likely cause: jax-metal is installed and has hijacked the default "
            "device (Apple Metal does not support float64).\n\n"
            "Fix options:\n"
            "  1. Uninstall jax-metal:  pip uninstall jax-metal\n"
            "  2. Force CPU backend:    JAX_PLATFORMS=cpu python ...\n"
            "  3. Use NVIDIA GPU:       pip install jax[cuda12]\n\n"
            "See memory/gpu_float64.md for details."
        )
