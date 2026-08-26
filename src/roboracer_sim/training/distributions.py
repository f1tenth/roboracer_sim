"""Bounded Gaussian policy helpers shared by PPO and SAC.

The environment consumes normalized actions in ``[-1, 1]``.  Sampling in an
unbounded Gaussian and applying ``tanh`` keeps every action valid while the
change-of-variables term below makes the reported likelihood exact.  The final
axis is always summed so a two-control vehicle has one scalar log probability.
"""

from __future__ import annotations

import distrax
import jax
import jax.numpy as jnp

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
_ACTION_EPSILON = 1e-6


def bounded_log_std(log_std: jax.Array) -> jax.Array:
    """Clip policy log standard deviations to a numerically stable range."""

    return jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)


def _normal(mean: jax.Array, log_std: jax.Array) -> distrax.Normal:
    return distrax.Normal(loc=mean, scale=jnp.exp(bounded_log_std(log_std)))


def _log_tanh_jacobian(raw_action: jax.Array) -> jax.Array:
    """Return ``log(1 - tanh(raw_action) ** 2)`` without saturation loss."""

    # Algebraically equivalent to the direct expression, but finite for large
    # float32 magnitudes where tanh(raw_action) rounds to exactly +/-1.
    return 2.0 * (
        jnp.log(jnp.asarray(2.0, dtype=raw_action.dtype))
        - raw_action
        - jax.nn.softplus(-2.0 * raw_action)
    )


def tanh_gaussian_log_prob_from_raw(
    mean: jax.Array,
    log_std: jax.Array,
    raw_action: jax.Array,
) -> jax.Array:
    """Evaluate a tanh-Gaussian from its unsquashed sample."""

    base = _normal(mean, log_std).log_prob(raw_action)
    return jnp.sum(base - _log_tanh_jacobian(raw_action), axis=-1)


def sample_tanh_gaussian(
    key: jax.Array,
    mean: jax.Array,
    log_std: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample a bounded action and return ``(action, log_prob, raw_action)``."""

    raw_action = _normal(mean, log_std).sample(seed=key)
    action = jnp.tanh(raw_action)
    log_prob = tanh_gaussian_log_prob_from_raw(mean, log_std, raw_action)
    return action, log_prob, raw_action


def tanh_gaussian_log_prob(
    mean: jax.Array,
    log_std: jax.Array,
    action: jax.Array,
) -> jax.Array:
    """Evaluate a tanh-Gaussian action, summing over the action dimensions."""

    clipped = jnp.clip(action, -1.0 + _ACTION_EPSILON, 1.0 - _ACTION_EPSILON)
    raw_action = jnp.arctanh(clipped)
    return tanh_gaussian_log_prob_from_raw(mean, log_std, raw_action)


def deterministic_tanh_action(mean: jax.Array) -> jax.Array:
    """Use the squashed distribution mode for deterministic evaluation."""

    return jnp.tanh(mean)


__all__ = [
    "LOG_STD_MAX",
    "LOG_STD_MIN",
    "bounded_log_std",
    "deterministic_tanh_action",
    "sample_tanh_gaussian",
    "tanh_gaussian_log_prob",
    "tanh_gaussian_log_prob_from_raw",
]
