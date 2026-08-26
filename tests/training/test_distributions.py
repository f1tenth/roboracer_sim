from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from roboracer_sim.training.distributions import (
    sample_tanh_gaussian,
    tanh_gaussian_log_prob,
    tanh_gaussian_log_prob_from_raw,
)


def test_tanh_gaussian_is_bounded_and_sums_action_log_probabilities() -> None:
    mean = jnp.zeros((8, 2), dtype=jnp.float32)
    log_std = jnp.full((8, 2), -0.4, dtype=jnp.float32)
    actions, sampled_log_prob, _ = sample_tanh_gaussian(jax.random.PRNGKey(4), mean, log_std)
    evaluated_log_prob = tanh_gaussian_log_prob(mean, log_std, actions)

    assert actions.shape == (8, 2)
    assert sampled_log_prob.shape == (8,)
    assert np.all(np.abs(np.asarray(actions)) < 1.0)
    np.testing.assert_allclose(sampled_log_prob, evaluated_log_prob, rtol=2e-5, atol=2e-5)


def test_raw_log_probability_stays_consistent_at_float32_tanh_saturation() -> None:
    mean = jnp.asarray((20.0, -20.0), dtype=jnp.float32)
    log_std = jnp.asarray((-5.0, -5.0), dtype=jnp.float32)
    action, sampled_log_prob, raw_action = sample_tanh_gaussian(
        jax.random.PRNGKey(8), mean, log_std
    )
    reevaluated = tanh_gaussian_log_prob_from_raw(mean, log_std, raw_action)
    _, tangent = jax.jvp(
        lambda value: tanh_gaussian_log_prob_from_raw(value, log_std, raw_action),
        (mean,),
        (jnp.ones_like(mean),),
    )

    assert np.any(np.abs(np.asarray(action)) == 1.0)
    assert np.isfinite(np.asarray((sampled_log_prob, reevaluated, tangent))).all()
    np.testing.assert_allclose(sampled_log_prob, reevaluated, rtol=1e-6, atol=1e-6)
