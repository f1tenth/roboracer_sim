from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import EnvConfig, VehicleConfig, make

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def gpu_env():
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")
    return make(
        EnvConfig(
            vehicle=VehicleConfig(control_decimation=1, settling_steps=0),
        )
    )


@pytest.mark.parametrize("batch_size", (256, 1024))
def test_large_batch_mjx_step_is_finite_without_throughput_threshold(
    gpu_env, batch_size: int
) -> None:
    keys = jax.random.split(jax.random.key(batch_size), batch_size)
    reset = jax.jit(jax.vmap(gpu_env.reset))
    step = jax.jit(jax.vmap(gpu_env.step, in_axes=(0, 0, 0)))

    started = time.perf_counter()
    observations, states = reset(keys)
    observations.block_until_ready()
    output = step(keys, states, jnp.zeros((batch_size, 2), dtype=jnp.float32))
    output[0].block_until_ready()
    elapsed_seconds = time.perf_counter() - started

    assert output[0].shape == (batch_size, gpu_env.observation_size)
    assert output[2].shape == (batch_size,)
    assert np.isfinite(np.asarray(output[0])).all()
    assert np.isfinite(np.asarray(output[2])).all()
    assert elapsed_seconds > 0.0
