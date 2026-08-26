from __future__ import annotations

from types import SimpleNamespace

import jax
import pytest

from roboracer_sim import EnvConfig, EpisodeConfig, VehicleConfig, make


@pytest.fixture(scope="session")
def mjx_runtime():
    """One lightweight MJX model and one set of compiled transforms per test run."""

    pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    config = EnvConfig(
        vehicle=VehicleConfig(
            control_decimation=1,
            settling_steps=0,
            spawn_xy_noise=0.04,
            spawn_yaw_noise=0.02,
        ),
        episode=EpisodeConfig(
            duration_seconds=0.004,
            offroad_grace_seconds=0.02,
        ),
    )
    env = make(config)
    return SimpleNamespace(
        config=config,
        env=env,
        reset_one=jax.jit(env.reset),
        step_one=jax.jit(env.step),
        reset_batch=jax.jit(jax.vmap(env.reset)),
        step_batch=jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0))),
    )
