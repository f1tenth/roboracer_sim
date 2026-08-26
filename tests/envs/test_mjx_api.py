from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import EnvConfig, EpisodeConfig, VehicleConfig, make
from roboracer_sim.envs.mjx import MjxRacingEnv
from roboracer_sim.model import action_to_physical
from roboracer_sim.racing import quaternion_to_matrix


def _ready(tree):
    return jax.tree.map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
        tree,
    )


def test_reset_is_deterministic_for_a_key(mjx_runtime) -> None:
    key = jax.random.key(17)
    observation_a, state_a = _ready(mjx_runtime.reset_one(key))
    observation_b, state_b = _ready(mjx_runtime.reset_one(key))

    np.testing.assert_array_equal(observation_a, observation_b)
    np.testing.assert_array_equal(state_a.data.qpos, state_b.data.qpos)
    np.testing.assert_array_equal(state_a.data.qvel, state_b.data.qvel)
    assert observation_a.shape == (mjx_runtime.env.observation_size,)
    assert np.isfinite(observation_a).all()
    assert 0.0 <= float(state_a.previous_lateral_error_cost) <= 1.0
    assert 0.0 <= float(state_a.previous_heading_error_cost) <= 1.0


def test_scalar_matches_jit_vmap_reset_and_step(mjx_runtime) -> None:
    key = jax.random.key(29)
    action = jnp.asarray((0.2, -0.3), dtype=jnp.float32)
    observation, state = _ready(mjx_runtime.reset_one(key))
    scalar = _ready(mjx_runtime.step_one(key, state, action))

    batched_observation, batched_state = _ready(mjx_runtime.reset_batch(key[None]))
    batched = _ready(mjx_runtime.step_batch(key[None], batched_state, action[None, :]))

    np.testing.assert_allclose(batched_observation[0], observation, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(batched[0][0], scalar[0], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(batched[1].data.qpos[0], scalar[1].data.qpos, rtol=2e-5)
    np.testing.assert_allclose(batched[2][0], scalar[2], rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(batched[3][0], scalar[3])
    np.testing.assert_allclose(
        scalar[4].rewards.lateral_error_improvement,
        mjx_runtime.env.config.reward.lateral_error_improvement
        * (state.previous_lateral_error_cost - scalar[1].previous_lateral_error_cost),
        rtol=2e-5,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        scalar[4].rewards.heading_error_improvement,
        mjx_runtime.env.config.reward.heading_error_improvement
        * (state.previous_heading_error_cost - scalar[1].previous_heading_error_cost),
        rtol=2e-5,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        batched[4].rewards.lateral_error_improvement[0],
        scalar[4].rewards.lateral_error_improvement,
        rtol=2e-5,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        batched[4].rewards.heading_error_improvement[0],
        scalar[4].rewards.heading_error_improvement,
        rtol=2e-5,
        atol=2e-6,
    )


def test_vmapped_worlds_use_independent_keys_and_actions(mjx_runtime) -> None:
    root_key = jax.random.key(31)
    keys = jax.random.split(root_key, 4)
    _, keyed_states = _ready(mjx_runtime.reset_batch(keys))
    qpos = np.asarray(keyed_states.data.qpos)
    assert np.unique(qpos[:, :2], axis=0).shape[0] > 1

    repeated_keys = jnp.broadcast_to(root_key, (4,))
    _, identical_states = _ready(mjx_runtime.reset_batch(repeated_keys))
    np.testing.assert_allclose(
        identical_states.data.qpos,
        np.broadcast_to(identical_states.data.qpos[0], identical_states.data.qpos.shape),
    )
    actions = jnp.asarray(
        ((-1.0, -1.0), (-0.25, 0.0), (0.25, 0.5), (1.0, 1.0)),
        dtype=jnp.float32,
    )
    _, next_states, _, _, _ = _ready(mjx_runtime.step_batch(keys, identical_states, actions))
    controls = np.asarray(next_states.data.ctrl)
    assert np.unique(controls, axis=0).shape[0] == 4


def test_action_transform_has_finite_forward_derivative() -> None:
    action = jnp.asarray((0.1, -0.2), dtype=jnp.float32)
    direction = jnp.asarray((0.25, 0.5), dtype=jnp.float32)
    physical, directional_derivative = jax.jvp(
        action_to_physical,
        (action,),
        (direction,),
    )

    assert physical.shape == directional_derivative.shape == (2,)
    assert np.isfinite(physical).all()
    assert np.isfinite(directional_derivative).all()
    assert np.all(np.asarray(directional_derivative) > 0.0)


@pytest.mark.slow
def test_grounded_env_step_has_finite_action_derivative(mjx_runtime) -> None:
    key = jax.random.key(73)
    _, state = _ready(mjx_runtime.reset_one(key))
    action = jnp.asarray((0.1, 0.2), dtype=jnp.float32)
    direction = jnp.asarray((0.2, 0.3), dtype=jnp.float32)

    def transition(candidate_action):
        observation, _, reward, _, _ = mjx_runtime.env.step(key, state, candidate_action)
        return observation, reward

    (observation, reward), (observation_tangent, reward_tangent) = _ready(
        jax.jvp(transition, (action,), (direction,))
    )

    assert np.isfinite(observation).all()
    assert np.isfinite(reward).all()
    assert np.isfinite(observation_tangent).all()
    assert np.isfinite(reward_tangent).all()
    assert np.linalg.norm(np.asarray(observation_tangent)) > 1e-6
    assert abs(float(reward_tangent)) > 1e-8


def test_free_joint_angular_velocity_is_not_rotated_twice() -> None:
    # The combined roll/pitch rotation makes an accidental world-to-body
    # transform observable; planar yaw alone can mask this frame regression.
    quaternion = jnp.asarray((0.8923991, 0.2391176, 0.3696438, -0.0990458))
    rotation = quaternion_to_matrix(quaternion)
    world_linear = jnp.asarray((1.2, -0.4, 0.7), dtype=jnp.float32)
    local_angular = jnp.asarray((0.3, -0.8, 1.1), dtype=jnp.float32)
    data = SimpleNamespace(qvel=jnp.concatenate((world_linear, local_angular)))

    linear, angular = MjxRacingEnv._body_velocity(None, data, rotation)

    np.testing.assert_allclose(linear, rotation.T @ world_linear, atol=1e-6)
    np.testing.assert_allclose(angular, local_angular, atol=1e-7)
    assert not np.allclose(np.asarray(angular), np.asarray(rotation.T @ local_angular))


@pytest.mark.slow
def test_inverted_vehicle_terminates_as_rollover_with_finite_terminal_data(
    mjx_runtime,
) -> None:
    mjx = pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    key = jax.random.key(79)
    _, state = _ready(mjx_runtime.reset_one(key))
    inverted_qpos = (
        state.data.qpos.at[2]
        .set(0.35)
        .at[3:7]
        .set(jnp.asarray((0.0, 1.0, 0.0, 0.0), dtype=jnp.float32))
    )
    inverted_data = mjx.forward(
        mjx_runtime.env.model,
        state.data.replace(
            qpos=inverted_qpos,
            qvel=jnp.zeros_like(state.data.qvel),
        ),
    )
    state = state.replace(
        data=inverted_data,
        previous_position=inverted_qpos[:3],
        previous_velocity=jnp.zeros(3, dtype=jnp.float32),
    )

    observation, terminal_state, reward, done, info = _ready(
        mjx_runtime.step_one(key, state, jnp.zeros(2, dtype=jnp.float32))
    )

    assert bool(done)
    assert bool(info.terminated)
    assert bool(info.rollover)
    assert int(info.termination_code) == 2
    assert np.isfinite(observation).all()
    assert np.isfinite(terminal_state.data.qpos).all()
    assert np.isfinite(reward)


@pytest.mark.slow
def test_nonfinite_vehicle_terminates_unrecoverable_with_finite_fallback(
    mjx_runtime,
) -> None:
    key = jax.random.key(83)
    _, state = _ready(mjx_runtime.reset_one(key))
    corrupt_data = state.data.replace(qvel=state.data.qvel.at[0].set(jnp.nan))
    state = state.replace(data=corrupt_data)

    observation, terminal_state, reward, done, info = _ready(
        mjx_runtime.step_one(key, state, jnp.zeros(2, dtype=jnp.float32))
    )

    assert bool(done)
    assert bool(info.terminated)
    assert bool(info.unrecoverable)
    assert int(info.termination_code) == 4
    assert np.isfinite(observation).all()
    assert np.isfinite(terminal_state.data.qpos).all()
    assert np.isfinite(terminal_state.data.qvel).all()
    assert np.isfinite(reward)


@pytest.mark.slow
@pytest.mark.parametrize("batch_size", (1, 4, 32))
def test_jit_vmap_supported_batch_sizes(mjx_runtime, batch_size: int) -> None:
    keys = jax.random.split(jax.random.key(batch_size), batch_size)
    observations, states = _ready(mjx_runtime.reset_batch(keys))
    output = _ready(
        mjx_runtime.step_batch(keys, states, jnp.zeros((batch_size, 2), dtype=jnp.float32))
    )

    assert observations.shape == (batch_size, mjx_runtime.env.observation_size)
    assert output[0].shape == observations.shape
    assert output[2].shape == (batch_size,)
    assert output[3].shape == (batch_size,)
    assert np.isfinite(output[0]).all()
    assert np.isfinite(output[2]).all()


@pytest.mark.slow
def test_multi_step_lax_scan_is_finite(mjx_runtime) -> None:
    key = jax.random.key(101)
    _, initial_state = mjx_runtime.reset_one(key)
    step_keys = jax.random.split(key, 5)
    actions = jnp.zeros((5, 2), dtype=jnp.float32)

    def rollout(state, inputs):
        step_key, action = inputs
        observation, next_state, reward, done, _ = mjx_runtime.env.step(step_key, state, action)
        return next_state, (observation, reward, done)

    final_state, (observations, rewards, dones) = _ready(
        jax.jit(lambda state: jax.lax.scan(rollout, state, (step_keys, actions)))(initial_state)
    )
    assert int(final_state.step) == 5
    assert observations.shape == (5, mjx_runtime.env.observation_size)
    assert rewards.shape == dones.shape == (5,)
    assert np.isfinite(observations).all()
    assert np.isfinite(rewards).all()


@pytest.mark.slow
def test_default_50_hz_control_rate_supports_compiled_vmap_scan() -> None:
    pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    config = EnvConfig(
        vehicle=VehicleConfig(
            settling_steps=0,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        episode=EpisodeConfig(duration_seconds=0.12),
    )
    env = make(config)
    batch_size = 4
    reset_keys = jax.random.split(jax.random.key(211), batch_size)
    observations, initial_states = _ready(jax.jit(jax.vmap(env.reset))(reset_keys))
    step_keys = jax.random.split(jax.random.key(223), 2 * batch_size).reshape(2, batch_size)
    lane_actions = jnp.asarray(
        ((-0.5, -0.5), (-0.2, 0.0), (0.2, 0.5), (0.5, 1.0)),
        dtype=jnp.float32,
    )
    actions = jnp.broadcast_to(lane_actions, (2, batch_size, 2))

    def rollout(states, inputs):
        keys, control = inputs
        observation, next_states, rewards, dones, _ = jax.vmap(env.step, in_axes=(0, 0, 0))(
            keys, states, control
        )
        return next_states, (observation, rewards, dones)

    final_states, (scan_observations, rewards, dones) = _ready(
        jax.jit(lambda states: jax.lax.scan(rollout, states, (step_keys, actions)))(
            initial_states
        )
    )

    assert config.vehicle.physics_timestep == pytest.approx(0.002)
    assert config.vehicle.control_decimation == 10
    assert config.vehicle.control_timestep == pytest.approx(0.02)
    assert observations.shape == (batch_size, env.observation_size)
    assert scan_observations.shape == (2, batch_size, env.observation_size)
    assert rewards.shape == dones.shape == (2, batch_size)
    np.testing.assert_array_equal(np.asarray(final_states.step), np.full(batch_size, 2))
    assert np.unique(np.asarray(final_states.data.ctrl), axis=0).shape[0] == batch_size
    assert np.isfinite(scan_observations).all()
    assert np.isfinite(rewards).all()
