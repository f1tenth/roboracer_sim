from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from roboracer_sim.envs import AutoResetWrapper


@struct.dataclass
class _FakeState:
    step: jax.Array
    lap_count: jax.Array
    done: jax.Array


@struct.dataclass
class _FakeInfo:
    truncated: jax.Array
    lap_count: jax.Array


class _FakeBatchEnv:
    action_size = 2

    def __init__(self, horizon: int = 2) -> None:
        self.horizon = horizon
        self.reset_callbacks: list[int] = []

    def _record_reset(self, value: np.ndarray) -> None:
        self.reset_callbacks.append(int(value))

    def reset(self, key: jax.Array):
        # A runtime callback distinguishes branch execution from ordinary JAX
        # tracing, where both lax.cond branches are necessarily staged.
        jax.debug.callback(
            self._record_reset,
            jax.random.key_data(key)[0],
            ordered=True,
        )
        return (
            jnp.asarray((-1.0, 0.0), dtype=jnp.float32),
            _FakeState(
                step=jnp.asarray(0, dtype=jnp.int32),
                lap_count=jnp.asarray(0, dtype=jnp.int32),
                done=jnp.asarray(False),
            ),
        )

    def step(self, key: jax.Array, state: _FakeState, action: jax.Array):
        del key
        next_step = state.step + 1
        done = next_step >= self.horizon
        final_state = state.replace(step=next_step, done=done)
        observation = jnp.stack((next_step.astype(jnp.float32), action[0]))
        reward = jnp.sum(action)
        info = _FakeInfo(truncated=done, lap_count=state.lap_count)
        return observation, final_state, reward, done, info


def test_autoreset_retains_terminal_transition_and_lap_summary(mjx_runtime) -> None:
    wrapper = AutoResetWrapper(mjx_runtime.env)
    key = jax.random.key(401)
    _, state = mjx_runtime.reset_one(key)
    state = state.replace(
        step=jnp.asarray(mjx_runtime.config.max_steps - 1, dtype=jnp.int32),
        lap_count=jnp.asarray(2, dtype=jnp.int32),
        last_lap_time=jnp.asarray(13.4, dtype=jnp.float32),
        best_lap_time=jnp.asarray(12.1, dtype=jnp.float32),
    )

    observation, next_state, reward, done, info = jax.jit(wrapper.step)(
        key, state, jnp.zeros((2,), dtype=jnp.float32)
    )
    jax.block_until_ready(observation)

    assert bool(done)
    assert bool(info.autoreset)
    assert bool(info.step_info.truncated)
    assert int(info.final_state.step) == mjx_runtime.config.max_steps
    assert bool(info.final_state.done)
    assert int(info.final_state.lap_count) == 2
    assert float(info.final_state.last_lap_time) == np.float32(13.4)
    assert float(info.final_state.best_lap_time) == np.float32(12.1)
    assert int(next_state.step) == 0
    assert int(next_state.lap_count) == 0
    assert np.isfinite(reward)


def test_batch_autoreset_matches_scalar_semantics_and_retains_terminal_lanes() -> None:
    env = _FakeBatchEnv()
    wrapper = AutoResetWrapper(env)
    keys = jax.random.split(jax.random.key(509), 3)
    states = _FakeState(
        step=jnp.asarray((0, 1, 0), dtype=jnp.int32),
        lap_count=jnp.asarray((4, 5, 6), dtype=jnp.int32),
        done=jnp.zeros((3,), dtype=jnp.bool_),
    )
    actions = jnp.asarray(((0.1, 0.2), (0.3, 0.4), (0.5, 0.6)))

    batched = jax.jit(wrapper.step_batch)(keys, states, actions)
    scalar = jax.jit(jax.vmap(wrapper.step, in_axes=(0, 0, 0)))(keys, states, actions)
    jax.block_until_ready(batched[0])
    jax.block_until_ready(scalar[0])

    np.testing.assert_allclose(batched[0], scalar[0])
    np.testing.assert_array_equal(batched[1].step, scalar[1].step)
    np.testing.assert_allclose(batched[2], scalar[2])
    np.testing.assert_array_equal(batched[3], (False, True, False))
    np.testing.assert_array_equal(batched[4].autoreset, batched[3])
    np.testing.assert_array_equal(batched[4].final_state.step, (1, 2, 1))
    np.testing.assert_array_equal(batched[4].final_state.lap_count, (4, 5, 6))
    np.testing.assert_array_equal(batched[1].step, (1, 0, 1))
    np.testing.assert_array_equal(batched[1].lap_count, (4, 0, 6))


def test_batch_autoreset_skips_reset_branch_when_no_lane_is_done() -> None:
    env = _FakeBatchEnv()
    wrapper = AutoResetWrapper(env)
    keys = jax.random.split(jax.random.key(521), 3)
    states = _FakeState(
        step=jnp.zeros((3,), dtype=jnp.int32),
        lap_count=jnp.asarray((1, 2, 3), dtype=jnp.int32),
        done=jnp.zeros((3,), dtype=jnp.bool_),
    )
    actions = jnp.zeros((3, 2), dtype=jnp.float32)

    output = jax.jit(wrapper.step_batch)(keys, states, actions)
    jax.block_until_ready(output[0])

    assert env.reset_callbacks == []
    np.testing.assert_array_equal(output[1].step, (1, 1, 1))
    np.testing.assert_array_equal(output[1].lap_count, (1, 2, 3))
