"""Tiny functional environment used to exercise algorithms without compiling MuJoCo."""

from __future__ import annotations

from types import SimpleNamespace

import flax
import jax
import jax.numpy as jnp


@flax.struct.dataclass
class FakeState:
    step: jax.Array
    previous_position: jax.Array
    previous_velocity: jax.Array
    previous_action: jax.Array
    done: jax.Array


@flax.struct.dataclass
class FakeRewardTerms:
    progress: jax.Array
    cross_track: jax.Array
    heading: jax.Array
    lap_completion: jax.Array
    lap_time: jax.Array
    offroad: jax.Array
    reverse: jax.Array
    stall: jax.Array
    slip: jax.Array
    action_rate: jax.Array
    jerk: jax.Array
    collision: jax.Array
    rollover: jax.Array


@flax.struct.dataclass
class FakeInfo:
    collision: jax.Array
    rollover: jax.Array
    unrecoverable: jax.Array
    offroad: jax.Array
    truncated: jax.Array
    progress: jax.Array
    lateral_error: jax.Array
    heading_error: jax.Array
    slip: jax.Array
    surface_id: jax.Array
    lap_count: jax.Array
    current_lap_time: jax.Array
    last_lap_time: jax.Array
    best_lap_time: jax.Array
    rewards: FakeRewardTerms


class FakeRacingEnv:
    """Four-step continuous-action task whose optimum is fixed and learnable."""

    action_size = 2
    observation_size = 4
    control_timestep = 0.1

    def __init__(self, horizon: int = 4):
        self.horizon = horizon
        self.config = SimpleNamespace(max_steps=horizon)
        self.target_action = jnp.asarray((0.6, -0.2), dtype=jnp.float32)

    def _observation(self, action: jax.Array) -> jax.Array:
        return jnp.concatenate((self.target_action, action))

    def reset(self, key: jax.Array) -> tuple[jax.Array, FakeState]:
        del key
        action = jnp.zeros((2,), dtype=jnp.float32)
        state = FakeState(
            step=jnp.asarray(0, dtype=jnp.int32),
            previous_position=jnp.zeros((3,), dtype=jnp.float32),
            previous_velocity=jnp.zeros((3,), dtype=jnp.float32),
            previous_action=action,
            done=jnp.asarray(False),
        )
        return self._observation(action), state

    def step(
        self, key: jax.Array, state: FakeState, action: jax.Array
    ) -> tuple[jax.Array, FakeState, jax.Array, jax.Array, FakeInfo]:
        del key
        action = jnp.clip(action, -1.0, 1.0)
        next_step = state.step + 1
        done = next_step >= self.horizon
        reward = 1.0 - jnp.sum(jnp.square(action - self.target_action))
        position = state.previous_position.at[0].add(0.1 * action[1])
        velocity = jnp.asarray((action[1], 0.0, 0.0), dtype=jnp.float32)
        next_state = state.replace(
            step=next_step,
            previous_position=position,
            previous_velocity=velocity,
            previous_action=action,
            done=done,
        )
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        missing_lap_time = jnp.asarray(jnp.finfo(jnp.float32).max, dtype=jnp.float32)
        false = jnp.asarray(False)
        terms = FakeRewardTerms(
            reward,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
        )
        info = FakeInfo(
            collision=false,
            rollover=false,
            unrecoverable=false,
            offroad=false,
            truncated=done,
            progress=position[0],
            lateral_error=zero,
            heading_error=zero,
            slip=zero,
            surface_id=jnp.asarray(0, dtype=jnp.int32),
            lap_count=jnp.asarray(0, dtype=jnp.int32),
            current_lap_time=next_step.astype(jnp.float32) * self.control_timestep,
            last_lap_time=missing_lap_time,
            best_lap_time=missing_lap_time,
            rewards=terms,
        )
        return self._observation(action), next_state, reward, done, info
