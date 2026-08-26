"""JIT-safe wrappers for the functional racing API."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..env_types import AutoResetInfo, EnvState


def _select(predicate: jax.Array, when_true: Any, when_false: Any) -> Any:
    return jax.tree.map(
        lambda true, false: jnp.where(predicate, true, false),
        when_true,
        when_false,
    )


def _select_batch(predicate: jax.Array, when_true: Any, when_false: Any) -> Any:
    """Select matching leading batch lanes throughout two PyTrees."""

    def select_leaf(true: jax.Array, false: jax.Array) -> jax.Array:
        condition = predicate
        condition = condition.reshape(
            (*condition.shape, *((1,) * (true.ndim - condition.ndim)))
        )
        return jnp.where(condition, true, false)

    return jax.tree.map(select_leaf, when_true, when_false)


class AutoResetWrapper:
    """Training-only autoreset that never discards a terminal transition.

    The wrapped environment itself remains explicit-reset.  On a terminal step
    this wrapper returns the next episode's initial observation/state while
    retaining the final observation, full final state, and lap telemetry inside
    :class:`~roboracer_sim.AutoResetInfo`.
    """

    def __init__(self, env: Any):
        self.env = env

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, key: jax.Array) -> tuple[jax.Array, EnvState]:
        return self.env.reset(key)

    def step(
        self, key: jax.Array, state: EnvState, action: jax.Array
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, AutoResetInfo]:
        step_key, reset_key = jax.random.split(key)
        final_observation, final_state, reward, done, step_info = self.env.step(
            step_key, state, action
        )
        reset_observation, reset_state = jax.lax.cond(
            done,
            lambda _: self.env.reset(reset_key),
            lambda _: (final_observation, final_state),
            operand=None,
        )
        observation = _select(done, reset_observation, final_observation)
        next_state = _select(done, reset_state, final_state)
        info = AutoResetInfo(
            step_info=step_info,
            final_observation=final_observation,
            final_state=final_state,
            autoreset=done,
        )
        return observation, next_state, reward, done, info

    def reset_batch(self, keys: jax.Array) -> tuple[jax.Array, EnvState]:
        """Reset a leading batch of independent worlds."""

        return jax.vmap(self.env.reset)(keys)

    def step_batch(
        self,
        keys: jax.Array,
        states: EnvState,
        actions: jax.Array,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, AutoResetInfo]:
        """Step and autoreset a batch without paying reset cost on ordinary steps.

        The conditional encloses the whole reset batch, so an outer ``jit``
        retains a real conditional rather than ``vmap`` lowering one scalar
        conditional per lane to eager selects.  If any lane ends, all reset
        candidates are computed once and only terminal lanes receive them.
        """

        split_keys = jax.vmap(jax.random.split)(keys)
        step_keys = split_keys[:, 0]
        reset_keys = split_keys[:, 1]
        final_observation, final_state, reward, done, step_info = jax.vmap(
            self.env.step,
            in_axes=(0, 0, 0),
        )(step_keys, states, actions)
        reset_observation, reset_state = jax.lax.cond(
            jnp.any(done),
            lambda _: jax.vmap(self.env.reset)(reset_keys),
            lambda _: (final_observation, final_state),
            operand=None,
        )
        observation = _select_batch(done, reset_observation, final_observation)
        next_state = _select_batch(done, reset_state, final_state)
        info = AutoResetInfo(
            step_info=step_info,
            final_observation=final_observation,
            final_state=final_state,
            autoreset=done,
        )
        return observation, next_state, reward, done, info


__all__ = ["AutoResetWrapper"]
