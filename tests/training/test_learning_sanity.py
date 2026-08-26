from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from roboracer_sim.training.common import evaluate_policy
from roboracer_sim.training.distributions import deterministic_tanh_action
from roboracer_sim.training.networks import PPOActorCritic, SACActor
from roboracer_sim.training.ppo import (
    PPOConfig,
    initialize_observation_normalization,
    normalize_observation,
    train_ppo,
)
from roboracer_sim.training.sac import SACConfig, train_sac

from ._fake_env import FakeRacingEnv


def _parameter_distance(initial: object, final: object) -> float:
    squared = sum(
        float(jnp.sum(jnp.square(after - before)))
        for before, after in zip(jax.tree.leaves(initial), jax.tree.leaves(final), strict=True)
    )
    return math.sqrt(squared)


def _initial_ppo(env: FakeRacingEnv, config: PPOConfig):
    key = jax.random.PRNGKey(config.seed)
    _, reset_key, init_key = jax.random.split(key, 3)
    observations, _ = jax.vmap(env.reset)(jax.random.split(reset_key, config.num_envs))
    model = PPOActorCritic(
        action_size=env.action_size,
        hidden_sizes=config.hidden_sizes,
        separate_trunks=config.separate_actor_critic,
        initial_log_std=config.initial_log_std,
    )
    normalization = initialize_observation_normalization(observations)
    conditioned = (
        normalize_observation(
            observations,
            normalization,
            epsilon=config.observation_normalization_epsilon,
            clip=config.observation_clip,
        )
        if config.normalize_observations
        else observations
    )
    params = model.init(init_key, conditioned)["params"]

    def policy(parameters, observation):
        conditioned_observation = (
            normalize_observation(
                observation,
                normalization,
                epsilon=config.observation_normalization_epsilon,
                clip=config.observation_clip,
            )
            if config.normalize_observations
            else observation
        )
        mean, _, _ = model.apply({"params": parameters}, conditioned_observation)
        return deterministic_tanh_action(mean)

    evaluation = evaluate_policy(
        env,
        params,
        jax.jit(policy),
        seed=config.seed + 1,
        max_steps=config.evaluation_steps,
    )
    return params, evaluation.return_


def _initial_sac(env: FakeRacingEnv, config: SACConfig):
    key = jax.random.PRNGKey(config.seed)
    _, reset_key, actor_key, _, _ = jax.random.split(key, 5)
    observations, _ = jax.vmap(env.reset)(jax.random.split(reset_key, config.num_envs))
    model = SACActor(
        action_size=env.action_size,
        hidden_sizes=config.hidden_sizes,
    )
    params = model.init(actor_key, observations)["params"]

    def policy(parameters, observation):
        mean, _ = model.apply({"params": parameters}, observation)
        return deterministic_tanh_action(mean)

    evaluation = evaluate_policy(
        env,
        params,
        jax.jit(policy),
        seed=config.seed + 1,
        max_steps=config.evaluation_steps,
    )
    return params, evaluation.return_


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_short_learning_curves_remain_finite_and_update(algorithm: str) -> None:
    env = FakeRacingEnv()
    if algorithm == "ppo":
        config = PPOConfig(
            num_envs=8,
            rollout_steps=8,
            total_updates=5,
            update_epochs=2,
            num_minibatches=4,
            hidden_sizes=(32, 32),
            evaluation_steps=4,
            # Five updates are too short for a meaningful decay schedule; the
            # schedule itself is covered by focused PPO tests.
            anneal_learning_rate=False,
        )
        initial_params, initial_return = _initial_ppo(env, config)
        result = train_ppo(
            env,
            config,
        )
        final_params = result.params
    else:
        config = SACConfig(
            num_envs=8,
            total_environment_steps=256,
            warmup_transitions=32,
            replay_capacity=512,
            batch_size=32,
            hidden_sizes=(32, 32),
            evaluation_steps=4,
        )
        initial_params, initial_return = _initial_sac(env, config)
        result = train_sac(
            env,
            config,
        )
        final_params = result.params["actor"]
    assert len(result.history) > 1
    assert all(math.isfinite(value) for point in result.history for value in point.values())
    assert any(point != result.history[0] for point in result.history[1:])
    assert _parameter_distance(initial_params, final_params) > 1.0e-6
    assert result.evaluation.return_ >= initial_return + 0.05
