"""Runnable, state-based Soft Actor-Critic reference for vmapped RoboRacer MJX."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax
import jax
import jax.numpy as jnp
import optax

from ..config import EnvConfig, TrackConfig
from ..envs.wrappers import AutoResetWrapper
from ..factory import make
from .common import (
    EvaluationResult,
    config_dict,
    evaluate_policy,
    log_optional_wandb,
    save_checkpoint,
)
from .distributions import deterministic_tanh_action, sample_tanh_gaussian
from .networks import SACActor, SACCritic


@dataclass(frozen=True, slots=True)
class SACConfig:
    """Static SAC shapes and optimization settings."""

    seed: int = 0
    num_envs: int = 4
    total_environment_steps: int = 512
    warmup_transitions: int = 64
    replay_capacity: int = 4096
    batch_size: int = 64
    updates_per_vector_step: int = 1
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    temperature_learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    target_entropy: float | None = None
    hidden_sizes: tuple[int, ...] = (256, 256)
    evaluation_steps: int = 128
    wandb_project: str | None = None
    wandb_run_name: str | None = None

    def __post_init__(self) -> None:
        if (
            min(
                self.num_envs,
                self.total_environment_steps,
                self.replay_capacity,
                self.batch_size,
                self.updates_per_vector_step,
            )
            < 1
        ):
            raise ValueError("SAC counts must be positive")
        if self.replay_capacity < max(self.batch_size, self.num_envs):
            raise ValueError("replay_capacity must fit one batch and one vector step")
        if self.warmup_transitions < 0:
            raise ValueError("warmup_transitions cannot be negative")
        if self.warmup_transitions > self.replay_capacity:
            raise ValueError("warmup_transitions cannot exceed replay_capacity")
        if (
            min(
                self.actor_learning_rate,
                self.critic_learning_rate,
                self.temperature_learning_rate,
            )
            <= 0
        ):
            raise ValueError("SAC learning rates must be positive")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")


@flax.struct.dataclass
class SACReplayBuffer:
    """Fixed-capacity device replay with circular vmapped insertion."""

    observations: jax.Array
    actions: jax.Array
    rewards: jax.Array
    next_observations: jax.Array
    dones: jax.Array
    position: jax.Array
    size: jax.Array


@flax.struct.dataclass
class SACBatch:
    observations: jax.Array
    actions: jax.Array
    rewards: jax.Array
    next_observations: jax.Array
    dones: jax.Array


@flax.struct.dataclass
class SACLearnerState:
    actor_params: Any
    actor_optimizer: Any
    critic1_params: Any
    critic1_optimizer: Any
    critic2_params: Any
    critic2_optimizer: Any
    target_critic1_params: Any
    target_critic2_params: Any
    log_alpha: jax.Array
    alpha_optimizer: Any
    updates: jax.Array


@dataclass(frozen=True, slots=True)
class SACTrainingResult:
    params: Any
    metrics: dict[str, float]
    history: tuple[dict[str, float], ...]
    checkpoint_path: Path | None
    evaluation: EvaluationResult


def create_replay_buffer(
    capacity: int,
    observation_shape: tuple[int, ...],
    action_size: int,
) -> SACReplayBuffer:
    return SACReplayBuffer(
        observations=jnp.zeros((capacity, *observation_shape), dtype=jnp.float32),
        actions=jnp.zeros((capacity, action_size), dtype=jnp.float32),
        rewards=jnp.zeros((capacity,), dtype=jnp.float32),
        next_observations=jnp.zeros((capacity, *observation_shape), dtype=jnp.float32),
        dones=jnp.zeros((capacity,), dtype=jnp.bool_),
        position=jnp.asarray(0, dtype=jnp.int32),
        size=jnp.asarray(0, dtype=jnp.int32),
    )


def add_vector_transition(
    buffer: SACReplayBuffer,
    observations: jax.Array,
    actions: jax.Array,
    rewards: jax.Array,
    next_observations: jax.Array,
    dones: jax.Array,
) -> SACReplayBuffer:
    """Insert an entire vmapped environment transition without leaving device."""

    count = observations.shape[0]
    capacity = buffer.observations.shape[0]
    indices = jnp.mod(buffer.position + jnp.arange(count, dtype=jnp.int32), capacity)
    return buffer.replace(
        observations=buffer.observations.at[indices].set(observations),
        actions=buffer.actions.at[indices].set(actions),
        rewards=buffer.rewards.at[indices].set(rewards),
        next_observations=buffer.next_observations.at[indices].set(next_observations),
        dones=buffer.dones.at[indices].set(dones),
        position=jnp.mod(buffer.position + count, capacity),
        size=jnp.minimum(buffer.size + count, capacity),
    )


def sample_replay(buffer: SACReplayBuffer, key: jax.Array, batch_size: int) -> SACBatch:
    indices = jax.random.randint(key, (batch_size,), 0, jnp.maximum(buffer.size, 1))
    return SACBatch(
        observations=buffer.observations[indices],
        actions=buffer.actions[indices],
        rewards=buffer.rewards[indices],
        next_observations=buffer.next_observations[indices],
        dones=buffer.dones[indices],
    )


def _polyak(target: Any, source: Any, tau: float) -> Any:
    return jax.tree.map(lambda old, new: (1.0 - tau) * old + tau * new, target, source)


def _make_train_step(
    env: Any,
    actor: SACActor,
    critic1: SACCritic,
    critic2: SACCritic,
    actor_tx: optax.GradientTransformation,
    critic_tx: optax.GradientTransformation,
    alpha_tx: optax.GradientTransformation,
    config: SACConfig,
):
    wrapped = AutoResetWrapper(env)
    batch_step = wrapped.step_batch
    threshold = max(config.warmup_transitions, config.batch_size)
    target_entropy = (
        float(config.target_entropy)
        if config.target_entropy is not None
        else -float(env.action_size)
    )

    def update_once(
        learner: SACLearnerState, batch: SACBatch, key: jax.Array
    ) -> tuple[SACLearnerState, jax.Array]:
        target_key, actor_key = jax.random.split(key)
        alpha = jnp.exp(learner.log_alpha)
        next_mean, next_log_std = actor.apply(
            {"params": learner.actor_params}, batch.next_observations
        )
        next_action, next_log_probability, _ = sample_tanh_gaussian(
            target_key, next_mean, next_log_std
        )
        target_q1 = critic1.apply(
            {"params": learner.target_critic1_params}, batch.next_observations, next_action
        )
        target_q2 = critic2.apply(
            {"params": learner.target_critic2_params}, batch.next_observations, next_action
        )
        target_value = jnp.minimum(target_q1, target_q2) - alpha * next_log_probability
        target = (
            batch.rewards
            + config.gamma * (1.0 - batch.dones.astype(jnp.float32)) * target_value
        )
        target = jax.lax.stop_gradient(target)

        def critic_loss(params1: Any, params2: Any):
            q1 = critic1.apply({"params": params1}, batch.observations, batch.actions)
            q2 = critic2.apply({"params": params2}, batch.observations, batch.actions)
            loss1 = jnp.mean(jnp.square(q1 - target))
            loss2 = jnp.mean(jnp.square(q2 - target))
            return loss1 + loss2, (loss1, loss2)

        (_, (critic1_loss, critic2_loss)), critic_gradients = jax.value_and_grad(
            critic_loss, argnums=(0, 1), has_aux=True
        )(learner.critic1_params, learner.critic2_params)
        update1, optimizer1 = critic_tx.update(
            critic_gradients[0], learner.critic1_optimizer, learner.critic1_params
        )
        update2, optimizer2 = critic_tx.update(
            critic_gradients[1], learner.critic2_optimizer, learner.critic2_params
        )
        critic1_params = optax.apply_updates(learner.critic1_params, update1)
        critic2_params = optax.apply_updates(learner.critic2_params, update2)

        def actor_loss(params: Any):
            mean, log_std = actor.apply({"params": params}, batch.observations)
            sampled_action, log_probability, _ = sample_tanh_gaussian(actor_key, mean, log_std)
            q1 = critic1.apply({"params": critic1_params}, batch.observations, sampled_action)
            q2 = critic2.apply({"params": critic2_params}, batch.observations, sampled_action)
            loss_value = jnp.mean(alpha * log_probability - jnp.minimum(q1, q2))
            return loss_value, log_probability

        (actor_loss_value, log_probability), actor_gradients = jax.value_and_grad(
            actor_loss, has_aux=True
        )(learner.actor_params)
        actor_updates, actor_optimizer = actor_tx.update(
            actor_gradients, learner.actor_optimizer, learner.actor_params
        )
        actor_params = optax.apply_updates(learner.actor_params, actor_updates)

        def alpha_loss(log_alpha: jax.Array) -> jax.Array:
            fixed_entropy_error = jax.lax.stop_gradient(log_probability + target_entropy)
            return -jnp.mean(log_alpha * fixed_entropy_error)

        alpha_loss_value, alpha_gradient = jax.value_and_grad(alpha_loss)(learner.log_alpha)
        alpha_updates, alpha_optimizer = alpha_tx.update(
            alpha_gradient, learner.alpha_optimizer, learner.log_alpha
        )
        log_alpha = optax.apply_updates(learner.log_alpha, alpha_updates)
        learner = learner.replace(
            actor_params=actor_params,
            actor_optimizer=actor_optimizer,
            critic1_params=critic1_params,
            critic1_optimizer=optimizer1,
            critic2_params=critic2_params,
            critic2_optimizer=optimizer2,
            target_critic1_params=_polyak(
                learner.target_critic1_params, critic1_params, config.tau
            ),
            target_critic2_params=_polyak(
                learner.target_critic2_params, critic2_params, config.tau
            ),
            log_alpha=log_alpha,
            alpha_optimizer=alpha_optimizer,
            updates=learner.updates + 1,
        )
        metrics = jnp.asarray(
            (
                actor_loss_value,
                critic1_loss,
                critic2_loss,
                alpha_loss_value,
                jnp.exp(log_alpha),
            )
        )
        return learner, metrics

    def vector_step(
        learner: SACLearnerState,
        buffer: SACReplayBuffer,
        observation: jax.Array,
        env_state: Any,
        key: jax.Array,
    ) -> tuple[SACLearnerState, SACReplayBuffer, jax.Array, Any, jax.Array, jax.Array]:
        key, action_key, env_key, update_key = jax.random.split(key, 4)

        def random_actions(_: None) -> jax.Array:
            return jax.random.uniform(
                action_key,
                (config.num_envs, env.action_size),
                minval=-1.0,
                maxval=1.0,
            )

        def policy_actions(_: None) -> jax.Array:
            mean, log_std = actor.apply({"params": learner.actor_params}, observation)
            action, _, _ = sample_tanh_gaussian(action_key, mean, log_std)
            return action

        action = jax.lax.cond(
            buffer.size < config.warmup_transitions,
            random_actions,
            policy_actions,
            None,
        )
        step_keys = jax.random.split(env_key, config.num_envs)
        next_observation, next_state, reward, done, autoreset_info = batch_step(
            step_keys, env_state, action
        )
        done_mask = done.reshape((*done.shape, *((1,) * (next_observation.ndim - done.ndim))))
        replay_next_observation = jnp.where(
            done_mask,
            autoreset_info.final_observation,
            next_observation,
        )
        step_info = autoreset_info.step_info
        truncated = getattr(step_info, "truncated", jnp.zeros_like(done))
        terminated = getattr(step_info, "terminated", done & ~truncated)
        buffer = add_vector_transition(
            buffer,
            observation,
            action,
            reward,
            replay_next_observation,
            terminated,
        )

        def optimize(args: tuple[SACLearnerState, jax.Array]):
            current, current_key = args

            def one(_: int, carry: tuple[SACLearnerState, jax.Array, jax.Array]):
                state, inner_key, _ = carry
                inner_key, sample_key, gradient_key = jax.random.split(inner_key, 3)
                batch = sample_replay(buffer, sample_key, config.batch_size)
                state, metrics = update_once(state, batch, gradient_key)
                return state, inner_key, metrics

            initial_metrics = jnp.zeros((5,), dtype=jnp.float32)
            return jax.lax.fori_loop(
                0,
                config.updates_per_vector_step,
                one,
                (current, current_key, initial_metrics),
            )

        def skip(args: tuple[SACLearnerState, jax.Array]):
            current, current_key = args
            return current, current_key, jnp.zeros((5,), dtype=jnp.float32)

        learner, update_key, metrics = jax.lax.cond(
            buffer.size >= threshold,
            optimize,
            skip,
            (learner, update_key),
        )
        metrics = jnp.concatenate((metrics, jnp.mean(reward, keepdims=True)))
        return learner, buffer, next_observation, next_state, key, metrics

    return jax.jit(vector_step)


def train_sac(
    env: Any,
    config: SACConfig | None = None,
    *,
    checkpoint_path: str | Path | None = None,
    replay_root: str | Path | None = None,
) -> SACTrainingResult:
    """Train SAC with vmapped collection and a device-resident replay buffer."""

    config = config or SACConfig()
    action_config = getattr(getattr(env, "config", None), "action", None)
    if (
        action_config is not None
        and getattr(action_config, "mode", "normalized") != "normalized"
    ):
        raise ValueError("the reference SAC example requires normalized actions")
    key = jax.random.PRNGKey(config.seed)
    key, reset_key, actor_key, critic1_key, critic2_key = jax.random.split(key, 5)
    reset_keys = jax.random.split(reset_key, config.num_envs)
    observation, env_state = jax.jit(jax.vmap(env.reset))(reset_keys)
    observation_shape = tuple(observation.shape[1:])
    dummy_action = jnp.zeros((config.num_envs, env.action_size), dtype=jnp.float32)
    actor = SACActor(action_size=env.action_size, hidden_sizes=config.hidden_sizes)
    critic1 = SACCritic(hidden_sizes=config.hidden_sizes)
    critic2 = SACCritic(hidden_sizes=config.hidden_sizes)
    actor_params = actor.init(actor_key, observation)["params"]
    critic1_params = critic1.init(critic1_key, observation, dummy_action)["params"]
    critic2_params = critic2.init(critic2_key, observation, dummy_action)["params"]
    actor_tx = optax.adam(config.actor_learning_rate)
    critic_tx = optax.adam(config.critic_learning_rate)
    alpha_tx = optax.adam(config.temperature_learning_rate)
    learner = SACLearnerState(
        actor_params=actor_params,
        actor_optimizer=actor_tx.init(actor_params),
        critic1_params=critic1_params,
        critic1_optimizer=critic_tx.init(critic1_params),
        critic2_params=critic2_params,
        critic2_optimizer=critic_tx.init(critic2_params),
        target_critic1_params=critic1_params,
        target_critic2_params=critic2_params,
        log_alpha=jnp.asarray(0.0, dtype=jnp.float32),
        alpha_optimizer=alpha_tx.init(jnp.asarray(0.0, dtype=jnp.float32)),
        updates=jnp.asarray(0, dtype=jnp.int32),
    )
    buffer = create_replay_buffer(config.replay_capacity, observation_shape, env.action_size)
    vector_step = _make_train_step(
        env, actor, critic1, critic2, actor_tx, critic_tx, alpha_tx, config
    )
    metric_values = jnp.zeros((6,), dtype=jnp.float32)
    vector_steps = math.ceil(config.total_environment_steps / config.num_envs)
    names = (
        "loss/actor",
        "loss/critic1",
        "loss/critic2",
        "loss/temperature",
        "policy/temperature",
        "rollout/mean_reward",
    )
    history: list[dict[str, float]] = []
    for _ in range(vector_steps):
        learner, buffer, observation, env_state, key, metric_values = vector_step(
            learner, buffer, observation, env_state, key
        )
        host_metrics = jax.device_get(metric_values)
        history.append(
            {name: float(value) for name, value in zip(names, host_metrics, strict=True)}
        )
    metric_values = jax.device_get(metric_values)
    metrics = {name: float(value) for name, value in zip(names, metric_values, strict=True)}
    params = {
        "actor": learner.actor_params,
        "critic1": learner.critic1_params,
        "critic2": learner.critic2_params,
        "log_alpha": learner.log_alpha,
    }
    saved = None
    if checkpoint_path is not None:
        saved = save_checkpoint(
            checkpoint_path,
            params,
            metadata={"algorithm": "sac", "config": config_dict(config), "metrics": metrics},
        )

    def deterministic(actor_parameters: Any, obs: jax.Array) -> jax.Array:
        mean, _ = actor.apply({"params": actor_parameters}, obs)
        return deterministic_tanh_action(mean)

    evaluation = evaluate_policy(
        env,
        learner.actor_params,
        jax.jit(deterministic),
        seed=config.seed + 1,
        max_steps=config.evaluation_steps,
        replay_root=replay_root,
        policy_name="sac",
        policy_metadata={
            "algorithm": "sac",
            "checkpoint": str(saved) if saved is not None else None,
        },
    )
    log_optional_wandb(
        config.wandb_project,
        {**metrics, "evaluation/return": evaluation.return_},
        run_name=config.wandb_run_name,
        config=config_dict(config),
    )
    return SACTrainingResult(params, metrics, tuple(history), saved, evaluation)


def main(argv: list[str] | None = None) -> None:
    from ..jax_cache import enable_compilation_cache

    enable_compilation_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="flat_debug")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/sac"))
    parser.add_argument("--replay-root", type=Path, default=Path("artifacts/rollouts"))
    args = parser.parse_args(argv)
    env = make(EnvConfig(track=TrackConfig(track=args.track)))
    training = SACConfig(
        seed=args.seed,
        num_envs=args.num_envs,
        total_environment_steps=args.steps,
    )
    result = train_sac(
        env,
        training,
        checkpoint_path=args.checkpoint,
        replay_root=args.replay_root,
    )
    print(
        f"SAC complete: return={result.evaluation.return_:.3f}, "
        f"checkpoint={result.checkpoint_path}, replay={result.evaluation.rollout_path}"
    )


if __name__ == "__main__":  # pragma: no cover - exercised as a command
    main()


__all__ = [
    "SACBatch",
    "SACConfig",
    "SACLearnerState",
    "SACReplayBuffer",
    "SACTrainingResult",
    "add_vector_transition",
    "create_replay_buffer",
    "main",
    "sample_replay",
    "train_sac",
]
