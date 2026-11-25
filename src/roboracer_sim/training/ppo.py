"""Runnable, state-based PPO reference implementation for RoboRacer MJX."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import flax
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

from ..config import EnvConfig, ResetConfig, RewardConfig, TrackConfig, VehicleConfig
from ..envs.wrappers import AutoResetWrapper
from ..factory import make
from .common import (
    REWARD_COMPONENT_NAMES,
    EvaluationResult,
    config_dict,
    evaluate_policy,
    load_checkpoint,
    save_checkpoint,
)
from .distributions import (
    deterministic_tanh_action,
    sample_tanh_gaussian,
    tanh_gaussian_log_prob_from_raw,
)
from .networks import PPOActorCritic


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """Static PPO shapes and optimizer settings."""

    seed: int = 0
    num_envs: int = 4
    rollout_steps: int = 32
    total_updates: int = 2
    update_epochs: int = 2
    num_minibatches: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 1e-3
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (128, 128)
    separate_actor_critic: bool = True
    initial_log_std: float = -0.5
    normalize_observations: bool = True
    observation_normalization_epsilon: float = 1e-6
    observation_clip: float = 10.0
    anneal_learning_rate: bool = True
    final_learning_rate_fraction: float = 0.1
    evaluation_steps: int = 128
    evaluation_interval: int = 0
    checkpoint_interval: int = 50
    wandb_project: str | None = None
    wandb_run_name: str | None = None

    def __post_init__(self) -> None:
        if (
            min(
                self.num_envs,
                self.rollout_steps,
                self.total_updates,
                self.update_epochs,
                self.num_minibatches,
            )
            < 1
        ):
            raise ValueError("PPO counts must be positive")
        if (self.num_envs * self.rollout_steps) % self.num_minibatches:
            raise ValueError("rollout batch must be divisible by num_minibatches")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must lie in [0, 1]")
        if min(self.learning_rate, self.clip_epsilon, self.max_grad_norm) <= 0:
            raise ValueError("learning rate, clip epsilon, and max grad norm must be positive")
        if self.value_coefficient < 0.0 or self.entropy_coefficient < 0.0:
            raise ValueError("value and entropy coefficients must be nonnegative")
        if not self.hidden_sizes or min(self.hidden_sizes) < 1:
            raise ValueError("hidden_sizes must contain positive widths")
        if self.observation_normalization_epsilon <= 0.0 or self.observation_clip <= 0.0:
            raise ValueError("observation normalization epsilon and clip must be positive")
        if not 0.0 < self.final_learning_rate_fraction <= 1.0:
            raise ValueError("final_learning_rate_fraction must lie in (0, 1]")
        if (
            self.evaluation_steps < 1
            or self.evaluation_interval < 0
            or self.checkpoint_interval < 0
        ):
            raise ValueError(
                "evaluation_steps must be positive and evaluation/checkpoint intervals "
                "nonnegative"
            )


@flax.struct.dataclass
class ObservationNormalizationState:
    """Mergeable running moments for flat state observations."""

    count: jax.Array
    mean: jax.Array
    variance: jax.Array


@flax.struct.dataclass
class PPOPolicyState:
    """Complete dynamic inference state passed through a jitted policy."""

    params: Any
    observation_normalization: ObservationNormalizationState


@dataclass(frozen=True, slots=True)
class RestoredPPOCheckpoint:
    """Parameters and observation conditioning restored for inference."""

    params: Any
    observation_normalization: ObservationNormalizationState
    normalize_observations: bool
    observation_normalization_epsilon: float
    observation_clip: float


def initialize_observation_normalization(
    observations: jax.Array,
) -> ObservationNormalizationState:
    """Initialize running moments from one or more observations."""

    observations = jnp.asarray(observations, dtype=jnp.float32)
    if observations.ndim < 1:
        raise ValueError("observations must have a feature axis")
    empty = ObservationNormalizationState(
        count=jnp.asarray(0.0, dtype=jnp.float32),
        mean=jnp.zeros(observations.shape[-1], dtype=jnp.float32),
        variance=jnp.ones(observations.shape[-1], dtype=jnp.float32),
    )
    return update_observation_normalization(empty, observations)


def update_observation_normalization(
    state: ObservationNormalizationState,
    observations: jax.Array,
) -> ObservationNormalizationState:
    """Merge a batch into running moments using the parallel variance formula."""

    observations = jnp.asarray(observations, dtype=jnp.float32).reshape(
        (-1, state.mean.shape[0])
    )
    batch_count = jnp.asarray(observations.shape[0], dtype=jnp.float32)
    batch_mean = jnp.mean(observations, axis=0)
    batch_variance = jnp.var(observations, axis=0)
    delta = batch_mean - state.mean
    total_count = state.count + batch_count
    mean = state.mean + delta * batch_count / total_count
    previous_m2 = state.variance * state.count
    batch_m2 = batch_variance * batch_count
    correction = jnp.square(delta) * state.count * batch_count / total_count
    variance = (previous_m2 + batch_m2 + correction) / total_count
    return ObservationNormalizationState(total_count, mean, jnp.maximum(variance, 0.0))


def normalize_observation(
    observation: jax.Array,
    state: ObservationNormalizationState,
    *,
    epsilon: float = 1e-6,
    clip: float = 10.0,
) -> jax.Array:
    """Normalize a state observation without host synchronization."""

    normalized = (jnp.asarray(observation, dtype=jnp.float32) - state.mean) / jnp.sqrt(
        state.variance + epsilon
    )
    return jnp.clip(normalized, -clip, clip)


def _normalization_metadata(
    state: ObservationNormalizationState,
    config: PPOConfig,
) -> dict[str, Any]:
    host_state = jax.device_get(state)
    return {
        "enabled": config.normalize_observations,
        "count": float(host_state.count),
        "mean": host_state.mean.tolist(),
        "variance": host_state.variance.tolist(),
        "epsilon": config.observation_normalization_epsilon,
        "clip": config.observation_clip,
    }


def load_ppo_checkpoint(
    path: str | Path,
    target_params: Any,
) -> RestoredPPOCheckpoint:
    """Restore PPO parameters together with their observation normalization.

    PPO checkpoints intentionally keep the primary msgpack payload compatible
    with :func:`load_checkpoint`.  Conditioning state lives in the atomically
    written neighboring metadata document and this helper restores both pieces
    needed for correct policy inference.
    """

    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.suffix == "":
        checkpoint_path = checkpoint_path / "parameters.msgpack"
    params = load_checkpoint(checkpoint_path, target_params)
    metadata_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    normalization = metadata.get("observation_normalization")
    if not isinstance(normalization, dict):
        raise ValueError(
            f"PPO checkpoint {checkpoint_path} has no observation-normalization state"
        )
    mean = jnp.asarray(normalization["mean"], dtype=jnp.float32)
    variance = jnp.asarray(normalization["variance"], dtype=jnp.float32)
    if mean.ndim != 1 or variance.shape != mean.shape:
        raise ValueError("invalid observation-normalization arrays in PPO checkpoint")
    state = ObservationNormalizationState(
        count=jnp.asarray(normalization["count"], dtype=jnp.float32),
        mean=mean,
        variance=variance,
    )
    return RestoredPPOCheckpoint(
        params=params,
        observation_normalization=state,
        normalize_observations=bool(normalization["enabled"]),
        observation_normalization_epsilon=float(normalization["epsilon"]),
        observation_clip=float(normalization["clip"]),
    )


@flax.struct.dataclass
class PPOTransition:
    observation: jax.Array
    action: jax.Array
    raw_action: jax.Array
    log_probability: jax.Array
    value: jax.Array
    next_value: jax.Array
    reward: jax.Array
    terminated: jax.Array
    done: jax.Array


@flax.struct.dataclass
class PPOBatch:
    transition: PPOTransition
    advantage: jax.Array
    target: jax.Array


@dataclass(frozen=True, slots=True)
class PPOTrainingResult:
    params: Any
    metrics: dict[str, float]
    history: tuple[dict[str, float], ...]
    checkpoint_path: Path | None
    evaluation: EvaluationResult
    observation_normalization: ObservationNormalizationState


def compute_gae(
    transitions: PPOTransition,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute generalized advantages over leading ``(time, world)`` axes."""

    def backward(advantage: jax.Array, transition: PPOTransition):
        # True terminations suppress value bootstrapping. Time-limit
        # truncations bootstrap from their retained final observation, but all
        # episode boundaries stop the lambda trace from entering a reset episode.
        bootstrap = 1.0 - transition.terminated.astype(jnp.float32)
        trace = 1.0 - transition.done.astype(jnp.float32)
        delta = transition.reward + gamma * bootstrap * transition.next_value - transition.value
        advantage = delta + gamma * gae_lambda * trace * advantage
        return advantage, advantage

    zeros = jnp.zeros_like(transitions.value[0])
    _, advantages = jax.lax.scan(
        backward,
        zeros,
        transitions,
        reverse=True,
    )
    return advantages, advantages + transitions.value


def _make_update(
    env: Any,
    model: PPOActorCritic,
    config: PPOConfig,
):
    wrapped = AutoResetWrapper(env)
    batch_step = wrapped.step_batch
    batch_size = config.num_envs * config.rollout_steps
    minibatch_size = batch_size // config.num_minibatches

    def loss(
        params: Any,
        batch: PPOBatch,
        entropy_key: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        mean, log_std, value = model.apply({"params": params}, batch.transition.observation)
        log_probability = tanh_gaussian_log_prob_from_raw(
            mean, log_std, batch.transition.raw_action
        )
        ratio = jnp.exp(log_probability - batch.transition.log_probability)
        advantage = batch.advantage
        unclipped = ratio * advantage
        clipped = (
            jnp.clip(
                ratio,
                1.0 - config.clip_epsilon,
                1.0 + config.clip_epsilon,
            )
            * advantage
        )
        policy_loss = -jnp.mean(jnp.minimum(unclipped, clipped))
        value_clipped = batch.transition.value + jnp.clip(
            value - batch.transition.value,
            -config.clip_epsilon,
            config.clip_epsilon,
        )
        value_error = jnp.square(value - batch.target)
        clipped_value_error = jnp.square(value_clipped - batch.target)
        value_loss = 0.5 * jnp.mean(jnp.maximum(value_error, clipped_value_error))
        _, entropy_log_probability, _ = sample_tanh_gaussian(entropy_key, mean, log_std)
        entropy = -jnp.mean(entropy_log_probability)
        total = (
            policy_loss
            + config.value_coefficient * value_loss
            - config.entropy_coefficient * entropy
        )
        approximate_kl = jnp.mean(batch.transition.log_probability - log_probability)
        clip_fraction = jnp.mean(
            (jnp.abs(ratio - 1.0) > config.clip_epsilon).astype(jnp.float32)
        )
        return total, (policy_loss, value_loss, entropy, approximate_kl, clip_fraction)

    def update(
        learner: train_state.TrainState,
        observation_normalization: ObservationNormalizationState,
        observation: jax.Array,
        env_state: Any,
        key: jax.Array,
    ) -> tuple[
        train_state.TrainState,
        ObservationNormalizationState,
        jax.Array,
        Any,
        jax.Array,
        jax.Array,
    ]:
        def collect(carry: tuple[jax.Array, Any, jax.Array], _: None):
            current_observation, current_state, current_key = carry
            current_key, sample_key, step_key = jax.random.split(current_key, 3)
            policy_observation = (
                normalize_observation(
                    current_observation,
                    observation_normalization,
                    epsilon=config.observation_normalization_epsilon,
                    clip=config.observation_clip,
                )
                if config.normalize_observations
                else current_observation
            )
            mean, log_std, value = model.apply({"params": learner.params}, policy_observation)
            sample_keys = jax.random.split(sample_key, config.num_envs)
            action, log_probability, raw_action = jax.vmap(sample_tanh_gaussian)(
                sample_keys, mean, log_std
            )
            step_keys = jax.random.split(step_key, config.num_envs)
            next_observation, next_state, reward, done, autoreset_info = batch_step(
                step_keys, current_state, action
            )
            done_mask = done.reshape(
                (*done.shape, *((1,) * (next_observation.ndim - done.ndim)))
            )
            bootstrap_observation = jnp.where(
                done_mask,
                autoreset_info.final_observation,
                next_observation,
            )
            policy_bootstrap_observation = (
                normalize_observation(
                    bootstrap_observation,
                    observation_normalization,
                    epsilon=config.observation_normalization_epsilon,
                    clip=config.observation_clip,
                )
                if config.normalize_observations
                else bootstrap_observation
            )
            _, _, next_value = model.apply(
                {"params": learner.params}, policy_bootstrap_observation
            )
            step_info = autoreset_info.step_info
            truncated = getattr(step_info, "truncated", jnp.zeros_like(done))
            terminated = getattr(step_info, "terminated", done & ~truncated)
            transition = PPOTransition(
                policy_observation,
                action,
                raw_action,
                log_probability,
                value,
                next_value,
                reward,
                terminated,
                done,
            )
            rewards = getattr(step_info, "rewards", None)
            zero = jnp.zeros_like(reward)
            telemetry = jnp.stack(
                (
                    getattr(step_info, "credited_progress_delta", zero),
                    jnp.abs(getattr(step_info, "lateral_error", zero)),
                    jnp.abs(getattr(step_info, "heading_error", zero)),
                    getattr(step_info, "track_speed", zero),
                    getattr(step_info, "offroad", zero).astype(jnp.float32),
                    getattr(step_info, "collision", zero).astype(jnp.float32),
                    getattr(step_info, "rollover", zero).astype(jnp.float32),
                    getattr(step_info, "lap_completed", zero).astype(jnp.float32),
                    *(getattr(rewards, name, zero) for name in REWARD_COMPONENT_NAMES),
                ),
                axis=-1,
            )
            return (next_observation, next_state, current_key), (
                transition,
                current_observation,
                telemetry,
            )

        (
            (observation, env_state, key),
            (
                transitions,
                raw_observations,
                telemetry,
            ),
        ) = jax.lax.scan(
            collect,
            (observation, env_state, key),
            None,
            length=config.rollout_steps,
        )
        advantages, targets = compute_gae(
            transitions,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        flat = PPOBatch(
            transition=jax.tree.map(
                lambda value: value.reshape((batch_size, *value.shape[2:])), transitions
            ),
            advantage=normalized.reshape((batch_size,)),
            target=targets.reshape((batch_size,)),
        )

        def epoch(carry: tuple[train_state.TrainState, jax.Array], _: None):
            current, epoch_key = carry
            epoch_key, permutation_key = jax.random.split(epoch_key)
            indices = jax.random.permutation(permutation_key, batch_size).reshape(
                config.num_minibatches, minibatch_size
            )
            minibatches = jax.tree.map(lambda value: value[indices], flat)

            def optimize(
                carry: tuple[train_state.TrainState, jax.Array],
                minibatch: PPOBatch,
            ):
                state, optimize_key = carry
                optimize_key, entropy_key = jax.random.split(optimize_key)
                (_, metrics), gradients = jax.value_and_grad(loss, has_aux=True)(
                    state.params,
                    minibatch,
                    entropy_key,
                )
                return (
                    state.apply_gradients(grads=gradients),
                    optimize_key,
                ), jnp.asarray(metrics)

            (current, epoch_key), metrics = jax.lax.scan(
                optimize, (current, epoch_key), minibatches
            )
            return (current, epoch_key), jnp.mean(metrics, axis=0)

        (learner, key), optimizer_metrics = jax.lax.scan(
            epoch,
            (learner, key),
            None,
            length=config.update_epochs,
        )
        target_variance = jnp.var(targets)
        explained_variance = 1.0 - jnp.var(targets - transitions.value) / (
            target_variance + 1e-8
        )
        action_reduce_axes = tuple(range(transitions.action.ndim - 1))
        action_means = jnp.mean(transitions.action, axis=action_reduce_axes)
        task_metrics = jnp.asarray(
            (
                jnp.mean(telemetry[..., 0]),
                jnp.mean(telemetry[..., 1]),
                jnp.mean(telemetry[..., 2]),
                jnp.mean(telemetry[..., 3]),
                jnp.mean(telemetry[..., 4]),
                jnp.mean(telemetry[..., 5]),
                jnp.mean(telemetry[..., 6]),
                jnp.sum(telemetry[..., 7]),
            )
        )
        component_metrics = jnp.mean(telemetry[..., 8:], axis=(0, 1))
        rollout_metrics = jnp.asarray(
            (
                jnp.mean(transitions.reward),
                jnp.mean(transitions.done.astype(jnp.float32)),
                jnp.mean((jnp.abs(transitions.action) >= 0.95).astype(jnp.float32)),
                jnp.mean(jnp.abs(transitions.action)),
                explained_variance,
                jnp.mean(transitions.value),
                jnp.mean(targets),
            )
        )
        metrics = jnp.concatenate(
            (
                jnp.mean(optimizer_metrics, axis=0),
                rollout_metrics,
                task_metrics,
                component_metrics,
                action_means,
            )
        )
        next_observation_normalization = (
            update_observation_normalization(observation_normalization, raw_observations)
            if config.normalize_observations
            else observation_normalization
        )
        return (
            learner,
            next_observation_normalization,
            observation,
            env_state,
            key,
            metrics,
        )

    return jax.jit(update)


def _learning_rate_schedule(config: PPOConfig) -> Callable[[jax.Array], jax.Array]:
    optimizer_steps = config.total_updates * config.update_epochs * config.num_minibatches
    if not config.anneal_learning_rate:
        return optax.constant_schedule(config.learning_rate)
    return optax.linear_schedule(
        init_value=config.learning_rate,
        end_value=config.learning_rate * config.final_learning_rate_fraction,
        transition_steps=max(1, optimizer_steps),
    )


def _environment_configs(training_env: Any, evaluation_env: Any) -> dict[str, Any]:
    """Return checkpoint-safe static configuration for both environment roles."""

    return {
        "training": config_dict(getattr(training_env, "config", {})),
        "evaluation": config_dict(getattr(evaluation_env, "config", {})),
    }


def _action_mode(env: Any) -> str | None:
    action = getattr(getattr(env, "config", None), "action", None)
    return getattr(action, "mode", None) if action is not None else None


def _validate_evaluation_environment(training_env: Any, evaluation_env: Any) -> None:
    """Reject evaluation environments that cannot consume the trained policy."""

    training_action_size = getattr(training_env, "action_size", None)
    evaluation_action_size = getattr(evaluation_env, "action_size", None)
    if training_action_size != evaluation_action_size:
        raise ValueError(
            "evaluation environment action_size must match the training environment"
        )

    training_observation_size = getattr(training_env, "observation_size", None)
    evaluation_observation_size = getattr(evaluation_env, "observation_size", None)
    if training_observation_size != evaluation_observation_size:
        raise ValueError(
            "evaluation environment observation_size must match the training environment"
        )

    training_action_mode = _action_mode(training_env)
    evaluation_action_mode = _action_mode(evaluation_env)
    if training_action_mode is not None and training_action_mode != "normalized":
        raise ValueError("the reference PPO example requires normalized actions")
    if evaluation_action_mode is not None and evaluation_action_mode != "normalized":
        raise ValueError("the PPO evaluation environment requires normalized actions")
    if (
        training_action_mode is not None
        and evaluation_action_mode is not None
        and training_action_mode != evaluation_action_mode
    ):
        raise ValueError(
            "evaluation environment action mode must match the training environment"
        )

    training_timestep = getattr(training_env, "control_timestep", None)
    evaluation_timestep = getattr(evaluation_env, "control_timestep", None)
    if training_timestep is not None and evaluation_timestep is not None:
        if not math.isclose(
            float(training_timestep),
            float(evaluation_timestep),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "evaluation environment control_timestep must match the training environment"
            )

    training_track = getattr(training_env, "track_spec", None)
    evaluation_track = getattr(evaluation_env, "track_spec", None)
    if training_track is not None and evaluation_track is not None:
        for attribute, label in (
            ("track_id", "track identity"),
            ("version", "track version"),
            ("content_hash", "track hash"),
        ):
            training_value = getattr(training_track, attribute, None)
            evaluation_value = getattr(evaluation_track, attribute, None)
            if (
                training_value not in (None, "")
                and evaluation_value not in (None, "")
                and training_value != evaluation_value
            ):
                raise ValueError(
                    f"evaluation environment {label} must match the training environment"
                )


def _start_wandb(
    config: PPOConfig,
    training_env: Any,
    evaluation_env: Any,
) -> Any | None:
    if config.wandb_project is None:
        return None
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - optional integration
        raise ImportError("W&B logging requires `pip install roboracer-sim[wandb]`") from exc
    return wandb.init(
        project=config.wandb_project,
        name=config.wandb_run_name,
        config={
            "training": config_dict(config),
            "environments": _environment_configs(training_env, evaluation_env),
        },
    )


def _condition_observation(
    observation: jax.Array,
    normalization: ObservationNormalizationState,
    config: PPOConfig,
) -> jax.Array:
    if not config.normalize_observations:
        return observation
    return normalize_observation(
        observation,
        normalization,
        epsilon=config.observation_normalization_epsilon,
        clip=config.observation_clip,
    )


def _periodic_checkpoint_path(
    checkpoint_path: str | Path,
    completed_updates: int,
) -> Path:
    """Resolve an immutable update snapshot beside the canonical checkpoint."""

    destination = Path(checkpoint_path).expanduser()
    if destination.suffix == "":
        destination = destination / "parameters.msgpack"
    return (
        destination.parent
        / "checkpoints"
        / f"update-{completed_updates:06d}"
        / destination.name
    )


def _progress_metric_suffix(metrics: Mapping[str, float]) -> str:
    """Format optional evaluation, action, and event telemetry for the console."""

    fields: list[str] = []
    if "evaluation/return" in metrics:
        fields.append(f"eval_return={metrics['evaluation/return']:.3f}")
    if "evaluation/completed_laps" in metrics:
        fields.append(f"eval_laps={metrics['evaluation/completed_laps']:.0f}")
    if "evaluation/steps" in metrics:
        fields.append(f"eval_steps={metrics['evaluation/steps']:.0f}")
    if "evaluation/distance_m" in metrics:
        fields.append(f"eval_distance={metrics['evaluation/distance_m']:.3f}m")
    reason_code = metrics.get("evaluation/termination_reason_code")
    if reason_code is not None:
        fields.append(
            f"eval_reason={_EVALUATION_REASON_LABELS.get(int(reason_code), 'unknown')}"
        )

    action_means: list[float] = []
    action_index = 0
    while (key := f"policy/action_mean_{action_index}") in metrics:
        action_means.append(metrics[key])
        action_index += 1
    if action_means:
        values = ",".join(f"{value:.3f}" for value in action_means)
        fields.append(f"action_mean=({values})")

    event_names = ("offroad", "collision", "rollover")
    event_rates = [
        f"{name}={metrics[f'events/{name}_fraction']:.3f}"
        for name in event_names
        if f"events/{name}_fraction" in metrics
    ]
    if event_rates:
        fields.append(f"events=({','.join(event_rates)})")
    return " ".join(fields)


_EVALUATION_REASON_CODES = {
    "evaluation_limit": 0,
    "time_limit": 1,
    "collision": 2,
    "rollover": 3,
    "offroad": 4,
    "unrecoverable": 5,
    "terminated": 6,
}
_EVALUATION_REASON_LABELS = {code: reason for reason, code in _EVALUATION_REASON_CODES.items()}


def _evaluation_metrics(result: EvaluationResult) -> dict[str, float]:
    """Convert an evaluation summary into numeric logger-safe telemetry."""

    return {
        "evaluation/return": result.return_,
        "evaluation/completed_laps": float(result.completed_laps),
        "evaluation/steps": float(result.steps),
        "evaluation/distance_m": result.distance_m,
        "evaluation/final_absolute_lateral_error_m": (result.final_absolute_lateral_error_m),
        "evaluation/final_absolute_heading_error_rad": (
            result.final_absolute_heading_error_rad
        ),
        "evaluation/termination_reason_code": float(
            _EVALUATION_REASON_CODES.get(result.termination_reason, -1)
        ),
    }


def train_ppo(
    env: Any,
    config: PPOConfig | None = None,
    *,
    evaluation_env: Any | None = None,
    checkpoint_path: str | Path | None = None,
    replay_root: str | Path | None = None,
    progress_callback: Callable[[int, int, Mapping[str, float]], None] | None = None,
) -> PPOTrainingResult:
    """Train PPO against any compatible functional state environment.

    Rollouts and autoresets always use ``env``. When ``evaluation_env`` is
    supplied, periodic evaluation, final evaluation, and replay export use that
    compatible environment instead, allowing broad training resets with a
    fixed evaluation start.

    ``progress_callback`` runs on the host after each completed update. It is
    intentionally outside the jitted update so terminal logging and ETA
    reporting cannot add callbacks to the accelerator program.
    """

    config = config or PPOConfig()
    evaluation_env = env if evaluation_env is None else evaluation_env
    _validate_evaluation_environment(env, evaluation_env)
    environment_configs = _environment_configs(env, evaluation_env)
    key = jax.random.PRNGKey(config.seed)
    key, reset_key, init_key = jax.random.split(key, 3)
    reset_keys = jax.random.split(reset_key, config.num_envs)
    observation, env_state = jax.jit(jax.vmap(env.reset))(reset_keys)
    model = PPOActorCritic(
        action_size=env.action_size,
        hidden_sizes=config.hidden_sizes,
        separate_trunks=config.separate_actor_critic,
        initial_log_std=config.initial_log_std,
    )
    observation_normalization = initialize_observation_normalization(observation)
    params = model.init(
        init_key,
        _condition_observation(observation, observation_normalization, config),
    )["params"]
    learning_rate = _learning_rate_schedule(config)
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(learning_rate),
    )
    learner = train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
    )
    update = _make_update(env, model, config)
    history: list[dict[str, float]] = []
    names = (
        "loss/policy",
        "loss/value",
        "policy/entropy",
        "policy/approximate_kl",
        "policy/clip_fraction",
        "rollout/mean_reward",
        "rollout/done_fraction",
        "policy/action_saturation_fraction",
        "policy/action_absolute_mean",
        "value/explained_variance",
        "value/prediction_mean",
        "value/target_mean",
        "task/mean_credited_progress_m",
        "task/mean_absolute_lateral_error_m",
        "task/mean_absolute_heading_error_rad",
        "task/mean_track_speed_mps",
        "events/offroad_fraction",
        "events/collision_fraction",
        "events/rollover_fraction",
        "task/lap_completions",
        *(f"reward/{name}_mean" for name in REWARD_COMPONENT_NAMES),
        *(f"policy/action_mean_{index}" for index in range(env.action_size)),
    )
    metric_values = jnp.zeros((len(names),), dtype=jnp.float32)

    def deterministic(policy_state: PPOPolicyState, obs: jax.Array) -> jax.Array:
        conditioned = _condition_observation(
            obs,
            policy_state.observation_normalization,
            config,
        )
        mean, _, _ = model.apply({"params": policy_state.params}, conditioned)
        return deterministic_tanh_action(mean)

    deterministic_policy = jax.jit(deterministic)
    training_started = time.perf_counter()
    wandb_run = _start_wandb(config, env, evaluation_env)
    try:
        for update_index in range(config.total_updates):
            (
                learner,
                observation_normalization,
                observation,
                env_state,
                key,
                metric_values,
            ) = update(
                learner,
                observation_normalization,
                observation,
                env_state,
                key,
            )
            host_metrics = jax.device_get(metric_values)
            update_metrics = {
                name: float(value) for name, value in zip(names, host_metrics, strict=True)
            }
            optimizer_step = update_index * config.update_epochs * config.num_minibatches
            update_metrics["optimizer/learning_rate"] = float(
                jax.device_get(learning_rate(jnp.asarray(optimizer_step)))
            )
            completed = update_index + 1
            update_metrics["training/environment_steps"] = float(
                completed * config.num_envs * config.rollout_steps
            )
            update_metrics["time/elapsed_seconds"] = time.perf_counter() - training_started
            if config.evaluation_interval and completed % config.evaluation_interval == 0:
                periodic = evaluate_policy(
                    evaluation_env,
                    PPOPolicyState(learner.params, observation_normalization),
                    deterministic_policy,
                    seed=config.seed + 1,
                    max_steps=config.evaluation_steps,
                )
                update_metrics.update(_evaluation_metrics(periodic))
            history.append(update_metrics)
            if (
                checkpoint_path is not None
                and config.checkpoint_interval
                and completed % config.checkpoint_interval == 0
            ):
                save_checkpoint(
                    _periodic_checkpoint_path(checkpoint_path, completed),
                    learner.params,
                    metadata={
                        "algorithm": "ppo",
                        "checkpoint_kind": "periodic",
                        "completed_updates": completed,
                        "config": config_dict(config),
                        # Retain the original training-only key for checkpoint
                        # readers while recording both static roles explicitly.
                        "environment": config_dict(getattr(env, "config", {})),
                        "environments": environment_configs,
                        "metrics": update_metrics,
                        "observation_normalization": _normalization_metadata(
                            observation_normalization,
                            config,
                        ),
                    },
                )
            if wandb_run is not None:
                wandb_run.log(update_metrics, step=completed)
            if progress_callback is not None:
                progress_callback(completed, config.total_updates, update_metrics)
        metrics = dict(history[-1])

        saved = None
        if checkpoint_path is not None:
            normalization_metadata = _normalization_metadata(
                observation_normalization,
                config,
            )
            saved = save_checkpoint(
                checkpoint_path,
                learner.params,
                metadata={
                    "algorithm": "ppo",
                    "config": config_dict(config),
                    "environment": config_dict(getattr(env, "config", {})),
                    "environments": environment_configs,
                    "metrics": metrics,
                    "observation_normalization": normalization_metadata,
                },
            )

        evaluation = evaluate_policy(
            evaluation_env,
            PPOPolicyState(learner.params, observation_normalization),
            deterministic_policy,
            seed=config.seed + 1,
            max_steps=config.evaluation_steps,
            replay_root=replay_root,
            policy_name="ppo",
            policy_metadata={
                "algorithm": "ppo",
                "checkpoint": str(saved) if saved is not None else None,
                "observation_normalization": config.normalize_observations,
            },
        )
        if wandb_run is not None:
            wandb_run.log(_evaluation_metrics(evaluation), step=config.total_updates)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    return PPOTrainingResult(
        learner.params,
        metrics,
        tuple(history),
        saved,
        evaluation,
        observation_normalization,
    )


def main(argv: list[str] | None = None) -> None:
    from ..jax_cache import enable_compilation_cache

    enable_compilation_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="flat_debug")
    parser.add_argument(
        "--reset-mode",
        choices=("authored", "road_randomized"),
        default="road_randomized",
        help=(
            "training reset distribution; deterministic evaluation always uses "
            "authored spawn index 0"
        ),
    )
    parser.add_argument(
        "--reset-reference-fraction-start",
        type=float,
        default=0.0,
        help="first normalized reference phase eligible for road-randomized resets",
    )
    parser.add_argument(
        "--reset-reference-fraction-span",
        type=float,
        default=1.0,
        help="normalized reference span sampled by road-randomized resets",
    )
    parser.add_argument(
        "--reset-lateral-offset-fraction-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(-0.35, 0.35),
        help="usable-corridor lateral-offset fraction range for training resets",
    )
    parser.add_argument(
        "--reset-heading-error-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(-0.20, 0.20),
        help="road-frame heading-error range in radians for training resets",
    )
    parser.add_argument(
        "--minimum-target-speed",
        type=float,
        default=0.0,
        help=(
            "minimum physical speed mapped from policy action -1 "
            "(training defaults forward-only)"
        ),
    )
    parser.add_argument(
        "--maximum-target-speed",
        type=float,
        default=5.0,
        help=(
            "maximum physical wheel-speed target mapped from policy action +1; "
            "lowering this is useful for safe, pure-RL terrain curricula"
        ),
    )
    parser.add_argument(
        "--reward-preset",
        choices=("default", "laptime"),
        default="default",
        help=(
            "environment reward configuration; 'default' preserves the general-purpose "
            "shaping reward, while 'laptime' prioritizes valid, faster laps"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=1e-3)
    parser.add_argument("--initial-log-std", type=float, default=-0.5)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=(128, 128))
    parser.add_argument(
        "--normalize-observations",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--observation-clip", type=float, default=10.0)
    parser.add_argument(
        "--anneal-learning-rate",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--final-learning-rate-fraction", type=float, default=0.1)
    parser.add_argument(
        "--shared-actor-critic",
        action="store_true",
        help="share one feature trunk instead of using separate actor and critic trunks",
    )
    parser.add_argument("--evaluation-steps", type=int, default=128)
    parser.add_argument(
        "--evaluate-every",
        type=int,
        default=0,
        help="run a deterministic evaluation every N updates (0 disables periodic evaluation)",
    )
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-run-name")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="print progress and ETA every N completed PPO updates",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="write an immutable checkpoint snapshot every N updates (0 disables)",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/ppo"))
    parser.add_argument("--replay-root", type=Path, default=Path("artifacts/rollouts"))
    args = parser.parse_args(argv)
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")
    reward_config = (
        RewardConfig.lap_time_focused() if args.reward_preset == "laptime" else RewardConfig()
    )
    training_environment_config = EnvConfig(
        track=TrackConfig(track=args.track),
        vehicle=VehicleConfig(
            minimum_target_speed=args.minimum_target_speed,
            maximum_target_speed=args.maximum_target_speed,
        ),
        reset=ResetConfig(
            mode=args.reset_mode,
            reference_fraction_start=args.reset_reference_fraction_start,
            reference_fraction_span=args.reset_reference_fraction_span,
            lateral_offset_fraction_range=tuple(args.reset_lateral_offset_fraction_range),
            heading_error_range=tuple(args.reset_heading_error_range),
        ),
        reward=reward_config,
    )
    evaluation_environment_config = replace(
        training_environment_config,
        vehicle=replace(
            training_environment_config.vehicle,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        reset=ResetConfig(mode="authored", authored_spawn_index=0),
    )
    env = make(training_environment_config)
    evaluation_env = make(evaluation_environment_config)
    training = PPOConfig(
        seed=args.seed,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        value_coefficient=args.value_coefficient,
        max_grad_norm=args.max_grad_norm,
        entropy_coefficient=args.entropy_coefficient,
        initial_log_std=args.initial_log_std,
        hidden_sizes=tuple(args.hidden_sizes),
        normalize_observations=args.normalize_observations,
        observation_clip=args.observation_clip,
        anneal_learning_rate=args.anneal_learning_rate,
        final_learning_rate_fraction=args.final_learning_rate_fraction,
        separate_actor_critic=not args.shared_actor_critic,
        evaluation_steps=args.evaluation_steps,
        evaluation_interval=args.evaluate_every,
        checkpoint_interval=args.checkpoint_every,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )
    progress_started = time.perf_counter()
    previous_update = progress_started
    steady_durations: list[float] = []

    def report_progress(
        completed: int,
        total: int,
        metrics: Mapping[str, float],
    ) -> None:
        nonlocal previous_update
        now = time.perf_counter()
        update_duration = now - previous_update
        previous_update = now
        # Update one includes XLA compilation. Excluding it makes the ETA useful
        # once one steady-state update has completed.
        if completed > 1:
            steady_durations.append(update_duration)
        should_report = (
            completed == 1 or completed == total or completed % args.progress_every == 0
        )
        if not should_report:
            return
        elapsed = now - progress_started
        if steady_durations:
            window = steady_durations[-min(10, len(steady_durations)) :]
            seconds_left = sum(window) / len(window) * (total - completed)
            eta = f"{seconds_left:.0f}s"
        else:
            eta = "calibrating after compile"
        optional_metrics = _progress_metric_suffix(metrics)
        optional_suffix = f" {optional_metrics}" if optional_metrics else ""
        print(
            f"PPO progress {completed}/{total} "
            f"({100.0 * completed / total:.1f}%) elapsed={elapsed:.0f}s eta={eta} "
            f"mean_reward={metrics['rollout/mean_reward']:.5f} "
            f"done_fraction={metrics['rollout/done_fraction']:.5f} "
            f"track_speed={metrics['task/mean_track_speed_mps']:.3f} "
            f"laps={metrics['task/lap_completions']:.0f} "
            f"action_saturation={metrics['policy/action_saturation_fraction']:.3f} "
            f"explained_variance={metrics['value/explained_variance']:.3f}"
            f"{optional_suffix}",
            flush=True,
        )

    result = train_ppo(
        env,
        training,
        evaluation_env=evaluation_env,
        checkpoint_path=args.checkpoint,
        replay_root=args.replay_root,
        progress_callback=report_progress,
    )
    print(
        f"PPO complete: return={result.evaluation.return_:.3f}, "
        f"laps={result.evaluation.completed_laps}, "
        f"steps={result.evaluation.steps}, "
        f"distance={result.evaluation.distance_m:.3f}m, "
        f"reason={result.evaluation.termination_reason}, "
        f"checkpoint={result.checkpoint_path}, replay={result.evaluation.rollout_path}"
    )


if __name__ == "__main__":  # pragma: no cover - exercised as a command
    main()


__all__ = [
    "ObservationNormalizationState",
    "PPOBatch",
    "PPOConfig",
    "PPOPolicyState",
    "PPOTrainingResult",
    "PPOTransition",
    "RestoredPPOCheckpoint",
    "compute_gae",
    "initialize_observation_normalization",
    "load_ppo_checkpoint",
    "main",
    "normalize_observation",
    "train_ppo",
    "update_observation_normalization",
]
