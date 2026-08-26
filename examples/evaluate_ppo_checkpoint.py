"""Evaluate an immutable PPO checkpoint and optionally export a browser replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from roboracer_sim import (
    ActionConfig,
    EnvConfig,
    EpisodeConfig,
    ObservationConfig,
    ReplayConfig,
    ResetConfig,
    RewardConfig,
    TrackConfig,
    VehicleConfig,
    make,
)
from roboracer_sim.training import evaluate_policy, load_ppo_checkpoint
from roboracer_sim.training.distributions import deterministic_tanh_action
from roboracer_sim.training.networks import PPOActorCritic
from roboracer_sim.training.ppo import normalize_observation


def _checkpoint_file(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded / "parameters.msgpack" if expanded.is_dir() else expanded


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"checkpoint metadata field {name!r} must be an object")
    return value


def _environment_config(raw: dict[str, Any]) -> EnvConfig:
    observation = dict(_mapping(raw.get("observation", {}), "observation"))
    if "lookahead_distances" in observation:
        observation["lookahead_distances"] = tuple(observation["lookahead_distances"])
    track = dict(_mapping(raw.get("track", {}), "track"))
    if "search_paths" in track:
        track["search_paths"] = tuple(track["search_paths"])
    replay = dict(_mapping(raw.get("replay", {}), "replay"))
    if "root" in replay:
        replay["root"] = Path(replay["root"])
    return EnvConfig(
        backend=raw.get("backend", "auto"),
        vehicle=VehicleConfig(**_mapping(raw.get("vehicle", {}), "vehicle")),
        track=TrackConfig(**track),
        reset=ResetConfig(**_mapping(raw.get("reset", {}), "reset")),
        observation=ObservationConfig(**observation),
        action=ActionConfig(**_mapping(raw.get("action", {}), "action")),
        reward=RewardConfig(**_mapping(raw.get("reward", {}), "reward")),
        episode=EpisodeConfig(**_mapping(raw.get("episode", {}), "episode")),
        replay=ReplayConfig(**replay),
        warp_batch_size=int(raw.get("warp_batch_size", 1)),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--policy-name")
    args = parser.parse_args(argv)

    checkpoint = _checkpoint_file(args.checkpoint)
    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".json")
    metadata = _mapping(json.loads(metadata_path.read_text(encoding="utf-8")), "root")
    if metadata.get("algorithm") != "ppo":
        raise ValueError(f"checkpoint {checkpoint} is not a PPO checkpoint")

    training = _mapping(metadata.get("config", {}), "config")
    environments = _mapping(metadata.get("environments", {}), "environments")
    environment_raw = _mapping(
        environments.get("evaluation", metadata.get("environment", {})),
        "environments.evaluation",
    )
    environment = make(_environment_config(environment_raw))

    hidden_sizes = tuple(int(width) for width in training.get("hidden_sizes", (128, 128)))
    model = PPOActorCritic(
        action_size=environment.action_size,
        hidden_sizes=hidden_sizes,
        separate_trunks=bool(training.get("separate_actor_critic", True)),
        initial_log_std=float(training.get("initial_log_std", -0.5)),
    )
    target_params = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((environment.observation_size,), dtype=jnp.float32),
    )["params"]
    restored = load_ppo_checkpoint(checkpoint, target_params)

    def deterministic_policy(params: Any, observation: jax.Array) -> jax.Array:
        conditioned = observation
        if restored.normalize_observations:
            conditioned = normalize_observation(
                observation,
                restored.observation_normalization,
                epsilon=restored.observation_normalization_epsilon,
                clip=restored.observation_clip,
            )
        mean, _, _ = model.apply({"params": params}, conditioned)
        return deterministic_tanh_action(mean)

    completed_updates = metadata.get("completed_updates")
    seed = args.seed if args.seed is not None else int(training.get("seed", 0)) + 1
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else int(training.get("evaluation_steps", environment.config.max_steps))
    )
    policy_name = args.policy_name or (
        f"ppo-update-{int(completed_updates):06d}"
        if completed_updates is not None
        else "ppo-checkpoint"
    )
    result = evaluate_policy(
        environment,
        restored.params,
        jax.jit(deterministic_policy),
        seed=seed,
        max_steps=max_steps,
        replay_root=args.replay_root,
        policy_name=policy_name,
        policy_metadata={
            "algorithm": "ppo",
            "checkpoint": str(checkpoint.resolve()),
            "completed_updates": completed_updates,
            "observation_normalization": restored.normalize_observations,
        },
    )
    print(
        json.dumps(
            {
                "return": result.return_,
                "steps": result.steps,
                "completed_laps": result.completed_laps,
                "distance_m": result.distance_m,
                "termination_reason": result.termination_reason,
                "rollout_path": (
                    str(result.rollout_path.resolve())
                    if result.rollout_path is not None
                    else None
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
