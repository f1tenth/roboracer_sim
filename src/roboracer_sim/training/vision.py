"""MuJoCo-Warp RGB/RGB-D rollout, encoder, and inference smoke utilities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp

from ..config import EnvConfig, ObservationConfig, TrackConfig
from ..factory import make
from .networks import VisionEncoder, VisionPolicy


@dataclass(frozen=True, slots=True)
class VisionSmokeResult:
    observation_shapes: dict[str, tuple[int, ...]]
    observation_dtypes: dict[str, str]
    feature_shape: tuple[int, ...]
    action_shape: tuple[int, ...]
    finite_depth: bool
    worlds_changed_independently: bool


def prepare_vision_input(observation: Any, *, depth_max: float) -> jax.Array:
    """Convert a Warp observation to normalized NHWC encoder channels."""

    channels: list[jax.Array] = []
    if observation.rgb is not None:
        channels.append(jnp.asarray(observation.rgb, dtype=jnp.float32) / 255.0)
    if observation.depth is not None:
        channels.append(
            jnp.clip(jnp.asarray(observation.depth, dtype=jnp.float32) / depth_max, 0.0, 1.0)
        )
    if not channels:
        raise ValueError("vision observation contains neither RGB nor depth")
    return channels[0] if len(channels) == 1 else jnp.concatenate(channels, axis=-1)


def run_vision_smoke(
    config: EnvConfig,
    *,
    steps: int = 2,
    seed: int = 0,
) -> VisionSmokeResult:
    """Render, encode, and infer actions through a native Warp batch."""

    if config.resolved_backend != "warp" or config.observation.mode == "state":
        raise ValueError("run_vision_smoke requires a Warp image EnvConfig")
    if steps < 1:
        raise ValueError("steps must be positive")
    # The smoke example exercises the same device-resident public boundary as
    # vision PPO even when a caller starts from the backward-compatible NumPy
    # default.  Only the two final boolean reductions are materialized below.
    config = replace(
        config,
        observation=replace(config.observation, array_backend="jax"),
    )
    env = make(config)
    reset_key = jax.random.PRNGKey(seed)
    observation, state = env.reset(reset_key)
    image = prepare_vision_input(observation, depth_max=config.observation.depth_max)
    proprioception = jnp.asarray(observation.proprioception, dtype=jnp.float32)
    encoder = VisionEncoder()
    encoder_params = encoder.init(jax.random.PRNGKey(seed), image, proprioception)
    features = jax.jit(encoder.apply)(encoder_params, image, proprioception)
    policy = VisionPolicy()
    policy_params = policy.init(jax.random.PRNGKey(seed + 1), image, proprioception)
    apply_policy = jax.jit(policy.apply)
    action = apply_policy(policy_params, image, proprioception)
    initial_positions = jnp.asarray(state.previous_position)
    for step_index in range(steps):
        step_key = jax.random.fold_in(reset_key, step_index + 1)
        observation, state, _, _, _ = env.step(step_key, state, action)
        image = prepare_vision_input(observation, depth_max=config.observation.depth_max)
        proprioception = jnp.asarray(observation.proprioception, dtype=jnp.float32)
        action = apply_policy(policy_params, image, proprioception)
    final_positions = jnp.asarray(state.previous_position)
    displacement = jnp.linalg.norm(final_positions - initial_positions, axis=-1)
    shape = {}
    dtype = {}
    for name in ("rgb", "depth", "proprioception"):
        value = getattr(observation, name)
        if value is not None:
            shape[name] = tuple(value.shape)
            dtype[name] = str(value.dtype)
    depth = getattr(observation, "depth", None)
    finite_depth = jnp.asarray(True) if depth is None else jnp.isfinite(depth).all()
    # Distinct reset noise/actions should not alias world storage.  A single-world
    # smoke trivially satisfies isolation; multiworld checks compare trajectories.
    independent = (
        jnp.asarray(True) if config.warp_batch_size == 1 else jnp.ptp(displacement) > 1e-8
    )
    finite_depth_host, independent_host = jax.device_get((finite_depth, independent))
    return VisionSmokeResult(
        shape,
        dtype,
        tuple(features.shape),
        tuple(action.shape),
        bool(finite_depth_host),
        bool(independent_host),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="flat_debug")
    parser.add_argument("--mode", choices=("rgb", "depth", "rgbd"), default="rgbd")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    config = EnvConfig(
        backend="warp",
        track=TrackConfig(track=args.track),
        observation=ObservationConfig(
            mode=args.mode,
            width=args.resolution,
            height=args.resolution,
            array_backend="jax",
        ),
        warp_batch_size=args.batch_size,
    )
    result = run_vision_smoke(config, steps=args.steps, seed=args.seed)
    print(
        f"Warp vision smoke complete: observations={result.observation_shapes}, "
        f"features={result.feature_shape}, actions={result.action_shape}"
    )


if __name__ == "__main__":  # pragma: no cover - exercised as a command
    main()


__all__ = ["VisionSmokeResult", "main", "prepare_vision_input", "run_vision_smoke"]
