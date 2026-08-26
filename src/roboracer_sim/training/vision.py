"""MuJoCo-Warp RGB/RGB-D rollout, encoder, and inference smoke utilities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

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
    env = make(config)
    observation, state = env.reset(seed)
    image = prepare_vision_input(observation, depth_max=config.observation.depth_max)
    proprioception = jnp.asarray(observation.proprioception, dtype=jnp.float32)
    encoder = VisionEncoder()
    encoder_params = encoder.init(jax.random.PRNGKey(seed), image, proprioception)
    features = jax.jit(encoder.apply)(encoder_params, image, proprioception)
    policy = VisionPolicy()
    policy_params = policy.init(jax.random.PRNGKey(seed + 1), image, proprioception)
    action = jax.jit(policy.apply)(policy_params, image, proprioception)
    initial_positions = np.asarray(state.previous_position).copy()
    for _ in range(steps):
        observation, state, _, _, _ = env.step(seed, state, np.asarray(action))
        image = prepare_vision_input(observation, depth_max=config.observation.depth_max)
        proprioception = jnp.asarray(observation.proprioception, dtype=jnp.float32)
        action = jax.jit(policy.apply)(policy_params, image, proprioception)
    final_positions = np.asarray(state.previous_position)
    displacement = np.linalg.norm(final_positions - initial_positions, axis=-1)
    shape = {}
    dtype = {}
    for name in ("rgb", "depth", "proprioception"):
        value = getattr(observation, name)
        if value is not None:
            array = np.asarray(value)
            shape[name] = tuple(array.shape)
            dtype[name] = str(array.dtype)
    depth = getattr(observation, "depth", None)
    finite_depth = depth is None or bool(np.isfinite(np.asarray(depth)).all())
    # Distinct reset noise/actions should not alias world storage.  A single-world
    # smoke trivially satisfies isolation; multiworld checks compare trajectories.
    independent = config.warp_batch_size == 1 or bool(np.ptp(displacement) > 1e-8)
    return VisionSmokeResult(
        shape,
        dtype,
        tuple(features.shape),
        tuple(action.shape),
        finite_depth,
        independent,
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
