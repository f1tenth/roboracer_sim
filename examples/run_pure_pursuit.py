"""Run a pure-pursuit baseline on a built-in or external track and export a replay.

This deterministic controller follows the selected track's authored reference
line, including the V2-specific line-choice offsets. It is a control baseline
only: the rollout is not consumed by PPO, behavior cloning, or a demonstration
pipeline.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from roboracer_sim import (
    ActionConfig,
    EnvConfig,
    EpisodeConfig,
    ObservationConfig,
    ResetConfig,
    RewardConfig,
    TrackConfig,
    VehicleConfig,
    make,
)
from roboracer_sim.tracks import ReferenceLine, TrackSpec, load_track, project_to_reference
from roboracer_sim.training import evaluate_policy


@dataclass(frozen=True, slots=True)
class PurePursuitConfig:
    """Geometry and conservative pace parameters for the baseline."""

    wheelbase: float = 0.3302  # VehicleConfig default (1/10 car)
    steering_limit: float = 0.38
    base_lookahead: float = 0.60
    speed_lookahead_gain: float = 0.25
    maximum_lookahead: float = 1.25
    minimum_speed: float = 0.8
    maximum_speed: float = 8.0
    obstacle_speed: float = 2.2
    authored_speed_scale: float = 0.75
    maximum_lateral_acceleration: float = 1.6
    traction_recovery_speed: float = 3.0
    traction_recovery_threshold: float = 0.08
    traction_recovery_steering_scale: float = 0.25

    def __post_init__(self) -> None:
        positive = (
            "wheelbase",
            "steering_limit",
            "base_lookahead",
            "maximum_lookahead",
            "minimum_speed",
            "maximum_speed",
            "obstacle_speed",
            "authored_speed_scale",
            "maximum_lateral_acceleration",
            "traction_recovery_speed",
        )
        if any(getattr(self, name) <= 0.0 for name in positive):
            raise ValueError("pure-pursuit geometry and pace values must be positive")
        if self.speed_lookahead_gain < 0.0:
            raise ValueError("speed_lookahead_gain must be non-negative")
        if self.base_lookahead > self.maximum_lookahead:
            raise ValueError("base_lookahead must not exceed maximum_lookahead")
        if self.minimum_speed > self.maximum_speed:
            raise ValueError("minimum_speed must not exceed maximum_speed")
        if self.obstacle_speed > self.maximum_speed:
            raise ValueError("obstacle_speed must not exceed maximum_speed")
        if self.traction_recovery_threshold < 0.0:
            raise ValueError("traction_recovery_threshold must be non-negative")
        if not 0.0 <= self.traction_recovery_steering_scale <= 1.0:
            raise ValueError("traction_recovery_steering_scale must be in [0, 1]")


def _compact_s_curve(
    phase: np.ndarray,
    start: float,
    end: float,
    scale: float,
) -> np.ndarray:
    """One compact S-cycle with zero value, slope, and curvature at its joins."""

    unit = (np.mod(phase, 1.0) - start) / (end - start)
    active = (unit >= 0.0) & (unit <= 1.0)
    clipped = np.clip(unit, 0.0, 1.0)
    value = scale * np.sin(2.0 * np.pi * clipped) * np.sin(np.pi * clipped) ** 2
    return np.where(active, value, 0.0)


def _smooth_plateau(
    phase: np.ndarray,
    start: float,
    plateau_start: float,
    plateau_end: float,
    end: float,
    height: float,
) -> np.ndarray:
    """C2-continuous window used to choose the smoother side of the climb."""

    phase = np.mod(np.asarray(phase, dtype=np.float64), 1.0)

    def smootherstep(value: np.ndarray) -> np.ndarray:
        value = np.clip(value, 0.0, 1.0)
        return value**3 * (value * (value * 6.0 - 15.0) + 10.0)

    ramp_in = smootherstep((phase - start) / (plateau_start - start))
    ramp_out = smootherstep((end - phase) / (end - plateau_end))
    return height * np.minimum(ramp_in, ramp_out)


def saved_path_reference(track: TrackSpec, path: str) -> ReferenceLine:
    """A path saved in the viewer's path editor, as the controller's route.

    ``path`` is a saved name for this track (see ``roboracer_sim.replay.paths``)
    or a CSV of closed-loop ``x,y[,z]`` waypoints. The waypoints are joined by
    straight segments, as drawn in the editor, and densified to 0.15 m. Heights
    come from the terrain; widths and target speeds from the nearest point of
    the track's own reference line, which still defines laps and rewards.
    """

    from roboracer_sim.replay.paths import default_path_root, load_path

    candidate = Path(path).expanduser()
    if candidate.suffix.lower() == ".csv" and candidate.is_file():
        waypoints = np.loadtxt(candidate, delimiter=",", comments="#", ndmin=2)[:, :2]
    else:
        waypoints = np.asarray(load_path(default_path_root(), track.track_id, path))[:, :2]
    closed = np.vstack((waypoints, waypoints[:1]))
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    samples = np.arange(0.0, distance[-1], 0.15)
    xy = np.column_stack([np.interp(samples, distance, closed[:, k]) for k in range(2)])
    reference = track.reference_line
    nearest = np.argmin(
        np.linalg.norm(xy[:, None, :] - np.asarray(reference.points)[None, :, :2], axis=2),
        axis=1,
    )
    points = np.column_stack((xy, track.sample_height(xy))).astype(np.float32)
    return ReferenceLine(
        points=points,
        widths=np.asarray(reference.widths)[nearest],
        target_speeds=np.asarray(reference.target_speeds)[nearest],
    )


def planned_reference(
    track: TrackSpec, path: str | None = None
) -> tuple[ReferenceLine, np.ndarray, np.ndarray]:
    """Return the controller path, including V2's authored obstacle offsets."""

    if path is not None:
        reference = saved_path_reference(track, path)
        phase = np.asarray(reference.cumulative_s, dtype=np.float64) / reference.total_length
        return reference, phase, np.zeros_like(phase)

    if track.track_id != "rock_garden_v2":
        reference = track.reference_line
        phase = np.asarray(reference.cumulative_s, dtype=np.float64) / reference.total_length
        return reference, phase, np.zeros_like(phase)
    reference = track.reference_line
    phase = np.asarray(reference.cumulative_s, dtype=np.float64) / reference.total_length
    offset = (
        _compact_s_curve(phase, 0.075, 0.225, 0.55)
        + _compact_s_curve(phase, 0.80, 0.95, 0.55)
        + _smooth_plateau(phase, 0.40, 0.47, 0.60, 0.67, 0.52)
    )
    xy = np.asarray(reference.points[:, :2], dtype=np.float64) + offset[:, None] * np.asarray(
        reference.lateral_axes[:, :2],
        dtype=np.float64,
    )
    points = np.column_stack((xy, track.sample_height(xy))).astype(np.float32)
    planned = ReferenceLine(
        points=points,
        widths=reference.widths,
        target_speeds=reference.target_speeds,
    )
    return planned, phase, offset


def _quaternion_to_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    quaternion /= max(float(np.linalg.norm(quaternion)), 1.0e-12)
    w, x, y, z = quaternion
    return np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ),
        dtype=np.float64,
    )


def _interpolate_reference(
    reference: ReferenceLine,
    progress: float,
) -> tuple[np.ndarray, float, int, float]:
    progress = float(progress % reference.total_length)
    index = int(np.searchsorted(reference.cumulative_s, progress, side="right") - 1)
    index %= reference.points.shape[0]
    next_index = (index + 1) % reference.points.shape[0]
    fraction = (progress - float(reference.cumulative_s[index])) / max(
        float(reference.segment_lengths[index]),
        1.0e-8,
    )
    point = reference.points[index] + fraction * (
        reference.points[next_index] - reference.points[index]
    )
    target_speed = float(
        reference.target_speeds[index]
        + fraction * (reference.target_speeds[next_index] - reference.target_speeds[index])
    )
    return np.asarray(point, dtype=np.float64), target_speed, index, float(fraction)


def pure_pursuit_action(
    target_body: Any,
    authored_speed: float,
    config: PurePursuitConfig,
    *,
    obstacle_sector: bool = False,
) -> jax.Array:
    """Return physical ``(steering radians, target speed m/s)`` controls."""

    target = jnp.asarray(target_body, dtype=jnp.float32)
    distance_squared = jnp.maximum(target[0] ** 2 + target[1] ** 2, 1.0e-6)
    curvature = 2.0 * target[1] / distance_squared
    steering = jnp.clip(
        jnp.arctan(config.wheelbase * curvature),
        -config.steering_limit,
        config.steering_limit,
    )
    lateral_acceleration_speed = jnp.sqrt(
        config.maximum_lateral_acceleration / jnp.maximum(jnp.abs(curvature), 0.05)
    )
    target_speed = jnp.minimum(
        config.authored_speed_scale * jnp.asarray(authored_speed, dtype=jnp.float32),
        lateral_acceleration_speed,
    )
    target_speed = jnp.clip(target_speed, config.minimum_speed, config.maximum_speed)
    target_speed = jnp.where(
        obstacle_sector,
        jnp.minimum(target_speed, config.obstacle_speed),
        target_speed,
    )
    return jnp.asarray((steering, target_speed), dtype=jnp.float32)


def _planned_phase(
    phase: np.ndarray,
    index: int,
    fraction: float,
) -> float:
    next_index = (index + 1) % phase.shape[0]
    start = float(phase[index])
    end = float(phase[next_index])
    if next_index == 0:
        end = 1.0
    return float((start + fraction * (end - start)) % 1.0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="rock_garden_v2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--duration-seconds", type=float, default=120.0)
    parser.add_argument(
        "--path",
        help="follow a raceline/centre line saved in the viewer (its name, or a CSV file)",
    )
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=Path("artifacts/tailnet_web_report_rollouts"),
    )
    parser.add_argument("--minimum-speed", type=float, default=0.8)
    parser.add_argument("--maximum-speed", type=float, default=8.0)
    parser.add_argument("--obstacle-speed", type=float, default=2.2)
    parser.add_argument("--authored-speed-scale", type=float, default=0.75)
    parser.add_argument("--maximum-lateral-acceleration", type=float, default=1.6)
    parser.add_argument("--traction-recovery-speed", type=float, default=3.0)
    parser.add_argument("--traction-recovery-threshold", type=float, default=0.08)
    parser.add_argument("--traction-recovery-steering-scale", type=float, default=0.25)
    parser.add_argument("--base-lookahead", type=float, default=0.60)
    parser.add_argument("--speed-lookahead-gain", type=float, default=0.25)
    parser.add_argument("--maximum-lookahead", type=float, default=1.25)
    args = parser.parse_args(argv)

    controller = PurePursuitConfig(
        base_lookahead=args.base_lookahead,
        speed_lookahead_gain=args.speed_lookahead_gain,
        maximum_lookahead=args.maximum_lookahead,
        minimum_speed=args.minimum_speed,
        maximum_speed=args.maximum_speed,
        obstacle_speed=args.obstacle_speed,
        authored_speed_scale=args.authored_speed_scale,
        maximum_lateral_acceleration=args.maximum_lateral_acceleration,
        traction_recovery_speed=args.traction_recovery_speed,
        traction_recovery_threshold=args.traction_recovery_threshold,
        traction_recovery_steering_scale=args.traction_recovery_steering_scale,
    )
    vehicle = VehicleConfig(
        minimum_target_speed=0.0,
        maximum_target_speed=args.maximum_speed,
        spawn_xy_noise=0.0,
        spawn_yaw_noise=0.0,
    )
    # A path saved with edited checkpoints also moves the lap checkpoints.
    track: Any = args.track
    if args.path is not None and not args.path.lower().endswith(".csv"):
        from roboracer_sim.replay.paths import default_path_root, load_checkpoints
        from roboracer_sim.tracks.loader import with_checkpoints

        spec = load_track(args.track)
        fractions = load_checkpoints(default_path_root(), spec.track_id, args.path)
        if fractions:
            track = with_checkpoints(spec, fractions)
            print(f"using {len(fractions)} checkpoints saved with {args.path}")
    environment = make(
        EnvConfig(
            backend="mjx",
            vehicle=vehicle,
            track=TrackConfig(track=track),
            reset=ResetConfig(mode="authored", authored_spawn_index=0),
            observation=ObservationConfig(mode="state"),
            action=ActionConfig(mode="physical"),
            reward=RewardConfig.traversability_focused(),
            episode=EpisodeConfig(duration_seconds=args.duration_seconds),
        )
    )
    route, route_phase, route_offset = planned_reference(environment.track_spec, args.path)

    def policy(_: Any, _observation: jax.Array, state: Any) -> jax.Array:
        qpos = np.asarray(jax.device_get(state.data.qpos), dtype=np.float64)
        qvel = np.asarray(jax.device_get(state.data.qvel), dtype=np.float64)
        rotation = _quaternion_to_matrix_wxyz(qpos[3:7])
        body_speed = float((rotation.T @ qvel[:3])[0])
        projection = project_to_reference(
            route,
            qpos[:3],
            previous_segment=int(np.asarray(jax.device_get(state.reference_index))),
            window=environment.config.track.projection_window,
            heading=rotation[:, 0],
        )
        lookahead = float(
            np.clip(
                controller.base_lookahead
                + controller.speed_lookahead_gain * max(body_speed, 0.0),
                controller.base_lookahead,
                controller.maximum_lookahead,
            )
        )
        target, authored_speed, index, fraction = _interpolate_reference(
            route,
            projection.progress_s + lookahead,
        )
        target_body = (target - qpos[:3]) @ rotation
        phase = _planned_phase(route_phase, index, fraction)
        obstacle_sector = environment.track_spec.track_id == "rock_garden_v2" and (
            (0.075 <= phase <= 0.225) or (0.80 <= phase <= 0.95)
        )
        action = pure_pursuit_action(
            target_body,
            authored_speed,
            controller,
            obstacle_sector=obstacle_sector,
        )
        loose_climb = 0.34 <= phase <= 0.52
        recovering_traction = (
            loose_climb
            and int(np.asarray(jax.device_get(state.step))) > 25
            and abs(body_speed) < controller.traction_recovery_threshold
        )
        if recovering_traction:
            action = action.at[0].multiply(controller.traction_recovery_steering_scale)
            action = action.at[1].set(controller.traction_recovery_speed)
        return action

    result = evaluate_policy(
        environment,
        None,
        policy,
        seed=args.seed,
        max_steps=args.max_steps,
        replay_root=args.replay_root,
        policy_name=f"pure-pursuit-{environment.track_spec.track_id}",
        policy_metadata={
            "algorithm": "pure_pursuit",
            "controller": asdict(controller),
            "planned_path": {
                "formula": (
                    f"saved_path:{args.path}"
                    if args.path
                    else "rock_garden_v2_connected_compact_s_with_smooth_climb_line"
                    if environment.track_spec.track_id == "rock_garden_v2"
                    else "track_reference_line"
                ),
                "length_m": route.total_length,
                "maximum_absolute_lateral_offset_m": float(np.max(np.abs(route_offset))),
                # The followed path, for the replay viewer (at most ~600 points).
                "points": np.round(
                    np.asarray(route.points)[:: max(1, len(route.points) // 600)], 4
                ).tolist(),
            },
            "training_data": False,
        },
        policy_uses_state=True,
    )
    print(
        json.dumps(
            {
                "completed_laps": result.completed_laps,
                "distance_m": result.distance_m,
                "final_absolute_heading_error_rad": result.final_absolute_heading_error_rad,
                "final_absolute_lateral_error_m": result.final_absolute_lateral_error_m,
                "return": result.return_,
                "rollout_path": (
                    str(result.rollout_path.resolve())
                    if result.rollout_path is not None
                    else None
                ),
                "steps": result.steps,
                "termination_reason": result.termination_reason,
                "track": {
                    "hash": environment.track_spec.content_hash,
                    "id": environment.track_spec.track_id,
                    "version": environment.track_spec.version,
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
