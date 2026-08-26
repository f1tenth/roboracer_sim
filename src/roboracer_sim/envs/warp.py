"""Native MuJoCo-Warp multiworld vision environment."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np

from ..config import REFERENCE_LAP_TIME_RATIO_CAP, EnvConfig
from ..env_types import RewardTerms, StepInfo, VisionObservation, WarpBatchState
from ..model import (
    action_to_physical,
    load_mujoco_model,
    physical_action_to_normalized,
    resolve_model_ids,
)
from ..tracks import (
    LapProgress,
    ReferenceLine,
    TrackSpec,
    advance_lap_progress,
    load_track,
)
from .mjx import (
    TERMINATION_COLLISION,
    TERMINATION_NONE,
    TERMINATION_OFFROAD,
    TERMINATION_ROLLOVER,
    TERMINATION_UNRECOVERABLE,
    TRUNCATION_NONE,
    TRUNCATION_TIME_LIMIT,
)


def _warp_modules() -> tuple[Any, Any]:
    try:
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as exc:  # pragma: no cover - depends on CUDA extra
        raise ImportError(
            "Warp vision requires `pip install roboracer-sim[cuda]` on Linux/NVIDIA"
        ) from exc
    return mjw, wp


def _rotation_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = np.moveaxis(q, -1, 0)
    result = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    result[..., 0, 0] = 1 - 2 * (y * y + z * z)
    result[..., 0, 1] = 2 * (x * y - z * w)
    result[..., 0, 2] = 2 * (x * z + y * w)
    result[..., 1, 0] = 2 * (x * y + z * w)
    result[..., 1, 1] = 1 - 2 * (x * x + z * z)
    result[..., 1, 2] = 2 * (y * z - x * w)
    result[..., 2, 0] = 2 * (x * z - y * w)
    result[..., 2, 1] = 2 * (y * z + x * w)
    result[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return result


def _seed_from_key(key: Any) -> int:
    if isinstance(key, (int, np.integer)):
        return int(key)
    try:
        import jax

        values = np.asarray(jax.random.key_data(key), dtype=np.uint32).reshape(-1)
    except (ImportError, TypeError, ValueError):
        values = np.asarray(key, dtype=np.uint32).reshape(-1)
    seed = np.uint64(0)
    for value in values:
        seed = (seed * np.uint64(0x9E3779B1) + np.uint64(value)) & np.uint64(0xFFFFFFFF)
    return int(seed)


def _sanitize_kinematics(
    qpos: np.ndarray,
    qvel: np.ndarray,
    previous_position: np.ndarray,
    qpos0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace invalid world kinematics with a finite terminal fallback.

    MuJoCo-Warp owns mutable device data, so a divergent lane must be repaired
    before host-side projection and rendering can safely inspect the whole native
    batch.  The returned mask records the original invalid lanes; repairing their
    device values does not erase the ``UNRECOVERABLE`` termination cause.
    """

    positions = np.asarray(qpos)
    velocities = np.asarray(qvel)
    previous = np.asarray(previous_position)
    baseline = np.asarray(qpos0, dtype=positions.dtype)
    if positions.ndim != 2 or velocities.ndim != 2:
        raise ValueError("Warp qpos and qvel must have leading world dimensions")
    if positions.shape[0] != velocities.shape[0]:
        raise ValueError("Warp qpos and qvel world counts must match")
    if previous.shape != (positions.shape[0], 3):
        raise ValueError("previous_position must have shape (nworld, 3)")
    if baseline.shape != (positions.shape[1],):
        raise ValueError("qpos0 must match one qpos row")

    unrecoverable = ~(np.isfinite(positions).all(axis=1) & np.isfinite(velocities).all(axis=1))
    if not np.any(unrecoverable):
        return positions, velocities, unrecoverable

    safe_positions = positions.copy()
    safe_velocities = velocities.copy()
    safe_positions[unrecoverable] = baseline
    fallback_xyz = np.broadcast_to(baseline[:3], previous.shape).copy()
    previous_is_finite = np.isfinite(previous).all(axis=1)
    fallback_xyz[previous_is_finite] = previous[previous_is_finite]
    safe_positions[unrecoverable, :3] = fallback_xyz[unrecoverable]
    safe_velocities[unrecoverable] = 0.0
    return safe_positions, safe_velocities, unrecoverable


def _safe_projection_heading(heading: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Return a finite heading with a non-zero horizontal component."""

    candidate = np.asarray(heading, dtype=np.float32)
    backup = np.asarray(fallback, dtype=np.float32)
    candidate_norm = float(np.linalg.norm(candidate[:2]))
    if np.isfinite(candidate).all() and np.isfinite(candidate_norm) and candidate_norm > 1e-8:
        return candidate
    backup_norm = float(np.linalg.norm(backup[:2]))
    if np.isfinite(backup).all() and np.isfinite(backup_norm) and backup_norm > 1e-8:
        return backup
    return np.asarray((1.0, 0.0, 0.0), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class _WarpProjection:
    """NumPy counterpart of :class:`racing.Projection` for native Warp worlds."""

    index: int
    fraction: float
    progress: float
    point: np.ndarray
    tangent: np.ndarray
    lateral_axis: np.ndarray
    up_axis: np.ndarray
    lateral_error: float
    vertical_error: float
    heading_error: float
    pitch_error: float
    half_width: float
    target_speed: float
    distance: float
    continuity_valid: bool
    valid: bool


def _project_reference_numpy(
    reference: ReferenceLine,
    position: np.ndarray,
    forward: np.ndarray,
    *,
    previous_index: int | None,
    window: int,
    previous_progress: float | None = None,
    previous_position: np.ndarray | None = None,
    vehicle_up: np.ndarray | None = None,
    reach_scale: float = 2.0,
    continuity_slack: float = 0.05,
    target_speed_minimum: float = 0.0,
    target_speed_limit: float | None = None,
) -> _WarpProjection:
    """Continuity-constrained 3-D road projection matching the MJX task kernel."""

    query = np.asarray(position, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64)
    count = reference.points.shape[0]
    if previous_index is None:
        indices = np.arange(count, dtype=np.int64)
    else:
        offsets = np.arange(-window, window + 1, dtype=np.int64)
        indices = (int(previous_index) + offsets) % count
    next_indices = (indices + 1) % count
    starts = np.asarray(reference.points[indices], dtype=np.float64)
    segments = np.asarray(reference.points[next_indices], dtype=np.float64) - starts
    denominator = np.maximum(np.einsum("ij,ij->i", segments, segments), 1e-9)
    fractions = np.clip(
        np.einsum("ij,ij->i", query - starts, segments) / denominator,
        0.0,
        1.0,
    )
    candidates = starts + fractions[:, None] * segments
    squared_distance = np.einsum("ij,ij->i", query - candidates, query - candidates)
    candidate_progress = np.asarray(
        reference.cumulative_s[indices], dtype=np.float64
    ) + fractions * np.asarray(reference.segment_lengths[indices], dtype=np.float64)
    continuity_valid = True
    if (
        previous_index is not None
        and previous_progress is not None
        and previous_position is not None
    ):
        displacement = query - np.asarray(previous_position, dtype=np.float64)
        predicted_delta = float(
            np.dot(displacement, reference.tangents[int(previous_index) % count])
        )
        length = reference.total_length
        candidate_delta = (
            candidate_progress - float(previous_progress) + 0.5 * length
        ) % length - 0.5 * length
        maximum_error = continuity_slack + reach_scale * float(np.linalg.norm(displacement))
        reachable = np.abs(candidate_delta - predicted_delta) <= maximum_error

        # Match the JAX kernel's segment-junction rule.  Closest-point progress
        # can jump at an outside polyline corner even under tiny physical
        # motion, so immediate neighbours are checked at their shared junction.
        # Non-adjacent candidates remain subject to the strict candidate-level
        # reachability bound, preserving branch/overpass protection.
        previous = int(previous_index) % count
        forward_index = (previous + 1) % count
        backward_index = (previous - 1) % count
        forward_handoff = indices == forward_index
        backward_handoff = indices == backward_index
        junction_progress = np.where(
            forward_handoff,
            reference.cumulative_s[forward_index],
            reference.cumulative_s[previous],
        )
        junction_delta = (
            junction_progress - float(previous_progress) + 0.5 * length
        ) % length - 0.5 * length
        junction_reachable = np.abs(junction_delta - predicted_delta) <= maximum_error
        adjacent_handoff = (forward_handoff | backward_handoff) & junction_reachable
        reachable = reachable | adjacent_handoff
        continuity_valid = bool(np.any(reachable))
        if continuity_valid:
            choice = int(np.argmin(np.where(reachable, squared_distance, np.inf)))
        else:
            fallback_cost = np.square(candidate_delta - predicted_delta) + (
                1e-3 * squared_distance
            )
            choice = int(np.argmin(fallback_cost))
    else:
        choice = int(np.argmin(squared_distance))

    index = int(indices[choice])
    fraction = float(fractions[choice])
    point = candidates[choice]
    tangent = np.asarray(reference.tangents[index], dtype=np.float64)
    next_index = (index + 1) % count
    lateral = (
        (1.0 - fraction) * reference.lateral_axes[index]
        + fraction * reference.lateral_axes[next_index]
    ).astype(np.float64)
    lateral -= tangent * float(np.dot(lateral, tangent))
    lateral /= max(float(np.linalg.norm(lateral)), 1e-8)
    road_up = np.cross(tangent, lateral)
    road_up /= max(float(np.linalg.norm(road_up)), 1e-8)
    residual = query - point
    lateral_error = float(np.dot(residual, lateral))
    vertical_error = float(np.dot(residual, road_up))
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    forward_tangent = float(np.dot(forward, tangent))
    forward_lateral = float(np.dot(forward, lateral))
    forward_up = float(np.dot(forward, road_up))
    heading_error = math.atan2(forward_lateral, forward_tangent)
    pitch_error = math.atan2(
        forward_up,
        math.sqrt(forward_tangent**2 + forward_lateral**2),
    )
    half_width = float(reference.widths[index, 0 if lateral_error >= 0.0 else 1])
    distance = math.sqrt(float(squared_distance[choice]))
    corridor_valid = abs(lateral_error) <= 2.0 * max(half_width, 1e-3) and abs(
        vertical_error
    ) <= max(1.0, 2.0 * half_width)
    up_valid = vehicle_up is None or float(np.dot(vehicle_up, road_up)) > -0.25
    return _WarpProjection(
        index=index,
        fraction=fraction,
        progress=float(candidate_progress[choice]),
        point=point.astype(np.float32),
        tangent=tangent.astype(np.float32),
        lateral_axis=lateral.astype(np.float32),
        up_axis=road_up.astype(np.float32),
        lateral_error=lateral_error,
        vertical_error=vertical_error,
        heading_error=heading_error,
        pitch_error=pitch_error,
        half_width=max(half_width, 1e-3),
        target_speed=float(
            np.clip(
                reference.target_speeds[index],
                target_speed_minimum,
                target_speed_limit
                if target_speed_limit is not None
                else reference.target_speeds[index],
            )
        ),
        distance=distance,
        continuity_valid=continuity_valid,
        valid=continuity_valid and corridor_valid and up_valid,
    )


def _physical_progress_delta(
    previous_position: np.ndarray,
    current_position: np.ndarray,
    projections: list[_WarpProjection],
    track_length: float | None = None,
    maximum_progress_distance: float | None = None,
) -> np.ndarray:
    """Return signed tangent displacement bounded by actual 3-D travel."""

    displacement = np.asarray(current_position) - np.asarray(previous_position)
    distance = np.linalg.norm(displacement, axis=1)
    tangents = np.asarray([projection.tangent for projection in projections])
    tangent_displacement = np.einsum("bi,bi->b", displacement, tangents)
    maximum_progress = distance
    if track_length is not None:
        maximum_progress = np.minimum(maximum_progress, 0.5 * track_length)
    if maximum_progress_distance is not None:
        maximum_progress = np.minimum(maximum_progress, maximum_progress_distance)
    result = np.clip(
        tangent_displacement,
        -maximum_progress,
        maximum_progress,
    )
    continuity_valid = np.asarray(
        [getattr(projection, "continuity_valid", True) for projection in projections],
        dtype=np.bool_,
    )
    return np.where(continuity_valid, result, 0.0).astype(np.float32)


def _road_relative_rollover(
    rotations: np.ndarray,
    projections: list[_WarpProjection],
    threshold: float,
) -> np.ndarray:
    vehicle_up = rotations[:, :, 2]
    road_up = np.asarray([projection.up_axis for projection in projections])
    return np.einsum("bi,bi->b", vehicle_up, road_up) < threshold


def _current_lap_time_numpy(
    time_seconds: np.ndarray,
    lap_start_time: np.ndarray,
    lap_armed: np.ndarray,
) -> np.ndarray:
    """Return elapsed lap time, suppressing partial randomized-start circuits."""

    return np.where(lap_armed, time_seconds - lap_start_time, 0.0).astype(np.float32)


def _bounded_frenet_error_costs_numpy(
    lateral_error: np.ndarray,
    half_width: np.ndarray,
    heading_error: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy equivalent of ``racing.bounded_frenet_error_costs``."""

    lateral_cost = np.clip(
        (lateral_error / np.maximum(half_width, 1e-3)) ** 2,
        0.0,
        1.0,
    )
    heading_cost = np.clip((heading_error / (0.5 * math.pi)) ** 2, 0.0, 1.0)
    return (
        lateral_cost.astype(np.float32, copy=False),
        heading_cost.astype(np.float32, copy=False),
    )


def _lap_time_reward_score_numpy(
    *,
    reward_config: Any,
    episode_config: Any,
    reference_time: float,
    last_lap_time: np.ndarray,
    lap_completed: np.ndarray,
) -> np.ndarray:
    """NumPy equivalent of ``racing.lap_time_reward_score``."""

    if reward_config.lap_time_mode == "reference_ratio":
        score = np.clip(
            reference_time / np.maximum(last_lap_time, 1e-6),
            0.0,
            REFERENCE_LAP_TIME_RATIO_CAP,
        )
    else:
        score = 1.0 - np.clip(
            last_lap_time / episode_config.duration_seconds,
            0.0,
            1.0,
        )
    return np.where(lap_completed, score, 0.0)


def _reward_terms_numpy(
    *,
    reward_config: Any,
    episode_config: Any,
    control_timestep: float,
    track_length: float,
    reference_time: float,
    progress_delta: np.ndarray,
    projection_continuity_valid: np.ndarray,
    projection_valid: np.ndarray,
    lateral_error: np.ndarray,
    half_width: np.ndarray,
    heading_error: np.ndarray,
    target_speed: np.ndarray,
    track_speed: np.ndarray,
    last_lap_time: np.ndarray,
    lap_completed: np.ndarray,
    offroad_fraction: np.ndarray,
    sustained_offroad: np.ndarray,
    action: np.ndarray,
    previous_action: np.ndarray,
    previous_lateral_error_cost: np.ndarray,
    previous_heading_error_cost: np.ndarray,
    jerk: np.ndarray,
    slip: np.ndarray,
    collision: np.ndarray,
    rollover: np.ndarray,
    unrecoverable: np.ndarray,
) -> RewardTerms:
    """NumPy reward kernel kept term-for-term equivalent to ``racing.reward_terms``."""

    cfg = reward_config
    dt = control_timestep
    positive_progress_allowed = (
        projection_valid
        & (np.abs(lateral_error) <= half_width)
        & (np.abs(heading_error) < 0.5 * math.pi)
        & (offroad_fraction <= 0.0)
    )
    credited_delta = np.where(
        (progress_delta > 0.0) & ~positive_progress_allowed,
        0.0,
        progress_delta,
    )
    safe_target_speed = np.maximum(target_speed, 0.5)
    normalized_speed_error = (track_speed - target_speed) / safe_target_speed
    lateral_error_cost, heading_error_cost = _bounded_frenet_error_costs_numpy(
        lateral_error,
        half_width,
        heading_error,
    )
    lateral_error_cost = np.where(
        projection_continuity_valid,
        lateral_error_cost,
        previous_lateral_error_cost,
    )
    heading_error_cost = np.where(
        projection_continuity_valid,
        heading_error_cost,
        previous_heading_error_cost,
    )
    lap_time_score = _lap_time_reward_score_numpy(
        reward_config=cfg,
        episode_config=episode_config,
        reference_time=reference_time,
        last_lap_time=last_lap_time,
        lap_completed=lap_completed,
    )
    normalized_jerk = np.minimum(
        np.sum((jerk / cfg.jerk_scale) ** 2, axis=1),
        cfg.jerk_clip,
    )
    terms = RewardTerms(
        progress=cfg.progress * np.clip(credited_delta / max(track_length, 1e-6), -0.5, 0.5),
        cross_track=-cfg.cross_track
        * np.minimum((lateral_error / half_width) ** 2, cfg.cross_track_cost_clip)
        * dt,
        heading=-cfg.heading * (heading_error / math.pi) ** 2 * dt,
        lateral_error_improvement=cfg.lateral_error_improvement
        * (previous_lateral_error_cost - lateral_error_cost),
        heading_error_improvement=cfg.heading_error_improvement
        * (previous_heading_error_cost - heading_error_cost),
        speed_tracking=-cfg.speed_tracking * normalized_speed_error**2 * dt,
        lap_completion=cfg.lap_completion * lap_completed,
        lap_time=cfg.lap_time * lap_time_score,
        offroad=(
            -cfg.offroad * offroad_fraction * dt - cfg.offroad_termination * sustained_offroad
        ),
        reverse=-cfg.reverse * np.maximum(-track_speed, 0.0) / safe_target_speed * dt,
        stall=-cfg.stall * (track_speed < episode_config.minimum_progress_speed) * dt,
        slip=-cfg.slip * slip**2 * dt,
        action_rate=-cfg.action_rate * np.sum((action - previous_action) ** 2, axis=1),
        jerk=-cfg.jerk * normalized_jerk * dt,
        collision=-cfg.collision * collision,
        rollover=-cfg.rollover * rollover,
        unrecoverable=-cfg.unrecoverable * unrecoverable,
    )
    # Python scalar configuration and angle constants can promote individual
    # NumPy expressions to float64.  Warp's public telemetry is explicitly
    # float32, matching MJX and avoiding mode-dependent reward PyTrees.
    return replace(
        terms,
        **{
            field_name: np.asarray(getattr(terms, field_name), dtype=np.float32)
            for field_name in terms.__dataclass_fields__
        },
    )


class WarpVisionBatchEnv:
    """Imperative native-``nworld`` RGB/depth environment.

    MuJoCo-Warp owns one device allocation containing every world.  This class
    deliberately must not be wrapped in ``jax.vmap``; actions and all telemetry
    have a leading ``warp_batch_size`` dimension.
    """

    action_size = 2

    def __init__(self, config: EnvConfig, track: TrackSpec | None = None):
        if config.resolved_backend != "warp" or config.observation.mode == "state":
            raise ValueError("WarpVisionBatchEnv requires a Warp image observation")
        if config.reset.mode != "authored":
            raise ValueError(
                "WarpVisionBatchEnv does not yet support reset mode "
                f"{config.reset.mode!r}; use ResetConfig(mode='authored')"
            )
        self.config = config
        self.batch_size = config.warp_batch_size
        self.track_spec = track or load_track(
            config.track.track, search_paths=config.track.search_paths
        )
        reference = self.track_spec.reference_line
        self._reference_lap_time = float(
            np.sum(
                reference.segment_lengths.astype(np.float64)
                / reference.target_speeds.astype(np.float64)
            )
        )
        self.model_mujoco = load_mujoco_model(config.vehicle, track=self.track_spec)
        self.model_ids = resolve_model_ids(self.model_mujoco)
        self._vehicle_mass = float(self.model_mujoco.body_mass.sum())
        commanded_speed = max(
            abs(config.vehicle.minimum_target_speed),
            abs(config.vehicle.maximum_target_speed),
        )
        self._maximum_progress_distance = (
            config.track.projection_continuity_slack
            + config.track.maximum_progress_speed_scale
            * commanded_speed
            * config.vehicle.control_timestep
        )
        self._reset_action = np.asarray(
            physical_action_to_normalized(
                np.zeros((2,), dtype=np.float32),
                config.vehicle,
            ),
            dtype=np.float32,
        )
        self._mjw, self._wp = _warp_modules()
        self.model = self._mjw.put_model(self.model_mujoco)
        base_friction = np.asarray(self.model.geom_friction.numpy(), dtype=np.float32)
        if base_friction.shape[0] != 1:
            raise RuntimeError(
                "MuJoCo-Warp model friction must start with one shared parameter row"
            )
        self._geom_friction_host = np.repeat(base_friction, self.batch_size, axis=0)
        # Model parameters with a leading ``*`` dimension can vary per native
        # world. Collision kernels select the row by contact.worldid.
        self.model.geom_friction = self._wp.array(
            np.ascontiguousarray(self._geom_friction_host),
            dtype=self.model.geom_friction.dtype,
            device=self.model.geom_friction.device,
        )
        self.data = self._mjw.make_data(self.model_mujoco, nworld=self.batch_size)
        camera_id = int(
            mujoco.mj_name2id(
                self.model_mujoco,
                mujoco.mjtObj.mjOBJ_CAMERA,
                config.observation.camera,
            )
        )
        if camera_id < 0:
            raise ValueError(
                f"unknown vehicle camera {config.observation.camera!r}; "
                "available cameras are first_person and third_person"
            )
        self._camera_id = camera_id
        camera_active = [index == camera_id for index in range(self.model_mujoco.ncam)]
        needs_rgb = config.observation.mode in {"rgb", "rgbd"}
        needs_depth = config.observation.mode in {"depth", "rgbd"}
        self.render_context = self._mjw.create_render_context(
            self.model_mujoco,
            nworld=self.batch_size,
            cam_res=(config.observation.width, config.observation.height),
            render_rgb=needs_rgb,
            render_depth=needs_depth,
            cam_active=camera_active,
            use_textures=True,
            use_shadows=False,
        )
        height, width = config.observation.height, config.observation.width
        self._rgb_device = (
            self._wp.zeros((self.batch_size, height, width), dtype=self._wp.vec3f)
            if needs_rgb
            else None
        )
        self._depth_device = (
            self._wp.zeros((self.batch_size, height, width), dtype=self._wp.float32)
            if needs_depth
            else None
        )
        self._track_arrays = self.track_spec.to_numpy()
        off_track_ids = np.flatnonzero(self._track_arrays.surface_off_track)
        self._outside_surface_id = int(off_track_ids[0]) if off_track_ids.size else 0
        self._wheel_qvel = np.asarray(
            [int(self.model_mujoco.jnt_dofadr[index]) for index in self.model_ids.wheel_joints],
            dtype=np.int32,
        )

    @property
    def control_timestep(self) -> float:
        return self.config.vehicle.control_timestep

    @property
    def observation_size(self) -> dict[str, tuple[int, ...]]:
        shape: dict[str, tuple[int, ...]] = {}
        prefix = (
            self.batch_size,
            self.config.observation.height,
            self.config.observation.width,
        )
        if self.config.observation.mode in {"rgb", "rgbd"}:
            shape["rgb"] = (*prefix, 3)
        if self.config.observation.mode in {"depth", "rgbd"}:
            shape["depth"] = (*prefix, 1)
        if self.config.observation.include_proprioception:
            shape["proprioception"] = (self.batch_size, 15)
        return shape

    def _copy_to_device(self, destination: Any, values: np.ndarray) -> None:
        source = self._wp.array(
            np.ascontiguousarray(values),
            dtype=destination.dtype,
            device=destination.device,
        )
        self._wp.copy(destination, source)

    def _restore_model_friction(self) -> None:
        """Restore the deterministic per-world model baseline before reset."""

        self._copy_to_device(self.model.geom_friction, self._geom_friction_host)

    def _repair_unrecoverable_kinematics(self, state: WarpBatchState) -> np.ndarray:
        """Make divergent lanes safe for batched projection/rendering."""

        qpos, qvel, unrecoverable = _sanitize_kinematics(
            state.data.qpos.numpy(),
            state.data.qvel.numpy(),
            state.previous_position,
            self.model_mujoco.qpos0,
        )
        if np.any(unrecoverable):
            self._copy_to_device(state.data.qpos, qpos)
            self._copy_to_device(state.data.qvel, qvel)
            self._mjw.forward(self.model, state.data)
        return unrecoverable

    def _render(self, state: WarpBatchState) -> VisionObservation:
        self._mjw.render(self.model, state.data, self.render_context)
        rgb = None
        depth = None
        if self._rgb_device is not None:
            self._mjw.get_rgb(self.render_context, self._camera_id, self._rgb_device)
            rgb = np.rint(np.clip(self._rgb_device.numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
        if self._depth_device is not None:
            self._mjw.get_depth(
                self.render_context,
                self._camera_id,
                self.config.observation.depth_max,
                self._depth_device,
            )
            depth = (
                self._depth_device.numpy().astype(np.float32, copy=False)
                * self.config.observation.depth_max
            )[..., None]
        proprioception = self._proprioception(state)
        return VisionObservation(
            rgb=rgb,
            depth=depth,
            proprioception=(
                proprioception if self.config.observation.include_proprioception else None
            ),
        )

    def _host_kinematics(
        self, state: WarpBatchState
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[_WarpProjection],
    ]:
        qpos = state.data.qpos.numpy()
        qvel = state.data.qvel.numpy()
        rotations = _rotation_matrix_wxyz(qpos[:, 3:7])
        linear = np.einsum("bij,bj->bi", rotations.transpose(0, 2, 1), qvel[:, :3])
        # Free-joint angular velocity is already expressed in the body frame.
        angular = qvel[:, 3:6]
        reference = self.track_spec.reference_line
        reference_count = reference.points.shape[0]
        headings = []
        for index in range(self.batch_size):
            segment_index = int(state.reference_index[index]) % reference_count
            fallback = (
                reference.points[(segment_index + 1) % reference_count]
                - reference.points[segment_index]
            )
            headings.append(_safe_projection_heading(rotations[index, :, 0], fallback))
        projections = [
            _project_reference_numpy(
                reference,
                qpos[index, :3],
                headings[index],
                previous_index=int(state.reference_index[index]),
                window=self.config.track.projection_window,
                previous_progress=float(state.progress[index]),
                previous_position=state.previous_position[index],
                vehicle_up=rotations[index, :, 2],
                reach_scale=self.config.track.projection_reach_scale,
                continuity_slack=self.config.track.projection_continuity_slack,
                target_speed_minimum=max(0.0, self.config.vehicle.minimum_target_speed),
                target_speed_limit=self.config.vehicle.maximum_target_speed,
            )
            for index in range(self.batch_size)
        ]
        return qpos, rotations, linear, angular, projections

    def _proprioception(self, state: WarpBatchState) -> np.ndarray:
        _, rotations, linear, angular, projections = self._host_kinematics(state)
        gravity = np.einsum(
            "bij,j->bi",
            rotations.transpose(0, 2, 1),
            np.asarray((0.0, 0.0, -1.0), dtype=np.float32),
        )
        reference = np.asarray(
            [
                (
                    projection.lateral_error / projection.half_width,
                    projection.vertical_error,
                    projection.heading_error / math.pi,
                    projection.target_speed,
                )
                for projection in projections
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            (linear, angular, gravity, state.previous_action, reference), axis=-1
        ).astype(np.float32, copy=False)

    def _surface_state(self, data: Any) -> tuple[np.ndarray, ...]:
        wheel_positions = data.xpos.numpy()[:, self.model_ids.wheel_bodies, :2]
        labels = self.track_spec.sample_surface(
            wheel_positions.reshape(-1, 2), outside_id=self._outside_surface_id
        ).reshape(self.batch_size, 4)
        traction = self._track_arrays.surface_traction[labels]
        resistance = self._track_arrays.surface_rolling_resistance[labels]
        offroad = self._track_arrays.surface_off_track[labels]
        return labels, traction, resistance, offroad.mean(axis=1)

    def reset(self, key: Any) -> tuple[VisionObservation, WarpBatchState]:
        """Reset every native Warp world from one deterministic seed/key."""

        rng = np.random.default_rng(_seed_from_key(key))
        self._restore_model_friction()
        self._mjw.reset_data(self.model, self.data)
        qpos = self.data.qpos.numpy()
        spawn_count = self._track_arrays.spawn_positions.shape[0]
        if self.config.reset.authored_spawn_index is None:
            indices = rng.integers(0, spawn_count, size=self.batch_size)
        else:
            if self.config.reset.authored_spawn_index >= spawn_count:
                raise ValueError(
                    "authored_spawn_index is outside the track's spawn-pose range: "
                    f"{self.config.reset.authored_spawn_index} >= {spawn_count}"
                )
            indices = np.full(
                self.batch_size,
                self.config.reset.authored_spawn_index,
                dtype=np.int64,
            )
        qpos[:, :3] = self._track_arrays.spawn_positions[indices]
        qpos[:, :2] += rng.uniform(
            -self.config.vehicle.spawn_xy_noise,
            self.config.vehicle.spawn_xy_noise,
            size=(self.batch_size, 2),
        )
        quaternions = self._track_arrays.spawn_quaternions_wxyz[indices].copy()
        yaw = rng.uniform(
            -self.config.vehicle.spawn_yaw_noise,
            self.config.vehicle.spawn_yaw_noise,
            size=self.batch_size,
        )
        c, s = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
        w, x, y, z = np.moveaxis(quaternions, -1, 0)
        qpos[:, 3:7] = np.stack(
            (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w),
            axis=-1,
        )
        self._copy_to_device(self.data.qpos, qpos)
        self.data.qvel.zero_()
        self.data.ctrl.zero_()
        self.data.xfrc_applied.zero_()
        self._mjw.forward(self.model, self.data)
        for _ in range(self.config.vehicle.settling_steps):
            self._mjw.step(self.model, self.data)
        # Settling establishes the contact pose.  Do not leak its drop/contact
        # impulse into the first policy transition or finite-difference jerk.
        self.data.qvel.zero_()
        self.data.ctrl.zero_()
        self.data.xfrc_applied.zero_()
        self._mjw.forward(self.model, self.data)
        positions = self.data.qpos.numpy()[:, :3]
        rotations = _rotation_matrix_wxyz(self.data.qpos.numpy()[:, 3:7])
        projections = [
            _project_reference_numpy(
                self.track_spec.reference_line,
                positions[index],
                rotations[index, :, 0],
                previous_index=None,
                window=self.config.track.projection_window,
                target_speed_minimum=max(0.0, self.config.vehicle.minimum_target_speed),
                target_speed_limit=self.config.vehicle.maximum_target_speed,
            )
            for index in range(self.batch_size)
        ]
        lateral_error_cost, heading_error_cost = _bounded_frenet_error_costs_numpy(
            np.asarray(
                [projection.lateral_error for projection in projections],
                dtype=np.float32,
            ),
            np.asarray(
                [projection.half_width for projection in projections],
                dtype=np.float32,
            ),
            np.asarray(
                [projection.heading_error for projection in projections],
                dtype=np.float32,
            ),
        )
        state = WarpBatchState(
            data=self.data,
            step=np.zeros(self.batch_size, dtype=np.int32),
            previous_action=np.broadcast_to(
                self._reset_action,
                (self.batch_size, 2),
            ).copy(),
            previous_velocity=np.zeros((self.batch_size, 3), dtype=np.float32),
            previous_acceleration=np.zeros((self.batch_size, 3), dtype=np.float32),
            previous_position=positions.copy(),
            previous_lateral_error_cost=lateral_error_cost.astype(np.float32),
            previous_heading_error_cost=heading_error_cost.astype(np.float32),
            reference_index=np.asarray(
                [projection.index for projection in projections], dtype=np.int32
            ),
            progress=np.asarray(
                [projection.progress for projection in projections], dtype=np.float32
            ),
            unwrapped_progress=np.zeros(self.batch_size, dtype=np.float32),
            next_checkpoint=np.zeros(self.batch_size, dtype=np.int32),
            lap_count=np.zeros(self.batch_size, dtype=np.int32),
            lap_armed=np.ones(self.batch_size, dtype=np.bool_),
            lap_start_time=np.zeros(self.batch_size, dtype=np.float32),
            last_lap_time=np.zeros(self.batch_size, dtype=np.float32),
            best_lap_time=np.full(self.batch_size, np.finfo(np.float32).max, dtype=np.float32),
            offroad_time=np.zeros(self.batch_size, dtype=np.float32),
            done=np.zeros(self.batch_size, dtype=np.bool_),
        )
        return self._render(state), state

    def _collisions(self, data: Any) -> np.ndarray:
        result = np.zeros(self.batch_size, dtype=np.bool_)
        contact_count = int(data.nacon.numpy().reshape(-1)[0])
        geoms = data.contact.geom.numpy()[:contact_count]
        worlds = data.contact.worldid.numpy()[:contact_count]
        distances = data.contact.dist.numpy()[:contact_count]
        for pair, world, distance in zip(geoms, worlds, distances, strict=True):
            if (
                distance < 0.0
                and 0 <= world < self.batch_size
                and self.model_ids.chassis_collision_geom in pair
            ):
                result[world] = True
        return result

    def step(
        self, key: Any, state: WarpBatchState, action: np.ndarray
    ) -> tuple[VisionObservation, WarpBatchState, np.ndarray, np.ndarray, StepInfo]:
        """Advance all native worlds by one control interval."""

        del key
        if state.data is not self.data:
            raise ValueError("state belongs to a different WarpVisionBatchEnv instance")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.batch_size, 2):
            raise ValueError(
                f"Warp actions must have shape ({self.batch_size}, 2), got {action.shape}"
            )
        preexisting_unrecoverable = self._repair_unrecoverable_kinematics(state)
        physical = action_to_physical(
            action,
            self.config.vehicle,
            normalized=self.config.action.mode == "normalized",
        ).astype(np.float32, copy=False)
        canonical_action = np.asarray(
            physical_action_to_normalized(physical, self.config.vehicle),
            dtype=np.float32,
        )
        _, traction, resistance, _ = self._surface_state(state.data)
        wheel_targets = np.broadcast_to(
            physical[:, 1, None], (self.batch_size, len(self.model_ids.wheel_joints))
        )
        controls = np.concatenate((physical[:, :1], wheel_targets), axis=1)
        self._copy_to_device(self.data.ctrl, controls)
        friction = self._geom_friction_host.copy()
        friction[:, self.model_ids.wheel_collision_geoms, 0] = traction
        self._copy_to_device(self.model.geom_friction, friction)
        qvel_before = self.data.qvel.numpy()
        velocity = qvel_before[:, :3]
        norm = np.linalg.norm(velocity, axis=1, keepdims=True)
        direction = velocity / np.maximum(norm, 1e-6)
        drag = (
            -direction[:, None, :]
            * resistance[:, :, None]
            * (self._vehicle_mass * 9.81 / len(self.model_ids.wheel_bodies))
            * self.config.vehicle.rolling_resistance_scale
        )
        drag[norm[:, 0] <= 1e-3] = 0.0
        applied = np.zeros(self.data.xfrc_applied.shape + (6,), dtype=np.float32)
        applied[:, self.model_ids.wheel_bodies, :3] = drag
        self._copy_to_device(self.data.xfrc_applied, applied)
        for _ in range(self.config.vehicle.control_decimation):
            self._mjw.step(self.model, self.data)

        stepped_unrecoverable = self._repair_unrecoverable_kinematics(state)
        qpos, rotations, linear, _, projections = self._host_kinematics(state)
        displacement = np.linalg.norm(qpos[:, :3] - state.previous_position, axis=1)
        implausible_motion = displacement > self._maximum_progress_distance
        projections = [
            replace(
                projection,
                continuity_valid=projection.continuity_valid
                and not bool(implausible_motion[index]),
                valid=projection.valid and not bool(implausible_motion[index]),
            )
            for index, projection in enumerate(projections)
        ]
        labels, traction, resistance, offroad_fraction = self._surface_state(self.data)
        next_step = state.step + 1
        time_seconds = next_step * self.control_timestep
        length = self.track_spec.reference_line.total_length
        progress = np.asarray([item.progress for item in projections], dtype=np.float32)
        progress_delta = _physical_progress_delta(
            state.previous_position,
            qpos[:, :3],
            projections,
            length,
            self._maximum_progress_distance,
        )
        unwrapped = state.unwrapped_progress + progress_delta
        next_checkpoint = state.next_checkpoint.copy()
        lap_count = state.lap_count.copy()
        lap_armed = state.lap_armed.copy()
        lap_start = state.lap_start_time.copy()
        last_lap = state.last_lap_time.copy()
        best_lap = state.best_lap_time.copy()
        lap_completed = np.zeros(self.batch_size, dtype=np.bool_)
        for index in range(self.batch_size):
            lap, completed = advance_lap_progress(
                self.track_spec,
                LapProgress(
                    next_checkpoint=int(state.next_checkpoint[index]),
                    lap_count=int(state.lap_count[index]),
                    lap_armed=bool(state.lap_armed[index]),
                    lap_start_time=float(state.lap_start_time[index]),
                    last_lap_time=(
                        float(state.last_lap_time[index])
                        if state.last_lap_time[index] > 0
                        else math.nan
                    ),
                    best_lap_time=(
                        float(state.best_lap_time[index])
                        if state.best_lap_time[index] < np.finfo(np.float32).max
                        else math.nan
                    ),
                ),
                state.previous_position[index],
                qpos[index, :3],
                float(time_seconds[index]),
            )
            next_checkpoint[index] = lap.next_checkpoint
            lap_count[index] = lap.lap_count
            lap_armed[index] = lap.lap_armed
            lap_start[index] = lap.lap_start_time
            last_lap[index] = 0.0 if math.isnan(lap.last_lap_time) else lap.last_lap_time
            best_lap[index] = (
                np.finfo(np.float32).max if math.isnan(lap.best_lap_time) else lap.best_lap_time
            )
            lap_completed[index] = completed

        offroad = offroad_fraction > 0
        offroad_event = offroad & (state.offroad_time <= 0)
        offroad_time = np.where(
            offroad, state.offroad_time + self.control_timestep, 0.0
        ).astype(np.float32)
        collision = self._collisions(self.data)
        rollover = _road_relative_rollover(
            rotations,
            projections,
            self.config.episode.rollover_up_z,
        )
        unrecoverable = preexisting_unrecoverable | stepped_unrecoverable | implausible_motion
        sustained_offroad = offroad_time >= self.config.episode.offroad_grace_seconds
        terminated = collision | rollover | sustained_offroad | unrecoverable
        truncated = next_step >= self.config.max_steps
        done = state.done | terminated | truncated
        termination_code = np.select(
            (collision, rollover, sustained_offroad, unrecoverable),
            (
                TERMINATION_COLLISION,
                TERMINATION_ROLLOVER,
                TERMINATION_OFFROAD,
                TERMINATION_UNRECOVERABLE,
            ),
            default=TERMINATION_NONE,
        ).astype(np.int32)
        truncation_code = np.where(truncated, TRUNCATION_TIME_LIMIT, TRUNCATION_NONE).astype(
            np.int32
        )
        qvel = self.data.qvel.numpy()
        wheel_speed = qvel[:, self._wheel_qvel].mean(axis=1) * self.config.vehicle.wheel_radius
        speed = linear[:, 0]
        slip = np.abs(wheel_speed - speed) / np.maximum(np.abs(speed), 0.5)
        widths = np.asarray([projection.half_width for projection in projections])
        lateral = np.asarray(
            [projection.lateral_error for projection in projections],
            dtype=np.float32,
        )
        vertical = np.asarray(
            [projection.vertical_error for projection in projections], dtype=np.float32
        )
        heading = np.asarray(
            [projection.heading_error for projection in projections], dtype=np.float32
        )
        pitch = np.asarray(
            [projection.pitch_error for projection in projections], dtype=np.float32
        )
        projection_valid = np.asarray(
            [projection.valid for projection in projections], dtype=np.bool_
        )
        continuity_valid = np.asarray(
            [projection.continuity_valid for projection in projections], dtype=np.bool_
        )
        target_speed = np.asarray(
            [projection.target_speed for projection in projections],
            dtype=np.float32,
        )
        world_velocity = qvel[:, :3]
        tangents = np.asarray([projection.tangent for projection in projections])
        track_speed = np.einsum("bi,bi->b", world_velocity, tangents)
        cfg = self.config.reward
        dt = self.control_timestep
        acceleration = (world_velocity - state.previous_velocity) / dt
        jerk = (acceleration - state.previous_acceleration) / dt
        terms = _reward_terms_numpy(
            reward_config=cfg,
            episode_config=self.config.episode,
            control_timestep=dt,
            track_length=length,
            reference_time=self._reference_lap_time,
            progress_delta=progress_delta,
            projection_continuity_valid=continuity_valid,
            projection_valid=projection_valid,
            lateral_error=lateral,
            half_width=widths,
            heading_error=heading,
            target_speed=target_speed,
            track_speed=track_speed,
            last_lap_time=last_lap,
            lap_completed=lap_completed,
            offroad_fraction=offroad_fraction,
            sustained_offroad=sustained_offroad,
            action=canonical_action,
            previous_action=state.previous_action,
            previous_lateral_error_cost=state.previous_lateral_error_cost,
            previous_heading_error_cost=state.previous_heading_error_cost,
            jerk=jerk,
            slip=slip,
            collision=collision,
            rollover=rollover,
            unrecoverable=unrecoverable,
        )
        reward = np.where(unrecoverable, -cfg.unrecoverable, terms.total()).astype(np.float32)
        lateral_error_cost, heading_error_cost = _bounded_frenet_error_costs_numpy(
            lateral,
            widths,
            heading,
        )
        retained_lateral_error_cost = np.where(
            continuity_valid,
            lateral_error_cost,
            state.previous_lateral_error_cost,
        ).astype(np.float32)
        retained_heading_error_cost = np.where(
            continuity_valid,
            heading_error_cost,
            state.previous_heading_error_cost,
        ).astype(np.float32)
        retained_reference_index = np.where(
            continuity_valid,
            np.asarray([projection.index for projection in projections], dtype=np.int32),
            state.reference_index,
        ).astype(np.int32)
        retained_progress = np.where(
            continuity_valid,
            progress,
            state.progress,
        ).astype(np.float32)
        credited_delta = np.where(
            (progress_delta > 0.0)
            & ~(
                projection_valid
                & (np.abs(lateral) <= widths)
                & (np.abs(heading) < 0.5 * math.pi)
                & (offroad_fraction <= 0.0)
            ),
            0.0,
            progress_delta,
        ).astype(np.float32)
        next_state = WarpBatchState(
            data=self.data,
            step=next_step,
            previous_action=canonical_action,
            previous_velocity=world_velocity,
            previous_acceleration=acceleration,
            previous_position=qpos[:, :3].copy(),
            previous_lateral_error_cost=retained_lateral_error_cost,
            previous_heading_error_cost=retained_heading_error_cost,
            reference_index=retained_reference_index,
            progress=retained_progress,
            unwrapped_progress=unwrapped,
            next_checkpoint=next_checkpoint,
            lap_count=lap_count,
            lap_armed=lap_armed,
            lap_start_time=lap_start,
            last_lap_time=last_lap,
            best_lap_time=best_lap,
            offroad_time=offroad_time,
            done=done,
        )
        info = StepInfo(
            terminated=terminated,
            truncated=truncated,
            termination_code=termination_code,
            truncation_code=truncation_code,
            collision=collision,
            rollover=rollover,
            unrecoverable=unrecoverable,
            offroad=offroad,
            offroad_event=offroad_event,
            surface_id=labels[:, 0].astype(np.int32),
            wheel_surface_ids=labels.astype(np.int32),
            surface_traction=traction.mean(axis=1).astype(np.float32),
            surface_rolling_resistance=resistance.mean(axis=1).astype(np.float32),
            progress=retained_progress,
            progress_delta=progress_delta,
            projected_progress_delta=(
                (progress - state.progress + 0.5 * length) % length - 0.5 * length
            ).astype(np.float32),
            credited_progress_delta=credited_delta,
            offroad_fraction=offroad_fraction.astype(np.float32),
            projection_continuity_valid=continuity_valid,
            projection_valid=projection_valid,
            lateral_error=lateral,
            vertical_error=vertical,
            heading_error=heading,
            pitch_error=pitch,
            speed=speed,
            track_speed=track_speed,
            target_speed=target_speed,
            slip=slip,
            lap_count=lap_count,
            current_lap_time=_current_lap_time_numpy(
                time_seconds,
                lap_start,
                lap_armed,
            ),
            last_lap_time=last_lap,
            best_lap_time=best_lap,
            lap_completed=lap_completed,
            rewards=terms,
        )
        return self._render(next_state), next_state, reward, done, info


__all__ = ["WarpVisionBatchEnv"]
